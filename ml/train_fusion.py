"""
Multimodal Adaptive Fusion Model Training with Full-Subset Modality Dropout.
Key improvements over v1.0:
1. Modality dropout samples ALL 7 non-empty subsets (especially [1, 0, 0] Patient Only).
2. Auxiliary single-modality losses prevent shortcut learning and force each encoder
   (especially PatientEncoder) to learn standalone predictive representations.
3. Checkpoint selection optimizes MEAN validation AUROC across all 4 clinical masks
   ([1,0,0], [1,1,0], [1,0,1], [1,1,1]) using deepcopy (fixes shallow-copy bug).
4. Per-mask post-hoc Temperature Scaling + validation Youden's J threshold selection.
5. Synthetic demo pairing removes trivial sine-wave leakage and adds realistic overlap
   (explicitly labeled as synthetic_paired_demo — NOT clinical validation).
"""
from __future__ import annotations

import copy
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from ml.calibration.temp_scale import (
    TemperatureScaler,
    expected_calibration_error,
    find_optimal_threshold,
    fit_per_mask_temperatures,
    fit_temperature,
    mask_to_key,
)
from ml.models.risk_head import MultimodalCDSSModel
from ml.pipelines.blood_pipeline import build_blood_vector
from ml.pipelines.ecg_pipeline import generate_synthetic_ecg, preprocess_ecg
from ml.pipelines.patient_pipeline import build_features, load_and_clean

DATA_PATH = REPO_ROOT / "datasets" / "raw" / "uci_heart.csv"
ARTIFACTS_DIR = REPO_ROOT / "models" / "artifacts"
METADATA_DIR = REPO_ROOT / "models" / "metadata"

# All 4 clinical inference masks (patient always available at visit time)
CLINICAL_EVAL_MASKS: List[Tuple[str, List[float]]] = [
    ("Patient only", [1.0, 0.0, 0.0]),
    ("Patient + Blood", [1.0, 1.0, 0.0]),
    ("Patient + ECG", [1.0, 0.0, 1.0]),
    ("Patient + Blood + ECG", [1.0, 1.0, 1.0]),
]

# All 7 non-empty modality subsets with balanced sampling weights favoring
# clinically evaluated combinations so [1, 0, 0] is thoroughly trained.
ALL_NON_EMPTY_MASKS: List[List[float]] = [
    [1.0, 0.0, 0.0],  # Patient only (heavily trained)
    [0.0, 1.0, 0.0],  # Blood only
    [0.0, 0.0, 1.0],  # ECG only
    [1.0, 1.0, 0.0],  # Patient + Blood
    [1.0, 0.0, 1.0],  # Patient + ECG
    [0.0, 1.0, 1.0],  # Blood + ECG
    [1.0, 1.0, 1.0],  # All 3 modalities
]
DEFAULT_MASK_WEIGHTS: List[float] = [0.22, 0.05, 0.05, 0.18, 0.18, 0.07, 0.25]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MultimodalDataset(Dataset):
    """
    Dataset combining tabular patient features, blood panel vector, and ECG signal.
    """
    def __init__(self, patient_feats: np.ndarray, blood_feats: np.ndarray, ecg_signals: np.ndarray, labels: np.ndarray):
        self.patient = torch.tensor(patient_feats, dtype=torch.float32)
        self.blood = torch.tensor(blood_feats, dtype=torch.float32)
        self.ecg = torch.tensor(ecg_signals, dtype=torch.float32).unsqueeze(1)  # (N, 1, 1000)
        self.labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)   # (N, 1)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.patient[idx], self.blood[idx], self.ecg[idx], self.labels[idx]


def apply_modality_dropout(
    mask_batch: torch.Tensor,
    drop_prob: float = 0.75,
    mask_weights: Optional[List[float]] = None,
) -> torch.Tensor:
    """
    Samples across ALL 7 non-empty modality subsets (including [1, 0, 0] Patient only).
    With probability (1 - drop_prob) retains the full mask [1, 1, 1]; otherwise samples
    from ALL_NON_EMPTY_MASKS using weighted probabilities.
    Guarantees at least one modality is always available.
    """
    weights = mask_weights if mask_weights is not None else DEFAULT_MASK_WEIGHTS
    new_mask = mask_batch.clone()
    batch_size = mask_batch.size(0)
    for i in range(batch_size):
        if random.random() < drop_prob:
            chosen = random.choices(ALL_NON_EMPTY_MASKS, weights=weights, k=1)[0]
            new_mask[i] = torch.tensor(chosen, dtype=mask_batch.dtype, device=mask_batch.device)
    return new_mask


def generate_paired_multimodal_data(
    df: pd.DataFrame,
    y: np.ndarray,
    random_state: int = 42,
    realistic: bool = True,
    use_cache: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Synthesize paired blood reports and ECG waveforms for research demonstration.
    NOTE: Explicitly synthetic-paired demonstration data — NOT real clinical validation.

    When realistic=True (default):
    - Removes the trivial deterministic sine wave from high-risk ECGs.
    - Varies random_state, heart rate, and noise per patient.
    - Uses overlapping physiological distributions for blood analytes so neither
      auxiliary modality acts as a zero-noise label leak.
    Caches output to datasets/synthetic/paired_demo_cache_v2.npz so train/eval/ablation
    share the exact same paired dataset quickly.
    """
    cache_path = REPO_ROOT / "datasets" / "synthetic" / f"paired_demo_cache_v2_r{int(realistic)}_s{random_state}.npz"
    if use_cache and cache_path.exists():
        data = np.load(cache_path)
        bld_cached = data["blood"]
        ecg_cached = data["ecg"]
        if len(bld_cached) == len(df) and len(ecg_cached) == len(df):
            return bld_cached.astype(np.float32), ecg_cached.astype(np.float32)

    rng = np.random.RandomState(random_state)
    n = len(df)

    blood_list = []
    ecg_list = []

    print(f"Generating synthetic paired demo data for {n} patients (realistic={realistic})...", flush=True)
    for i in range(n):
        is_high_risk = bool(y[i] == 1)
        age = float(df.iloc[i].get("age", 55.0))
        chol = float(df.iloc[i].get("chol", 240.0))
        fbs = float(df.iloc[i].get("fbs", 0.0))
        trestbps = float(df.iloc[i].get("trestbps", 130.0))

        # 1. Blood panel synthesis with realistic physiological overlap
        ldl_base = (chol * 0.58) if chol > 100 else 120.0
        if realistic:
            # Overlapping distributions: weak-to-moderate signal, not linearly separable
            risk_shift = 1.0 if is_high_risk else 0.0
            ldl = np.clip(ldl_base + rng.normal(12.0 * risk_shift, 26.0), 55.0, 260.0)
            hdl = np.clip(rng.normal(48.0 - 6.0 * risk_shift, 12.0), 22.0, 95.0)
            tg = np.clip(rng.normal(128.0 + 28.0 * risk_shift + 0.15 * max(chol - 200.0, 0.0), 48.0), 50.0, 380.0)
            glucose = np.clip(rng.normal(96.0 + 18.0 * fbs + 10.0 * risk_shift, 22.0), 65.0, 240.0)
            hba1c = np.clip(rng.normal(5.45 + 0.55 * fbs + 0.35 * risk_shift + 0.005 * max(age - 45.0, 0.0), 0.65), 4.4, 9.5)
            crp = np.clip(rng.normal(1.6 + 1.1 * risk_shift + 0.01 * max(trestbps - 120.0, 0.0), 1.4), 0.2, 10.0)
        else:
            if is_high_risk:
                ldl = ldl_base + rng.normal(25.0, 15.0)
                hdl = max(35.0 + rng.normal(-5.0, 5.0), 20.0)
                tg = 160.0 + rng.normal(40.0, 25.0)
                glucose = 110.0 + rng.normal(20.0, 15.0)
                hba1c = 6.2 + rng.normal(0.6, 0.4)
                crp = 3.5 + rng.normal(1.5, 0.8)
            else:
                ldl = max(ldl_base - 10.0 + rng.normal(0.0, 10.0), 60.0)
                hdl = max(52.0 + rng.normal(5.0, 6.0), 38.0)
                tg = max(110.0 + rng.normal(0.0, 20.0), 50.0)
                glucose = max(90.0 + rng.normal(0.0, 10.0), 70.0)
                hba1c = max(5.2 + rng.normal(0.0, 0.3), 4.5)
                crp = max(0.9 + rng.normal(0.0, 0.4), 0.2)

        bld_dict = {
            "total_cholesterol": chol,
            "ldl": float(ldl),
            "hdl": float(hdl),
            "triglycerides": float(tg),
            "glucose": float(glucose),
            "hba1c": float(hba1c),
            "crp": float(crp),
        }
        bld_vec, _ = build_blood_vector(bld_dict)
        blood_list.append(bld_vec[0])

        # 2. ECG signal synthesis (unique seed, HR & noise per patient — NO deterministic sine leak)
        patient_seed = int(random_state * 1000 + i)
        if realistic:
            base_hr = rng.normal(78.0 if is_high_risk else 70.0, 11.0)
            hr = int(np.clip(round(base_hr), 50, 115))
            noise_lvl = float(np.clip(rng.normal(0.08 if is_high_risk else 0.06, 0.03), 0.02, 0.20))
            raw_ecg = generate_synthetic_ecg(
                duration_sec=10,
                sampling_rate=100,
                heart_rate=hr,
                noise=noise_lvl,
                random_state=patient_seed,
            )
            # Subtle, overlapping ST-like drift/jitter instead of deterministic sine wave
            if is_high_risk and rng.rand() < 0.45:
                t = np.linspace(0.0, 10.0, len(raw_ecg))
                drift_freq = rng.uniform(0.15, 0.45)
                drift_amp = rng.uniform(0.04, 0.12)
                raw_ecg = raw_ecg + (drift_amp * np.sin(2.0 * np.pi * drift_freq * t + rng.uniform(0, 2 * np.pi))).astype(np.float32)
        else:
            raw_ecg = generate_synthetic_ecg(duration_sec=10, sampling_rate=100, random_state=patient_seed)

        ecg_proc, _ = preprocess_ecg(raw_ecg)
        ecg_list.append(ecg_proc)
        if (i + 1) % 75 == 0 or (i + 1) == n:
            print(f"  Generated {i + 1}/{n} paired samples", flush=True)

    bld_arr = np.array(blood_list, dtype=np.float32)
    ecg_arr = np.array(ecg_list, dtype=np.float32)
    if use_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, blood=bld_arr, ecg=ecg_arr)
        print(f"  Cached paired demo dataset to {cache_path}", flush=True)
    return bld_arr, ecg_arr


def evaluate_val_logits_by_mask(
    model: nn.Module,
    dataset: MultimodalDataset,
    masks: List[Tuple[str, List[float]]] = CLINICAL_EVAL_MASKS,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
    """Run forward pass for each clinical evaluation mask (reusing encoder outputs)."""
    model.eval()
    logits_by_mask: Dict[str, torch.Tensor] = {}
    aurocs: Dict[str, float] = {}
    y_true = dataset.labels.numpy().ravel()
    can_reuse = hasattr(model, "encode_modalities") and hasattr(model, "fuse_from_embeddings")

    with torch.no_grad():
        if can_reuse:
            e_pat, e_bld, e_ecg = model.encode_modalities(dataset.patient, dataset.blood, dataset.ecg)
        for _, m_vals in masks:
            key = mask_to_key(m_vals)
            mask_t = torch.tensor([m_vals], dtype=torch.float32).repeat(len(dataset), 1)
            if can_reuse:
                out = model.fuse_from_embeddings(e_pat, e_bld, e_ecg, mask_t)
            else:
                out = model(dataset.patient, dataset.blood, dataset.ecg, mask_t)
            logits = out[0] if isinstance(out, tuple) else out
            logits_by_mask[key] = logits
            probs = torch.sigmoid(logits).numpy().ravel()
            aurocs[key] = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.5

    return logits_by_mask, aurocs


def fit_model_on_splits(
    train_ds: MultimodalDataset,
    val_ds: MultimodalDataset,
    patient_dim: int,
    epochs: int = 80,
    batch_size: int = 32,
    lr: float = 5e-4,
    weight_decay: float = 2e-2,
    aux_patient_weight: float = 0.8,
    aux_other_weight: float = 0.25,
    drop_prob: float = 0.75,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[MultimodalCDSSModel, TemperatureScaler, Dict[str, float], Dict[str, float], Dict[str, float], float]:
    """
    Train MultimodalCDSSModel end-to-end on provided train/val datasets.
    Returns:
        model, global_temp_scaler, per_mask_temps, per_mask_thresholds, best_val_aurocs, mean_best_val_auroc
    """
    set_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = MultimodalCDSSModel(patient_dim=patient_dim, blood_dim=7, embed_dim=32)

    y_tr = train_ds.labels.numpy().ravel()
    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=6)

    best_val_score = float("inf")
    best_mean_auc = -1.0
    best_val_aurocs: Dict[str, float] = {}
    best_weights = None

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0

        for pat_x, bld_x, ecg_x, labels in train_loader:
            optimizer.zero_grad()
            bsz = pat_x.size(0)

            # Encode each modality ONCE per batch, then reuse across main + auxiliary masks (~4x faster)
            e_pat, e_bld, e_ecg = model.encode_modalities(pat_x, bld_x, ecg_x)

            # Main masked-fusion loss over all 7 non-empty subsets
            mask = torch.ones((bsz, 3), dtype=torch.float32)
            mask = apply_modality_dropout(mask, drop_prob=drop_prob)
            logits, _, _ = model.fuse_from_embeddings(e_pat, e_bld, e_ecg, mask)
            main_loss = criterion(logits, labels)

            # Auxiliary single-modality losses to prevent shortcut dominance
            pat_mask = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32).repeat(bsz, 1)
            pat_logits, _, _ = model.fuse_from_embeddings(e_pat, e_bld, e_ecg, pat_mask)
            loss_pat = criterion(pat_logits, labels)

            bld_mask = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32).repeat(bsz, 1)
            bld_logits, _, _ = model.fuse_from_embeddings(e_pat, e_bld, e_ecg, bld_mask)
            loss_bld = criterion(bld_logits, labels)

            ecg_mask = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32).repeat(bsz, 1)
            ecg_logits, _, _ = model.fuse_from_embeddings(e_pat, e_bld, e_ecg, ecg_mask)
            loss_ecg = criterion(ecg_logits, labels)

            loss = (
                main_loss
                + aux_patient_weight * loss_pat
                + aux_other_weight * (loss_bld + loss_ecg)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            epoch_loss += loss.item() * len(labels)

        # Evaluate across ALL 4 clinical masks for checkpointing
        # Optimize mean validation BCE (proper scoring rule: rewards BOTH ranking & calibration)
        val_logits_by_mask, val_aurocs = evaluate_val_logits_by_mask(model, val_ds)
        mean_val_auc = float(np.mean(list(val_aurocs.values())))
        mean_val_bce = float(np.mean([
            criterion(logits, val_ds.labels).item() for logits in val_logits_by_mask.values()
        ]))
        scheduler.step(mean_val_bce)

        if mean_val_bce < best_val_score:
            best_val_score = mean_val_bce
            best_mean_auc = mean_val_auc
            best_val_aurocs = dict(val_aurocs)
            best_weights = copy.deepcopy(model.state_dict())

        if verbose and (epoch % 10 == 0 or epoch == epochs):
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | Loss: {epoch_loss / len(train_ds):.4f} | "
                f"Val BCE: {mean_val_bce:.4f} | Val Mean AUROC: {mean_val_auc:.4f} | "
                f"P={val_aurocs['1,0,0']:.3f} PB={val_aurocs['1,1,0']:.3f} "
                f"PE={val_aurocs['1,0,1']:.3f} PBE={val_aurocs['1,1,1']:.3f}"
            )

    if best_weights is not None:
        model.load_state_dict(best_weights)

    # Post-hoc Calibration: fit BOTH global (across all 4 masks) and per-mask Temperature Scalers
    val_logits_by_mask, _ = evaluate_val_logits_by_mask(model, val_ds)

    all_val_logits = torch.cat(list(val_logits_by_mask.values()), dim=0)
    all_val_labels = val_ds.labels.repeat(len(val_logits_by_mask), 1)
    global_temp_scaler = fit_temperature(all_val_logits, all_val_labels)

    per_mask_scalers, per_mask_temps = fit_per_mask_temperatures(val_logits_by_mask, val_ds.labels)

    # Validation-set optimal thresholds per mask (Youden's J)
    per_mask_thresholds: Dict[str, float] = {}
    y_val_np = val_ds.labels.numpy().ravel()
    for key, logits in val_logits_by_mask.items():
        cal_probs = torch.sigmoid(per_mask_scalers[key](logits)).detach().numpy().ravel()
        per_mask_thresholds[key] = find_optimal_threshold(cal_probs, y_val_np, method="youden")

    return (
        model,
        global_temp_scaler,
        per_mask_temps,
        per_mask_thresholds,
        best_val_aurocs,
        best_mean_auc,
    )


def train_fusion_model(epochs: int = 80, batch_size: int = 32, lr: float = 0.0005, seed: int = 42):
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    df = load_and_clean(DATA_PATH)
    y = (pd.to_numeric(df["target"], errors="coerce") > 0).astype(int).values

    # Stratified 70/15/15 split
    train_idx, temp_idx = train_test_split(np.arange(len(y)), test_size=0.30, stratify=y, random_state=42)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.50, stratify=y[temp_idx], random_state=42)

    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_val = df.iloc[val_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)

    # Patient features (fit scaler strictly on train split)
    X_train_p, scaler, feature_names = build_features(df_train, fit=True)
    X_val_p, _, _ = build_features(df_val, scaler=scaler, fit=False)
    X_test_p, _, _ = build_features(df_test, scaler=scaler, fit=False)

    # Realistic synthetic demonstration pairing (no trivial sine-wave leakage)
    bld_all, ecg_all = generate_paired_multimodal_data(df, y, random_state=42, realistic=True)

    train_ds = MultimodalDataset(X_train_p, bld_all[train_idx], ecg_all[train_idx], y[train_idx])
    val_ds = MultimodalDataset(X_val_p, bld_all[val_idx], ecg_all[val_idx], y[val_idx])
    test_ds = MultimodalDataset(X_test_p, bld_all[test_idx], ecg_all[test_idx], y[test_idx])

    print("\n--- TRAINING ADAPTIVE MULTIMODAL FUSION MODEL (v2.0) ---")
    print("Data mode: synthetic_paired_demo (realistic overlapping noise, no ECG sine-wave leak)")
    (
        model,
        global_temp_scaler,
        per_mask_temps,
        per_mask_thresholds,
        best_val_aurocs,
        best_mean_auc,
    ) = fit_model_on_splits(
        train_ds=train_ds,
        val_ds=val_ds,
        patient_dim=X_train_p.shape[1],
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
        verbose=True,
    )

    # Compute validation ECE per mask and mean
    val_logits_by_mask, _ = evaluate_val_logits_by_mask(model, val_ds)
    y_val_np = val_ds.labels.numpy().ravel()
    per_mask_val_ece: Dict[str, float] = {}
    for key, logits in val_logits_by_mask.items():
        t_val = per_mask_temps[key]
        cal_probs = torch.sigmoid(logits / t_val).detach().numpy().ravel()
        per_mask_val_ece[key] = round(expected_calibration_error(cal_probs, y_val_np), 4)
    mean_val_ece = round(float(np.mean(list(per_mask_val_ece.values()))), 4)

    print("\n--- CALIBRATION & THRESHOLDS (FIT ON VALIDATION SET) ---")
    print(f"Global Temperature T (all 4 masks): {float(global_temp_scaler.temperature.item()):.4f}")
    print(f"Per-Mask Temperatures: {per_mask_temps}")
    print(f"Per-Mask Thresholds (Youden J): {per_mask_thresholds}")
    print(f"Per-Mask Validation ECE: {per_mask_val_ece} | Mean Val ECE: {mean_val_ece:.4f}")

    # Save Model Artifacts
    joblib.dump(scaler, ARTIFACTS_DIR / "patient_scaler.joblib")
    torch.save(model.state_dict(), ARTIFACTS_DIR / "fusion_model.pt")
    torch.save(global_temp_scaler.state_dict(), ARTIFACTS_DIR / "temperature_scaler.pt")

    # Save metadata (keeps all existing keys for backend/UI compatibility)
    training_info = {
        "model_name": "Adaptive Multimodal CDSS",
        "version": "fusion-v1.0",
        "training_revision": "v2-all-masks-aux-loss-per-mask-calib",
        "data_mode": "synthetic_paired_demo",
        "patient_dim": int(X_train_p.shape[1]),
        "blood_dim": 7,
        "ecg_length": 1000,
        "embed_dim": 32,
        "best_val_auroc": round(best_mean_auc, 4),
        "best_val_aurocs_by_mask": {k: round(v, 4) for k, v in best_val_aurocs.items()},
        "temperature": round(float(global_temp_scaler.temperature.item()), 4),
        "per_mask_temperatures": per_mask_temps,
        "per_mask_thresholds": per_mask_thresholds,
        "validation_ece": mean_val_ece,
        "validation_ece_by_mask": per_mask_val_ece,
        "feature_names": feature_names,
    }
    (METADATA_DIR / "fusion_metrics.json").write_text(json.dumps(training_info, indent=2), encoding="utf-8")
    print(f"\nSaved trained fusion weights to {ARTIFACTS_DIR / 'fusion_model.pt'}")
    return model, global_temp_scaler, test_ds


if __name__ == "__main__":
    train_fusion_model()
