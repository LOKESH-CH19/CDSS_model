"""
Fair Research Ablation Experiments (Section 23 of Build Manual).
Trains all 3 architectures END-TO-END with the exact same data splits, seed,
epochs, optimizer, modality-dropout schedule, auxiliary losses, validation
checkpointing (mean AUROC across 4 masks), per-mask temperature scaling,
and validation Youden's J thresholding:
1. Proposed Adaptive Masked Attention Fusion (F = Σ a_m w_m E_m / Σ a_m w_m)
2. Ablation 1 (Exp 8): Uniform Masked Averaging (F = Σ a_m E_m / Σ a_m)
3. Ablation 2 (Exp 6): Naive Zero-Filled Concatenation (no mask re-normalization)
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import brier_score_loss, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from ml.calibration.temp_scale import (
    expected_calibration_error,
    find_optimal_threshold,
    fit_per_mask_temperatures,
    mask_to_key,
)
from ml.models.blood_encoder import BloodEncoder
from ml.models.ecg_encoder import ECGEncoder
from ml.models.patient_encoder import PatientEncoder
from ml.models.risk_head import MultimodalCDSSModel, RiskHead
from ml.pipelines.patient_pipeline import build_features, load_and_clean
from ml.train_fusion import (
    CLINICAL_EVAL_MASKS,
    DATA_PATH,
    MultimodalDataset,
    apply_modality_dropout,
    evaluate_val_logits_by_mask,
    generate_paired_multimodal_data,
    set_seed,
)

ARTIFACTS_DIR = REPO_ROOT / "models" / "artifacts"
METADATA_DIR = REPO_ROOT / "models" / "metadata"
DOCS_DIR = REPO_ROOT / "docs"


class UniformAverageModel(nn.Module):
    """End-to-end multimodal model using masked uniform averaging instead of attention."""
    def __init__(self, patient_dim: int = 20, blood_dim: int = 7, embed_dim: int = 32):
        super().__init__()
        self.patient_encoder = PatientEncoder(input_dim=patient_dim, embed_dim=embed_dim)
        self.blood_encoder = BloodEncoder(input_dim=blood_dim, embed_dim=embed_dim)
        self.ecg_encoder = ECGEncoder(in_channels=1, embed_dim=embed_dim)
        self.risk_head = RiskHead(embed_dim=embed_dim)

    def encode_modalities(self, pat_x, bld_x, ecg_x):
        return (
            self.patient_encoder(pat_x),
            self.blood_encoder(bld_x),
            self.ecg_encoder(ecg_x),
        )

    def fuse_from_embeddings(self, e_pat, e_bld, e_ecg, mask):
        p = e_pat * mask[:, 0].unsqueeze(-1)
        b = e_bld * mask[:, 1].unsqueeze(-1)
        e = e_ecg * mask[:, 2].unsqueeze(-1)
        stacked = torch.stack([p, b, e], dim=1)
        mask_expanded = mask.unsqueeze(-1)
        mask_sum = mask.sum(dim=1, keepdim=True).clamp(min=1e-8)
        fused = (stacked * mask_expanded).sum(dim=1) / mask_sum
        return self.risk_head(fused)

    def forward(self, pat_x, bld_x, ecg_x, mask):
        e_pat, e_bld, e_ecg = self.encode_modalities(pat_x, bld_x, ecg_x)
        return self.fuse_from_embeddings(e_pat, e_bld, e_ecg, mask)


class ZeroFillConcatModel(nn.Module):
    """End-to-end multimodal model using zero-filled concatenation (no mask re-normalization)."""
    def __init__(self, patient_dim: int = 20, blood_dim: int = 7, embed_dim: int = 32):
        super().__init__()
        self.patient_encoder = PatientEncoder(input_dim=patient_dim, embed_dim=embed_dim)
        self.blood_encoder = BloodEncoder(input_dim=blood_dim, embed_dim=embed_dim)
        self.ecg_encoder = ECGEncoder(in_channels=1, embed_dim=embed_dim)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim * 3, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def encode_modalities(self, pat_x, bld_x, ecg_x):
        return (
            self.patient_encoder(pat_x),
            self.blood_encoder(bld_x),
            self.ecg_encoder(ecg_x),
        )

    def fuse_from_embeddings(self, e_pat, e_bld, e_ecg, mask):
        p = e_pat * mask[:, 0].unsqueeze(-1)
        b = e_bld * mask[:, 1].unsqueeze(-1)
        e = e_ecg * mask[:, 2].unsqueeze(-1)
        return self.fc(torch.cat([p, b, e], dim=-1))

    def forward(self, pat_x, bld_x, ecg_x, mask):
        e_pat, e_bld, e_ecg = self.encode_modalities(pat_x, bld_x, ecg_x)
        return self.fuse_from_embeddings(e_pat, e_bld, e_ecg, mask)


def train_fair_variant(
    model: nn.Module,
    train_ds: MultimodalDataset,
    val_ds: MultimodalDataset,
    epochs: int = 80,
    batch_size: int = 32,
    lr: float = 5e-4,
    weight_decay: float = 2e-2,
    aux_patient_weight: float = 0.8,
    aux_other_weight: float = 0.25,
    drop_prob: float = 0.75,
    seed: int = 42,
) -> Tuple[nn.Module, Dict[str, float], Dict[str, float]]:
    """Train any ablation model with the identical schedule used for the proposed model."""
    set_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    y_tr = train_ds.labels.numpy().ravel()
    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=6)

    best_val_bce = float("inf")
    best_weights = None

    for _ in range(epochs):
        model.train()
        for pat_x, bld_x, ecg_x, labels in train_loader:
            optimizer.zero_grad()
            bsz = pat_x.size(0)
            e_pat, e_bld, e_ecg = model.encode_modalities(pat_x, bld_x, ecg_x)
            mask = apply_modality_dropout(torch.ones((bsz, 3), dtype=torch.float32), drop_prob=drop_prob)
            out = model.fuse_from_embeddings(e_pat, e_bld, e_ecg, mask)
            logits = out[0] if isinstance(out, tuple) else out
            main_loss = criterion(logits, labels)

            pat_mask = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32).repeat(bsz, 1)
            bld_mask = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32).repeat(bsz, 1)
            ecg_mask = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32).repeat(bsz, 1)

            p_out = model.fuse_from_embeddings(e_pat, e_bld, e_ecg, pat_mask)
            b_out = model.fuse_from_embeddings(e_pat, e_bld, e_ecg, bld_mask)
            e_out = model.fuse_from_embeddings(e_pat, e_bld, e_ecg, ecg_mask)
            loss = (
                main_loss
                + aux_patient_weight * criterion(p_out[0] if isinstance(p_out, tuple) else p_out, labels)
                + aux_other_weight * criterion(b_out[0] if isinstance(b_out, tuple) else b_out, labels)
                + aux_other_weight * criterion(e_out[0] if isinstance(e_out, tuple) else e_out, labels)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

        val_logits_by_mask, _ = evaluate_val_logits_by_mask(model, val_ds)
        mean_val_bce = float(np.mean([
            criterion(logits, val_ds.labels).item() for logits in val_logits_by_mask.values()
        ]))
        scheduler.step(mean_val_bce)
        if mean_val_bce < best_val_bce:
            best_val_bce = mean_val_bce
            best_weights = copy.deepcopy(model.state_dict())

    if best_weights is not None:
        model.load_state_dict(best_weights)

    val_logits_by_mask, _ = evaluate_val_logits_by_mask(model, val_ds)
    scalers, per_mask_temps = fit_per_mask_temperatures(val_logits_by_mask, val_ds.labels)
    y_val_np = val_ds.labels.numpy().ravel()
    per_mask_thresholds = {
        k: find_optimal_threshold(torch.sigmoid(scalers[k](v)).detach().numpy().ravel(), y_val_np, method="youden")
        for k, v in val_logits_by_mask.items()
    }
    return model, per_mask_temps, per_mask_thresholds


def evaluate_model_on_mask(
    model: nn.Module,
    test_ds: MultimodalDataset,
    mask_vals: List[float],
    per_mask_temps: Dict[str, float],
    per_mask_thresholds: Dict[str, float],
) -> Dict[str, float]:
    key = mask_to_key(mask_vals)
    t_val = float(per_mask_temps.get(key, 1.0))
    thresh = float(per_mask_thresholds.get(key, 0.5))
    mask = torch.tensor([mask_vals], dtype=torch.float32).repeat(len(test_ds), 1)

    model.eval()
    with torch.no_grad():
        out = model(test_ds.patient, test_ds.blood, test_ds.ecg, mask)
        raw_logits = out[0] if isinstance(out, tuple) else out
        probs = torch.sigmoid(raw_logits / t_val).numpy().ravel()

    y_true = test_ds.labels.numpy().ravel()
    preds = (probs >= thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()

    return {
        "auroc": round(float(roc_auc_score(y_true, probs)), 4),
        "sensitivity": round(float(tp / max(tp + fn, 1)), 4),
        "specificity": round(float(tn / max(tn + fp, 1)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "ece": round(float(expected_calibration_error(probs, y_true)), 4),
        "threshold": round(thresh, 4),
        "temperature": round(t_val, 4),
    }


def run_ablations(epochs: int = 80, seed: int = 42):
    print("=" * 72)
    print("RUNNING FAIR END-TO-END ABLATION EXPERIMENTS (EXPERIMENTS 6 & 8)")
    print("=" * 72)

    df = load_and_clean(DATA_PATH)
    y = (pd.to_numeric(df["target"], errors="coerce") > 0).astype(int).values

    train_idx, temp_idx = train_test_split(np.arange(len(y)), test_size=0.30, stratify=y, random_state=42)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.50, stratify=y[temp_idx], random_state=42)

    X_train_p, scaler, _ = build_features(df.iloc[train_idx].reset_index(drop=True), fit=True)
    X_val_p, _, _ = build_features(df.iloc[val_idx].reset_index(drop=True), scaler=scaler, fit=False)
    X_test_p, _, _ = build_features(df.iloc[test_idx].reset_index(drop=True), scaler=scaler, fit=False)

    bld_all, ecg_all = generate_paired_multimodal_data(df, y, random_state=42, realistic=True)

    train_ds = MultimodalDataset(X_train_p, bld_all[train_idx], ecg_all[train_idx], y[train_idx])
    val_ds = MultimodalDataset(X_val_p, bld_all[val_idx], ecg_all[val_idx], y[val_idx])
    test_ds = MultimodalDataset(X_test_p, bld_all[test_idx], ecg_all[test_idx], y[test_idx])

    p_dim = X_train_p.shape[1]
    print("Training Proposed Adaptive Attention Fusion...")
    proposed_model, p_temps, p_thresh = train_fair_variant(
        MultimodalCDSSModel(patient_dim=p_dim, blood_dim=7, embed_dim=32),
        train_ds, val_ds, epochs=epochs, seed=seed,
    )
    print("Training Uniform Average Ablation (end-to-end)...")
    uniform_model, u_temps, u_thresh = train_fair_variant(
        UniformAverageModel(patient_dim=p_dim, blood_dim=7, embed_dim=32),
        train_ds, val_ds, epochs=epochs, seed=seed,
    )
    print("Training Zero-Fill Concat Ablation (end-to-end)...")
    concat_model, c_temps, c_thresh = train_fair_variant(
        ZeroFillConcatModel(patient_dim=p_dim, blood_dim=7, embed_dim=32),
        train_ds, val_ds, epochs=epochs, seed=seed,
    )

    ablation_results = []
    print("\nEvaluating All 3 Fairly-Trained Architectures:\n")
    for c_name, m_vals in CLINICAL_EVAL_MASKS:
        res_proposed = evaluate_model_on_mask(proposed_model, test_ds, m_vals, p_temps, p_thresh)
        res_uniform = evaluate_model_on_mask(uniform_model, test_ds, m_vals, u_temps, u_thresh)
        res_concat = evaluate_model_on_mask(concat_model, test_ds, m_vals, c_temps, c_thresh)

        ablation_results.append({
            "modality_combination": c_name,
            "mask": m_vals,
            "proposed_adaptive_attention": res_proposed,
            "ablation_uniform_average": res_uniform,
            "ablation_zero_fill_concat": res_concat,
        })
        print(f"[{c_name}] Mask={m_vals}:")
        print(f"  - Proposed Adaptive Attention: AUROC={res_proposed['auroc']:.4f} | F1={res_proposed['f1']:.4f} | ECE={res_proposed['ece']:.4f}")
        print(f"  - Uniform Average Ablation:    AUROC={res_uniform['auroc']:.4f} | F1={res_uniform['f1']:.4f} | ECE={res_uniform['ece']:.4f}")
        print(f"  - Zero-Fill Concat Ablation:   AUROC={res_concat['auroc']:.4f} | F1={res_concat['f1']:.4f} | ECE={res_concat['ece']:.4f}")

    output_path = METADATA_DIR / "ablation_results.json"
    output_path.write_text(json.dumps(ablation_results, indent=2), encoding="utf-8")
    print(f"\nSaved fair ablation results to {output_path}")

    # Dynamic markdown summary
    md_table = """
### Fair End-to-End Ablation Comparison (Same Seed, Mask Schedule, Aux Loss, Per-Mask Calibration)

| Modality Combination | Mask | Proposed Adaptive (AUROC) | Uniform Avg (AUROC) | Zero-Fill Concat (AUROC) | Δ vs Zero-Fill | Δ vs Uniform |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for r in ablation_results:
        pa = r["proposed_adaptive_attention"]["auroc"]
        ua = r["ablation_uniform_average"]["auroc"]
        ca = r["ablation_zero_fill_concat"]["auroc"]
        md_table += (
            f"| **{r['modality_combination']}** | `{r['mask']}` | **{pa:.4f}** | {ua:.4f} | {ca:.4f} | "
            f"`{pa - ca:+.4f}` | `{pa - ua:+.4f}` |\n"
        )

    mean_p = float(np.mean([r["proposed_adaptive_attention"]["auroc"] for r in ablation_results]))
    mean_u = float(np.mean([r["ablation_uniform_average"]["auroc"] for r in ablation_results]))
    mean_c = float(np.mean([r["ablation_zero_fill_concat"]["auroc"] for r in ablation_results]))
    md_table += (
        f"\n**Mean AUROC across 4 masks:** Proposed = `{mean_p:.4f}` | "
        f"Uniform Avg = `{mean_u:.4f}` | Zero-Fill Concat = `{mean_c:.4f}`.\n"
    )

    exp_doc = DOCS_DIR / "experiment_results.md"
    existing = exp_doc.read_text(encoding="utf-8") if exp_doc.exists() else ""
    marker = "\n### Fair End-to-End Ablation Comparison"
    if marker in existing:
        existing = existing.split(marker)[0]
    exp_doc.write_text(existing.rstrip() + "\n" + md_table, encoding="utf-8")
    print(f"Updated ablation section in {exp_doc}")
    return ablation_results


if __name__ == "__main__":
    run_ablations()
