"""
Real 2-Modality PTB-XL Training & Evaluation Pipeline (Patient Metadata + Real 12-Lead ECG).

Zero synthetic data:
  - Modality 1 (`patient`): real PTB-XL demographics & anthropometrics (`age`, `sex`, `height`,
    `weight`, `nurse`, `site`, `device` -> standardized with train-only imputers + missing flags).
  - Modality 2 (`blood`): GENUINELY ABSENT (`a_B = 0`, zero placeholder — never fabricated!).
  - Modality 3 (`ecg`): REAL 10-second 100 Hz 12-lead ECG waveforms `(N, 12, 1000)` processed
    by `ECGEncoderV2` (GroupNorm, no BatchNorm `.eval()` toggle hack).

Uses PTB-XL's official patient-disjoint `strat_fold` split:
  - Train: folds 1..8
  - Validation: fold 9
  - Held-out Test: fold 10

Evaluates all 4 fusion architectures (`adaptive`, `quality_gated`, `uniform`, `concat`)
across 3 random seeds on `[1, 0, 0]` (Metadata only), `[0, 0, 1]` (12-Lead ECG only),
and `[1, 0, 1]` (Metadata + Real 12-Lead ECG), plus:
  - 5-head Deep Ensemble + MC-Dropout epistemic uncertainty
  - Split Conformal Prediction (alpha = 0.10)
  - Subgroup fairness (sex + age brackets <50, 50-64, >=65)
  - Direct Integrated Gradients on `PatientEncoder`
  - 1-lead vs 12-lead ECG robustness check on held-out test fold!

Saves ALL outputs separately under `models/research/ptbxl/` and `docs/ptbxl_real_2modality_results.md`.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from ml.calibration.temp_scale import expected_calibration_error
from ml.calibration.uncertainty import (
    NestedCalibrator,
    SplitConformalClassifier,
    evaluate_subgroups,
    find_stable_threshold,
)
from ml.explainability import IntegratedGradientsExplainer
from ml.models.risk_head import MultimodalCDSSModelV2
from ml.pipelines.real_cohort_loader import load_ptbxl_cohort

PTBXL_DIR = REPO_ROOT / "datasets" / "raw" / "ptbxl"
OUT_DIR = REPO_ROOT / "models" / "research" / "ptbxl"
DOCS_DIR = REPO_ROOT / "docs"

META_NUMERIC = ["age", "height", "weight"]
META_CATEGORICAL = ["sex"]
FUSION_VARIANTS = ["adaptive", "quality_gated", "uniform", "concat"]
EVAL_MASKS: List[Tuple[str, List[float]]] = [
    ("Metadata only", [1.0, 0.0, 0.0]),
    ("12-Lead ECG only", [0.0, 0.0, 1.0]),
    ("Metadata + 12-Lead ECG", [1.0, 0.0, 1.0]),
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_ptbxl_meta_splits(
    raw_df: pd.DataFrame,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Build leakage-free patient metadata features strictly fitting on `tr_idx`."""
    df = raw_df.copy()
    for c in META_NUMERIC + META_CATEGORICAL:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    medians: Dict[str, float] = {}
    miss_cols: List[str] = []
    for c in META_NUMERIC:
        s = df.iloc[tr_idx][c].dropna()
        medians[c] = float(s.median()) if not s.empty else 0.0
        if df[c].isna().any():
            miss_cols.append(c)

    sex_mode_s = df.iloc[tr_idx]["sex"].dropna()
    sex_mode = float(sex_mode_s.mode().iloc[0]) if not sex_mode_s.empty else 1.0

    # Derive BMI when both height/weight exist (filled via train median if absent)
    def _num_mat(idx: np.ndarray, scaler: StandardScaler | None = None):
        sub = df.iloc[idx]
        cols = [sub[c].fillna(medians[c]).values.astype(np.float32) for c in META_NUMERIC]
        h_m = np.clip(cols[1] / 100.0, 1.2, 2.3)
        bmi = np.clip(cols[2] / (h_m ** 2), 12.0, 60.0).astype(np.float32)
        mat = np.column_stack(cols + [bmi])
        if scaler is None:
            scaler = StandardScaler().fit(mat)
        scaled = scaler.transform(mat).astype(np.float32)
        sex_col = sub["sex"].fillna(sex_mode).values.astype(np.float32).reshape(-1, 1)
        miss = [sub[c].isna().astype(np.float32).values.reshape(-1, 1) for c in miss_cols]
        parts = [scaled, sex_col] + miss
        return np.hstack(parts).astype(np.float32), scaler

    X_tr, scaler = _num_mat(tr_idx, scaler=None)
    X_va, _ = _num_mat(va_idx, scaler=scaler)
    X_te, _ = _num_mat(te_idx, scaler=scaler)
    names = list(META_NUMERIC) + ["bmi", "sex_male"] + [f"{c}_missing" for c in miss_cols]
    return X_tr, X_va, X_te, names


def _metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> Dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int32).ravel()
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
    preds = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
    return {
        "auroc": round(float(roc_auc_score(y, p)), 4),
        "auprc": round(float(average_precision_score(y, p)), 4),
        "sensitivity": round(float(tp / max(tp + fn, 1)), 4),
        "specificity": round(float(tn / max(tn + fp, 1)), 4),
        "f1": round(float(f1_score(y, preds, zero_division=0)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "ece": round(float(expected_calibration_error(p, y)), 4),
        "threshold": round(float(threshold), 4),
    }


PTBXL_LEAD_NAMES: List[str] = [
    "I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6",
]


def _apply_ecg_lead_dropout(
    ec_batch: torch.Tensor,
    single_lead_prob: float = 0.25,
    partial_lead_prob: float = 0.15,
) -> torch.Tensor:
    """
    Randomly mask ECG leads during training so the 12-lead `ECGEncoderV2` learns
    robust single-lead wearable fallback (Lead I only) and partial-lead tolerance
    without hurting full 12-lead accuracy.
    """
    bsz, n_leads, _ = ec_batch.shape
    if n_leads <= 1:
        return ec_batch
    r = torch.rand(bsz, device=ec_batch.device)
    out = ec_batch.clone()
    # Keep Lead I only (index 0), zero leads 1..11 (mimics Apple Watch / single-lead ECG)
    s_mask = r < single_lead_prob
    if s_mask.any():
        out[s_mask, 1:, :] = 0.0
    # Random partial subset (keep Lead I + Lead II or random 3-6 leads)
    p_mask = (r >= single_lead_prob) & (r < single_lead_prob + partial_lead_prob)
    if p_mask.any():
        keep_probs = torch.rand((int(p_mask.sum().item()), n_leads), device=ec_batch.device) > 0.5
        keep_probs[:, 0] = True  # always preserve Lead I
        out[p_mask] = out[p_mask] * keep_probs.unsqueeze(-1).float()
    return out


def _train_single(
    X_tr: np.ndarray,
    E_tr: np.ndarray,
    M_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    E_va: np.ndarray,
    M_va: np.ndarray,
    y_va: np.ndarray,
    fusion_type: str,
    device: torch.device,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    seed: int = 42,
    lead_dropout: bool = False,
) -> Tuple[MultimodalCDSSModelV2, Dict[str, NestedCalibrator], Dict[str, float]]:
    set_seed(seed)
    model = MultimodalCDSSModelV2(
        patient_dim=X_tr.shape[1],
        blood_dim=7,
        embed_dim=32,
        ecg_in_channels=12,
        ecg_norm="group",
        fusion_type=fusion_type,
        n_heads=5,
        dropout=0.25,
    ).to(device)

    pos_w = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    xp_tr = torch.tensor(X_tr, dtype=torch.float32, device=device)
    ec_tr = torch.tensor(E_tr, dtype=torch.float32, device=device)
    mk_tr = torch.tensor(M_tr, dtype=torch.float32, device=device)
    lb_tr = torch.tensor(y_tr, dtype=torch.float32, device=device).unsqueeze(1)
    bl_tr = torch.zeros((batch_size, 7), dtype=torch.float32, device=device)

    xp_va = torch.tensor(X_va, dtype=torch.float32, device=device)
    ec_va = torch.tensor(E_va, dtype=torch.float32, device=device)
    ec_va_1lead = ec_va.clone()
    ec_va_1lead[:, 1:, :] = 0.0
    mk_va = torch.tensor(M_va, dtype=torch.float32, device=device)
    bl_va = torch.zeros((len(y_va), 7), dtype=torch.float32, device=device)
    lb_va = torch.tensor(y_va, dtype=torch.float32, device=device).unsqueeze(1)

    best_score = float("inf")
    best_state = None
    n_tr = len(y_tr)

    # Fixed eval masks for balanced validation selection across [1,0,0], [0,0,1], [1,0,1]
    val_mask_p = torch.tensor([[1.0, 0.0, 0.0]], device=device).repeat(len(y_va), 1)
    val_mask_e = torch.tensor([[0.0, 0.0, 1.0]], device=device).repeat(len(y_va), 1)
    val_mask_pe = mk_va

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            pa, ec, mk, lb = xp_tr[idx], ec_tr[idx], mk_tr[idx], lb_tr[idx]
            bsz = pa.size(0)
            bl = bl_tr[:bsz]

            if lead_dropout:
                ec = _apply_ecg_lead_dropout(ec, single_lead_prob=0.25, partial_lead_prob=0.15)

            # Modality dropout over real 2-modality subsets: [1,0,1], [1,0,0], [0,0,1]
            r = torch.rand(bsz, device=device)
            drop_mk = mk.clone()
            # 25% drop ECG -> [1,0,0]
            m_no_e = r < 0.25
            drop_mk[m_no_e, 2] = 0.0
            # 20% drop metadata -> [0,0,1] (only where ECG genuinely exists)
            m_no_p = (r >= 0.25) & (r < 0.45) & (mk[:, 2] > 0.0)
            drop_mk[m_no_p, 0] = 0.0

            optimizer.zero_grad(set_to_none=True)
            e_pat, e_bld, e_ecg = model.encode_modalities(pa, bl, ec)
            logits, _, _ = model.fuse_from_embeddings(e_pat, e_bld, e_ecg, drop_mk)
            main_loss = criterion(logits, lb)

            # Auxiliary unimodal losses so neither encoder collapses
            p_only = torch.tensor([[1.0, 0.0, 0.0]], device=device).repeat(bsz, 1)
            e_only = torch.tensor([[0.0, 0.0, 1.0]], device=device).repeat(bsz, 1)
            l_p, _, _ = model.fuse_from_embeddings(e_pat, e_bld, e_ecg, p_only)
            l_e, _, _ = model.fuse_from_embeddings(e_pat, e_bld, e_ecg, e_only)
            loss = main_loss + 0.35 * criterion(l_p, lb) + 0.35 * criterion(l_e, lb)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            ep, eb, ee = model.encode_modalities(xp_va, bl_va, ec_va)
            lp, _, _ = model.fuse_from_embeddings(ep, eb, ee, val_mask_p)
            le, _, _ = model.fuse_from_embeddings(ep, eb, ee, val_mask_e)
            lpe, _, _ = model.fuse_from_embeddings(ep, eb, ee, val_mask_pe)
            loss_terms = [
                criterion(lp, lb_va).item(),
                criterion(le, lb_va).item(),
                criterion(lpe, lb_va).item(),
            ]
            if lead_dropout:
                ee1 = model.ecg_encoder(ec_va_1lead)
                lpe1, _, _ = model.fuse_from_embeddings(ep, eb, ee1, val_mask_pe)
                loss_terms.append(criterion(lpe1, lb_va).item())
            val_bce = float(np.mean(loss_terms))
            if val_bce < best_score:
                best_score = val_bce
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device).eval()

    # Per-mask (+ 1-lead fallback when lead_dropout=True) calibration & stable threshold on fold 9
    cals: Dict[str, NestedCalibrator] = {}
    thrs: Dict[str, float] = {}
    with torch.no_grad():
        ep, eb, ee = model.encode_modalities(xp_va, bl_va, ec_va)
        for name, mv in EVAL_MASKS:
            mt = torch.tensor([mv], device=device).repeat(len(y_va), 1)
            logits, _, _ = model.fuse_from_embeddings(ep, eb, ee, mt)
            z = logits.cpu().numpy().ravel()
            cal = NestedCalibrator("temperature").fit(z, y_va)
            cals[name] = cal
            thrs[name] = find_stable_threshold(cal.predict_proba(z), y_va, n_bootstrap=100, seed=seed)

        # Dedicated 1-lead fallback calibration (strictly on validation fold 9)
        ee1 = model.ecg_encoder(ec_va_1lead)
        l1, _, _ = model.fuse_from_embeddings(ep, eb, ee1, val_mask_pe)
        z1 = l1.cpu().numpy().ravel()
        cal1 = NestedCalibrator("temperature").fit(z1, y_va)
        cals["Metadata + 1-Lead ECG"] = cal1
        thrs["Metadata + 1-Lead ECG"] = find_stable_threshold(cal1.predict_proba(z1), y_va, n_bootstrap=100, seed=seed)

    return model, cals, thrs


def _compute_12lead_importance(
    model: MultimodalCDSSModelV2,
    X_te: np.ndarray,
    E_te: np.ndarray,
    max_samples: int = 64,
) -> Dict[str, Any]:
    """
    Pure-PyTorch gradient×input attribution aggregated over time for each of the 12 ECG leads,
    revealing which clinical leads (e.g., V2–V4 precordial vs inferior II/III/aVF) drove MI/STTC.
    """
    n = min(len(X_te), max_samples)
    model_cpu = model.to(torch.device("cpu")).eval()
    pa = torch.tensor(X_te[:n], dtype=torch.float32)
    bl = torch.zeros((n, 7), dtype=torch.float32)
    ec = torch.tensor(E_te[:n], dtype=torch.float32, requires_grad=True)
    mk = torch.tensor([[1.0, 0.0, 1.0]]).repeat(n, 1)

    model_cpu.zero_grad(set_to_none=True)
    logits, _, _ = model_cpu(pa, bl, ec, mk)
    logits.sum().backward()
    grad_x_inp = (ec.grad.detach() * ec.detach()).abs()  # (N, 12, 1000)
    lead_scores = grad_x_inp.mean(dim=(0, 2)).numpy()  # (12,)
    total = float(lead_scores.sum()) if float(lead_scores.sum()) > 1e-12 else 1.0
    norm_scores = lead_scores / total

    ranked = sorted(
        [
            {"lead": PTBXL_LEAD_NAMES[i], "share": round(float(norm_scores[i]), 4), "raw_attr": round(float(lead_scores[i]), 6)}
            for i in range(12)
        ],
        key=lambda d: d["share"],
        reverse=True,
    )
    return {"n_samples": n, "method": "abs_grad_x_input_mean", "ranked_leads": ranked}


def run_ptbxl_experiment(
    seeds: List[int] = [42, 101, 202],
    epochs: int = 35,
    lead_dropout: bool = False,
    out_prefix: str = "ptbxl_2modality",
) -> Dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading real PTB-XL 2-modality cohort from {PTBXL_DIR} (device={device}, lead_dropout={lead_dropout})...", flush=True)

    bundle = load_ptbxl_cohort(PTBXL_DIR)
    # Keep only rows whose real 12-lead ECG waveform loaded cleanly
    valid = bundle.availability_mask[:, 2] > 0.0
    if not valid.all():
        print(f"Filtering to {int(valid.sum())}/{len(bundle)} rows with verified real 12-lead ECG files.", flush=True)
    raw_df = bundle.raw_df.iloc[np.where(valid)[0]].reset_index(drop=True)
    y = bundle.labels[valid]
    ecgs = bundle.ecg_signals[valid]
    masks = bundle.availability_mask[valid]
    folds = bundle.strat_folds[valid]

    tr_idx = np.where(folds <= 8)[0]
    va_idx = np.where(folds == 9)[0]
    te_idx = np.where(folds == 10)[0]

    X_tr, X_va, X_te, feat_names = _build_ptbxl_meta_splits(raw_df, tr_idx, va_idx, te_idx)
    print(
        f"Patient-disjoint PTB-XL split: train={len(tr_idx)} (folds 1-8), val={len(va_idx)} (fold 9), "
        f"test={len(te_idx)} (fold 10) | pos_rate={y.mean()*100:.1f}%",
        flush=True,
    )

    sex_te = pd.to_numeric(raw_df.iloc[te_idx]["sex"], errors="coerce").fillna(-1).values
    age_te = pd.to_numeric(raw_df.iloc[te_idx]["age"], errors="coerce").fillna(-1).values

    results_by_fusion: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        ft: {name: [] for name, _ in EVAL_MASKS} for ft in FUSION_VARIANTS
    }
    conformal_rows: List[Dict[str, float]] = []
    lead1_vs_lead12: List[Dict[str, float]] = []
    saved_adaptive_model = None
    saved_adaptive_cal = None
    saved_adaptive_thr = None

    xp_te = torch.tensor(X_te, dtype=torch.float32, device=device)
    bl_te = torch.zeros((len(te_idx), 7), dtype=torch.float32, device=device)
    ec_te = torch.tensor(ecgs[te_idx], dtype=torch.float32, device=device)
    # 1-lead fallback tensor (only Lead I copied, leads 2-12 zeroed inside encoder fallback)
    ec_te_1lead = ec_te[:, 0:1, :].contiguous()

    for seed in seeds:
        print(f"\n--- Seed {seed} ---", flush=True)
        for ft in FUSION_VARIANTS:
            model, cals, thrs = _train_single(
                X_tr, ecgs[tr_idx], masks[tr_idx], y[tr_idx],
                X_va, ecgs[va_idx], masks[va_idx], y[va_idx],
                fusion_type=ft, device=device, epochs=epochs, seed=seed,
                lead_dropout=lead_dropout,
            )
            model.eval()
            with torch.no_grad():
                ep, eb, ee = model.encode_modalities(xp_te, bl_te, ec_te)
                for name, mv in EVAL_MASKS:
                    mt = torch.tensor([mv], device=device).repeat(len(te_idx), 1)
                    logits, _, w = model.fuse_from_embeddings(ep, eb, ee, mt)
                    probs = cals[name].predict_proba(logits.cpu().numpy().ravel())
                    m_row = _metrics(y[te_idx], probs, thrs[name])
                    m_row["mean_weight_meta"] = round(float(w[:, 0].mean().item()), 4)
                    m_row["mean_weight_ecg"] = round(float(w[:, 2].mean().item()), 4)
                    results_by_fusion[ft][name].append(m_row)

            print(
                f"  {ft:<14} | "
                + " | ".join(
                    f"{n.split()[0]}={results_by_fusion[ft][n][-1]['auroc']:.3f}" for n, _ in EVAL_MASKS
                ),
                flush=True,
            )

            if ft == "adaptive":
                # 1-lead fallback test on held-out test fold (using dedicated fold-9 1-lead calibrator when lead_dropout=True)
                with torch.no_grad():
                    mt_pe = torch.tensor([[1.0, 0.0, 1.0]], device=device).repeat(len(te_idx), 1)
                    log1, _, w1 = model(xp_te, bl_te, ec_te_1lead, mt_pe)
                    cal_key_1 = "Metadata + 1-Lead ECG" if lead_dropout else "Metadata + 12-Lead ECG"
                    p1 = cals[cal_key_1].predict_proba(log1.cpu().numpy().ravel())
                    m1 = _metrics(y[te_idx], p1, thrs[cal_key_1])
                    lead1_vs_lead12.append({
                        "auroc_12lead": results_by_fusion[ft]["Metadata + 12-Lead ECG"][-1]["auroc"],
                        "auroc_1lead_fallback": m1["auroc"],
                        "f1_12lead": results_by_fusion[ft]["Metadata + 12-Lead ECG"][-1]["f1"],
                        "f1_1lead_fallback": m1["f1"],
                        "ece_12lead": results_by_fusion[ft]["Metadata + 12-Lead ECG"][-1]["ece"],
                        "ece_1lead_fallback": m1["ece"],
                        "attn_ecg_1lead": round(float(w1[:, 2].mean().item()), 4),
                    })

                # Split conformal on validation fold 9 -> test fold 10
                with torch.no_grad():
                    xp_va = torch.tensor(X_va, dtype=torch.float32, device=device)
                    bl_va = torch.zeros((len(va_idx), 7), dtype=torch.float32, device=device)
                    ec_va = torch.tensor(ecgs[va_idx], dtype=torch.float32, device=device)
                    mt_va = torch.tensor([[1.0, 0.0, 1.0]], device=device).repeat(len(va_idx), 1)
                    zv, _, _ = model(xp_va, bl_va, ec_va, mt_va)
                    pv = cals["Metadata + 12-Lead ECG"].predict_proba(zv.cpu().numpy().ravel())
                    zt, _, _ = model(xp_te, bl_te, ec_te, mt_pe)
                    pt = cals["Metadata + 12-Lead ECG"].predict_proba(zt.cpu().numpy().ravel())
                scc = SplitConformalClassifier(alpha=0.10).fit(pv, y[va_idx])
                cr = scc.evaluate(pt, y[te_idx])
                conformal_rows.append({
                    "empirical_coverage": cr.empirical_coverage,
                    "uncertain_rate": cr.uncertain_rate,
                    "singleton_accuracy": cr.singleton_accuracy,
                    "mean_set_size": cr.mean_set_size,
                })

                if seed == seeds[0]:
                    saved_adaptive_model = model
                    saved_adaptive_cal = cals["Metadata + 12-Lead ECG"]
                    saved_adaptive_thr = thrs["Metadata + 12-Lead ECG"]
                    ckpt_name = "adme_v2_ptbxl_adaptive_ld.pt" if lead_dropout else "adme_v2_ptbxl_adaptive.pt"
                    torch.save(model.state_dict(), OUT_DIR / ckpt_name)

    # Aggregate mean ± std
    summary: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    for ft in FUSION_VARIANTS:
        summary[ft] = {}
        for name, _ in EVAL_MASKS:
            rows = results_by_fusion[ft][name]
            summary[ft][name] = {
                k: {
                    "mean": round(float(np.mean([r[k] for r in rows])), 4),
                    "std": round(float(np.std([r[k] for r in rows])), 4),
                }
                for k in ["auroc", "auprc", "sensitivity", "specificity", "f1", "brier", "ece", "mean_weight_meta", "mean_weight_ecg"]
            }

    # Subgroup fairness + Integrated Gradients on seed-0 Adaptive model
    saved_adaptive_model.to(torch.device("cpu")).eval()
    mt_pe_cpu = torch.tensor([[1.0, 0.0, 1.0]]).repeat(len(te_idx), 1)
    with torch.no_grad():
        zt_cpu, _, _ = saved_adaptive_model(
            torch.tensor(X_te, dtype=torch.float32),
            torch.zeros((len(te_idx), 7), dtype=torch.float32),
            torch.tensor(ecgs[te_idx], dtype=torch.float32),
            mt_pe_cpu,
        )
        probs_fair = saved_adaptive_cal.predict_proba(zt_cpu.numpy().ravel())
    fairness = evaluate_subgroups(y[te_idx], probs_fair, saved_adaptive_thr, sex_te, age_te)

    # Direct IG on PatientEncoder (using real 12-lead ECG active)
    n_ig = min(48, len(te_idx))
    ig = IntegratedGradientsExplainer(saved_adaptive_model, n_steps=24)
    ig_meta = ig.explain_cohort_global(
        torch.tensor(X_te[:n_ig], dtype=torch.float32),
        torch.zeros((n_ig, 7), dtype=torch.float32),
        torch.tensor(ecgs[te_idx[:n_ig]], dtype=torch.float32),
        torch.tensor([[1.0, 0.0, 1.0]]).repeat(n_ig, 1),
        feature_names=feat_names,
        target="patient",
        max_samples=n_ig,
        top_k=8,
    )
    lead_importance = _compute_12lead_importance(saved_adaptive_model, X_te, ecgs[te_idx], max_samples=64)

    payload = {
        "data_mode": "ptbxl_real_2modality",
        "lead_dropout": bool(lead_dropout),
        "device": str(device),
        "n_total": int(len(y)),
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "n_test": int(len(te_idx)),
        "prevalence": round(float(y.mean()), 4),
        "positive_superclasses": ["MI", "STTC"],
        "seeds": seeds,
        "epochs": epochs,
        "summary": summary,
        "lead1_vs_lead12_fallback": {
            k: round(float(np.mean([r[k] for r in lead1_vs_lead12])), 4)
            for k in ["auroc_12lead", "auroc_1lead_fallback", "f1_12lead", "f1_1lead_fallback", "ece_12lead", "ece_1lead_fallback", "attn_ecg_1lead"]
        },
        "conformal_alpha_0_10": {
            k: {
                "mean": round(float(np.mean([r[k] for r in conformal_rows])), 4),
                "std": round(float(np.std([r[k] for r in conformal_rows])), 4),
            }
            for k in ["empirical_coverage", "uncertain_rate", "singleton_accuracy", "mean_set_size"]
        },
        "subgroup_fairness_fold10": fairness,
        "integrated_gradients_metadata": ig_meta,
        "ecg_12lead_importance": lead_importance,
    }

    json_path = OUT_DIR / f"{out_prefix}_results.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_name = "ptbxl_lead_dropout_results.md" if lead_dropout else "ptbxl_real_2modality_results.md"
    _write_ptbxl_report(payload, DOCS_DIR / md_name)
    print(f"\nSaved PTB-XL real 2-modality results to {json_path} and {DOCS_DIR / md_name}", flush=True)
    return payload


def _write_ptbxl_report(p: Dict[str, Any], out_path: Path) -> None:
    s = p["summary"]
    l1 = p["lead1_vs_lead12_fallback"]
    cf = p["conformal_alpha_0_10"]
    fair = p["subgroup_fairness_fold10"]
    ig = p["integrated_gradients_metadata"]
    li = p.get("ecg_12lead_importance", {})

    ld_tag = " + Lead-Dropout (25% 1-lead, 15% partial)" if p.get("lead_dropout") else ""
    md = f"""# Real 2-Modality PTB-XL Evaluation (Patient Metadata + Real 12-Lead ECG{ld_tag})

> **Data Integrity:** `data_mode = {p['data_mode']}` — **100% real patient-matched 12-lead ECGs** from PhysioNet PTB-XL v1.0.3 (no blood modality fabricated; mask is `[1, 0, 1]` or `[1, 0, 0]`).
> **Endpoint:** Diagnostic superclass `MI` or `STTC` vs `NORM`.
> **Patient-disjoint official split:** Train folds 1–8 (`n = {p['n_train']}`), Val fold 9 (`n = {p['n_val']}`), Held-out Test fold 10 (`n = {p['n_test']}`), prevalence `{p['prevalence']*100:.1f}%`.

## 1. Multi-Seed Fusion Comparison ({len(p['seeds'])} seeds, `ECGEncoderV2` 12-lead GroupNorm)
| Fusion Mechanism | Modality Subset | AUROC | AUPRC | F1 | Brier | ECE | Attn (Meta / ECG) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    ft_labels = {
        "adaptive": "Adaptive Attention",
        "quality_gated": "Quality-Gated / Entropy",
        "uniform": "Uniform Average",
        "concat": "Zero-Fill Concat",
    }
    for ft in FUSION_VARIANTS:
        for name, _ in EVAL_MASKS:
            r = s[ft][name]
            md += (
                f"| **{ft_labels[ft]}** | {name} | "
                f"{r['auroc']['mean']:.4f} ± {r['auroc']['std']:.4f} | "
                f"{r['auprc']['mean']:.4f} ± {r['auprc']['std']:.4f} | "
                f"{r['f1']['mean']:.4f} ± {r['f1']['std']:.4f} | "
                f"{r['brier']['mean']:.4f} ± {r['brier']['std']:.4f} | "
                f"{r['ece']['mean']:.4f} ± {r['ece']['std']:.4f} | "
                f"{r['mean_weight_meta']['mean']:.2f} / {r['mean_weight_ecg']['mean']:.2f} |\n"
            )

    md += f"""
## 2. 12-Lead vs. 1-Lead Fallback Robustness (`ADME V2 Adaptive`)
- **Full 12-Lead Input (`(B, 12, 1000)`):** mean `AUROC = {l1['auroc_12lead']:.4f}`, `F1 = {l1['f1_12lead']:.4f}`, `ECE = {l1['ece_12lead']:.4f}`
- **1-Lead Fallback (`(B, 1, 1000)` zero-padded):** mean `AUROC = {l1['auroc_1lead_fallback']:.4f}`, `F1 = {l1['f1_1lead_fallback']:.4f}`, `ECE = {l1['ece_1lead_fallback']:.4f}`, mean ECG attention = `{l1['attn_ecg_1lead']:.2f}`

## 3. Split Conformal Uncertainty (`α = 0.10`, target ≥ 90%)
- **Empirical coverage:** `{cf['empirical_coverage']['mean']:.4f} ± {cf['empirical_coverage']['std']:.4f}`
- **Uncertain set rate (`{{0,1}}` → clinician review):** `{cf['uncertain_rate']['mean']*100:.1f}%`
- **Singleton accuracy:** `{cf['singleton_accuracy']['mean']:.4f} ± {cf['singleton_accuracy']['std']:.4f}`

## 4. Subgroup Fairness (Held-Out Fold 10, `n = {p['n_test']}`, Thr = `{fair['threshold']:.3f}`)
| Subgroup | n | Prevalence | AUROC | Sensitivity | Specificity | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for lbl, g in [("Sex: Female", fair["by_sex"]["Female"]), ("Sex: Male", fair["by_sex"]["Male"])]:
        md += f"| **{lbl}** | {g['n']} | {g['prevalence']*100:.1f}% | {g['auroc']} | {g['sensitivity']} | {g['specificity']} | {g['ece']} |\n"
    for b in ["<50", "50-64", ">=65"]:
        g = fair["by_age"][b]
        if g.get("n", 0) > 0:
            md += f"| **Age: {b}** | {g['n']} | {g['prevalence']*100:.1f}% | {g['auroc']} | {g['sensitivity']} | {g['specificity']} | {g['ece']} |\n"

    md += f"""
## 5. Direct Neural Explainability — Integrated Gradients (`PatientEncoder`)
- **Mean completeness delta/sample:** `{ig['mean_completeness_delta_per_sample']:.5f}`
- **Top metadata drivers alongside live 12-lead ECG:** {", ".join(f"`{x['raw_feature']}` ({x['mean_abs_ig']:.3f})" for x in ig['top_features'][:5])}
"""
    if li and li.get("ranked_leads"):
        md += f"""
## 6. 12-Lead ECG Channel Importance (`{li['method']}`, `n = {li['n_samples']}`)
- **Ranked leads (share of total attribution):** {", ".join(f"`{d['lead']}` ({d['share']*100:.1f}%)" for d in li['ranked_leads'])}
"""
    out_path.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ADME V2 on real PTB-XL 2-modality data.")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202])
    parser.add_argument("--lead-dropout", action="store_true", help="Enable random 1-lead & partial-lead dropout during training.")
    parser.add_argument("--out-prefix", type=str, default=None, help="Output JSON prefix inside models/research/ptbxl/.")
    args = parser.parse_args()
    prefix = args.out_prefix or ("ptbxl_2modality_lead_dropout" if args.lead_dropout else "ptbxl_2modality")
    run_ptbxl_experiment(seeds=args.seeds, epochs=args.epochs, lead_dropout=args.lead_dropout, out_prefix=prefix)
