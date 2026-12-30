"""
Ready-to-Run 3-Modality MIMIC-IV + MIMIC-IV-ECG Training CLI.

Uses `load_mimic_iv_cohort()` to join REAL patient-matched demographics,
blood lab panels (lipid panel, glucose, HbA1c, CRP), and 12-lead ECG waveforms
by exact `subject_id` / `hadm_id` — preserving natural missingness masks `[a_P, a_B, a_E]`
where `a_m = 0` reflects genuinely unordered tests.

Usage (once PhysioNet credentialed files are placed locally):
    python ml/train_mimic_3modality.py \
        --hosp-dir datasets/raw/mimic-iv/hosp \
        --ecg-dir datasets/raw/mimic-iv-ecg \
        --epochs 40 --seed 42
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from ml.calibration.temp_scale import expected_calibration_error, mask_to_key
from ml.calibration.uncertainty import (
    NestedCalibrator,
    SplitConformalClassifier,
    evaluate_subgroups,
    find_stable_threshold,
)
from ml.models.risk_head import MultimodalCDSSModelV2
from ml.pipelines.real_cohort_loader import build_tabular_splits_no_leak, load_mimic_iv_cohort

OUT_DIR = REPO_ROOT / "models" / "research" / "mimic"


def train_mimic(
    hosp_dir: Path,
    ecg_dir: Path | None = None,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    fusion_type: str = "adaptive",
    max_admissions: int | None = None,
    seed: int = 42,
) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading real MIMIC-IV cohort from {hosp_dir} (ecg_dir={ecg_dir})...", flush=True)
    bundle = load_mimic_iv_cohort(
        mimic_hosp_dir=hosp_dir,
        mimic_ecg_dir=ecg_dir,
        max_admissions=max_admissions,
    )
    print("Bundle summary:", json.dumps(bundle.summary(), indent=2), flush=True)

    # Strictly patient-disjoint split by `subject_id` (zero patient leakage across splits)
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    tr_idx, temp_idx = next(gss1.split(np.arange(len(bundle)), bundle.labels, groups=bundle.patient_ids))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    va_rel, te_rel = next(gss2.split(temp_idx, bundle.labels[temp_idx], groups=bundle.patient_ids[temp_idx]))
    va_idx, te_idx = temp_idx[va_rel], temp_idx[te_rel]

    X_tr, X_va, X_te, feat_names, _ = build_tabular_splits_no_leak(
        bundle.raw_df, tr_idx, va_idx, te_idx,
        numeric_cols=["age"], categorical_cols=["sex"], add_missing_indicators=True,
    )

    n_leads = 12
    ecg_all = bundle.ecg_signals
    has_ecg = ecg_all is not None

    model = MultimodalCDSSModelV2(
        patient_dim=X_tr.shape[1],
        blood_dim=bundle.blood_features.shape[1],
        embed_dim=32,
        ecg_in_channels=n_leads,
        ecg_norm="group",
        fusion_type=fusion_type,
        n_heads=5,
        dropout=0.25,
    ).to(device)

    y_tr, y_va, y_te = bundle.labels[tr_idx], bundle.labels[va_idx], bundle.labels[te_idx]
    pos_w = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)

    xp_tr = torch.tensor(X_tr, dtype=torch.float32, device=device)
    xb_tr = torch.tensor(bundle.blood_features[tr_idx], dtype=torch.float32, device=device)
    mk_tr = torch.tensor(bundle.availability_mask[tr_idx], dtype=torch.float32, device=device)
    lb_tr = torch.tensor(y_tr, dtype=torch.float32, device=device).unsqueeze(1)

    xp_va = torch.tensor(X_va, dtype=torch.float32, device=device)
    xb_va = torch.tensor(bundle.blood_features[va_idx], dtype=torch.float32, device=device)
    mk_va = torch.tensor(bundle.availability_mask[va_idx], dtype=torch.float32, device=device)
    lb_va = torch.tensor(y_va, dtype=torch.float32, device=device).unsqueeze(1)

    best_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(len(tr_idx))
        for start in range(0, len(tr_idx), batch_size):
            b_idx = perm[start : start + batch_size]
            pa = xp_tr[b_idx]
            bl = xb_tr[b_idx]
            mk = mk_tr[b_idx]
            lb = lb_tr[b_idx]
            if has_ecg:
                ec = torch.tensor(ecg_all[tr_idx[b_idx]], dtype=torch.float32, device=device)
            else:
                ec = torch.zeros((len(b_idx), n_leads, 1000), dtype=torch.float32, device=device)

            optimizer.zero_grad(set_to_none=True)
            # Train directly on natural missingness masks [a_P, a_B, a_E]
            logits, _, _ = model(pa, bl, ec, mk)
            loss = criterion(logits, lb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            ec_va = (
                torch.tensor(ecg_all[va_idx], dtype=torch.float32, device=device)
                if has_ecg
                else torch.zeros((len(va_idx), n_leads, 1000), dtype=torch.float32, device=device)
            )
            v_logits, _, _ = model(xp_va, xb_va, ec_va, mk_va)
            v_loss = float(criterion(v_logits, lb_va).item())
            if v_loss < best_loss:
                best_loss = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Calibration & conformal prediction on held-out val split -> test split
    with torch.no_grad():
        ec_va = (
            torch.tensor(ecg_all[va_idx], dtype=torch.float32, device=device)
            if has_ecg
            else torch.zeros((len(va_idx), n_leads, 1000), dtype=torch.float32, device=device)
        )
        ec_te = (
            torch.tensor(ecg_all[te_idx], dtype=torch.float32, device=device)
            if has_ecg
            else torch.zeros((len(te_idx), n_leads, 1000), dtype=torch.float32, device=device)
        )
        z_va = model(xp_va, xb_va, ec_va, mk_va)[0].cpu().numpy().ravel()
        z_te = model(
            torch.tensor(X_te, dtype=torch.float32, device=device),
            torch.tensor(bundle.blood_features[te_idx], dtype=torch.float32, device=device),
            ec_te,
            torch.tensor(bundle.availability_mask[te_idx], dtype=torch.float32, device=device),
        )[0].cpu().numpy().ravel()

    cal = NestedCalibrator("temperature").fit(z_va, y_va)
    p_va, p_te = cal.predict_proba(z_va), cal.predict_proba(z_te)
    thr = find_stable_threshold(p_va, y_va, seed=seed)
    scc = SplitConformalClassifier(alpha=0.10).fit(p_va, y_va)
    cres = scc.evaluate(p_te, y_te)

    # Report overall + stratified by natural mask pattern
    te_masks = bundle.availability_mask[te_idx]
    by_natural_mask = {}
    for key in sorted({mask_to_key(m) for m in te_masks}):
        idx_m = np.array([mask_to_key(m) == key for m in te_masks])
        if idx_m.sum() >= 5 and len(np.unique(y_te[idx_m])) == 2:
            by_natural_mask[key] = {
                "n": int(idx_m.sum()),
                "auroc": round(float(roc_auc_score(y_te[idx_m], p_te[idx_m])), 4),
                "ece": round(float(expected_calibration_error(p_te[idx_m], y_te[idx_m])), 4),
            }

    sex_te = pd.to_numeric(bundle.raw_df.iloc[te_idx]["sex"], errors="coerce").fillna(-1).values
    age_te = pd.to_numeric(bundle.raw_df.iloc[te_idx]["age"], errors="coerce").fillna(-1).values
    fairness = evaluate_subgroups(y_te, p_te, thr, sex_te, age_te)

    results = {
        "data_mode": bundle.data_mode,
        "summary": bundle.summary(),
        "fusion_type": fusion_type,
        "overall_test": {
            "auroc": round(float(roc_auc_score(y_te, p_te)), 4),
            "auprc": round(float(average_precision_score(y_te, p_te)), 4),
            "f1": round(float(f1_score(y_te, (p_te >= thr).astype(int), zero_division=0)), 4),
            "brier": round(float(brier_score_loss(y_te, p_te)), 4),
            "ece": round(float(expected_calibration_error(p_te, y_te)), 4),
            "threshold": thr,
        },
        "by_natural_mask": by_natural_mask,
        "conformal_alpha_0_10": cres.__dict__,
        "subgroup_fairness": fairness,
        "feature_names": feat_names,
    }
    torch.save(model.state_dict(), OUT_DIR / f"adme_v2_mimic_{fusion_type}.pt")
    (OUT_DIR / f"mimic_{fusion_type}_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results["overall_test"], indent=2), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ADME V2 on real credentialed MIMIC-IV (+ MIMIC-IV-ECG).")
    parser.add_argument("--hosp-dir", type=Path, required=True, help="Path to MIMIC-IV hosp/ directory")
    parser.add_argument("--ecg-dir", type=Path, default=None, help="Optional path to MIMIC-IV-ECG directory")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--fusion", type=str, default="adaptive", choices=["adaptive", "quality_gated", "uniform", "concat"])
    parser.add_argument("--max-admissions", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_mimic(
        hosp_dir=args.hosp_dir,
        ecg_dir=args.ecg_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        fusion_type=args.fusion,
        max_admissions=args.max_admissions,
        seed=args.seed,
    )
