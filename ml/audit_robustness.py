"""Comprehensive Robustness, All-7-Subset, Bootstrap 95% CI, and Synthetic-Leakage Audit.

Addresses reviewer requirements without modifying production weights or API contracts:
1. Audits exact UCI Cleveland row counts, missingness ('?'), duplicates, and split balances.
2. Evaluates ALL 7 non-empty modality subsets on the saved fusion_model.pt checkpoint
   with per-mask validation-only temperature scaling and Youden thresholding.
3. Computes 2,000-resample stratified bootstrap 95% confidence intervals on held-out N=46
   for both ADME (all 7 subsets) and the real-data XGBoost baseline.
4. Quantifies standalone synthetic-label signal (leakage diagnostic) in the cached
   synthetic blood and ECG demo modalities.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from ml.calibration.temp_scale import (
    expected_calibration_error,
    find_optimal_threshold,
    fit_temperature,
    mask_to_key,
)
from ml.models.risk_head import MultimodalCDSSModel
from ml.pipelines.blood_pipeline import BLOOD_ANALYTES
from ml.pipelines.patient_pipeline import build_features, load_and_clean
from ml.train_fusion import DATA_PATH, generate_paired_multimodal_data

ARTIFACTS_DIR = REPO_ROOT / "models" / "artifacts"
METADATA_DIR = REPO_ROOT / "models" / "metadata"

ALL_7_SUBSETS: List[Tuple[str, List[float]]] = [
    ("Patient only", [1.0, 0.0, 0.0]),
    ("Blood only", [0.0, 1.0, 0.0]),
    ("ECG only", [0.0, 0.0, 1.0]),
    ("Patient + Blood", [1.0, 1.0, 0.0]),
    ("Patient + ECG", [1.0, 0.0, 1.0]),
    ("Blood + ECG", [0.0, 1.0, 1.0]),
    ("Patient + Blood + ECG", [1.0, 1.0, 1.0]),
]


def _bootstrap_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, List[float]]:
    rng = np.random.RandomState(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    aucs, f1s, sens_list, spec_list, briers, eces = [], [], [], [], [], []
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        yt = y_true[idx]
        pr = probs[idx]
        pd_bin = (pr >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt, pd_bin, labels=[0, 1]).ravel()
        aucs.append(float(roc_auc_score(yt, pr)))
        f1s.append(float(f1_score(yt, pd_bin, zero_division=0)))
        sens_list.append(float(tp / max(tp + fn, 1)))
        spec_list.append(float(tn / max(tn + fp, 1)))
        briers.append(float(brier_score_loss(yt, pr)))
        eces.append(float(expected_calibration_error(pr, yt)))

    def ci(vals):
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "auroc_ci95": ci(aucs),
        "f1_ci95": ci(f1s),
        "sensitivity_ci95": ci(sens_list),
        "specificity_ci95": ci(spec_list),
        "brier_ci95": ci(briers),
        "ece_ci95": ci(eces),
    }


def _metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> Dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "auroc": round(float(roc_auc_score(y_true, probs)), 4),
        "auprc": round(float(average_precision_score(y_true, probs)), 4),
        "sensitivity": round(float(tp / max(tp + fn, 1)), 4),
        "specificity": round(float(tn / max(tn + fp, 1)), 4),
        "f1_score": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
        "ece": round(float(expected_calibration_error(probs, y_true)), 4),
        "threshold": round(float(threshold), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def run_audit() -> Dict:
    # 1. Dataset audit
    raw_df = pd.read_csv(DATA_PATH)
    missing_q = {col: int((raw_df[col].astype(str) == "?").sum()) for col in raw_df.columns}
    missing_q_nonzero = {k: v for k, v in missing_q.items() if v > 0}
    n_duplicates = int(raw_df.duplicated().sum())

    df = load_and_clean(DATA_PATH)
    y = (pd.to_numeric(df["target"], errors="coerce") > 0).astype(int).values

    train_idx, temp_idx = train_test_split(np.arange(len(y)), test_size=0.30, stratify=y, random_state=42)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.50, stratify=y[temp_idx], random_state=42)

    X_train_p, scaler, _ = build_features(df.iloc[train_idx].reset_index(drop=True), fit=True)
    X_val_p, _, _ = build_features(df.iloc[val_idx].reset_index(drop=True), scaler=scaler, fit=False)
    X_test_p, _, _ = build_features(df.iloc[test_idx].reset_index(drop=True), scaler=scaler, fit=False)

    bld_all, ecg_all = generate_paired_multimodal_data(df, y, random_state=42, realistic=True)

    # 2. All 7 non-empty subsets on saved fusion_model.pt
    model = MultimodalCDSSModel(patient_dim=X_train_p.shape[1], blood_dim=7, embed_dim=32)
    model.load_state_dict(torch.load(ARTIFACTS_DIR / "fusion_model.pt", map_location="cpu", weights_only=True))
    model.eval()

    val_pat = torch.tensor(X_val_p, dtype=torch.float32)
    val_bld = torch.tensor(bld_all[val_idx], dtype=torch.float32)
    val_ecg = torch.tensor(ecg_all[val_idx], dtype=torch.float32).unsqueeze(1)
    y_val = y[val_idx]
    y_val_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)

    te_pat = torch.tensor(X_test_p, dtype=torch.float32)
    te_bld = torch.tensor(bld_all[test_idx], dtype=torch.float32)
    te_ecg = torch.tensor(ecg_all[test_idx], dtype=torch.float32).unsqueeze(1)
    y_test = y[test_idx]

    # Reuse saved per-mask T/thresh when available; fit on validation for the 3 extra masks
    fusion_meta = json.loads((METADATA_DIR / "fusion_metrics.json").read_text(encoding="utf-8"))
    saved_temps = fusion_meta.get("per_mask_temperatures", {})
    saved_thresh = fusion_meta.get("per_mask_thresholds", {})

    all_7_results = []
    with torch.no_grad():
        val_ep, val_eb, val_ee = model.encode_modalities(val_pat, val_bld, val_ecg)
        te_ep, te_eb, te_ee = model.encode_modalities(te_pat, te_bld, te_ecg)

        for name, m_vals in ALL_7_SUBSETS:
            key = mask_to_key(m_vals)
            mv_val = torch.tensor([m_vals], dtype=torch.float32).repeat(len(val_idx), 1)
            mv_te = torch.tensor([m_vals], dtype=torch.float32).repeat(len(test_idx), 1)

            v_logits, _, v_weights = model.fuse_from_embeddings(val_ep, val_eb, val_ee, mv_val)
            t_logits, _, t_weights = model.fuse_from_embeddings(te_ep, te_eb, te_ee, mv_te)

            if key in saved_temps:
                t_val = float(saved_temps[key])
            else:
                ts = fit_temperature(v_logits, y_val_t)
                t_val = round(float(ts.temperature.item()), 4)

            if key in saved_thresh:
                thr = float(saved_thresh[key])
            else:
                v_probs = torch.sigmoid(v_logits / t_val).numpy().ravel()
                thr = find_optimal_threshold(v_probs, y_val, method="youden")

            te_probs = torch.sigmoid(t_logits / t_val).numpy().ravel()
            row_m = _metrics(y_test, te_probs, thr)
            ci_m = _bootstrap_ci(y_test, te_probs, thr, n_boot=2000, seed=42)
            mean_w = [round(float(x), 4) for x in t_weights.mean(dim=0).numpy()]

            all_7_results.append({
                "combination": name,
                "mask": m_vals,
                "temperature": t_val,
                "mean_attention_weights": mean_w,
                **row_m,
                **ci_m,
            })

    # 3. XGBoost baseline bootstrap 95% CIs on exact same held-out test set
    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(str(ARTIFACTS_DIR / "baseline_xgb.json"))
    xgb_probs = xgb_model.predict_proba(X_test_p)[:, 1]
    xgb_metrics = _metrics(y_test, xgb_probs, 0.5)
    xgb_ci = _bootstrap_ci(y_test, xgb_probs, 0.5, n_boot=2000, seed=42)

    # 4. Quantitative synthetic-label signal (leakage diagnostic)
    blood_clf = LogisticRegression(max_iter=1000).fit(bld_all[train_idx], y[train_idx])
    blood_lr_auroc = round(float(roc_auc_score(y_test, blood_clf.predict_proba(bld_all[test_idx])[:, 1])), 4)

    blood_corrs = {
        analyte: round(float(np.corrcoef(bld_all[:, i], y)[0, 1]), 4)
        for i, analyte in enumerate(BLOOD_ANALYTES)
    }

    # Simple ECG statistical features (std, skew-proxy, max, low-freq energy ratio)
    def ecg_stats(arr: np.ndarray) -> np.ndarray:
        fft_mag = np.abs(np.fft.rfft(arr, axis=1))
        freqs = np.fft.rfftfreq(arr.shape[1], d=0.01)
        lf = fft_mag[:, (freqs >= 0.1) & (freqs <= 0.6)].mean(axis=1)
        hf = fft_mag[:, (freqs >= 1.0) & (freqs <= 20.0)].mean(axis=1)
        return np.column_stack([
            arr.max(axis=1),
            arr.min(axis=1),
            np.percentile(arr, 95, axis=1),
            np.percentile(arr, 5, axis=1),
            lf / np.maximum(hf, 1e-6),
        ])

    ecg_feats = ecg_stats(ecg_all)
    ecg_clf = LogisticRegression(max_iter=1000).fit(ecg_feats[train_idx], y[train_idx])
    ecg_lr_auroc = round(float(roc_auc_score(y_test, ecg_clf.predict_proba(ecg_feats[test_idx])[:, 1])), 4)

    # Also measure real-patient baseline correlation on key features for comparison
    chol_corr = round(float(np.corrcoef(df["chol"].values, y)[0, 1]), 4)
    oldpeak_corr = round(float(np.corrcoef(df["oldpeak"].values, y)[0, 1]), 4)

    # Check entropy-certainty heuristic correlation with actual correctness (Patient+Blood+ECG & Patient-only)
    def heuristic_conf(p: np.ndarray) -> np.ndarray:
        pc = np.clip(p, 1e-6, 1.0 - 1e-6)
        h = -(pc * np.log2(pc) + (1.0 - pc) * np.log2(1.0 - pc))
        return 0.50 + 0.48 * (1.0 - h)

    with torch.no_grad():
        mv_p = torch.tensor([[1.0, 0.0, 0.0]]).repeat(len(test_idx), 1)
        logits_p, _, _ = model.fuse_from_embeddings(te_ep, te_eb, te_ee, mv_p)
        probs_p = torch.sigmoid(logits_p / float(saved_temps["1,0,0"])).numpy().ravel()
        corr_p = ((probs_p >= float(saved_thresh["1,0,0"])).astype(int) == y_test).astype(float)
        conf_p_corr = round(float(np.corrcoef(heuristic_conf(probs_p), corr_p)[0, 1]), 4)

    payload = {
        "dataset_audit": {
            "total_rows": int(len(raw_df)),
            "total_columns": int(raw_df.shape[1]),
            "duplicate_rows": n_duplicates,
            "missing_question_marks_by_col": missing_q_nonzero,
            "target_negative_0": int((y == 0).sum()),
            "target_positive_gt0": int((y == 1).sum()),
            "split_sizes": {"train": int(len(train_idx)), "val": int(len(val_idx)), "test": int(len(test_idx))},
            "test_class_counts": {"negative": int((y_test == 0).sum()), "positive": int((y_test == 1).sum())},
        },
        "all_7_subsets": all_7_results,
        "xgboost_baseline_test": {**xgb_metrics, **xgb_ci},
        "synthetic_signal_audit": {
            "blood_only_logreg_test_auroc": blood_lr_auroc,
            "ecg_only_stats_logreg_test_auroc": ecg_lr_auroc,
            "blood_feature_label_correlations": blood_corrs,
            "reference_real_uci_correlations": {"chol": chol_corr, "oldpeak": oldpeak_corr},
            "entropy_conf_correctness_corr_patient_only": conf_p_corr,
        },
    }

    out_path = METADATA_DIR / "robust_audit.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"\nSaved robust audit to {out_path}")
    return payload


if __name__ == "__main__":
    run_audit()
