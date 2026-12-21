"""
Comprehensive Evaluation Suite for Adaptive Multimodal CDSS.
Generates:
1. Held-out modality availability matrix across all 4 clinical subsets:
   - Patient only [1, 0, 0]
   - Patient + Blood [1, 1, 0]
   - Patient + ECG [1, 0, 1]
   - Patient + Blood + ECG [1, 1, 1]
2. Uses per-mask temperature scaling and validation-tuned thresholds (Youden's J)
   instead of a hardcoded 0.50 cutoff, while also logging fixed-0.50 comparison.
3. Computes AUROC, AUPRC, Sensitivity, Specificity, F1, Brier score, and ECE.
4. Supports 5-fold stratified cross-validation (`--cv`) for mean ± std reporting.
5. Dynamically generates docs/experiment_results.md from ACTUAL measured numbers
   (never hardcoding baseline metrics or contradictory claims).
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
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from ml.calibration.temp_scale import (
    TemperatureScaler,
    expected_calibration_error,
    mask_to_key,
)
from ml.models.risk_head import MultimodalCDSSModel
from ml.pipelines.patient_pipeline import build_features, load_and_clean
from ml.train_fusion import (
    CLINICAL_EVAL_MASKS,
    DATA_PATH,
    MultimodalDataset,
    fit_model_on_splits,
    generate_paired_multimodal_data,
)

ARTIFACTS_DIR = REPO_ROOT / "models" / "artifacts"
METADATA_DIR = REPO_ROOT / "models" / "metadata"
DOCS_DIR = REPO_ROOT / "docs"


def _compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> Dict:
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


def _load_baseline_metrics() -> Dict:
    baseline_path = METADATA_DIR / "uci-baseline.json"
    if baseline_path.exists():
        return json.loads(baseline_path.read_text(encoding="utf-8"))
    return {}


def _load_fusion_metadata() -> Dict:
    meta_path = METADATA_DIR / "fusion_metrics.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    return {}


def evaluate_cross_validation(n_splits: int = 5, epochs: int = 50, seed: int = 42) -> Dict:
    """Run stratified k-fold CV (with inner validation split for calibration/thresholding)."""
    df = load_and_clean(DATA_PATH)
    y = (pd.to_numeric(df["target"], errors="coerce") > 0).astype(int).values
    bld_all, ecg_all = generate_paired_multimodal_data(df, y, random_state=seed, realistic=True)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    metrics_per_mask: Dict[str, List[Dict]] = {name: [] for name, _ in CLINICAL_EVAL_MASKS}

    print(f"\nRunning {n_splits}-Fold Stratified Cross-Validation (synthetic_paired_demo)...")
    for fold, (train_val_idx, test_idx) in enumerate(skf.split(np.arange(len(y)), y), start=1):
        tr_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=0.20,
            stratify=y[train_val_idx],
            random_state=seed + fold,
        )
        X_tr, scaler, _ = build_features(df.iloc[tr_idx].reset_index(drop=True), fit=True)
        X_val, _, _ = build_features(df.iloc[val_idx].reset_index(drop=True), scaler=scaler, fit=False)
        X_te, _, _ = build_features(df.iloc[test_idx].reset_index(drop=True), scaler=scaler, fit=False)

        train_ds = MultimodalDataset(X_tr, bld_all[tr_idx], ecg_all[tr_idx], y[tr_idx])
        val_ds = MultimodalDataset(X_val, bld_all[val_idx], ecg_all[val_idx], y[val_idx])
        test_ds = MultimodalDataset(X_te, bld_all[test_idx], ecg_all[test_idx], y[test_idx])

        model, _, per_mask_temps, per_mask_thresholds, _, _ = fit_model_on_splits(
            train_ds=train_ds,
            val_ds=val_ds,
            patient_dim=X_tr.shape[1],
            epochs=epochs,
            seed=seed + fold,
            verbose=False,
        )
        model.eval()
        y_te = test_ds.labels.numpy().ravel()

        with torch.no_grad():
            for name, m_vals in CLINICAL_EVAL_MASKS:
                key = mask_to_key(m_vals)
                m_t = torch.tensor([m_vals], dtype=torch.float32).repeat(len(test_ds), 1)
                raw_logits, _, _ = model(test_ds.patient, test_ds.blood, test_ds.ecg, m_t)
                t_val = per_mask_temps.get(key, 1.0)
                thresh = per_mask_thresholds.get(key, 0.5)
                probs = torch.sigmoid(raw_logits / t_val).numpy().ravel()
                metrics_per_mask[name].append(_compute_metrics(y_te, probs, thresh))

        print(
            f"  Fold {fold}/{n_splits} | "
            + " | ".join(
                f"{n.replace('Patient', 'P').replace(' + ', '+')}: "
                f"AUC={metrics_per_mask[n][-1]['auroc']:.3f} F1={metrics_per_mask[n][-1]['f1_score']:.3f}"
                for n, _ in CLINICAL_EVAL_MASKS
            )
        )

    summary: Dict[str, Dict] = {}
    print(f"\n--- {n_splits}-FOLD CV SUMMARY (MEAN ± STD) ---")
    for name, _ in CLINICAL_EVAL_MASKS:
        rows = metrics_per_mask[name]
        entry = {}
        for k in ["auroc", "auprc", "sensitivity", "specificity", "f1_score", "brier_score", "ece"]:
            vals = np.array([r[k] for r in rows], dtype=np.float64)
            entry[k] = {"mean": round(float(vals.mean()), 4), "std": round(float(vals.std()), 4)}
        summary[name] = entry
        print(
            f"{name:<22} | AUROC={entry['auroc']['mean']:.4f}±{entry['auroc']['std']:.4f} "
            f"| Sens={entry['sensitivity']['mean']:.4f}±{entry['sensitivity']['std']:.4f} "
            f"| Spec={entry['specificity']['mean']:.4f}±{entry['specificity']['std']:.4f} "
            f"| F1={entry['f1_score']['mean']:.4f}±{entry['f1_score']['std']:.4f} "
            f"| ECE={entry['ece']['mean']:.4f}±{entry['ece']['std']:.4f}"
        )

    cv_payload = {
        "n_splits": n_splits,
        "epochs_per_fold": epochs,
        "data_mode": "synthetic_paired_demo",
        "summary": summary,
        "per_fold": metrics_per_mask,
    }
    (METADATA_DIR / "cv_evaluation.json").write_text(json.dumps(cv_payload, indent=2), encoding="utf-8")
    return cv_payload


def _write_experiment_report(
    results: List[Dict],
    n_test: int,
    baseline: Dict,
    fusion_meta: Dict,
    cv_summary: Dict | None = None,
) -> None:
    """Generate docs/experiment_results.md dynamically from actual measured metrics."""
    data_mode = fusion_meta.get("data_mode", "synthetic_paired_demo")
    max_ece = max(r["ece"] for r in results)
    min_sens = min(r["sensitivity"] for r in results)
    p_only = next((r for r in results if r["mask"] == [1.0, 0.0, 0.0]), None)
    all_mod = next((r for r in results if r["mask"] == [1.0, 1.0, 1.0]), None)

    base_auroc = baseline.get("auroc")
    base_sens = baseline.get("sensitivity")
    base_spec = baseline.get("specificity")
    base_f1 = baseline.get("f1_score")
    base_brier = baseline.get("brier_score")

    md = f"""# Adaptive Multimodal Clinical Decision Support Framework
## Experimental Evaluation & Missing-Modality Matrix

> **Data Caveat:** `data_mode = {data_mode}`. Real patient tabular features come from the UCI Heart Disease dataset, while paired blood panels and ECG waveforms are **synthetically generated for prototype demonstration**. Metrics involving blood/ECG must **not** be interpreted as clinical validation.

### 1. Central Research Hypothesis
The **Adaptive Multimodal Fusion** mechanism (availability mask + attention weighting) enables a single model to handle any non-empty subset of `{{patient, blood, ecg}}` without retraining or zero-imputation collapse.

### 2. Modality Availability Matrix (Held-out Test Cohort, N={n_test})
Per-mask temperature scaling and Youden's J operating thresholds were fitted on the **validation** set (never on test data).

| Modality Combination | Mask `[a_P, a_B, a_E]` | AUROC | AUPRC | Sensitivity | Specificity | F1 Score | Brier | ECE | Val Thresh | Val Temp T |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for r in results:
        md += (
            f"| **{r['combination']}** | `{r['mask']}` | {r['auroc']:.4f} | {r['auprc']:.4f} | "
            f"{r['sensitivity']:.4f} | {r['specificity']:.4f} | {r['f1_score']:.4f} | "
            f"{r['brier_score']:.4f} | {r['ece']:.4f} | {r['threshold']:.3f} | {r['temperature']:.3f} |\n"
        )

    md += "\n### 3. Dynamic Findings (Derived Directly from Measured Results)\n"
    if max_ece < 0.10:
        md += f"- **Calibration:** All 4 modality combinations achieved `ECE < 0.10` (worst `ECE = {max_ece:.4f}`).\n"
    else:
        md += f"- **Calibration Needs Attention:** Worst subset `ECE = {max_ece:.4f}` (exceeds `0.10` target on at least one subset).\n"

    if min_sens >= 0.70:
        md += f"- **Missing-Modality Sensitivity:** Minimum sensitivity across all 4 masks is `{min_sens:.4f}` (no collapsed class predictions).\n"
    else:
        md += f"- **Sensitivity Gap:** Minimum sensitivity across all 4 masks is `{min_sens:.4f}` — inspect probability separation and threshold tuning.\n"

    if p_only and all_mod:
        diff_auc = all_mod["auroc"] - p_only["auroc"]
        sign = "+" if diff_auc >= 0 else ""
        md += (
            f"- **Multimodal Progression (Synthetic-Paired Demo):** Moving from Patient-only "
            f"(`AUROC = {p_only['auroc']:.4f}`) to Patient+Blood+ECG (`AUROC = {all_mod['auroc']:.4f}`) "
            f"changes AUROC by `{sign}{diff_auc:.4f}`.\n"
        )

    md += "\n### 4. Comparison with Real-Data Tabular Baseline (`uci-baseline.json`)\n"
    if base_auroc is not None:
        md += (
            f"- **XGBoost Tabular Baseline (UCI real data only):** "
            f"`AUROC = {base_auroc:.4f}`, `Sensitivity = {base_sens:.4f}`, "
            f"`Specificity = {base_spec:.4f}`, `F1 = {base_f1:.4f}`, `Brier = {base_brier:.4f}`\n"
        )
    else:
        md += "- **XGBoost Tabular Baseline:** `models/metadata/uci-baseline.json` not found.\n"

    if p_only:
        md += (
            f"- **Multimodal Patient-Only (`[1, 0, 0]`):** "
            f"`AUROC = {p_only['auroc']:.4f}`, `Sensitivity = {p_only['sensitivity']:.4f}`, "
            f"`Specificity = {p_only['specificity']:.4f}`, `F1 = {p_only['f1_score']:.4f}`, "
            f"`Brier = {p_only['brier_score']:.4f}`\n"
        )
    if all_mod:
        md += (
            f"- **Multimodal All-Modalities (`[1, 1, 1]`, synthetic-paired):** "
            f"`AUROC = {all_mod['auroc']:.4f}`, `Sensitivity = {all_mod['sensitivity']:.4f}`, "
            f"`Specificity = {all_mod['specificity']:.4f}`, `F1 = {all_mod['f1_score']:.4f}`, "
            f"`Brier = {all_mod['brier_score']:.4f}`\n"
        )

    if cv_summary:
        md += f"\n### 5. {cv_summary['n_splits']}-Fold Stratified Cross-Validation (Mean ± Std)\n\n"
        md += "| Modality Combination | AUROC | AUPRC | Sensitivity | Specificity | F1 Score | Brier | ECE |\n"
        md += "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n"
        for name, entry in cv_summary["summary"].items():
            md += (
                f"| **{name}** | "
                f"{entry['auroc']['mean']:.4f} ± {entry['auroc']['std']:.4f} | "
                f"{entry['auprc']['mean']:.4f} ± {entry['auprc']['std']:.4f} | "
                f"{entry['sensitivity']['mean']:.4f} ± {entry['sensitivity']['std']:.4f} | "
                f"{entry['specificity']['mean']:.4f} ± {entry['specificity']['std']:.4f} | "
                f"{entry['f1_score']['mean']:.4f} ± {entry['f1_score']['std']:.4f} | "
                f"{entry['brier_score']['mean']:.4f} ± {entry['brier_score']['std']:.4f} | "
                f"{entry['ece']['mean']:.4f} ± {entry['ece']['std']:.4f} |\n"
            )

    (DOCS_DIR / "experiment_results.md").write_text(md, encoding="utf-8")


def evaluate_all(run_cv: bool = False, cv_splits: int = 5):
    df = load_and_clean(DATA_PATH)
    y = (pd.to_numeric(df["target"], errors="coerce") > 0).astype(int).values

    # Same stratified split as training
    train_idx, temp_idx = train_test_split(np.arange(len(y)), test_size=0.30, stratify=y, random_state=42)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.50, stratify=y[temp_idx], random_state=42)

    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)

    X_train_p, scaler, _ = build_features(df_train, fit=True)
    X_test_p, _, _ = build_features(df_test, scaler=scaler, fit=False)

    bld_all, ecg_all = generate_paired_multimodal_data(df, y, random_state=42, realistic=True)

    pat_tensor = torch.tensor(X_test_p, dtype=torch.float32)
    bld_tensor = torch.tensor(bld_all[test_idx], dtype=torch.float32)
    ecg_tensor = torch.tensor(ecg_all[test_idx], dtype=torch.float32).unsqueeze(1)
    y_test = y[test_idx]

    fusion_meta = _load_fusion_metadata()
    baseline = _load_baseline_metrics()

    # Load Model
    model = MultimodalCDSSModel(patient_dim=X_train_p.shape[1], blood_dim=7, embed_dim=32)
    model.load_state_dict(torch.load(ARTIFACTS_DIR / "fusion_model.pt", map_location="cpu", weights_only=True))
    model.eval()

    # Load global temperature scaler (fallback)
    global_temp_scaler = TemperatureScaler()
    temp_path = ARTIFACTS_DIR / "temperature_scaler.pt"
    if temp_path.exists():
        global_temp_scaler.load_state_dict(torch.load(temp_path, map_location="cpu", weights_only=True))
    global_temp_scaler.eval()
    global_temp = float(global_temp_scaler.temperature.clamp(min=0.1, max=10.0).item())

    per_mask_temps = fusion_meta.get("per_mask_temperatures", {})
    per_mask_thresholds = fusion_meta.get("per_mask_thresholds", {})

    results = []

    print("\n==============================================================================================")
    print("      ADAPTIVE MULTIMODAL CDSS — MODALITY COMBINATION EVALUATION MATRIX (synthetic_paired)    ")
    print("==============================================================================================")
    print(f"{'Modality Combination':<24} | {'AUROC':<6} | {'AUPRC':<6} | {'Sens':<6} | {'Spec':<6} | {'F1':<6} | {'Brier':<6} | {'ECE':<6} | {'Thr':<5} | {'T':<5}")
    print("----------------------------------------------------------------------------------------------")

    with torch.no_grad():
        for name, m_vals in CLINICAL_EVAL_MASKS:
            key = mask_to_key(m_vals)
            t_val = float(per_mask_temps.get(key, global_temp))
            threshold = float(per_mask_thresholds.get(key, 0.5))

            mask_val = torch.tensor([m_vals], dtype=torch.float32).repeat(len(y_test), 1)
            raw_logits, _, _ = model(pat_tensor, bld_tensor, ecg_tensor, mask_val)
            probs = torch.sigmoid(raw_logits / t_val).numpy().ravel()

            m = _compute_metrics(y_test, probs, threshold)
            m_fixed = _compute_metrics(y_test, probs, 0.5)

            row = {
                "combination": name,
                "mask": m_vals,
                "temperature": round(t_val, 4),
                **m,
                "fixed_050_f1": m_fixed["f1_score"],
                "fixed_050_sens": m_fixed["sensitivity"],
                "fixed_050_spec": m_fixed["specificity"],
            }
            results.append(row)
            print(
                f"{name:<24} | {row['auroc']:<6.4f} | {row['auprc']:<6.4f} | "
                f"{row['sensitivity']:<6.4f} | {row['specificity']:<6.4f} | "
                f"{row['f1_score']:<6.4f} | {row['brier_score']:<6.4f} | "
                f"{row['ece']:<6.4f} | {row['threshold']:<5.3f} | {row['temperature']:<5.3f}"
            )

    print("==============================================================================================\n")

    if baseline:
        print(
            f"Real-data XGBoost baseline: AUROC={baseline.get('auroc', 0):.4f} | "
            f"Sens={baseline.get('sensitivity', 0):.4f} | Spec={baseline.get('specificity', 0):.4f} | "
            f"F1={baseline.get('f1_score', 0):.4f} | Brier={baseline.get('brier_score', 0):.4f}\n"
        )

    (METADATA_DIR / "evaluation_matrix.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    cv_summary = evaluate_cross_validation(n_splits=cv_splits) if run_cv else None
    _write_experiment_report(results, len(y_test), baseline, fusion_meta, cv_summary=cv_summary)
    print(f"Saved evaluation matrix to {METADATA_DIR / 'evaluation_matrix.json'} and {DOCS_DIR / 'experiment_results.md'}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Adaptive Multimodal CDSS")
    parser.add_argument("--cv", action="store_true", help="Also run 5-fold stratified cross-validation")
    parser.add_argument("--folds", type=int, default=5, help="Number of CV folds (default: 5)")
    args = parser.parse_args()
    evaluate_all(run_cv=args.cv, cv_splits=args.folds)
