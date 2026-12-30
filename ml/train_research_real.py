"""
Research-Grade Real-Cohort Training, Multi-Seed 5-Fold CV, Fusion Ablation,
Calibrated Uncertainty, Subgroup Fairness & Cross-Hospital External Validation.

Runs strictly on the REAL 4-cohort UCI Heart Disease dataset (N=920 patients:
Cleveland, Hungarian, Switzerland, VA Long Beach) — ZERO synthetic blood/ECG labels!

To test all 4 fusion mechanisms (`Adaptive`, `QualityGatedEntropy`, `UniformAverage`,
`ZeroFillConcat`) honestly under real-world natural missingness without fabricating
a fake modality, this script evaluates two views of real patient data:
  1. Single-cohort unified tabular view (`mask = [1, 0, 0]`) for fair head-to-head
     comparison vs. XGBoost and Logistic Regression baselines.
  2. Real two-view clinical workup view (NO synthetic labels!):
       - View A (Intake/History/Vitals — always available at triage):
         `age`, `sex`, `cp`, `trestbps`, `fbs`, `exang`
       - View B (Diagnostic/Lab Workup — genuinely incomplete across hospitals):
         `chol`, `restecg`, `thalach`, `oldpeak`, `slope`, `ca`, `thal`
       where natural missingness indicator `a_B = 1` iff at least 4 of 7 workup tests
       were actually recorded for that patient (reflecting real hospital ordering gaps!).

Saves ALL outputs separately under `models/research/` and `docs/research_real_cohort_results.md`,
leaving existing `models/artifacts/fusion_model.pt` and the backend API 100% untouched.
"""
from __future__ import annotations

import copy
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from ml.calibration.temp_scale import compute_confidence, expected_calibration_error, find_optimal_threshold
from ml.calibration.uncertainty import (
    NestedCalibrator,
    SplitConformalClassifier,
    evaluate_subgroups,
    find_stable_threshold,
)
from ml.explainability import IntegratedGradientsExplainer
from ml.models.risk_head import MultimodalCDSSModelV2
from ml.pipelines.real_cohort_loader import (
    build_tabular_splits_no_leak,
    get_cross_hospital_splits,
    load_uci_multicohort,
)

RESEARCH_DIR = REPO_ROOT / "models" / "research"
DOCS_DIR = REPO_ROOT / "docs"

# Two genuine non-overlapping real clinical views from UCI 4-cohort data
VIEW_A_NUM = ["age", "trestbps"]
VIEW_A_CAT = ["sex", "cp", "fbs", "exang"]
VIEW_B_NUM = ["chol", "thalach", "oldpeak"]
VIEW_B_CAT = ["restecg", "slope", "ca", "thal"]

FUSION_VARIANTS = ["adaptive", "quality_gated", "uniform", "concat"]
DEFAULT_SEEDS = [42, 101, 202, 303, 404]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> Dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int32).ravel()
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
    preds = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
    has_both = len(np.unique(y)) == 2
    return {
        "auroc": round(float(roc_auc_score(y, p)), 4) if has_both else 0.5,
        "auprc": round(float(average_precision_score(y, p)), 4) if has_both else 0.0,
        "sensitivity": round(float(tp / max(tp + fn, 1)), 4),
        "specificity": round(float(tn / max(tn + fp, 1)), 4),
        "f1": round(float(f1_score(y, preds, zero_division=0)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "ece": round(float(expected_calibration_error(p, y)), 4),
        "threshold": round(float(threshold), 4),
    }


def _train_v2_two_view(
    X_tr_a: np.ndarray,
    X_tr_b: np.ndarray,
    m_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va_a: np.ndarray,
    X_va_b: np.ndarray,
    m_va: np.ndarray,
    y_va: np.ndarray,
    fusion_type: str = "adaptive",
    epochs: int = 45,
    batch_size: int = 128,
    lr: float = 3e-3,
    weight_decay: float = 2e-2,
    seed: int = 42,
    n_heads: int = 5,
    cal_method: str = "temperature",
) -> Tuple[MultimodalCDSSModelV2, NestedCalibrator, float, float]:
    """
    Train MultimodalCDSSModelV2 using real 2-view patient tensors (View A in patient slot,
    View B in blood slot, zero ECG slot) with natural missingness mask `m = [1, a_B, 0]`.
    Uses vectorized batch slicing (no DataLoader or dead 12-lead zero-tensor allocation).
    Returns: (model, calibrator, stable_threshold, naive_threshold)
    """
    set_seed(seed)
    n_tr = len(y_tr)

    pa_tr = torch.tensor(X_tr_a, dtype=torch.float32)
    pb_tr = torch.tensor(X_tr_b, dtype=torch.float32)
    mk_tr = torch.tensor(m_tr, dtype=torch.float32)
    lb_tr = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)

    pa_va = torch.tensor(X_va_a, dtype=torch.float32)
    pb_va = torch.tensor(X_va_b, dtype=torch.float32)
    mk_va = torch.tensor(m_va, dtype=torch.float32)
    lb_va = torch.tensor(y_va, dtype=torch.float32).unsqueeze(1)

    model = MultimodalCDSSModelV2(
        patient_dim=X_tr_a.shape[1],
        blood_dim=X_tr_b.shape[1],
        embed_dim=32,
        ecg_in_channels=12,
        ecg_norm="group",
        fusion_type=fusion_type,
        n_heads=n_heads,
        dropout=0.25,
    )

    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_loss = float("inf")
    best_state = None
    zero_ecg_tr = torch.zeros((batch_size, 32), dtype=torch.float32)
    zero_ecg_va = torch.zeros((len(y_va), 32), dtype=torch.float32)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            pa = pa_tr[idx]
            pb = pb_tr[idx]
            mk = mk_tr[idx]
            lb = lb_tr[idx]
            bsz = pa.size(0)
            e_ecg = zero_ecg_tr[:bsz]

            # Vectorized mild View-B dropout layered on natural missingness
            keep_b = (torch.rand(bsz) >= 0.25).float()
            drop_mask = mk.clone()
            drop_mask[:, 1] = mk[:, 1] * keep_b

            optimizer.zero_grad(set_to_none=True)
            e_pat = model.patient_encoder(pa)
            e_bld = model.blood_encoder(pb)
            logits, _, _ = model.fuse_from_embeddings(e_pat, e_bld, e_ecg, drop_mask)
            main_loss = criterion(logits, lb)

            # Auxiliary View-A-only loss guarantees graceful degradation when workup missing
            a_only = torch.zeros_like(drop_mask)
            a_only[:, 0] = 1.0
            a_logits, _, _ = model.fuse_from_embeddings(e_pat, e_bld, e_ecg, a_only)
            loss = main_loss + 0.4 * criterion(a_logits, lb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            ve_pat = model.patient_encoder(pa_va)
            ve_bld = model.blood_encoder(pb_va)
            v_logits, _, _ = model.fuse_from_embeddings(ve_pat, ve_bld, zero_ecg_va, mk_va)
            v_loss = float(criterion(v_logits, lb_va).item())
            if v_loss < best_loss:
                best_loss = v_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        ve_pat = model.patient_encoder(pa_va)
        ve_bld = model.blood_encoder(pb_va)
        val_logits, _, _ = model.fuse_from_embeddings(ve_pat, ve_bld, zero_ecg_va, mk_va)
        val_logits_np = val_logits.numpy().ravel()

    cal = NestedCalibrator(method=cal_method).fit(val_logits_np, y_va)
    val_probs = cal.predict_proba(val_logits_np)
    stable_thr = find_stable_threshold(val_probs, y_va, n_bootstrap=100, seed=seed)
    naive_thr = find_optimal_threshold(val_probs, y_va, method="youden")
    return model, cal, stable_thr, naive_thr


def _predict_v2_two_view(
    model: MultimodalCDSSModelV2,
    cal: NestedCalibrator,
    X_a: np.ndarray,
    X_b: np.ndarray,
    m: np.ndarray,
    mc_samples: int = 12,
) -> Dict[str, np.ndarray]:
    """Fast inference + ensemble/MC-Dropout uncertainty (skips zeroed ECG conv pass)."""
    pa = torch.tensor(X_a, dtype=torch.float32)
    pb = torch.tensor(X_b, dtype=torch.float32)
    mk = torch.tensor(m, dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        e_pat = model.patient_encoder(pa)
        e_bld = model.blood_encoder(pb)
        e_ecg = torch.zeros_like(e_pat)
        det_logits, _, det_w = model.fuse_from_embeddings(e_pat, e_bld, e_ecg, mk)
        det_logits_np = det_logits.numpy().ravel()
        cal_probs = cal.predict_proba(det_logits_np)

    # Enable dropout ONLY for MC-Dropout epistemic variance over heads & encoders
    for mod in model.modules():
        if isinstance(mod, (nn.Dropout, nn.Dropout1d)):
            mod.train()

    samples = []
    with torch.no_grad():
        for _ in range(mc_samples):
            ep = model.patient_encoder(pa)
            eb = model.blood_encoder(pb)
            ee = torch.zeros_like(ep)
            fused, _ = model.fusion([ep * mk[:, 0:1], eb * mk[:, 1:2], ee], mk)
            head_logits = model.risk_head.forward_all(fused).squeeze(-1)  # (n_heads, B)
            head_probs = np.vstack([cal.predict_proba(head_logits[h].numpy()) for h in range(head_logits.size(0))])
            samples.append(head_probs)
    model.eval()

    all_probs = np.vstack(samples)  # (mc * n_heads, B)
    return {
        "probs": cal_probs,
        "mc_mean_probs": all_probs.mean(axis=0),
        "mc_std": all_probs.std(axis=0),
        "mc_var": all_probs.var(axis=0),
        "weights": det_w.numpy(),
        "logits": det_logits_np,
    }


def _natural_workup_mask(raw_df: pd.DataFrame, min_observed: int = 4) -> np.ndarray:
    """
    Construct genuine hospital-driven availability mask `[1, a_B, 0]`.
    `a_B = 1` only when at least `min_observed` of the 7 real diagnostic/lab workup
    features (`chol`, `thalach`, `oldpeak`, `restecg`, `slope`, `ca`, `thal`) were
    actually recorded for that patient — reflecting real unordered tests!
    """
    df = raw_df.replace(["?", "-9", "-9.0"], np.nan)
    workup_cols = VIEW_B_NUM + VIEW_B_CAT
    observed_count = df[workup_cols].notna().sum(axis=1).values
    mask = np.zeros((len(raw_df), 3), dtype=np.float32)
    mask[:, 0] = 1.0
    mask[:, 1] = (observed_count >= min_observed).astype(np.float32)
    return mask


def _summarize_records(records: List[Dict[str, Any]], keys: Sequence[str]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = np.array([float(r[k]) for r in records], dtype=np.float64)
        out[k] = {
            "mean": round(float(vals.mean()), 4),
            "std": round(float(vals.std()), 4),
        }
    return out


def run_all_research_experiments(
    seeds: List[int] = DEFAULT_SEEDS,
    n_folds: int = 5,
    epochs: int = 45,
) -> Dict[str, Any]:
    torch.set_num_threads(1)
    RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    bundle = load_uci_multicohort()
    df = bundle.raw_df
    y = bundle.labels
    cohorts = bundle.cohorts
    sex_arr = pd.to_numeric(df["sex"], errors="coerce").fillna(-1).values
    age_arr = pd.to_numeric(df["age"], errors="coerce").fillna(-1).values
    natural_mask = _natural_workup_mask(df, min_observed=4)

    print("=" * 80)
    print("REAL 4-COHORT UCI MULTIMODAL RESEARCH PIPELINE (N = %d REAL PATIENTS)" % len(y))
    print("=" * 80)
    print("Cohort counts:", bundle.summary()["cohort_counts"])
    n_b_avail = int(natural_mask[:, 1].sum())
    print(f"Natural Workup View B available: {n_b_avail}/{len(y)} ({n_b_avail/len(y)*100:.1f}%)")

    # ------------------------------------------------------------------
    # 1. MULTI-SEED × 5-FOLD STRATIFIED CV (4 Fusion Variants + XGB + LR)
    # ------------------------------------------------------------------
    print(f"\n[1/5] Running {len(seeds)} seeds × {n_folds}-fold Stratified CV ({len(seeds)*n_folds} runs/model)...", flush=True)
    metric_keys = ["auroc", "auprc", "sensitivity", "specificity", "f1", "brier", "ece", "threshold"]
    fusion_cv: Dict[str, List[Dict[str, Any]]] = {ft: [] for ft in FUSION_VARIANTS}
    fusion_cv_naive_thr: Dict[str, List[float]] = {ft: [] for ft in FUSION_VARIANTS}
    cal_compare: Dict[str, List[Dict[str, Any]]] = {"temperature": [], "isotonic": [], "platt": []}
    xgb_cv: List[Dict[str, Any]] = []
    lr_cv: List[Dict[str, Any]] = []
    conformal_cv: List[Dict[str, Any]] = []
    uncertainty_corr_mc: List[float] = []
    uncertainty_corr_entropy: List[float] = []

    oof_adaptive_y, oof_adaptive_p, oof_adaptive_thr = [], [], []
    oof_sex, oof_age, oof_cohort = [], [], []

    for s_idx, seed in enumerate(seeds):
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for fold, (tv_idx, te_idx) in enumerate(skf.split(np.arange(len(y)), y), start=1):
            tr_idx, va_idx = train_test_split(
                tv_idx, test_size=0.20, stratify=y[tv_idx], random_state=seed + fold
            )
            # Full tabular splits (for XGBoost & LogisticRegression baselines)
            X_tr_all, X_va_all, X_te_all, all_names, _ = build_tabular_splits_no_leak(
                df, tr_idx, va_idx, te_idx, add_missing_indicators=True
            )
            # Split real View A / View B matrices (for ADME fusion variants)
            Xa_tr, Xa_va, Xa_te, na_names, _ = build_tabular_splits_no_leak(
                df, tr_idx, va_idx, te_idx,
                numeric_cols=VIEW_A_NUM, categorical_cols=VIEW_A_CAT, add_missing_indicators=True,
            )
            Xb_tr, Xb_va, Xb_te, nb_names, _ = build_tabular_splits_no_leak(
                df, tr_idx, va_idx, te_idx,
                numeric_cols=VIEW_B_NUM, categorical_cols=VIEW_B_CAT, add_missing_indicators=True,
            )

            # Baselines (XGBoost & Logistic Regression)
            pos_w = float((y[tr_idx] == 0).sum() / max((y[tr_idx] == 1).sum(), 1))
            xgb = XGBClassifier(
                n_estimators=220, max_depth=3, learning_rate=0.04,
                subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
                scale_pos_weight=pos_w, eval_metric="logloss", random_state=seed + fold,
            )
            xgb.fit(X_tr_all, y[tr_idx], eval_set=[(X_va_all, y[va_idx])], verbose=False)
            xgb_va_p = xgb.predict_proba(X_va_all)[:, 1]
            xgb_te_p = xgb.predict_proba(X_te_all)[:, 1]
            xgb_thr = find_stable_threshold(xgb_va_p, y[va_idx], n_bootstrap=100, seed=seed + fold)
            xgb_cv.append(_compute_metrics(y[te_idx], xgb_te_p, xgb_thr))

            lr = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced")
            lr.fit(X_tr_all, y[tr_idx])
            lr_va_p = lr.predict_proba(X_va_all)[:, 1]
            lr_te_p = lr.predict_proba(X_te_all)[:, 1]
            lr_thr = find_stable_threshold(lr_va_p, y[va_idx], n_bootstrap=100, seed=seed + fold)
            lr_cv.append(_compute_metrics(y[te_idx], lr_te_p, lr_thr))

            # All 4 fusion variants on EXACT SAME split & seed
            for ft in FUSION_VARIANTS:
                model, cal, s_thr, n_thr = _train_v2_two_view(
                    Xa_tr, Xb_tr, natural_mask[tr_idx], y[tr_idx],
                    Xa_va, Xb_va, natural_mask[va_idx], y[va_idx],
                    fusion_type=ft, epochs=epochs, seed=seed + fold, cal_method="temperature",
                )
                pred = _predict_v2_two_view(model, cal, Xa_te, Xb_te, natural_mask[te_idx], mc_samples=10)
                m_row = _compute_metrics(y[te_idx], pred["probs"], s_thr)
                fusion_cv[ft].append(m_row)
                fusion_cv_naive_thr[ft].append(n_thr)

                if ft == "adaptive":
                    # Calibration comparison (temperature vs isotonic vs platt) on same validation logits
                    with torch.no_grad():
                        ve_p = model.patient_encoder(torch.tensor(Xa_va, dtype=torch.float32))
                        ve_b = model.blood_encoder(torch.tensor(Xb_va, dtype=torch.float32))
                        v_log, _, _ = model.fuse_from_embeddings(ve_p, ve_b, torch.zeros_like(ve_p), torch.tensor(natural_mask[va_idx]))
                        v_log_np = v_log.numpy().ravel()
                    for cm in ("temperature", "isotonic", "platt"):
                        c_obj = NestedCalibrator(cm).fit(v_log_np, y[va_idx])
                        cp_va = c_obj.predict_proba(v_log_np)
                        cp_te = c_obj.predict_proba(pred["logits"])
                        c_thr = find_stable_threshold(cp_va, y[va_idx], n_bootstrap=100, seed=seed + fold)
                        cal_compare[cm].append(_compute_metrics(y[te_idx], cp_te, c_thr))

                    # Split conformal prediction (alpha=0.10 -> 90% coverage target)
                    val_probs_t = cal.predict_proba(v_log_np)
                    scc = SplitConformalClassifier(alpha=0.10).fit(val_probs_t, y[va_idx])
                    cres = scc.evaluate(pred["probs"], y[te_idx])
                    conformal_cv.append({
                        "empirical_coverage": cres.empirical_coverage,
                        "uncertain_rate": cres.uncertain_rate,
                        "singleton_accuracy": cres.singleton_accuracy,
                        "mean_set_size": cres.mean_set_size,
                    })

                    # Compare MC-Dropout/Ensemble certainty (-std) vs old entropy heuristic vs correctness
                    corr = ((pred["probs"] >= s_thr).astype(int) == y[te_idx]).astype(float)
                    if np.std(corr) > 0 and np.std(pred["mc_std"]) > 0:
                        uncertainty_corr_mc.append(float(np.corrcoef(-pred["mc_std"], corr)[0, 1]))
                    ent_conf = np.array([compute_confidence(float(p)) for p in pred["probs"]])
                    if np.std(corr) > 0 and np.std(ent_conf) > 0:
                        uncertainty_corr_entropy.append(float(np.corrcoef(ent_conf, corr)[0, 1]))

                    # Collect OOF predictions (seed 0 only for clean subgroup audit, N=920 exact)
                    if s_idx == 0:
                        oof_adaptive_y.extend(y[te_idx].tolist())
                        oof_adaptive_p.extend(pred["probs"].tolist())
                        oof_adaptive_thr.append(s_thr)
                        oof_sex.extend(sex_arr[te_idx].tolist())
                        oof_age.extend(age_arr[te_idx].tolist())
                        oof_cohort.extend(cohorts[te_idx].tolist())

        print(
            f"  Seed {seed} done | "
            + " | ".join(
                f"{ft[:4]}={np.mean([r['auroc'] for r in fusion_cv[ft][-n_folds:]]):.3f}"
                for ft in FUSION_VARIANTS
            )
            + f" | xgb={np.mean([r['auroc'] for r in xgb_cv[-n_folds:]]):.3f}"
            + f" | lr={np.mean([r['auroc'] for r in lr_cv[-n_folds:]]):.3f}"
        )

    cv_summary = {
        ft: _summarize_records(fusion_cv[ft], metric_keys) for ft in FUSION_VARIANTS
    }
    cv_summary["xgboost_baseline"] = _summarize_records(xgb_cv, metric_keys)
    cv_summary["logreg_baseline"] = _summarize_records(lr_cv, metric_keys)

    thr_stability = {
        ft: {
            "stable_thr_std": round(float(np.std([r["threshold"] for r in fusion_cv[ft]])), 4),
            "stable_thr_range": [
                round(float(np.min([r["threshold"] for r in fusion_cv[ft]])), 4),
                round(float(np.max([r["threshold"] for r in fusion_cv[ft]])), 4),
            ],
            "naive_thr_std": round(float(np.std(fusion_cv_naive_thr[ft])), 4),
            "naive_thr_range": [
                round(float(np.min(fusion_cv_naive_thr[ft])), 4),
                round(float(np.max(fusion_cv_naive_thr[ft])), 4),
            ],
        }
        for ft in FUSION_VARIANTS
    }

    cal_summary = {
        cm: _summarize_records(cal_compare[cm], ["auroc", "brier", "ece", "f1"])
        for cm in ("temperature", "isotonic", "platt")
    }
    conformal_summary = _summarize_records(
        conformal_cv, ["empirical_coverage", "uncertain_rate", "singleton_accuracy", "mean_set_size"]
    )
    uncertainty_comparison = {
        "mc_ensemble_certainty_correctness_corr_mean": round(float(np.mean(uncertainty_corr_mc)), 4),
        "mc_ensemble_certainty_correctness_corr_std": round(float(np.std(uncertainty_corr_mc)), 4),
        "legacy_entropy_conf_correctness_corr_mean": round(float(np.mean(uncertainty_corr_entropy)), 4),
        "legacy_entropy_conf_correctness_corr_std": round(float(np.std(uncertainty_corr_entropy)), 4),
    }

    # ------------------------------------------------------------------
    # 2. SUBGROUP FAIRNESS AUDIT (N=920 out-of-fold, seed 0)
    # ------------------------------------------------------------------
    print("\n[2/5] Computing subgroup fairness audit (sex, age brackets, hospital cohort)...")
    mean_oof_thr = float(np.median(oof_adaptive_thr))
    fairness = evaluate_subgroups(
        y_true=np.array(oof_adaptive_y),
        probs=np.array(oof_adaptive_p),
        threshold=mean_oof_thr,
        sex=np.array(oof_sex),
        age=np.array(oof_age),
        cohort=np.array(oof_cohort),
    )

    # ------------------------------------------------------------------
    # 3. CROSS-HOSPITAL EXTERNAL VALIDATION
    #    (a) Train Cleveland+Hungarian -> Test Switzerland+VA Long Beach
    #    (b) Leave-One-Hospital-Out (LOHO) across all 4 hospitals
    # ------------------------------------------------------------------
    print("\n[3/5] Running cross-hospital external validation...")
    ext_tr_all, ext_te = get_cross_hospital_splits(cohorts, ["cleveland", "hungarian"], ["switzerland", "va"])
    ext_tr, ext_va = train_test_split(ext_tr_all, test_size=0.20, stratify=y[ext_tr_all], random_state=42)

    Xa_tr, Xa_va, Xa_te, na_names, _ = build_tabular_splits_no_leak(
        df, ext_tr, ext_va, ext_te, numeric_cols=VIEW_A_NUM, categorical_cols=VIEW_A_CAT, add_missing_indicators=True
    )
    Xb_tr, Xb_va, Xb_te, nb_names, _ = build_tabular_splits_no_leak(
        df, ext_tr, ext_va, ext_te, numeric_cols=VIEW_B_NUM, categorical_cols=VIEW_B_CAT, add_missing_indicators=True
    )
    Xall_tr, Xall_va, Xall_te, _, _ = build_tabular_splits_no_leak(
        df, ext_tr, ext_va, ext_te, add_missing_indicators=True
    )

    ext_model, ext_cal, ext_thr, _ = _train_v2_two_view(
        Xa_tr, Xb_tr, natural_mask[ext_tr], y[ext_tr],
        Xa_va, Xb_va, natural_mask[ext_va], y[ext_va],
        fusion_type="adaptive", epochs=epochs, seed=42, cal_method="temperature",
    )
    ext_pred = _predict_v2_two_view(ext_model, ext_cal, Xa_te, Xb_te, natural_mask[ext_te], mc_samples=15)
    ext_adme_metrics = _compute_metrics(y[ext_te], ext_pred["probs"], ext_thr)
    ext_fairness = evaluate_subgroups(
        y_true=y[ext_te], probs=ext_pred["probs"], threshold=ext_thr,
        sex=sex_arr[ext_te], age=age_arr[ext_te], cohort=cohorts[ext_te],
    )

    pos_w_ext = float((y[ext_tr] == 0).sum() / max((y[ext_tr] == 1).sum(), 1))
    ext_xgb = XGBClassifier(
        n_estimators=220, max_depth=3, learning_rate=0.04,
        subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
        scale_pos_weight=pos_w_ext, eval_metric="logloss", random_state=42,
    )
    ext_xgb.fit(Xall_tr, y[ext_tr], eval_set=[(Xall_va, y[ext_va])], verbose=False)
    ext_xgb_thr = find_stable_threshold(ext_xgb.predict_proba(Xall_va)[:, 1], y[ext_va], seed=42)
    ext_xgb_metrics = _compute_metrics(y[ext_te], ext_xgb.predict_proba(Xall_te)[:, 1], ext_xgb_thr)

    # Save research model checkpoint (strictly in models/research/)
    torch.save(ext_model.state_dict(), RESEARCH_DIR / "adme_v2_ch_to_sv.pt")

    # Leave-One-Hospital-Out
    loho_results: Dict[str, Dict[str, Any]] = {}
    unique_cohorts = sorted(np.unique(cohorts).tolist())
    for held_out in unique_cohorts:
        tr_cohs = [c for c in unique_cohorts if c != held_out]
        lo_tr_all, lo_te = get_cross_hospital_splits(cohorts, tr_cohs, [held_out])
        lo_tr, lo_va = train_test_split(lo_tr_all, test_size=0.20, stratify=y[lo_tr_all], random_state=42)
        xa_tr, xa_va, xa_te, _, _ = build_tabular_splits_no_leak(
            df, lo_tr, lo_va, lo_te, numeric_cols=VIEW_A_NUM, categorical_cols=VIEW_A_CAT, add_missing_indicators=True
        )
        xb_tr, xb_va, xb_te, _, _ = build_tabular_splits_no_leak(
            df, lo_tr, lo_va, lo_te, numeric_cols=VIEW_B_NUM, categorical_cols=VIEW_B_CAT, add_missing_indicators=True
        )
        lo_model, lo_cal, lo_thr, _ = _train_v2_two_view(
            xa_tr, xb_tr, natural_mask[lo_tr], y[lo_tr],
            xa_va, xb_va, natural_mask[lo_va], y[lo_va],
            fusion_type="adaptive", epochs=epochs, seed=42,
        )
        lo_pred = _predict_v2_two_view(lo_model, lo_cal, xa_te, xb_te, natural_mask[lo_te], mc_samples=8)
        loho_results[held_out] = {
            "n_test": int(len(lo_te)),
            "prevalence": round(float(y[lo_te].mean()), 4),
            "workup_view_b_avail_pct": round(float(natural_mask[lo_te, 1].mean() * 100.0), 1),
            **_compute_metrics(y[lo_te], lo_pred["probs"], lo_thr),
        }
        print(f"  LOHO held-out={held_out:<12} n={len(lo_te):3d} | AUROC={loho_results[held_out]['auroc']:.4f} | ECE={loho_results[held_out]['ece']:.4f}")

    # ------------------------------------------------------------------
    # 4. DIRECT NEURAL EXPLAINABILITY (Integrated Gradients on ADME V2)
    # ------------------------------------------------------------------
    print("\n[4/5] Computing Integrated Gradients directly on ADME V2 encoders...")
    ig_explainer = IntegratedGradientsExplainer(ext_model, n_steps=32)
    n_ig = min(64, len(ext_te))
    ig_view_a = ig_explainer.explain_cohort_global(
        torch.tensor(Xa_te[:n_ig], dtype=torch.float32),
        torch.tensor(Xb_te[:n_ig], dtype=torch.float32),
        torch.zeros((n_ig, 12, 1000), dtype=torch.float32),
        torch.tensor(natural_mask[ext_te[:n_ig]], dtype=torch.float32),
        feature_names=na_names,
        target="patient",
        max_samples=n_ig,
        top_k=8,
    )
    ig_view_b = ig_explainer.explain_cohort_global(
        torch.tensor(Xa_te[:n_ig], dtype=torch.float32),
        torch.tensor(Xb_te[:n_ig], dtype=torch.float32),
        torch.zeros((n_ig, 12, 1000), dtype=torch.float32),
        torch.tensor(natural_mask[ext_te[:n_ig]], dtype=torch.float32),
        feature_names=nb_names,
        target="blood",
        max_samples=n_ig,
        top_k=8,
    )

    # ------------------------------------------------------------------
    # 5. SAVE JSON RESULTS & DYNAMIC MARKDOWN REPORT
    # ------------------------------------------------------------------
    payload = {
        "data_mode": "uci_multicohort_real_tabular",
        "dataset_summary": bundle.summary(),
        "natural_workup_view_b_available": n_b_avail,
        "natural_workup_view_b_pct": round(float(n_b_avail / len(y) * 100.0), 2),
        "cv_config": {"seeds": seeds, "n_folds": n_folds, "epochs": epochs, "total_runs_per_model": len(seeds) * n_folds},
        "cv_summary": cv_summary,
        "threshold_stability": thr_stability,
        "calibration_comparison": cal_summary,
        "conformal_prediction_alpha_0_10": conformal_summary,
        "uncertainty_comparison": uncertainty_comparison,
        "subgroup_fairness_oof_n920": fairness,
        "external_validation_ch_to_sv": {
            "train_cohorts": ["cleveland", "hungarian"],
            "test_cohorts": ["switzerland", "va"],
            "n_train": int(len(ext_tr)),
            "n_val": int(len(ext_va)),
            "n_test": int(len(ext_te)),
            "adme_v2_adaptive": ext_adme_metrics,
            "xgboost_baseline": ext_xgb_metrics,
            "subgroup_fairness": ext_fairness,
        },
        "leave_one_hospital_out": loho_results,
        "integrated_gradients_adme_v2": {
            "view_a_intake": ig_view_a,
            "view_b_workup": ig_view_b,
        },
    }

    json_path = RESEARCH_DIR / "uci_multicohort_results.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_research_report(payload)
    print(f"\n[5/5] Saved research results to {json_path} and {DOCS_DIR / 'research_real_cohort_results.md'}")
    return payload


def _write_research_report(p: Dict[str, Any]) -> None:
    ds = p["dataset_summary"]
    cv = p["cv_summary"]
    cc = p["calibration_comparison"]
    cf = p["conformal_prediction_alpha_0_10"]
    uc = p["uncertainty_comparison"]
    ts = p["threshold_stability"]["adaptive"]
    ext = p["external_validation_ch_to_sv"]
    fair = p["subgroup_fairness_oof_n920"]

    md = f"""# Real Multi-Cohort Evaluation (Path A + Path B Upgrades)

> **Data Integrity:** `data_mode = {p['data_mode']}` — **100% real patient records** across 4 hospitals (**N = {ds['n_patients']}**, prevalence `{ds['prevalence']*100:.1f}%`). **Zero synthetic blood/ECG labels** are generated. Existing production artifacts (`models/artifacts/fusion_model.pt`) and the live backend API remain untouched.

## 1. Real 4-Cohort Dataset Summary
| Cohort | Patients | Avg Missingness (%) |
| :--- | :---: | :---: |
"""
    for coh, cnt in sorted(ds["cohort_counts"].items()):
        md += f"| **{coh}** | {cnt} | {ds['avg_missing_pct_by_cohort'][coh]:.1f}% |\n"

    md += f"""
To evaluate all 4 fusion architectures honestly under **natural hospital missingness** (without fabricating blood/ECG), real features are split into two non-overlapping clinical views:
- **View A (Intake/History — always available):** `age`, `sex`, `cp`, `trestbps`, `fbs`, `exang`
- **View B (Diagnostic/Lab Workup — genuinely missing across hospitals):** `chol`, `thalach`, `oldpeak`, `restecg`, `slope`, `ca`, `thal` (`a_B = 1` recorded in **{p['natural_workup_view_b_available']}/{ds['n_patients']}** patients = `{p['natural_workup_view_b_pct']:.1f}%`)

## 2. Multi-Seed × 5-Fold Stratified CV ({p['cv_config']['total_runs_per_model']} runs/model)
| Model / Fusion Mechanism | AUROC | AUPRC | Sensitivity | Specificity | F1 | Brier | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    label_map = {
        "adaptive": "ADME V2 — Adaptive Attention",
        "quality_gated": "ADME V2 — Quality-Gated / Entropy",
        "uniform": "ADME V2 — Uniform Average",
        "concat": "ADME V2 — Zero-Fill Concat",
        "xgboost_baseline": "XGBoost Baseline (full tabular)",
        "logreg_baseline": "Logistic Regression (full tabular)",
    }
    for k in ["adaptive", "quality_gated", "uniform", "concat", "xgboost_baseline", "logreg_baseline"]:
        r = cv[k]
        md += (
            f"| **{label_map[k]}** | "
            f"{r['auroc']['mean']:.4f} ± {r['auroc']['std']:.4f} | "
            f"{r['auprc']['mean']:.4f} ± {r['auprc']['std']:.4f} | "
            f"{r['sensitivity']['mean']:.4f} ± {r['sensitivity']['std']:.4f} | "
            f"{r['specificity']['mean']:.4f} ± {r['specificity']['std']:.4f} | "
            f"{r['f1']['mean']:.4f} ± {r['f1']['std']:.4f} | "
            f"{r['brier']['mean']:.4f} ± {r['brier']['std']:.4f} | "
            f"{r['ece']['mean']:.4f} ± {r['ece']['std']:.4f} |\n"
        )

    md += f"""
## 3. Calibration, Threshold Stability & Conformal Uncertainty
### Nested Calibration Comparison (ADME V2 Adaptive)
| Method | AUROC | Brier | ECE | F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Temperature Scaling** | {cc['temperature']['auroc']['mean']:.4f} ± {cc['temperature']['auroc']['std']:.4f} | {cc['temperature']['brier']['mean']:.4f} ± {cc['temperature']['brier']['std']:.4f} | {cc['temperature']['ece']['mean']:.4f} ± {cc['temperature']['ece']['std']:.4f} | {cc['temperature']['f1']['mean']:.4f} ± {cc['temperature']['f1']['std']:.4f} |
| **Isotonic Regression** | {cc['isotonic']['auroc']['mean']:.4f} ± {cc['isotonic']['auroc']['std']:.4f} | {cc['isotonic']['brier']['mean']:.4f} ± {cc['isotonic']['brier']['std']:.4f} | {cc['isotonic']['ece']['mean']:.4f} ± {cc['isotonic']['ece']['std']:.4f} | {cc['isotonic']['f1']['mean']:.4f} ± {cc['isotonic']['f1']['std']:.4f} |
| **Platt Scaling** | {cc['platt']['auroc']['mean']:.4f} ± {cc['platt']['auroc']['std']:.4f} | {cc['platt']['brier']['mean']:.4f} ± {cc['platt']['brier']['std']:.4f} | {cc['platt']['ece']['mean']:.4f} ± {cc['platt']['ece']['std']:.4f} | {cc['platt']['f1']['mean']:.4f} ± {cc['platt']['f1']['std']:.4f} |

- **Threshold Stability (ADME V2 Adaptive):** Bootstrap-shrunk Youden std = `{ts['stable_thr_std']:.4f}` (range `{ts['stable_thr_range']}`) vs. naive Youden std = `{ts['naive_thr_std']:.4f}` (range `{ts['naive_thr_range']}`).
- **Split Conformal Prediction (`α = 0.10`, target coverage ≥ 90%):**
  - Empirical coverage: `{cf['empirical_coverage']['mean']:.4f} ± {cf['empirical_coverage']['std']:.4f}`
  - Uncertain set rate (`{{0,1}}` → clinician review): `{cf['uncertain_rate']['mean']*100:.1f}%`
  - Singleton accuracy (confident `Low`/`High` calls): `{cf['singleton_accuracy']['mean']:.4f} ± {cf['singleton_accuracy']['std']:.4f}`
  - Mean set size: `{cf['mean_set_size']['mean']:.4f}`
- **Epistemic Certainty vs. Legacy Heuristic Entropy (`r` with prediction correctness):**
  - 5-head Deep Ensemble + MC-Dropout (`-std`): `{uc['mc_ensemble_certainty_correctness_corr_mean']:+.4f} ± {uc['mc_ensemble_certainty_correctness_corr_std']:.4f}`
  - Legacy heuristic `0.50 + 0.48(1 - H(p))`: `{uc['legacy_entropy_conf_correctness_corr_mean']:+.4f} ± {uc['legacy_entropy_conf_correctness_corr_std']:.4f}`

## 4. Cross-Hospital External Validation
### Cleveland + Hungarian (n={ext['n_train']+ext['n_val']}) → Switzerland + VA Long Beach (n={ext['n_test']})
| Model | AUROC | AUPRC | Sensitivity | Specificity | F1 | Brier | ECE | Thresh |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ADME V2 Adaptive** | {ext['adme_v2_adaptive']['auroc']:.4f} | {ext['adme_v2_adaptive']['auprc']:.4f} | {ext['adme_v2_adaptive']['sensitivity']:.4f} | {ext['adme_v2_adaptive']['specificity']:.4f} | {ext['adme_v2_adaptive']['f1']:.4f} | {ext['adme_v2_adaptive']['brier']:.4f} | {ext['adme_v2_adaptive']['ece']:.4f} | {ext['adme_v2_adaptive']['threshold']:.3f} |
| **XGBoost Baseline** | {ext['xgboost_baseline']['auroc']:.4f} | {ext['xgboost_baseline']['auprc']:.4f} | {ext['xgboost_baseline']['sensitivity']:.4f} | {ext['xgboost_baseline']['specificity']:.4f} | {ext['xgboost_baseline']['f1']:.4f} | {ext['xgboost_baseline']['brier']:.4f} | {ext['xgboost_baseline']['ece']:.4f} | {ext['xgboost_baseline']['threshold']:.3f} |

### Leave-One-Hospital-Out (LOHO) — ADME V2 Adaptive
| Held-Out Hospital | n | Prevalence | View B Avail (%) | AUROC | Sens | Spec | F1 | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for coh, r in p["leave_one_hospital_out"].items():
        md += (
            f"| **{coh}** | {r['n_test']} | {r['prevalence']*100:.1f}% | {r['workup_view_b_avail_pct']:.1f}% | "
            f"{r['auroc']:.4f} | {r['sensitivity']:.4f} | {r['specificity']:.4f} | {r['f1']:.4f} | {r['ece']:.4f} |\n"
        )

    md += f"""
## 5. Subgroup Fairness Audit (Out-of-Fold, N=920, Threshold = `{fair['threshold']:.3f}`)
| Subgroup | n | Prevalence | AUROC | Sensitivity | Specificity | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for grp_name, grp in [("Sex: Female", fair["by_sex"]["Female"]), ("Sex: Male", fair["by_sex"]["Male"])]:
        md += (
            f"| **{grp_name}** | {grp['n']} | {grp['prevalence']*100:.1f}% | {grp['auroc']} | "
            f"{grp['sensitivity']} | {grp['specificity']} | {grp['ece']} |\n"
        )
    for bracket in ["<50", "50-64", ">=65"]:
        grp = fair["by_age"][bracket]
        md += (
            f"| **Age: {bracket}** | {grp['n']} | {grp['prevalence']*100:.1f}% | {grp['auroc']} | "
            f"{grp['sensitivity']} | {grp['specificity']} | {grp['ece']} |\n"
        )

    g = fair["gaps"]
    md += f"\n- **Sex Gaps:** AUROC `{g['sex_auroc_gap']}` | Sens `{g['sex_sensitivity_gap']}` | Spec `{g['sex_specificity_gap']}` | ECE `{g['sex_ece_gap']}`\n"
    md += f"- **Age Gaps:** AUROC `{g['age_auroc_gap']}` | Sens `{g['age_sensitivity_gap']}` | Spec `{g['age_specificity_gap']}` | ECE `{g['age_ece_gap']}`\n"

    ig_a = p["integrated_gradients_adme_v2"]["view_a_intake"]
    ig_b = p["integrated_gradients_adme_v2"]["view_b_workup"]
    md += f"""
## 6. Direct Neural Explainability — Integrated Gradients on ADME V2
*Pure-PyTorch Integrated Gradients (`n_steps = 32`) run directly on ADME's own neural encoders.*

- **View A (`PatientEncoder`)** — mean completeness delta/sample: `{ig_a['mean_completeness_delta_per_sample']:.5f}`
  - Top drivers: {", ".join(f"`{x['raw_feature']}` ({x['mean_abs_ig']:.3f})" for x in ig_a['top_features'][:5])}
- **View B (`BloodEncoder` / Workup)** — mean completeness delta/sample: `{ig_b['mean_completeness_delta_per_sample']:.5f}`
  - Top drivers: {", ".join(f"`{x['raw_feature']}` ({x['mean_abs_ig']:.3f})" for x in ig_b['top_features'][:5])}

## 7. Next Step for True 3-Modality Clinical Validation
Use the ready-to-run loaders in `ml/pipelines/real_cohort_loader.py`:
- **Open-access 2-modality (no credentialing):** Download PTB-XL (`1.0.3`) and call `load_ptbxl_cohort(ptbxl_dir)` → real patient metadata + real 12-lead ECG `(N, 12, 1000)` fed directly into `ECGEncoderV2`.
- **Full 3-modality (PhysioNet credentialed):** Place MIMIC-IV `hosp/` + MIMIC-IV-ECG files locally and call `load_mimic_iv_cohort(hosp_dir, ecg_dir)` → real patient-matched demographics, real blood labs, and real 12-lead ECGs with natural missingness masks `[a_P, a_B, a_E]`.
"""
    (DOCS_DIR / "research_real_cohort_results.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    run_all_research_experiments()
