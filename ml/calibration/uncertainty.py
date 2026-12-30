"""
Calibrated Uncertainty, Split Conformal Prediction, Nested Calibration,
Stable Threshold Selection, and Subgroup Fairness Evaluation (Path B #5 & #6).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)

from ml.calibration.temp_scale import expected_calibration_error, fit_temperature


class NestedCalibrator:
    """
    Post-hoc probability calibrator fitted strictly on validation logits/probs.
    Supports:
      - 'temperature': scalar temperature scaling (Guo et al. 2017)
      - 'isotonic': non-parametric isotonic regression (clipped to [1e-4, 1-1e-4])
      - 'platt': logistic/Platt scaling on raw logits
    """
    def __init__(self, method: str = "temperature"):
        method = method.lower()
        if method not in ("temperature", "isotonic", "platt"):
            raise ValueError(f"Unsupported calibration method: {method}")
        self.method = method
        self.temperature: float = 1.0
        self._iso: Optional[IsotonicRegression] = None
        self._platt: Optional[LogisticRegression] = None

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> "NestedCalibrator":
        z = np.asarray(logits, dtype=np.float64).ravel()
        y = np.asarray(labels, dtype=np.int32).ravel()
        if len(np.unique(y)) < 2 or len(z) < 5:
            return self

        if self.method == "temperature":
            ts = fit_temperature(
                torch.tensor(z, dtype=torch.float32).view(-1, 1),
                torch.tensor(y, dtype=torch.float32).view(-1, 1),
            )
            self.temperature = float(ts.temperature.clamp(0.1, 10.0).item())
        elif self.method == "isotonic":
            raw_probs = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
            self._iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
            self._iso.fit(raw_probs, y)
        elif self.method == "platt":
            self._platt = LogisticRegression(C=1.0, max_iter=500)
            self._platt.fit(z.reshape(-1, 1), y)
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        z = np.asarray(logits, dtype=np.float64).ravel()
        if self.method == "temperature":
            return 1.0 / (1.0 + np.exp(-np.clip(z / self.temperature, -20.0, 20.0)))
        if self.method == "isotonic" and self._iso is not None:
            raw_probs = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
            return np.clip(self._iso.predict(raw_probs), 1e-4, 1.0 - 1e-4)
        if self.method == "platt" and self._platt is not None:
            return np.clip(self._platt.predict_proba(z.reshape(-1, 1))[:, 1], 1e-4, 1.0 - 1e-4)
        return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def find_stable_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bootstrap: int = 200,
    low_bound: float = 0.30,
    high_bound: float = 0.70,
    prior: float = 0.50,
    shrinkage: float = 0.15,
    seed: int = 42,
) -> float:
    """
    Bootstrap-stabilized Youden's J threshold with mild shrinkage toward `prior` (0.50).
    Eliminates single-split outlier cutoffs (e.g., Blood-only jumping to 0.6644 on small val sets).
    """
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.int32).ravel()
    if len(p) < 10 or len(np.unique(y)) < 2:
        return round(float(prior), 4)

    rng = np.random.RandomState(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return round(float(prior), 4)

    boot_thresholds: List[float] = []
    for _ in range(n_bootstrap):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        fpr, tpr, thr = roc_curve(y[idx], p[idx])
        finite = np.isfinite(thr)
        fpr, tpr, thr = fpr[finite], tpr[finite], thr[finite]
        in_rng = np.where((thr >= low_bound) & (thr <= high_bound))[0]
        if len(in_rng) > 0:
            j = tpr[in_rng] - fpr[in_rng]
            boot_thresholds.append(float(thr[in_rng[int(np.argmax(j))]]))
        elif len(thr) > 0:
            j = tpr - fpr
            boot_thresholds.append(float(np.clip(thr[int(np.argmax(j))], low_bound, high_bound)))

    if not boot_thresholds:
        return round(float(prior), 4)

    med_thr = float(np.median(boot_thresholds))
    shrunk = (1.0 - shrinkage) * med_thr + shrinkage * prior
    return round(float(np.clip(shrunk, low_bound, high_bound)), 4)


@dataclass
class ConformalResult:
    """Summary of split conformal evaluation on a test split."""
    alpha: float
    q_hat: float
    empirical_coverage: float
    uncertain_rate: float
    singleton_accuracy: float
    mean_set_size: float


class SplitConformalClassifier:
    """
    Distribution-free Split Conformal Prediction for binary risk classification.
    Calibrated on a held-out calibration split using nonconformity score:
      s_i = 1 - p(y_i | x_i)
    Produces prediction sets mapped cleanly to clinical triage buckets:
      - {0}    -> "Low"
      - {1}    -> "High"
      - {0, 1} -> "Uncertain"  (triggers clinician review / additional testing!)
      - {}     -> "Uncertain"  (rare extreme score fallback)
    """
    def __init__(self, alpha: float = 0.10):
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be strictly between 0 and 1.")
        self.alpha = float(alpha)
        self.q_hat: float = 0.5

    def fit(self, cal_probs: np.ndarray, cal_labels: np.ndarray) -> "SplitConformalClassifier":
        p = np.clip(np.asarray(cal_probs, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
        y = np.asarray(cal_labels, dtype=np.int32).ravel()
        n = len(y)
        if n == 0:
            self.q_hat = 0.5
            return self
        # Probability assigned to the true class
        true_class_prob = np.where(y == 1, p, 1.0 - p)
        scores = 1.0 - true_class_prob
        # Finite-sample conformal quantile: ceil((n + 1)(1 - alpha)) / n
        q_level = min(1.0, float(np.ceil((n + 1) * (1.0 - self.alpha))) / n)
        self.q_hat = float(np.quantile(scores, q_level, method="higher"))
        return self

    def predict_sets(self, probs: np.ndarray) -> Tuple[List[List[int]], List[str]]:
        p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
        sets: List[List[int]] = []
        labels_out: List[str] = []
        thresh = 1.0 - self.q_hat
        for pi in p:
            s: List[int] = []
            if (1.0 - pi) >= thresh:
                s.append(0)
            if pi >= thresh:
                s.append(1)
            sets.append(s)
            if s == [0]:
                labels_out.append("Low")
            elif s == [1]:
                labels_out.append("High")
            else:
                labels_out.append("Uncertain")
        return sets, labels_out

    def evaluate(self, test_probs: np.ndarray, test_labels: np.ndarray) -> ConformalResult:
        y = np.asarray(test_labels, dtype=np.int32).ravel()
        sets, _ = self.predict_sets(test_probs)
        covered = [int(y[i] in sets[i]) for i in range(len(y))]
        sizes = [len(s) for s in sets]
        singletons = [i for i, s in enumerate(sets) if len(s) == 1]
        if singletons:
            sing_acc = float(np.mean([int(y[i] == sets[i][0]) for i in singletons]))
        else:
            sing_acc = 0.0
        uncertain_rate = float(np.mean([int(len(s) != 1) for s in sets]))
        return ConformalResult(
            alpha=round(self.alpha, 4),
            q_hat=round(self.q_hat, 4),
            empirical_coverage=round(float(np.mean(covered)), 4) if len(y) else 0.0,
            uncertain_rate=round(uncertain_rate, 4),
            singleton_accuracy=round(sing_acc, 4),
            mean_set_size=round(float(np.mean(sizes)), 4) if len(y) else 0.0,
        )


def _compute_group_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> Dict[str, Any]:
    n = len(y_true)
    if n == 0:
        return {"n": 0}
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    has_both = len(np.unique(y_true)) == 2
    return {
        "n": int(n),
        "n_pos": int((y_true == 1).sum()),
        "prevalence": round(float(y_true.mean()), 4),
        "pos_pred_rate": round(float(preds.mean()), 4),
        "auroc": round(float(roc_auc_score(y_true, probs)), 4) if has_both else None,
        "auprc": round(float(average_precision_score(y_true, probs)), 4) if has_both else None,
        "sensitivity": round(float(tp / max(tp + fn, 1)), 4) if (tp + fn) > 0 else None,
        "specificity": round(float(tn / max(tn + fp, 1)), 4) if (tn + fp) > 0 else None,
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "ece": round(float(expected_calibration_error(probs, y_true)), 4),
    }


def evaluate_subgroups(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    sex: np.ndarray,
    age: np.ndarray,
    cohort: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Stratified fairness audit across:
      - Sex: Female (0) vs Male (1)
      - Age brackets: <50, 50-64, >=65
      - Optional Hospital Cohort (e.g., cleveland, hungarian, switzerland, va)
    Also reports max-minus-min AUROC, sensitivity, specificity, and ECE gaps.
    """
    y = np.asarray(y_true, dtype=np.int32).ravel()
    p = np.asarray(probs, dtype=np.float64).ravel()
    sex_num = np.asarray(sex, dtype=np.float64).ravel()
    age_num = np.asarray(age, dtype=np.float64).ravel()

    by_sex = {
        "Female": _compute_group_metrics(y[sex_num == 0], p[sex_num == 0], threshold),
        "Male": _compute_group_metrics(y[sex_num == 1], p[sex_num == 1], threshold),
    }

    by_age = {
        "<50": _compute_group_metrics(y[age_num < 50], p[age_num < 50], threshold),
        "50-64": _compute_group_metrics(y[(age_num >= 50) & (age_num < 65)], p[(age_num >= 50) & (age_num < 65)], threshold),
        ">=65": _compute_group_metrics(y[age_num >= 65], p[age_num >= 65], threshold),
    }

    def _gap(group_dict: Dict[str, Dict[str, Any]], metric: str) -> Optional[float]:
        vals = [g[metric] for g in group_dict.values() if g.get("n", 0) > 0 and g.get(metric) is not None]
        if len(vals) < 2:
            return None
        return round(float(max(vals) - min(vals)), 4)

    result: Dict[str, Any] = {
        "threshold": round(float(threshold), 4),
        "by_sex": by_sex,
        "by_age": by_age,
        "gaps": {
            "sex_auroc_gap": _gap(by_sex, "auroc"),
            "sex_sensitivity_gap": _gap(by_sex, "sensitivity"),
            "sex_specificity_gap": _gap(by_sex, "specificity"),
            "sex_ece_gap": _gap(by_sex, "ece"),
            "age_auroc_gap": _gap(by_age, "auroc"),
            "age_sensitivity_gap": _gap(by_age, "sensitivity"),
            "age_specificity_gap": _gap(by_age, "specificity"),
            "age_ece_gap": _gap(by_age, "ece"),
        },
    }

    if cohort is not None:
        coh = np.asarray(cohort).astype(str)
        by_cohort = {
            c: _compute_group_metrics(y[coh == c], p[coh == c], threshold)
            for c in sorted(np.unique(coh))
        }
        result["by_cohort"] = by_cohort
        result["gaps"]["cohort_auroc_gap"] = _gap(by_cohort, "auroc")
        result["gaps"]["cohort_ece_gap"] = _gap(by_cohort, "ece")

    return result
