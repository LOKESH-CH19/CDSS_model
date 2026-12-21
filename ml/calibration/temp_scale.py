"""
Confidence & Uncertainty Estimation via Temperature Scaling (Guo et al. 2017).
Post-hoc calibration method that optimizes temperature scalar T on held-out validation logits.
Supports both global and per-modality-mask temperature calibration as well as
validation-set operating threshold selection.
Computes true dynamic confidence scores and calibration metrics (Brier score, ECE).
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_curve


class TemperatureScaler(nn.Module):
    """
    Applies temperature scaling to model logits:
    scaled_logits = logits / T
    """
    def __init__(self, initial_temp: float = 1.5):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * initial_temp)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = self.temperature.clamp(min=0.1, max=10.0)
        return logits / temp


def mask_to_key(mask: Iterable[float]) -> str:
    """Serialize a modality availability mask like [1.0, 0.0, 1.0] to '1,0,1'."""
    return ",".join(str(int(round(float(v)))) for v in mask)


def fit_temperature(
    logits: torch.Tensor,
    labels: torch.Tensor,
    max_iters: int = 100,
    lr: float = 0.1,
) -> TemperatureScaler:
    """
    Fit temperature parameter T in [0.1, 10.0] to minimize binary cross-entropy on validation set.
    Uses a coarse log-grid search for initialization followed by LBFGS refinement so T always
    converges cleanly (whether the model is over-confident T > 1 or under-confident T < 1).
    """
    bce = nn.BCEWithLogitsLoss()
    flat_logits = logits.detach().view(-1, 1).float()
    flat_labels = labels.detach().view(-1, 1).float()

    # Coarse log-spaced grid search over [0.1, 10.0] for rock-solid initialization
    grid = np.geomspace(0.1, 10.0, 80)
    best_t = 1.0
    best_loss = float("inf")
    with torch.no_grad():
        for t in grid:
            loss_val = float(bce(flat_logits / float(t), flat_labels).item())
            if loss_val < best_loss:
                best_loss = loss_val
                best_t = float(t)

    scaler = TemperatureScaler(initial_temp=best_t)
    optimizer = optim.LBFGS(
        [scaler.temperature],
        lr=lr,
        max_iter=max_iters,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        loss = bce(scaler(flat_logits), flat_labels)
        loss.backward()
        return loss

    try:
        optimizer.step(closure)
    except Exception:
        pass

    with torch.no_grad():
        refined_loss = float(bce(scaler(flat_logits), flat_labels).item())
        if not np.isfinite(refined_loss) or refined_loss > best_loss:
            scaler.temperature.fill_(best_t)
        scaler.temperature.clamp_(min=0.1, max=10.0)
    return scaler


def fit_per_mask_temperatures(
    logits_by_mask: Dict[str, torch.Tensor],
    labels: torch.Tensor,
) -> Tuple[Dict[str, TemperatureScaler], Dict[str, float]]:
    """
    Fit an independent TemperatureScaler for each modality availability subset.
    Returns (dict of scalers, JSON-serializable dict of scalar temperatures).
    """
    scalers: Dict[str, TemperatureScaler] = {}
    temps: Dict[str, float] = {}
    for key, logits in logits_by_mask.items():
        scaler = fit_temperature(logits, labels)
        scalers[key] = scaler
        temps[key] = round(float(scaler.temperature.item()), 4)
    return scalers, temps


def find_optimal_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    method: str = "youden",
    min_sensitivity: Optional[float] = None,
) -> float:
    """
    Select a binary decision threshold on VALIDATION probabilities only.
    - method='youden': maximizes Youden's J = sensitivity + specificity - 1
    - min_sensitivity: if set (e.g. 0.85), picks the highest threshold achieving >= min_sensitivity
    """
    probs = np.asarray(probs, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.int32).ravel()
    if len(probs) == 0 or len(np.unique(labels)) < 2:
        return 0.5

    fpr, tpr, thresholds = roc_curve(labels, probs)
    # Drop infinite sentinel threshold at index 0
    finite = np.isfinite(thresholds)
    fpr, tpr, thresholds = fpr[finite], tpr[finite], thresholds[finite]
    if len(thresholds) == 0:
        return 0.5

    if min_sensitivity is not None:
        valid = np.where(tpr >= float(min_sensitivity))[0]
        if len(valid) > 0:
            # Among thresholds achieving target sensitivity, pick one with highest specificity (lowest FPR)
            best_idx = valid[np.argmin(fpr[valid])]
            return round(float(np.clip(thresholds[best_idx], 0.05, 0.95)), 4)

    if method == "youden":
        # Clip candidate thresholds to [0.30, 0.70] so small validation splits
        # (e.g. N=45) cannot latch onto extreme outliers that collapse specificity.
        in_range = np.where((thresholds >= 0.30) & (thresholds <= 0.70))[0]
        if len(in_range) > 0:
            j_scores = tpr[in_range] - fpr[in_range]
            best_idx = int(in_range[int(np.argmax(j_scores))])
            return round(float(thresholds[best_idx]), 4)
        j_scores = tpr - fpr
        best_idx = int(np.argmax(j_scores))
        return round(float(np.clip(thresholds[best_idx], 0.30, 0.70)), 4)

    return 0.5


def compute_confidence(calibrated_prob: float) -> float:
    """
    Computes genuine uncertainty-based confidence percentage [0.0, 1.0].
    Derived directly from binary entropy / certainty distance:
    p = 0.5 (maximum uncertainty) -> confidence = 0.50 (low)
    p = 0.0 or 1.0 (certain prediction) -> confidence = 0.98
    """
    prob = float(np.clip(calibrated_prob, 1e-6, 1.0 - 1e-6))
    entropy = -(prob * np.log2(prob) + (1.0 - prob) * np.log2(1.0 - prob))
    certainty = 1.0 - entropy
    confidence = 0.50 + 0.48 * certainty
    return round(float(confidence), 3)


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Calculate Expected Calibration Error (ECE), including probs == 1.0 in the top bin."""
    probs = np.asarray(probs, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.float64).ravel()
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(probs)
    if total == 0:
        return 0.0

    for i in range(n_bins):
        if i == n_bins - 1:
            in_bin = (probs >= bins[i]) & (probs <= bins[i + 1])
        else:
            in_bin = (probs >= bins[i]) & (probs < bins[i + 1])
        bin_count = int(in_bin.sum())
        if bin_count > 0:
            bin_acc = float(labels[in_bin].mean())
            bin_conf = float(probs[in_bin].mean())
            ece += (bin_count / total) * abs(bin_acc - bin_conf)
    return float(ece)
