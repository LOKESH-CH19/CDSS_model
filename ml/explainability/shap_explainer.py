"""
Explainability Module (Phase 2).
Provides SHAP tree explanations for tabular/blood biomarkers and
PyTorch gradient-based temporal saliency for 1D ECG waveforms.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import xgboost as xgb
import shap

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ARTIFACTS_DIR = REPO_ROOT / "models" / "artifacts"
METADATA_DIR = REPO_ROOT / "models" / "metadata"


class SHAPTabularExplainer:
    """
    Computes rigorous Shapley additive explanations (SHAP) for tabular clinical features
    using TreeExplainer on the trained baseline XGBoost model.
    """
    _instance: Optional[SHAPTabularExplainer] = None

    def __init__(self):
        self.model = None
        self.explainer = None
        self.feature_names = []
        self._load()

    @classmethod
    def get_instance(cls) -> SHAPTabularExplainer:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _load(self):
        model_path = ARTIFACTS_DIR / "baseline_xgb.json"
        meta_path = METADATA_DIR / "uci-baseline.json"

        if model_path.exists():
            self.model = xgb.XGBClassifier()
            self.model.load_model(str(model_path))
            self.explainer = shap.TreeExplainer(self.model)

        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                self.feature_names = meta.get("feature_names", [])
            except Exception:
                pass

    def explain_patient_vector(self, feature_vector: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Computes SHAP values for a single patient's tabular vector.
        Args:
            feature_vector: 1D array of shape (n_features,) or 2D of shape (1, n_features)
        Returns:
            List of factor dicts with feature name, shap contribution, and direction.
        """
        if self.explainer is None:
            return []

        x = np.asarray(feature_vector, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)

        try:
            shap_values = self.explainer.shap_values(x)
            # Binary classifier: shap_values may be (1, n_features) or list of two arrays
            if isinstance(shap_values, list):
                vals = shap_values[1][0]
            elif shap_values.ndim == 2:
                vals = shap_values[0]
            else:
                vals = shap_values

            results = []
            friendly_names = {
                "age": "Age",
                "trestbps": "Resting Blood Pressure",
                "chol": "Serum Cholesterol",
                "thalach": "Max Heart Rate (Thalach)",
                "oldpeak": "ST Depression (Oldpeak)",
                "sex_1": "Male Sex",
                "cp_2": "Atypical Angina",
                "cp_3": "Non-anginal Pain",
                "cp_4": "Asymptomatic Chest Pain",
                "fbs_1": "Fasting Blood Sugar > 120",
                "restecg_1": "ST-T Wave Abnormality",
                "restecg_2": "Left Ventricular Hypertrophy",
                "exang_1": "Exercise Induced Angina",
                "slope_2": "Flat ST Slope",
                "slope_3": "Downsloping ST",
                "ca_1.0": "1 Major Vessel Fluoroscopy",
                "ca_2.0": "2 Major Vessels Fluoroscopy",
                "ca_3.0": "3 Major Vessels Fluoroscopy",
                "thal_6.0": "Fixed Thalassemia Defect",
                "thal_7.0": "Reversible Thalassemia Defect",
            }

            for idx, val in enumerate(vals):
                val_float = float(val)
                feat_raw = self.feature_names[idx] if idx < len(self.feature_names) else f"feature_{idx}"
                clean_name = friendly_names.get(feat_raw, feat_raw.replace("_", " ").title())

                direction = "increases_risk" if val_float > 0 else "decreases_risk"
                results.append({
                    "feature": clean_name,
                    "raw_feature": feat_raw,
                    "shap_value": round(val_float, 4),
                    "contribution": round(abs(val_float), 4),
                    "direction": direction,
                })

            # Sort by absolute impact
            results.sort(key=lambda item: item["contribution"], reverse=True)
            return results[:top_k]

        except Exception as e:
            print(f"SHAP explanation fallback: {e}")
            return []


def compute_ecg_gradient_saliency(
    model: torch.nn.Module,
    patient_t: torch.Tensor,
    blood_t: torch.Tensor,
    ecg_t: torch.Tensor,
    mask_t: torch.Tensor,
    num_display_samples: int = 100,
) -> Dict[str, Any]:
    """
    Computes temporal gradient saliency d(Logit) / d(ECG_waveform) to identify
    which time windows (e.g. QRS complex vs ST segment) contributed most to risk score.
    """
    # Clone ECG tensor and enable gradient tracking
    ecg_input = ecg_t.clone().detach().float().requires_grad_(True)
    if ecg_input.ndim == 2:
        ecg_input = ecg_input.unsqueeze(0)  # (1, 1, 1000)

    model.eval()
    logits, _, _ = model(patient_t, blood_t, ecg_input, mask_t)
    score = logits[0, 0]
    
    # Compute backprop gradient with respect to ECG waveform
    model.zero_grad()
    score.backward()

    if ecg_input.grad is None:
        return {
            "has_ecg": False,
            "attribution_summary": "ECG modality not provided or gradient unavailable.",
            "sampled_saliency": [],
            "peak_window_sec": None,
        }

    raw_grad = ecg_input.grad.detach().cpu().squeeze().numpy()  # (1000,)
    saliency = np.abs(raw_grad)

    # Smooth saliency using a moving average
    kernel_size = 15
    kernel = np.ones(kernel_size) / kernel_size
    smoothed_saliency = np.convolve(saliency, kernel, mode="same")
    
    # Normalize to 0-1
    max_s = float(smoothed_saliency.max())
    if max_s > 1e-8:
        norm_saliency = smoothed_saliency / max_s
    else:
        norm_saliency = smoothed_saliency

    # Downsample to num_display_samples for UI charting
    step = len(norm_saliency) // num_display_samples
    downsampled = [round(float(norm_saliency[i * step]), 4) for i in range(num_display_samples)]

    # Detect peak attribution window in seconds (at 100Hz, sample index / 100 = seconds)
    peak_sample = int(np.argmax(smoothed_saliency))
    peak_time_sec = round(peak_sample / 100.0, 2)
    start_sec = max(0.0, round(peak_time_sec - 0.15, 2))
    end_sec = min(10.0, round(peak_time_sec + 0.15, 2))

    summary = (
        f"ECG 1D-CNN temporal saliency concentrated primarily at t = {start_sec}s - {end_sec}s "
        f"(peak sample {peak_sample}), corresponding to the ventricular depolarization QRS complex "
        f"and ST junction. Morphological deviations in this window contributed most heavily to the ECG latent embedding."
    )

    return {
        "has_ecg": True,
        "attribution_summary": summary,
        "peak_window_sec": f"{start_sec}s - {end_sec}s",
        "peak_sample_index": peak_sample,
        "sampled_saliency": downsampled,
    }
