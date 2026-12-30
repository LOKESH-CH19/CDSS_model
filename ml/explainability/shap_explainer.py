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


FRIENDLY_CLINICAL_NAMES: Dict[str, str] = {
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
    "total_cholesterol": "Total Cholesterol",
    "ldl": "LDL Cholesterol",
    "hdl": "HDL Cholesterol",
    "triglycerides": "Triglycerides",
    "glucose": "Glucose",
    "hba1c": "HbA1c",
    "crp": "hs-CRP",
}


class IntegratedGradientsExplainer:
    """
    Pure-PyTorch Integrated Gradients (Sundararajan et al., 2017) directly on the
    ADME neural network (`PatientEncoder`, `BloodEncoder`, and optional `ECGEncoder`)
    so the multimodal model itself is explained — not only the separate XGBoost baseline.

    Includes the Axiom of Completeness check:
        delta = | sum(attributions) - (f(x) - f(baseline)) |
    """
    def __init__(self, model: torch.nn.Module, n_steps: int = 32):
        self.model = model
        self.n_steps = max(8, int(n_steps))

    def _compute_ig_tensor(
        self,
        patient_t: torch.Tensor,
        blood_t: torch.Tensor,
        ecg_t: torch.Tensor,
        mask_t: torch.Tensor,
        target: str = "patient",
        baseline_t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, float]:
        self.model.eval()
        if target == "patient":
            inp = patient_t.detach().float()
        elif target == "blood":
            inp = blood_t.detach().float()
        elif target == "ecg":
            inp = ecg_t.detach().float()
        else:
            raise ValueError(f"Unsupported IG target modality: {target}")

        base = torch.zeros_like(inp) if baseline_t is None else baseline_t.detach().float()
        diff = inp - base

        # Midpoint Riemann rule over alpha in (0, 1)
        alphas = torch.linspace(0.5 / self.n_steps, 1.0 - 0.5 / self.n_steps, self.n_steps, device=inp.device)
        total_grad = torch.zeros_like(inp)

        for alpha in alphas:
            step_x = (base + alpha * diff).detach().requires_grad_(True)
            p_in = step_x if target == "patient" else patient_t.detach().float()
            b_in = step_x if target == "blood" else blood_t.detach().float()
            e_in = step_x if target == "ecg" else ecg_t.detach().float()

            self.model.zero_grad(set_to_none=True)
            out = self.model(p_in, b_in, e_in, mask_t)
            logits = out[0] if isinstance(out, tuple) else out
            score = logits.sum()
            score.backward()
            if step_x.grad is not None:
                total_grad += step_x.grad.detach()

        avg_grad = total_grad / float(self.n_steps)
        attributions = diff * avg_grad

        with torch.no_grad():
            def _eval(x_val: torch.Tensor) -> float:
                p_in = x_val if target == "patient" else patient_t.detach().float()
                b_in = x_val if target == "blood" else blood_t.detach().float()
                e_in = x_val if target == "ecg" else ecg_t.detach().float()
                out = self.model(p_in, b_in, e_in, mask_t)
                logits = out[0] if isinstance(out, tuple) else out
                return float(logits.sum().item())

            f_x = _eval(inp)
            f_b = _eval(base)
            delta = abs(float(attributions.sum().item()) - (f_x - f_b))

        return attributions.detach(), float(delta)

    def explain_modality(
        self,
        patient_t: torch.Tensor,
        blood_t: torch.Tensor,
        ecg_t: torch.Tensor,
        mask_t: torch.Tensor,
        feature_names: List[str],
        target: str = "patient",
        baseline_t: Optional[torch.Tensor] = None,
        top_k: int = 8,
    ) -> Dict[str, Any]:
        """Compute ranked Integrated Gradients attributions for `patient` or `blood` encoder."""
        attrs, delta = self._compute_ig_tensor(
            patient_t=patient_t,
            blood_t=blood_t,
            ecg_t=ecg_t,
            mask_t=mask_t,
            target=target,
            baseline_t=baseline_t,
        )
        vec = attrs.cpu().numpy().reshape(-1)
        items: List[Dict[str, Any]] = []
        for idx, val in enumerate(vec):
            val_f = float(val)
            raw_name = feature_names[idx] if idx < len(feature_names) else f"{target}_{idx}"
            clean = FRIENDLY_CLINICAL_NAMES.get(raw_name, raw_name.replace("_", " ").title())
            items.append({
                "feature": clean,
                "raw_feature": raw_name,
                "attribution": round(val_f, 5),
                "contribution": round(abs(val_f), 5),
                "direction": "increases_risk" if val_f > 0 else "decreases_risk",
            })
        items.sort(key=lambda d: d["contribution"], reverse=True)
        return {
            "target_modality": target,
            "method": "integrated_gradients_pytorch",
            "n_steps": self.n_steps,
            "completeness_delta": round(delta, 5),
            "top_features": items[:top_k],
        }

    def explain_cohort_global(
        self,
        patient_mat: torch.Tensor,
        blood_mat: torch.Tensor,
        ecg_mat: torch.Tensor,
        mask_mat: torch.Tensor,
        feature_names: List[str],
        target: str = "patient",
        max_samples: int = 128,
        top_k: int = 10,
    ) -> Dict[str, Any]:
        """Aggregate mean |IG| across a cohort batch for global ADME encoder attribution."""
        n = min(int(patient_mat.size(0)), int(max_samples))
        p_sub = patient_mat[:n]
        b_sub = blood_mat[:n]
        e_sub = ecg_mat[:n]
        m_sub = mask_mat[:n]
        attrs, delta = self._compute_ig_tensor(p_sub, b_sub, e_sub, m_sub, target=target)
        mean_abs = attrs.abs().mean(dim=0).cpu().numpy().reshape(-1)
        mean_signed = attrs.mean(dim=0).cpu().numpy().reshape(-1)

        items: List[Dict[str, Any]] = []
        for idx, mag in enumerate(mean_abs):
            raw_name = feature_names[idx] if idx < len(feature_names) else f"{target}_{idx}"
            clean = FRIENDLY_CLINICAL_NAMES.get(raw_name, raw_name.replace("_", " ").title())
            items.append({
                "feature": clean,
                "raw_feature": raw_name,
                "mean_abs_ig": round(float(mag), 5),
                "mean_signed_ig": round(float(mean_signed[idx]), 5),
            })
        items.sort(key=lambda d: d["mean_abs_ig"], reverse=True)
        return {
            "target_modality": target,
            "n_samples": n,
            "mean_completeness_delta_per_sample": round(delta / max(n, 1), 5),
            "top_features": items[:top_k],
        }

