"""
Interactive / CLI Single-Patient Inference for Adaptive Multimodal CDSS.
Allows supplying ANY subset of modalities:
  - Patient vitals (always supported; interactive prompts or CLI flags)
  - Optional Blood panel (manual flags, JSON, or PDF report)
  - Optional ECG waveform (CSV / TXT / NPY file)

Outputs calibrated risk probability, risk bucket, uncertainty-based confidence,
availability mask, learned modality attention weights, top risk factors, and
clinical recommendations.

Examples:
  # Patient only [1, 0, 0]
  python ml/predict.py --age 62 --sex M --bp 152 --chol 245 --thalach 138 --oldpeak 2.2 --cp 4 --exang 1 --ca 2 --thal 7

  # Patient + Blood (manual values) [1, 1, 0]
  python ml/predict.py --age 55 --sex F --bp 134 --chol 205 --ldl 125 --hdl 48 --tg 145 --glucose 98 --hba1c 5.5 --crp 1.2

  # Patient + Blood PDF + ECG CSV [1, 1, 1]
  python ml/predict.py --age 62 --sex M --bp 152 --chol 245 --blood-pdf datasets/synthetic/sample_blood_report_high_risk.pdf --ecg-file datasets/synthetic/sample_ecg_ischemic_lead1.csv

  # Fully interactive prompt mode
  python ml/predict.py --interactive
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib
import numpy as np
import torch

from ml.calibration.temp_scale import TemperatureScaler, compute_confidence, mask_to_key
from ml.explainability import SHAPTabularExplainer
from ml.models.risk_head import MultimodalCDSSModel
from ml.pipelines.blood_pipeline import build_blood_vector, parse_blood_report
from ml.pipelines.ecg_pipeline import TARGET_LENGTH, load_ecg_from_bytes
from ml.pipelines.patient_pipeline import clean_patient_dict
from ml.rules.recommend import bucket_risk, generate_recommendations

ARTIFACTS_DIR = REPO_ROOT / "models" / "artifacts"
METADATA_DIR = REPO_ROOT / "models" / "metadata"


def load_artifacts():
    meta_path = METADATA_DIR / "fusion_metrics.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    scaler_path = ARTIFACTS_DIR / "patient_scaler.joblib"
    patient_scaler = joblib.load(scaler_path) if scaler_path.exists() else None

    patient_dim = int(metadata.get("patient_dim", 20))
    model = MultimodalCDSSModel(patient_dim=patient_dim, blood_dim=7, embed_dim=32)
    weights_path = ARTIFACTS_DIR / "fusion_model.pt"
    if not weights_path.exists():
        raise FileNotFoundError(f"Trained model not found at {weights_path}. Run `python ml/train_fusion.py` first.")
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model.eval()

    temp_scaler = TemperatureScaler()
    temp_path = ARTIFACTS_DIR / "temperature_scaler.pt"
    if temp_path.exists():
        temp_scaler.load_state_dict(torch.load(temp_path, map_location="cpu", weights_only=True))
    temp_scaler.eval()

    return model, temp_scaler, patient_scaler, metadata


def predict_single_patient(
    patient_raw: Dict[str, Any],
    blood_dict: Optional[Dict[str, Any]] = None,
    ecg_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    model, temp_scaler, patient_scaler, metadata = load_artifacts()

    # 1. Patient modality
    pat_vec = clean_patient_dict(patient_raw, scaler=patient_scaler)
    pat_tensor = torch.tensor(pat_vec, dtype=torch.float32)
    p_avail = 1.0

    # 2. Blood modality (optional)
    blood_used: Dict[str, Any] = blood_dict or {}
    bld_vec, b_avail_bool = build_blood_vector(blood_used)
    b_avail = 1.0 if b_avail_bool else 0.0
    bld_tensor = torch.tensor(bld_vec, dtype=torch.float32)

    # 3. ECG modality (optional)
    ecg_meta: Optional[Dict[str, Any]] = None
    if ecg_path:
        ecg_file = Path(ecg_path)
        ecg_proc, ecg_meta = load_ecg_from_bytes(ecg_file.read_bytes(), ecg_file.name)
        e_avail = 1.0
    else:
        ecg_proc = np.zeros(TARGET_LENGTH, dtype=np.float32)
        e_avail = 0.0
    ecg_tensor = torch.tensor(ecg_proc, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

    # 4. Mask & forward pass with per-mask temperature calibration
    mask_list = [p_avail, b_avail, e_avail]
    mask = torch.tensor([mask_list], dtype=torch.float32)
    mask_key = mask_to_key(mask_list)
    per_mask_temps = metadata.get("per_mask_temperatures", {})

    with torch.no_grad():
        raw_logits, _, weights = model(pat_tensor, bld_tensor, ecg_tensor, mask)
        if mask_key in per_mask_temps:
            t_val = float(max(0.1, min(10.0, float(per_mask_temps[mask_key]))))
            cal_logits = raw_logits / t_val
        else:
            t_val = float(temp_scaler.temperature.clamp(min=0.1, max=10.0).item())
            cal_logits = temp_scaler(raw_logits)
        prob = float(torch.sigmoid(cal_logits).item())
        w_arr = weights.numpy().ravel()

    modalities_used = [m for m, a in zip(["patient", "blood", "ecg"], mask_list) if a == 1.0]
    modalities_missing = [m for m, a in zip(["patient", "blood", "ecg"], mask_list) if a == 0.0]

    risk_level = bucket_risk(prob)
    confidence = compute_confidence(prob)

    # Explainability factors (SHAP + abnormal labs)
    top_factors = []
    try:
        shap_results = SHAPTabularExplainer.get_instance().explain_patient_vector(pat_vec, top_k=4)
        top_factors.extend(shap_results)
    except Exception:
        pass

    combined_for_rules = {**patient_raw, **blood_used}
    recommendations = generate_recommendations(risk_level, combined_for_rules, modalities_used)

    return {
        "risk_level": risk_level,
        "probability": round(prob, 4),
        "confidence": round(confidence, 3),
        "temperature_used": round(t_val, 4),
        "availability_mask": [int(x) for x in mask_list],
        "modalities_used": modalities_used,
        "modalities_missing": modalities_missing,
        "modality_weights": {
            "patient": round(float(w_arr[0]), 3),
            "blood": round(float(w_arr[1]), 3),
            "ecg": round(float(w_arr[2]), 3),
        },
        "ecg_metadata": ecg_meta,
        "top_factors": top_factors,
        "recommendations": recommendations,
        "data_mode": metadata.get("data_mode", "synthetic_paired_demo"),
    }


def _prompt_float(label: str, default: float) -> float:
    raw = input(f"  {label} [{default}]: ").strip()
    return float(raw) if raw else default


def _prompt_optional_float(label: str) -> Optional[float]:
    raw = input(f"  {label} (blank to skip): ").strip()
    return float(raw) if raw else None


def _run_interactive():
    print("\n=== Adaptive Multimodal CDSS — Interactive Single-Patient Prediction ===")
    print("1) Patient Vitals (required baseline):")
    age = _prompt_float("Age (years)", 55)
    sex_str = input("  Sex (M/F) [M]: ").strip().upper() or "M"
    sex = 1 if sex_str in ("M", "1", "MALE") else 0
    patient_raw = {
        "age": age,
        "sex": sex,
        "trestbps": _prompt_float("Systolic BP (mmHg)", 135),
        "chol": _prompt_float("Serum Cholesterol (mg/dL)", 220),
        "thalach": _prompt_float("Max Heart Rate / thalach (bpm)", 150),
        "oldpeak": _prompt_float("ST Depression / oldpeak", 1.0),
        "cp": _prompt_float("Chest Pain Type cp (1-4)", 2),
        "fbs": _prompt_float("Fasting Blood Sugar >120 (0/1)", 0),
        "restecg": _prompt_float("Resting ECG (0-2)", 0),
        "exang": _prompt_float("Exercise Angina (0/1)", 0),
        "slope": _prompt_float("ST Slope (1-3)", 1),
        "ca": _prompt_float("Major Vessels ca (0-3)", 0),
        "thal": _prompt_float("Thalassemia thal (3/6/7)", 3),
    }

    blood_dict: Dict[str, Any] = {}
    has_blood = (input("\n2) Include Blood Report? (y/n) [n]: ").strip().lower() or "n") == "y"
    if has_blood:
        pdf_path = input("  Blood PDF path (or leave blank to enter values manually): ").strip()
        if pdf_path:
            parsed = parse_blood_report(Path(pdf_path))
            for k, v in parsed.get("values", {}).items():
                if v and v.get("value") is not None:
                    blood_dict[k] = float(v["value"])
            print(f"  Extracted analytes: {blood_dict}")
        else:
            for k, lbl in [
                ("total_cholesterol", "Total Cholesterol (mg/dL)"),
                ("ldl", "LDL (mg/dL)"),
                ("hdl", "HDL (mg/dL)"),
                ("triglycerides", "Triglycerides (mg/dL)"),
                ("glucose", "Glucose (mg/dL)"),
                ("hba1c", "HbA1c (%)"),
                ("crp", "hs-CRP (mg/L)"),
            ]:
                val = _prompt_optional_float(lbl)
                if val is not None:
                    blood_dict[k] = val

    ecg_path = input("\n3) ECG file path (.csv/.txt/.npy, blank to skip): ").strip() or None
    return patient_raw, blood_dict, ecg_path


def _print_result(res: Dict[str, Any]) -> None:
    print("\n=====================================================================")
    print("        ADAPTIVE MULTIMODAL CDSS — PATIENT PREDICTION RESULT         ")
    print("=====================================================================")
    print(f"Risk Level        : {res['risk_level']}")
    print(f"Risk Probability  : {res['probability'] * 100:.1f}%")
    print(f"Confidence Level  : {res['confidence'] * 100:.1f}%  (Temp T={res['temperature_used']:.3f})")
    print(f"Availability Mask : {res['availability_mask']}  [Patient, Blood, ECG]")
    print(f"Modalities Used   : {', '.join(res['modalities_used'])}")
    print(f"Modalities Missing: {', '.join(res['modalities_missing']) or 'None'}")
    w = res["modality_weights"]
    print(f"Attention Weights : Patient={w['patient']:.3f} | Blood={w['blood']:.3f} | ECG={w['ecg']:.3f}")
    if res["ecg_metadata"]:
        em = res["ecg_metadata"]
        print(f"ECG Signal Info   : HR={em.get('estimated_heart_rate')} bpm | Quality={em.get('quality')}")
    if res["top_factors"]:
        print("\nTop Contributing Risk Factors (SHAP):")
        for f in res["top_factors"]:
            arrow = "+" if f.get("direction") == "increases_risk" else "-"
            print(f"  [{arrow}] {f.get('feature')} (impact={f.get('contribution'):.3f})")
    print("\nClinical Suggestions & Next Steps:")
    for i, rec in enumerate(res["recommendations"], 1):
        print(f"  {i}. {rec}")
    print(f"\nNote: Prototype trained in data_mode={res['data_mode']}. Not for clinical diagnosis.")
    print("=====================================================================\n")


def main():
    parser = argparse.ArgumentParser(description="Run single-patient prediction on any available modality subset.")
    parser.add_argument("--interactive", action="store_true", help="Prompt interactively for patient/blood/ECG inputs")
    parser.add_argument("--json", action="store_true", help="Print raw JSON output")

    # Patient vitals
    parser.add_argument("--age", type=float, default=55.0)
    parser.add_argument("--sex", type=str, default="M", help="M/F or 1/0")
    parser.add_argument("--bp", type=float, default=130.0, help="Resting systolic BP (mmHg)")
    parser.add_argument("--chol", type=float, default=220.0, help="Serum cholesterol (mg/dL)")
    parser.add_argument("--thalach", type=float, default=150.0, help="Max heart rate (bpm)")
    parser.add_argument("--oldpeak", type=float, default=0.8, help="Exercise ST depression")
    parser.add_argument("--cp", type=int, default=2, help="Chest pain type (1-4)")
    parser.add_argument("--fbs", type=int, default=0, help="Fasting blood sugar > 120 mg/dL (0/1)")
    parser.add_argument("--restecg", type=int, default=0, help="Resting ECG (0-2)")
    parser.add_argument("--exang", type=int, default=0, help="Exercise-induced angina (0/1)")
    parser.add_argument("--slope", type=int, default=1, help="ST slope (1-3)")
    parser.add_argument("--ca", type=float, default=0.0, help="Major vessels colored (0-3)")
    parser.add_argument("--thal", type=float, default=3.0, help="Thalassemia (3/6/7)")

    # Optional Blood inputs
    parser.add_argument("--blood-pdf", type=str, default=None, help="Path to blood report PDF")
    parser.add_argument("--total-chol", type=float, default=None)
    parser.add_argument("--ldl", type=float, default=None)
    parser.add_argument("--hdl", type=float, default=None)
    parser.add_argument("--tg", type=float, default=None, help="Triglycerides (mg/dL)")
    parser.add_argument("--glucose", type=float, default=None)
    parser.add_argument("--hba1c", type=float, default=None)
    parser.add_argument("--crp", type=float, default=None)

    # Optional ECG input
    parser.add_argument("--ecg-file", type=str, default=None, help="Path to ECG CSV/TXT/NPY file")
    args = parser.parse_args()

    if args.interactive:
        patient_raw, blood_dict, ecg_path = _run_interactive()
    else:
        patient_raw = {
            "age": args.age,
            "sex": 1 if str(args.sex).upper() in ("M", "1", "MALE") else 0,
            "trestbps": args.bp,
            "chol": args.chol,
            "thalach": args.thalach,
            "oldpeak": args.oldpeak,
            "cp": args.cp,
            "fbs": args.fbs,
            "restecg": args.restecg,
            "exang": args.exang,
            "slope": args.slope,
            "ca": args.ca,
            "thal": args.thal,
        }
        blood_dict = {}
        if args.blood_pdf:
            parsed = parse_blood_report(Path(args.blood_pdf))
            for k, v in parsed.get("values", {}).items():
                if v and v.get("value") is not None:
                    blood_dict[k] = float(v["value"])
        manual_map = {
            "total_cholesterol": args.total_chol,
            "ldl": args.ldl,
            "hdl": args.hdl,
            "triglycerides": args.tg,
            "glucose": args.glucose,
            "hba1c": args.hba1c,
            "crp": args.crp,
        }
        for k, v in manual_map.items():
            if v is not None:
                blood_dict[k] = v
        ecg_path = args.ecg_file

    result = predict_single_patient(patient_raw, blood_dict or None, ecg_path)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        _print_result(result)


if __name__ == "__main__":
    main()
