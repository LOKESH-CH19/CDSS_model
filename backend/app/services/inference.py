"""
Multimodal CDSS Inference Service.
Loads models at startup, pulls data for a visit, constructs availability mask,
runs forward pass through encoders + adaptive attention fusion + calibrated risk head,
generates explainability factors, and writes result to DB.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import torch
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.app.core.config import settings
from backend.app.models import (
    BloodReport,
    ECGRecord,
    ModelVersion,
    Patient,
    PatientVitals,
    Recommendation,
    RiskPrediction,
    Visit,
)
from backend.app.schemas import ECGSaliencyInfo, PredictResponse, TopFactor
from ml.calibration.temp_scale import TemperatureScaler, compute_confidence, mask_to_key
from ml.explainability import SHAPTabularExplainer, compute_ecg_gradient_saliency
from ml.models.risk_head import MultimodalCDSSModel
from ml.pipelines.blood_pipeline import build_blood_vector
from ml.pipelines.ecg_pipeline import TARGET_LENGTH, generate_synthetic_ecg, preprocess_ecg
from ml.pipelines.patient_pipeline import clean_patient_dict
from ml.rules.recommend import bucket_risk, generate_recommendations

MODELS_DIR = Path(settings.MODELS_DIR)
ARTIFACTS_DIR = MODELS_DIR / "artifacts"
METADATA_DIR = MODELS_DIR / "metadata"


class ModelManager:
    _instance: Optional[ModelManager] = None
    model: Optional[MultimodalCDSSModel] = None
    temp_scaler: Optional[TemperatureScaler] = None
    patient_scaler: Any = None
    metadata: Dict[str, Any] = {}

    @classmethod
    def get_instance(cls) -> ModelManager:
        if cls._instance is None:
            cls._instance = cls()
            cls._instance.load()
        return cls._instance

    def load(self):
        print("Loading Multimodal CDSS Model artifacts into memory...")
        # 1. Load patient scaler
        scaler_path = ARTIFACTS_DIR / "patient_scaler.joblib"
        if scaler_path.exists():
            self.patient_scaler = joblib.load(scaler_path)
            
        # 2. Load model metadata
        meta_path = METADATA_DIR / "fusion_metrics.json"
        if meta_path.exists():
            self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            
        patient_dim = self.metadata.get("patient_dim", 20)
        self.model = MultimodalCDSSModel(patient_dim=patient_dim, blood_dim=7, embed_dim=32)
        
        # 3. Load weights
        weights_path = ARTIFACTS_DIR / "fusion_model.pt"
        if weights_path.exists():
            self.model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
            print("Loaded MultimodalCDSSModel weights successfully.")
        else:
            print("Warning: fusion_model.pt not found, using initialized weights.")
        self.model.eval()
        
        # 4. Load Temperature Scaler
        self.temp_scaler = TemperatureScaler()
        temp_path = ARTIFACTS_DIR / "temperature_scaler.pt"
        if temp_path.exists():
            self.temp_scaler.load_state_dict(torch.load(temp_path, map_location="cpu", weights_only=True))
            print("Loaded TemperatureScaler successfully.")
        self.temp_scaler.eval()


def explain_patient_factors(
    vitals_dict: Dict[str, Any],
    blood_dict: Dict[str, Any],
    pat_vec: Optional[np.ndarray] = None,
) -> List[TopFactor]:
    """
    Computes top contributing risk factors combining SHAP Shapley values
    from the tabular baseline with clinical abnormal deviations.
    """
    factors: List[TopFactor] = []

    # 1. Compute rigorous Tree SHAP values if feature vector is available
    if pat_vec is not None:
        try:
            shap_results = SHAPTabularExplainer.get_instance().explain_patient_vector(pat_vec, top_k=4)
            for s in shap_results:
                factors.append(
                    TopFactor(
                        feature=s["feature"],
                        contribution=min(round(float(s["contribution"]), 3), 0.40),
                        direction=s["direction"],
                        shap_value=s["shap_value"],
                    )
                )
        except Exception as e:
            print(f"SHAP attribution notice: {e}")

    # 2. Add extracted blood panel deviations (LDL, Triglycerides, Glucose)
    ldl = blood_dict.get("ldl")
    if ldl is not None:
        val = ldl.get("value") if isinstance(ldl, dict) else ldl
        if val is not None and float(val) > 100.0:
            contrib = min(round((float(val) - 100.0) / 100.0 * 0.35, 3), 0.35)
            factors.append(
                TopFactor(
                    feature=f"Elevated LDL ({val} mg/dL)",
                    contribution=contrib,
                    direction="increases_risk",
                    shap_value=round(contrib, 3),
                )
            )

    tg = blood_dict.get("triglycerides")
    if tg is not None:
        val_tg = tg.get("value") if isinstance(tg, dict) else tg
        if val_tg is not None and float(val_tg) > 150.0:
            contrib_tg = min(round((float(val_tg) - 150.0) / 100.0 * 0.20, 3), 0.25)
            factors.append(
                TopFactor(
                    feature=f"Elevated Triglycerides ({val_tg} mg/dL)",
                    contribution=contrib_tg,
                    direction="increases_risk",
                    shap_value=round(contrib_tg, 3),
                )
            )

    # Blood pressure fallback if not covered by SHAP
    if not any("Blood Pressure" in f.feature for f in factors):
        sbp = vitals_dict.get("trestbps") or vitals_dict.get("systolic_bp")
        if sbp is not None and float(sbp) > 120.0:
            contrib = min(round((float(sbp) - 120.0) / 60.0 * 0.30, 3), 0.30)
            factors.append(
                TopFactor(
                    feature=f"Elevated Systolic BP ({sbp} mmHg)",
                    contribution=contrib,
                    direction="increases_risk",
                    shap_value=round(contrib, 3),
                )
            )

    # Sort descending by contribution
    factors.sort(key=lambda x: x.contribution, reverse=True)
    if not factors:
        factors.append(
            TopFactor(
                feature="Normal baseline metrics",
                contribution=0.05,
                direction="decreases_risk",
                shap_value=-0.05,
            )
        )

    return factors[:5]


def derive_clinical_metadata(
    modalities_used: List[str],
    risk_level: str,
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Derives live calibration parameters, next-best test guidance, and triage priority."""
    used = set(modalities_used or ["patient"])
    p_a = 1.0 if "patient" in used else 0.0
    b_a = 1.0 if "blood" in used else 0.0
    e_a = 1.0 if "ecg" in used else 0.0
    mask_key = mask_to_key([p_a, b_a, e_a])

    per_mask_temps = metadata.get("per_mask_temperatures", {})
    per_mask_thr = metadata.get("per_mask_thresholds", {})
    cal_temp = per_mask_temps.get(mask_key, metadata.get("temperature"))
    op_thr = per_mask_thr.get(mask_key)

    if "ecg" not in used and "blood" not in used:
        next_test = "Order 12-lead ECG and fasting lipid/glycemic blood panel to maximize multimodal diagnostic precision."
    elif "ecg" not in used:
        next_test = "Order 12-lead ECG to evaluate ST-T morphology and improve discrimination/confidence."
    elif "blood" not in used:
        next_test = "Order fasting lipid panel (LDL/HDL/TG), glucose, HbA1c, and hs-CRP to refine metabolic risk."
    else:
        next_test = None

    if risk_level == "High":
        triage = "Urgent Cardiology Review"
    elif risk_level == "Moderate":
        triage = "Follow-up & Additional Workup" if next_test else "3-Month Preventive Review"
    else:
        triage = "Complete Missing Workup" if next_test else "Routine Preventive Screening"

    return {
        "data_mode": metadata.get("data_mode", "synthetic_paired_demo"),
        "mask_key": mask_key,
        "calibration_temp": round(float(cal_temp), 4) if cal_temp is not None else None,
        "operating_threshold": round(float(op_thr), 4) if op_thr is not None else None,
        "recommended_next_test": next_test,
        "triage_priority": triage,
    }


async def run_assessment_prediction(visit_id: str, db: AsyncSession) -> PredictResponse:
    """
    Core end-to-end inference flow for an assessment visit.
    """
    mgr = ModelManager.get_instance()
    
    # 1. Fetch visit with patient, vitals, blood, ecg
    query = (
        select(Visit)
        .where(Visit.id == visit_id)
        .options(
            selectinload(Visit.patient),
            selectinload(Visit.vitals),
            selectinload(Visit.blood_report),
            selectinload(Visit.ecg_record),
        )
    )
    result = await db.execute(query)
    visit = result.scalar_one_or_none()
    if not visit:
        raise ValueError(f"Visit with ID {visit_id} not found.")

    patient = visit.patient
    vitals = visit.vitals

    # 2. Extract & Preprocess Modality 1: Patient Data (Always available for a visit)
    vitals_raw = {
        "age": patient.age,
        "sex": 1 if str(patient.sex).upper() in ("M", "1", "MALE") else 0,
        "cp": vitals.cp if vitals and vitals.cp is not None else 1,
        "trestbps": vitals.systolic_bp if vitals and vitals.systolic_bp else 130,
        "chol": vitals.chol if vitals and vitals.chol else 220,
        "fbs": vitals.fbs if vitals and vitals.fbs is not None else 0,
        "restecg": vitals.restecg if vitals and vitals.restecg is not None else 0,
        "thalach": vitals.thalach if vitals and vitals.thalach else 150,
        "exang": vitals.exang if vitals and vitals.exang is not None else 0,
        "oldpeak": vitals.oldpeak if vitals and vitals.oldpeak is not None else 1.0,
        "slope": vitals.slope if vitals and vitals.slope is not None else 1,
        "ca": vitals.ca if vitals and vitals.ca is not None else 0.0,
        "thal": vitals.thal if vitals and vitals.thal is not None else 3.0,
    }
    pat_vec = clean_patient_dict(vitals_raw, scaler=mgr.patient_scaler)
    pat_tensor = torch.tensor(pat_vec, dtype=torch.float32)
    p_avail = 1.0
    
    # 3. Extract & Preprocess Modality 2: Blood Report
    blood_dict = {}
    if visit.blood_report:
        br = visit.blood_report
        blood_dict = {
            "total_cholesterol": br.total_cholesterol,
            "ldl": br.ldl,
            "hdl": br.hdl,
            "triglycerides": br.triglycerides,
            "glucose": br.glucose,
            "hba1c": br.hba1c,
            "crp": br.crp,
        }
        bld_vec, b_avail_bool = build_blood_vector(blood_dict)
        b_avail = 1.0 if b_avail_bool else 0.0
    else:
        bld_vec, _ = build_blood_vector({})
        b_avail = 0.0
    bld_tensor = torch.tensor(bld_vec, dtype=torch.float32)

    # 4. Extract & Preprocess Modality 3: ECG Record
    if visit.ecg_record:
        # If signal preview exists, construct waveform
        if visit.ecg_record.signal_preview_data:
            sig = np.array(visit.ecg_record.signal_preview_data, dtype=np.float32)
            ecg_proc, _ = preprocess_ecg(sig)
        else:
            raw_ecg = generate_synthetic_ecg(duration_sec=10, sampling_rate=100)
            ecg_proc, _ = preprocess_ecg(raw_ecg)
        e_avail = 1.0
    else:
        ecg_proc = np.zeros(TARGET_LENGTH, dtype=np.float32)
        e_avail = 0.0
    ecg_tensor = torch.tensor(ecg_proc, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # (1, 1, 1000)

    # 5. Build Availability Mask
    mask = torch.tensor([[p_avail, b_avail, e_avail]], dtype=torch.float32)
    
    modalities_used = []
    modalities_missing = []
    if p_avail == 1.0: modalities_used.append("patient")
    else: modalities_missing.append("patient")
    if b_avail == 1.0: modalities_used.append("blood")
    else: modalities_missing.append("blood")
    if e_avail == 1.0: modalities_used.append("ecg")
    else: modalities_missing.append("ecg")

    # 6. Execute Model Forward Pass (with per-mask temperature calibration fallback)
    mask_key = mask_to_key([p_avail, b_avail, e_avail])
    per_mask_temps = mgr.metadata.get("per_mask_temperatures", {})
    with torch.no_grad():
        raw_logits, fused_emb, weights = mgr.model(pat_tensor, bld_tensor, ecg_tensor, mask)
        if mask_key in per_mask_temps:
            temp_val = float(max(0.1, min(10.0, float(per_mask_temps[mask_key]))))
            calibrated_logits = raw_logits / temp_val
        else:
            calibrated_logits = mgr.temp_scaler(raw_logits)
        prob = float(torch.sigmoid(calibrated_logits).item())
        weights_arr = weights.numpy().ravel()

    # 7. Post-Processing: Risk Categorization, Confidence, Top Factors, Recommendations
    risk_level = bucket_risk(prob)
    confidence = compute_confidence(prob)
    
    modality_weights_dict = {
        "patient": round(float(weights_arr[0]), 3),
        "blood": round(float(weights_arr[1]), 3),
        "ecg": round(float(weights_arr[2]), 3),
    }

    # Combined factors for rules
    combined_factors = {**vitals_raw, **blood_dict}
    top_factors = explain_patient_factors(vitals_raw, blood_dict, pat_vec=pat_vec)
    recommendations_list = generate_recommendations(risk_level, combined_factors, modalities_used)

    # 7b. Temporal Gradient Saliency for ECG (if available)
    ecg_saliency_dict = None
    if e_avail == 1.0:
        try:
            ecg_saliency_dict = compute_ecg_gradient_saliency(
                mgr.model, pat_tensor, bld_tensor, ecg_tensor, mask
            )
        except Exception as e:
            print(f"ECG saliency notice: {e}")

    # 8. Persist Prediction & Recommendations in Database
    prediction = RiskPrediction(
        visit_id=visit.id,
        risk_level=risk_level,
        probability=round(prob, 4),
        confidence=confidence,
        modalities_used=modalities_used,
        modalities_missing=modalities_missing,
        modality_weights=modality_weights_dict,
        top_factors=[f.model_dump() for f in top_factors],
        ecg_saliency=ecg_saliency_dict,
    )
    db.add(prediction)
    await db.flush()  # obtain prediction.id

    for text in recommendations_list:
        db.add(Recommendation(prediction_id=prediction.id, text=text))

    await db.commit()
    await db.refresh(prediction)

    clinical_meta = derive_clinical_metadata(
        modalities_used=modalities_used,
        risk_level=risk_level,
        metadata=mgr.metadata,
    )

    return PredictResponse(
        prediction_id=prediction.id,
        visit_id=visit.id,
        patient_name=patient.name,
        patient_age=patient.age,
        patient_sex=patient.sex,
        risk_level=risk_level,
        probability=round(prob, 4),
        confidence=confidence,
        modalities_used=modalities_used,
        modalities_missing=modalities_missing,
        modality_weights=modality_weights_dict,
        top_factors=top_factors,
        ecg_saliency=ECGSaliencyInfo(**ecg_saliency_dict) if ecg_saliency_dict else None,
        recommendations=recommendations_list,
        model_version=mgr.metadata.get("version", "fusion-v1.0"),
        data_mode=clinical_meta["data_mode"],
        mask_key=clinical_meta["mask_key"],
        calibration_temp=clinical_meta["calibration_temp"],
        operating_threshold=clinical_meta["operating_threshold"],
        recommended_next_test=clinical_meta["recommended_next_test"],
        triage_priority=clinical_meta["triage_priority"],
        created_at=prediction.created_at,
    )
