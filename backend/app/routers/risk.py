"""
Risk Prediction Router: Triggers multimodal inference, returns calibrated risk,
uncertainty confidence score, modality attention weights, top factors, and recommendations.
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.app.db import get_db
from backend.app.models import RiskPrediction, User, Visit
from backend.app.routers.auth import get_current_user
from backend.app.routers.patients import ensure_patient_access
from backend.app.schemas import PredictRequest, PredictResponse
from backend.app.services.inference import (
    ModelManager,
    derive_clinical_metadata,
    run_assessment_prediction,
)

router = APIRouter(prefix="/risk", tags=["Cardiovascular Risk Prediction"])


@router.post("/predict", response_model=PredictResponse)
async def predict_risk(
    req: PredictRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    visit_res = await db.execute(
        select(Visit).where(Visit.id == req.visit_id).options(selectinload(Visit.patient))
    )
    visit = visit_res.scalar_one_or_none()
    if not visit:
        raise HTTPException(status_code=404, detail="Visit encounter not found.")
    ensure_patient_access(visit.patient, current_user)

    try:
        response = await run_assessment_prediction(req.visit_id, db)
        return response
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


@router.get("/prediction/{prediction_id}")
async def get_prediction_detail(
    prediction_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query = (
        select(RiskPrediction)
        .where(RiskPrediction.id == prediction_id)
        .options(
            selectinload(RiskPrediction.recommendations),
            selectinload(RiskPrediction.visit).selectinload(Visit.patient),
        )
    )
    result = await db.execute(query)
    pred = result.scalar_one_or_none()
    if not pred:
        raise HTTPException(status_code=404, detail="Prediction record not found.")

    patient = pred.visit.patient if pred.visit else None
    if patient:
        ensure_patient_access(patient, current_user)

    mgr = ModelManager.get_instance()
    clinical_meta = derive_clinical_metadata(
        modalities_used=pred.modalities_used or ["patient"],
        risk_level=pred.risk_level,
        metadata=mgr.metadata,
    )

    return {
        "prediction_id": pred.id,
        "visit_id": pred.visit_id,
        "patient": {
            "name": patient.name if patient else "Unknown",
            "age": patient.age if patient else 0,
            "sex": patient.sex if patient else "",
        },
        "risk_level": pred.risk_level,
        "probability": pred.probability,
        "confidence": pred.confidence,
        "modalities_used": pred.modalities_used,
        "modalities_missing": pred.modalities_missing,
        "modality_weights": pred.modality_weights,
        "top_factors": pred.top_factors,
        "ecg_saliency": pred.ecg_saliency,
        "recommendations": [r.text for r in pred.recommendations],
        "model_version": mgr.metadata.get("version", "fusion-v1.0"),
        "data_mode": clinical_meta["data_mode"],
        "mask_key": clinical_meta["mask_key"],
        "calibration_temp": clinical_meta["calibration_temp"],
        "operating_threshold": clinical_meta["operating_threshold"],
        "recommended_next_test": clinical_meta["recommended_next_test"],
        "triage_priority": clinical_meta["triage_priority"],
        "created_at": pred.created_at,
        "disclaimer": (
            "This is an educational decision-support research prototype, NOT a medical diagnosis. "
            "All predictions require comprehensive evaluation by a qualified medical professional."
        ),
    }
