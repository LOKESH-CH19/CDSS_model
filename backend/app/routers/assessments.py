"""
Assessments Router: Vitals recording and comprehensive assessment retrieval.
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.app.db import get_db
from backend.app.models import BloodReport, ECGRecord, Patient, PatientVitals, RiskPrediction, User, Visit
from backend.app.routers.auth import get_current_user
from backend.app.routers.patients import ensure_patient_access
from backend.app.schemas import AssessmentCreateResponse, VitalsInput

router = APIRouter(tags=["Assessments"])


@router.post("/assessments", response_model=AssessmentCreateResponse)
async def record_vitals(
    vitals_in: VitalsInput,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # Verify patient
    res_pat = await db.execute(select(Patient).where(Patient.id == vitals_in.patient_id))
    patient = res_pat.scalar_one_or_none()
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found.")
    ensure_patient_access(patient, current_user)

    # Find or create active visit
    res_vis = await db.execute(
        select(Visit)
        .where(Visit.patient_id == patient.id)
        .order_by(Visit.visit_date.desc())
        .options(selectinload(Visit.vitals), selectinload(Visit.blood_report), selectinload(Visit.ecg_record))
    )
    visit = res_vis.scalars().first()
    if not visit:
        visit = Visit(patient_id=patient.id, notes=vitals_in.notes or "Clinical encounter")
        db.add(visit)
        await db.flush()

    # Record or update vitals
    vitals = visit.vitals
    if not vitals:
        vitals = PatientVitals(visit_id=visit.id)
        db.add(vitals)

    vitals.systolic_bp = vitals_in.systolic_bp
    vitals.diastolic_bp = vitals_in.diastolic_bp
    vitals.chol = vitals_in.chol
    vitals.thalach = vitals_in.thalach
    vitals.oldpeak = vitals_in.oldpeak
    vitals.cp = vitals_in.cp
    vitals.fbs = vitals_in.fbs
    vitals.restecg = vitals_in.restecg
    vitals.exang = vitals_in.exang
    vitals.slope = vitals_in.slope
    vitals.ca = vitals_in.ca
    vitals.thal = vitals_in.thal
    vitals.smoking = vitals_in.smoking
    vitals.diabetes = vitals_in.diabetes
    vitals.family_history = vitals_in.family_history

    await db.commit()

    mods = ["patient"]
    if visit.blood_report:
        mods.append("blood")
    if visit.ecg_record:
        mods.append("ecg")

    return AssessmentCreateResponse(
        visit_id=visit.id,
        patient_id=patient.id,
        status="vitals_recorded",
        modalities_available=mods,
    )


@router.get("/assessment/{visit_id}")
async def get_assessment_detail(
    visit_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query = (
        select(Visit)
        .where(Visit.id == visit_id)
        .options(
            selectinload(Visit.patient),
            selectinload(Visit.vitals),
            selectinload(Visit.blood_report),
            selectinload(Visit.ecg_record),
            selectinload(Visit.predictions).selectinload(RiskPrediction.recommendations),
        )
    )
    result = await db.execute(query)
    visit = result.scalar_one_or_none()
    if not visit:
        raise HTTPException(status_code=404, detail="Visit assessment not found.")
    ensure_patient_access(visit.patient, current_user)

    vitals_dict = None
    if visit.vitals:
        v = visit.vitals
        vitals_dict = {
            "systolic_bp": v.systolic_bp,
            "diastolic_bp": v.diastolic_bp,
            "chol": v.chol,
            "thalach": v.thalach,
            "oldpeak": v.oldpeak,
            "cp": v.cp,
            "fbs": v.fbs,
            "restecg": v.restecg,
            "exang": v.exang,
            "slope": v.slope,
            "ca": v.ca,
            "thal": v.thal,
            "smoking": v.smoking,
            "diabetes": v.diabetes,
            "family_history": v.family_history,
        }

    blood_dict = None
    if visit.blood_report:
        b = visit.blood_report
        blood_dict = {
            "total_cholesterol": b.total_cholesterol,
            "ldl": b.ldl,
            "hdl": b.hdl,
            "triglycerides": b.triglycerides,
            "glucose": b.glucose,
            "hba1c": b.hba1c,
            "crp": b.crp,
            "extraction_method": b.extraction_method,
            "is_confirmed": b.is_confirmed_by_doctor,
        }

    ecg_dict = None
    if visit.ecg_record:
        e = visit.ecg_record
        ecg_dict = {
            "sampling_rate": e.sampling_rate,
            "estimated_heart_rate": e.estimated_heart_rate,
            "signal_quality": e.signal_quality,
            "preview_samples": e.signal_preview_data[:200] if e.signal_preview_data else [],
        }

    latest_pred = visit.predictions[0] if visit.predictions else None
    prediction_dict = None
    if latest_pred:
        prediction_dict = {
            "id": latest_pred.id,
            "risk_level": latest_pred.risk_level,
            "probability": latest_pred.probability,
            "confidence": latest_pred.confidence,
            "modalities_used": latest_pred.modalities_used,
            "modalities_missing": latest_pred.modalities_missing,
            "modality_weights": latest_pred.modality_weights,
            "top_factors": latest_pred.top_factors,
            "recommendations": [r.text for r in latest_pred.recommendations],
            "created_at": latest_pred.created_at,
        }

    return {
        "visit_id": visit.id,
        "visit_date": visit.visit_date,
        "patient": {
            "id": visit.patient.id,
            "name": visit.patient.name,
            "age": visit.patient.age,
            "sex": visit.patient.sex,
            "medical_record_number": visit.patient.medical_record_number,
        },
        "vitals": vitals_dict,
        "blood_report": blood_dict,
        "ecg_record": ecg_dict,
        "prediction": prediction_dict,
        "modalities_status": {
            "patient": vitals_dict is not None,
            "blood": blood_dict is not None,
            "ecg": ecg_dict is not None,
        },
    }
