"""
Patients Router: Patient registration, listing, retrieval, and longitudinal assessment history.
"""
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.app.db import get_db
from backend.app.models import Patient, RiskPrediction, User, Visit
from backend.app.routers.auth import get_current_user
from backend.app.schemas import AssessmentHistoryItem, PatientCreate, PatientResponse

router = APIRouter(prefix="/patients", tags=["Patients"])


@router.get("", response_model=List[PatientResponse])
async def list_patients(db: AsyncSession = Depends(get_db), current_user: User = Depends(get_current_user)):
    query = (
        select(Patient)
        .order_by(Patient.created_at.desc())
        .options(selectinload(Patient.visits))
    )
    result = await db.execute(query)
    patients = result.scalars().all()
    
    response = []
    for p in patients:
        active_visit = p.visits[0].id if p.visits else None
        response.append(
            PatientResponse(
                id=p.id,
                name=p.name,
                age=p.age,
                sex=p.sex,
                medical_record_number=p.medical_record_number,
                created_at=p.created_at,
                active_visit_id=active_visit,
            )
        )
    return response


@router.post("", response_model=PatientResponse)
async def create_patient(
    patient_in: PatientCreate,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    new_patient = Patient(
        name=patient_in.name,
        age=patient_in.age,
        sex=patient_in.sex,
        medical_record_number=patient_in.medical_record_number,
        created_by=current_user.id,
    )
    db.add(new_patient)
    await db.flush()

    # Automatically create initial clinical visit
    initial_visit = Visit(patient_id=new_patient.id, notes="Initial clinical assessment encounter.")
    db.add(initial_visit)
    await db.commit()
    await db.refresh(new_patient)

    return PatientResponse(
        id=new_patient.id,
        name=new_patient.name,
        age=new_patient.age,
        sex=new_patient.sex,
        medical_record_number=new_patient.medical_record_number,
        created_at=new_patient.created_at,
        active_visit_id=initial_visit.id,
    )


@router.get("/{patient_id}")
async def get_patient_detail(
    patient_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query = (
        select(Patient)
        .where(Patient.id == patient_id)
        .options(
            selectinload(Patient.visits).selectinload(Visit.vitals),
            selectinload(Patient.visits).selectinload(Visit.blood_report),
            selectinload(Patient.visits).selectinload(Visit.ecg_record),
            selectinload(Patient.visits).selectinload(Visit.predictions),
        )
    )
    result = await db.execute(query)
    patient = result.scalar_one_or_none()
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found.")

    visits_data = []
    for v in patient.visits:
        has_vitals = v.vitals is not None
        has_blood = v.blood_report is not None
        has_ecg = v.ecg_record is not None
        latest_pred = v.predictions[0] if v.predictions else None

        visits_data.append(
            {
                "visit_id": v.id,
                "visit_date": v.visit_date,
                "notes": v.notes,
                "modalities": {
                    "patient": has_vitals,
                    "blood": has_blood,
                    "ecg": has_ecg,
                },
                "latest_prediction": {
                    "id": latest_pred.id,
                    "risk_level": latest_pred.risk_level,
                    "probability": latest_pred.probability,
                    "confidence": latest_pred.confidence,
                    "created_at": latest_pred.created_at,
                }
                if latest_pred
                else None,
            }
        )

    return {
        "id": patient.id,
        "name": patient.name,
        "age": patient.age,
        "sex": patient.sex,
        "medical_record_number": patient.medical_record_number,
        "created_at": patient.created_at,
        "visits": visits_data,
    }


@router.get("/{patient_id}/history", response_model=List[AssessmentHistoryItem])
async def get_patient_history(
    patient_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    query = (
        select(RiskPrediction)
        .join(Visit, RiskPrediction.visit_id == Visit.id)
        .where(Visit.patient_id == patient_id)
        .order_by(RiskPrediction.created_at.asc())
        .options(selectinload(RiskPrediction.recommendations), selectinload(RiskPrediction.visit))
    )
    result = await db.execute(query)
    predictions = result.scalars().all()

    history = []
    for pred in predictions:
        history.append(
            AssessmentHistoryItem(
                prediction_id=pred.id,
                visit_id=pred.visit_id,
                visit_date=pred.visit.visit_date if pred.visit else pred.created_at,
                risk_level=pred.risk_level,
                probability=pred.probability,
                confidence=pred.confidence or 0.75,
                modalities_used=pred.modalities_used or ["patient"],
                modalities_missing=pred.modalities_missing or [],
                recommendations_count=len(pred.recommendations),
            )
        )
    return history
