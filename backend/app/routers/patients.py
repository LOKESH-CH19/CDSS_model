"""
Patients Router: Patient registration, listing, retrieval, demo seeding, and longitudinal assessment history.
Scoped strictly per authenticated doctor account (admin role may view all).
"""
from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.app.db import get_db
from backend.app.models import (
    BloodReport,
    ECGRecord,
    Patient,
    PatientVitals,
    RiskPrediction,
    User,
    Visit,
)
from backend.app.routers.auth import get_current_user
from backend.app.schemas import AssessmentHistoryItem, PatientCreate, PatientResponse
from ml.pipelines.ecg_pipeline import generate_synthetic_ecg, preprocess_ecg

router = APIRouter(prefix="/patients", tags=["Patients"])


def ensure_patient_access(patient: Patient, current_user: User) -> None:
    """Enforces per-doctor patient isolation."""
    if current_user.role == "admin":
        return
    if patient.created_by != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have access to this patient record.",
        )


@router.get("", response_model=List[PatientResponse])
async def list_patients(db: AsyncSession = Depends(get_db), current_user: User = Depends(get_current_user)):
    query = select(Patient).order_by(Patient.created_at.desc()).options(selectinload(Patient.visits))
    if current_user.role != "admin":
        query = query.where(Patient.created_by == current_user.id)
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


@router.post("/seed-demo")
async def seed_demo_patients_for_doctor(
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Seeds 3 showcase demo patients into the signed-in doctor's private panel if missing."""
    existing_res = await db.execute(
        select(Patient.name).where(Patient.created_by == current_user.id)
    )
    existing_names = set(existing_res.scalars().all())
    created: List[str] = []

    if "Robert Chen" not in existing_names:
        p1 = Patient(
            name="Robert Chen",
            age=62,
            sex="M",
            medical_record_number="MRN-88412",
            created_by=current_user.id,
        )
        db.add(p1)
        await db.flush()
        v1 = Visit(patient_id=p1.id, notes="Follow-up cardiovascular evaluation for chest tightness.")
        db.add(v1)
        await db.flush()
        db.add(PatientVitals(
            visit_id=v1.id, systolic_bp=152, diastolic_bp=94, chol=245.0, thalach=138.0,
            oldpeak=2.2, cp=3, fbs=1, restecg=1, exang=1, slope=2, ca=2.0, thal=7.0,
            smoking=True, diabetes=True, family_history=True,
        ))
        db.add(BloodReport(
            visit_id=v1.id, total_cholesterol=245.0, ldl=165.0, hdl=35.0, triglycerides=210.0,
            glucose=135.0, hba1c=6.8, crp=4.5, source_file_url="sample_blood_report_high_risk.pdf",
            extraction_method="native_text", is_confirmed_by_doctor=True,
        ))
        raw_ecg = generate_synthetic_ecg(duration_sec=10, sampling_rate=100)
        proc_ecg, _ = preprocess_ecg(raw_ecg)
        db.add(ECGRecord(
            visit_id=v1.id, signal_file_url="sample_ecg_ischemic_lead1.csv", sampling_rate=100,
            estimated_heart_rate=88.0, signal_quality="good", signal_preview_data=proc_ecg.tolist(),
        ))
        created.append("Robert Chen")

    if "Sarah Jenkins" not in existing_names:
        p2 = Patient(
            name="Sarah Jenkins",
            age=55,
            sex="F",
            medical_record_number="MRN-77309",
            created_by=current_user.id,
        )
        db.add(p2)
        await db.flush()
        v2 = Visit(patient_id=p2.id, notes="Routine executive health checkup; ECG not yet performed.")
        db.add(v2)
        await db.flush()
        db.add(PatientVitals(
            visit_id=v2.id, systolic_bp=134, diastolic_bp=86, chol=205.0, thalach=148.0,
            oldpeak=0.6, cp=1, fbs=0, restecg=0, exang=0, slope=1, ca=0.0, thal=3.0,
            smoking=False, diabetes=False, family_history=True,
        ))
        db.add(BloodReport(
            visit_id=v2.id, total_cholesterol=205.0, ldl=128.0, hdl=52.0, triglycerides=145.0,
            glucose=98.0, hba1c=5.6, crp=1.8, source_file_url="sample_blood_report_moderate.pdf",
            extraction_method="native_text", is_confirmed_by_doctor=True,
        ))
        created.append("Sarah Jenkins")

    if "Michael Davis" not in existing_names:
        p3 = Patient(
            name="Michael Davis",
            age=42,
            sex="M",
            medical_record_number="MRN-61204",
            created_by=current_user.id,
        )
        db.add(p3)
        await db.flush()
        v3 = Visit(patient_id=p3.id, notes="Annual preventive intake; vitals recorded only.")
        db.add(v3)
        await db.flush()
        db.add(PatientVitals(
            visit_id=v3.id, systolic_bp=118, diastolic_bp=76, chol=180.0, thalach=172.0,
            oldpeak=0.0, cp=1, fbs=0, restecg=0, exang=0, slope=1, ca=0.0, thal=3.0,
            smoking=False, diabetes=False, family_history=False,
        ))
        created.append("Michael Davis")

    await db.commit()
    return {"created": created, "count": len(created)}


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
    ensure_patient_access(patient, current_user)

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
    pat_res = await db.execute(select(Patient).where(Patient.id == patient_id))
    patient = pat_res.scalar_one_or_none()
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found.")
    ensure_patient_access(patient, current_user)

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
