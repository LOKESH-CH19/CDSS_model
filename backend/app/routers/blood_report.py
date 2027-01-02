"""
Blood Report Router: Uploads PDF/image lab reports, runs extraction pipeline,
stores candidate values, and supports clinician review/confirmation.
"""
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.app.core.config import settings
from backend.app.db import get_db
from backend.app.models import BloodReport, User, Visit
from backend.app.routers.auth import get_current_user
from backend.app.routers.patients import ensure_patient_access
from backend.app.schemas import BloodReportResponse, BloodReportUpdate
from ml.pipelines.blood_pipeline import parse_blood_report

router = APIRouter(prefix="/blood-report", tags=["Blood Report OCR"])
UPLOAD_DIR = Path(settings.UPLOAD_DIR)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


@router.post("/upload", response_model=BloodReportResponse)
async def upload_blood_report(
    visit_id: str = Form(...),
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    # Validate visit & ownership
    res = await db.execute(
        select(Visit)
        .where(Visit.id == visit_id)
        .options(selectinload(Visit.blood_report), selectinload(Visit.patient))
    )
    visit = res.scalar_one_or_none()
    if not visit:
        raise HTTPException(status_code=404, detail="Visit encounter not found.")
    ensure_patient_access(visit.patient, current_user)

    contents = await file.read()
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds 10 MB limit.")

    # Save to disk using sanitized filename
    safe_name = Path(file.filename or "blood_report.pdf").name
    file_path = UPLOAD_DIR / f"blood_{visit_id}_{safe_name}"
    file_path.write_bytes(contents)

    # Parse with extraction pipeline
    try:
        parsed = parse_blood_report(contents, filename=safe_name)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Failed to process document: {str(e)}")

    extracted_vals = parsed["values"]

    # Save or update BloodReport
    blood = visit.blood_report
    if not blood:
        blood = BloodReport(visit_id=visit.id)
        db.add(blood)

    def get_num(key: str) -> Optional[float]:
        item = extracted_vals.get(key)
        return float(item["value"]) if item and item.get("value") is not None else None

    blood.total_cholesterol = get_num("total_cholesterol")
    blood.ldl = get_num("ldl")
    blood.hdl = get_num("hdl")
    blood.triglycerides = get_num("triglycerides")
    blood.glucose = get_num("glucose")
    blood.hba1c = get_num("hba1c")
    blood.crp = get_num("crp")
    blood.source_file_url = str(file_path.name)
    blood.extraction_method = parsed.get("extraction_method", "native_text")
    blood.raw_extracted_json = parsed
    blood.is_confirmed_by_doctor = True

    await db.commit()
    await db.refresh(blood)

    return BloodReportResponse(
        id=blood.id,
        visit_id=visit.id,
        extraction_method=blood.extraction_method,
        values=extracted_vals,
        warnings=parsed.get("warnings", []),
        is_confirmed=blood.is_confirmed_by_doctor,
    )


@router.post("/confirm", response_model=BloodReportResponse)
async def confirm_blood_values(
    update_in: BloodReportUpdate,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Allows doctor to review, edit, and confirm extracted blood values before running prediction."""
    visit_res = await db.execute(
        select(Visit).where(Visit.id == update_in.visit_id).options(selectinload(Visit.patient))
    )
    visit = visit_res.scalar_one_or_none()
    if not visit:
        raise HTTPException(status_code=404, detail="Visit encounter not found.")
    ensure_patient_access(visit.patient, current_user)

    res = await db.execute(
        select(BloodReport).where(BloodReport.visit_id == update_in.visit_id)
    )
    blood = res.scalar_one_or_none()
    if not blood:
        blood = BloodReport(visit_id=update_in.visit_id)
        db.add(blood)

    if update_in.total_cholesterol is not None: blood.total_cholesterol = update_in.total_cholesterol
    if update_in.ldl is not None: blood.ldl = update_in.ldl
    if update_in.hdl is not None: blood.hdl = update_in.hdl
    if update_in.triglycerides is not None: blood.triglycerides = update_in.triglycerides
    if update_in.glucose is not None: blood.glucose = update_in.glucose
    if update_in.hba1c is not None: blood.hba1c = update_in.hba1c
    if update_in.crp is not None: blood.crp = update_in.crp

    blood.is_confirmed_by_doctor = True
    await db.commit()
    await db.refresh(blood)

    values = {
        "total_cholesterol": {"value": blood.total_cholesterol, "unit": "mg/dL"},
        "ldl": {"value": blood.ldl, "unit": "mg/dL"},
        "hdl": {"value": blood.hdl, "unit": "mg/dL"},
        "triglycerides": {"value": blood.triglycerides, "unit": "mg/dL"},
        "glucose": {"value": blood.glucose, "unit": "mg/dL"},
        "hba1c": {"value": blood.hba1c, "unit": "%"},
        "crp": {"value": blood.crp, "unit": "mg/L"},
    }

    return BloodReportResponse(
        id=blood.id,
        visit_id=blood.visit_id,
        extraction_method=blood.extraction_method or "manual_entry",
        values=values,
        warnings=[],
        is_confirmed=True,
    )
