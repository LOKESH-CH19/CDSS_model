"""
ECG Router: Uploads and processes ECG recordings, computes heart rate and signal quality,
and supplies downsampled waveform coordinates for interactive frontend Recharts visualization.
"""
from pathlib import Path
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.app.core.config import settings
from backend.app.db import get_db
from backend.app.models import ECGRecord, User, Visit
from backend.app.routers.auth import get_current_user
from backend.app.routers.patients import ensure_patient_access
from backend.app.schemas import ECGUploadResponse
from ml.pipelines.ecg_pipeline import generate_synthetic_ecg, load_ecg_from_bytes, preprocess_ecg

router = APIRouter(prefix="/ecg", tags=["ECG Signal Processing"])
UPLOAD_DIR = Path(settings.UPLOAD_DIR)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


@router.post("/upload", response_model=ECGUploadResponse)
async def upload_ecg(
    visit_id: str = Form(...),
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    res = await db.execute(
        select(Visit)
        .where(Visit.id == visit_id)
        .options(selectinload(Visit.ecg_record), selectinload(Visit.patient))
    )
    visit = res.scalar_one_or_none()
    if not visit:
        raise HTTPException(status_code=404, detail="Visit encounter not found.")
    ensure_patient_access(visit.patient, current_user)

    contents = await file.read()
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Uploaded ECG file is empty.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded ECG file exceeds 10 MB limit.")

    # Save to disk using sanitized filename
    safe_name = Path(file.filename or "ecg.csv").name
    file_path = UPLOAD_DIR / f"ecg_{visit_id}_{safe_name}"
    file_path.write_bytes(contents)

    try:
        proc_signal, metadata = load_ecg_from_bytes(contents, safe_name)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Failed to process ECG signal: {str(e)}")

    ecg = visit.ecg_record
    if not ecg:
        ecg = ECGRecord(visit_id=visit.id)
        db.add(ecg)

    ecg.signal_file_url = str(file_path.name)
    ecg.sampling_rate = metadata["sampling_rate"]
    ecg.estimated_heart_rate = metadata["estimated_heart_rate"]
    ecg.signal_quality = metadata["quality"]
    ecg.signal_preview_data = proc_signal.tolist()

    await db.commit()
    await db.refresh(ecg)

    return ECGUploadResponse(
        id=ecg.id,
        visit_id=visit.id,
        sampling_rate=ecg.sampling_rate,
        estimated_heart_rate=ecg.estimated_heart_rate,
        signal_quality=ecg.signal_quality,
        preview_samples=proc_signal[:250].tolist(),  # First 2.5 seconds
    )


@router.post("/simulate", response_model=ECGUploadResponse)
async def simulate_ecg(
    visit_id: str = Form(...),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """1-Click demonstration generator: generates a realistic synthetic 10-second ECG waveform."""
    res = await db.execute(
        select(Visit)
        .where(Visit.id == visit_id)
        .options(selectinload(Visit.ecg_record), selectinload(Visit.patient))
    )
    visit = res.scalar_one_or_none()
    if not visit:
        raise HTTPException(status_code=404, detail="Visit encounter not found.")
    ensure_patient_access(visit.patient, current_user)

    raw_ecg = generate_synthetic_ecg(duration_sec=10, sampling_rate=100)
    proc_signal, metadata = preprocess_ecg(raw_ecg)

    ecg = visit.ecg_record
    if not ecg:
        ecg = ECGRecord(visit_id=visit.id)
        db.add(ecg)

    ecg.signal_file_url = "synthetic_simulated_lead1.csv"
    ecg.sampling_rate = metadata["sampling_rate"]
    ecg.estimated_heart_rate = metadata["estimated_heart_rate"]
    ecg.signal_quality = metadata["quality"]
    ecg.signal_preview_data = proc_signal.tolist()

    await db.commit()
    await db.refresh(ecg)

    return ECGUploadResponse(
        id=ecg.id,
        visit_id=visit.id,
        sampling_rate=ecg.sampling_rate,
        estimated_heart_rate=ecg.estimated_heart_rate,
        signal_quality=ecg.signal_quality,
        preview_samples=proc_signal[:250].tolist(),
    )
