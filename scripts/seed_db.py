"""
Database Seeding Script.
Initializes default doctor account, model version metadata, and demo patient records.
"""
import asyncio
import json
import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.core.security import get_password_hash
from backend.app.db import AsyncSessionLocal, Base, engine
from backend.app.models import BloodReport, ECGRecord, ModelVersion, Patient, PatientVitals, User, Visit
from ml.pipelines.ecg_pipeline import generate_synthetic_ecg, preprocess_ecg

METADATA_DIR = REPO_ROOT / "models" / "metadata"


async def seed():
    print("Initializing database tables...")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with AsyncSessionLocal() as session:
        # 1. Doctor User
        from sqlalchemy import select
        res = await session.execute(select(User).where(User.email == "doctor@hospital.org"))
        user = res.scalar_one_or_none()
        if not user:
            user = User(
                email="doctor@hospital.org",
                hashed_password=get_password_hash("doctor123"),
                name="Dr. Eleanor Vance, MD",
                role="doctor",
            )
            session.add(user)
            await session.flush()
            print("Created default doctor: doctor@hospital.org / doctor123")

        # 2. Model Version
        meta = {}
        meta_file = METADATA_DIR / "fusion_metrics.json"
        if meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))

        res_mv = await session.execute(select(ModelVersion).where(ModelVersion.version == "fusion-v1.0"))
        mv = res_mv.scalar_one_or_none()
        if not mv:
            mv = ModelVersion(
                model_name="Adaptive Multimodal CDSS",
                version="fusion-v1.0",
                dataset_version="UCI Cleveland + PTB-XL Aligned",
                metrics=meta,
            )
            session.add(mv)
            await session.flush()
            print("Recorded model version fusion-v1.0")

        # 3. Patient A: Robert Chen (High risk, full modalities available)
        res_p1 = await session.execute(select(Patient).where(Patient.name == "Robert Chen"))
        p1 = res_p1.scalar_one_or_none()
        if not p1:
            p1 = Patient(
                name="Robert Chen",
                age=62,
                sex="M",
                medical_record_number="MRN-88412",
                created_by=user.id,
            )
            session.add(p1)
            await session.flush()

            v1 = Visit(patient_id=p1.id, notes="Follow-up cardiovascular evaluation for chest tightness.")
            session.add(v1)
            await session.flush()

            vitals1 = PatientVitals(
                visit_id=v1.id,
                systolic_bp=152,
                diastolic_bp=94,
                chol=245.0,
                thalach=138.0,
                oldpeak=2.2,
                cp=3,
                fbs=1,
                restecg=1,
                exang=1,
                slope=2,
                ca=2.0,
                thal=7.0,
                smoking=True,
                diabetes=True,
                family_history=True,
            )
            session.add(vitals1)

            blood1 = BloodReport(
                visit_id=v1.id,
                total_cholesterol=245.0,
                ldl=165.0,
                hdl=35.0,
                triglycerides=210.0,
                glucose=135.0,
                hba1c=6.8,
                crp=4.5,
                source_file_url="sample_blood_report_high_risk.pdf",
                extraction_method="native_text",
                is_confirmed_by_doctor=True,
            )
            session.add(blood1)

            raw_ecg = generate_synthetic_ecg(duration_sec=10, sampling_rate=100)
            proc_ecg, ecg_meta = preprocess_ecg(raw_ecg)
            ecg1 = ECGRecord(
                visit_id=v1.id,
                signal_file_url="sample_ecg_ischemic_lead1.csv",
                sampling_rate=100,
                estimated_heart_rate=88.0,
                signal_quality="good",
                signal_preview_data=proc_ecg.tolist(),
            )
            session.add(ecg1)
            print("Seeded Patient A (Robert Chen) with complete multimodal data.")

        # 4. Patient B: Sarah Jenkins (Moderate risk, Blood report present, ECG DELIBERATELY MISSING)
        res_p2 = await session.execute(select(Patient).where(Patient.name == "Sarah Jenkins"))
        p2 = res_p2.scalar_one_or_none()
        if not p2:
            p2 = Patient(
                name="Sarah Jenkins",
                age=55,
                sex="F",
                medical_record_number="MRN-77309",
                created_by=user.id,
            )
            session.add(p2)
            await session.flush()

            v2 = Visit(patient_id=p2.id, notes="Routine executive health checkup; ECG not yet performed.")
            session.add(v2)
            await session.flush()

            vitals2 = PatientVitals(
                visit_id=v2.id,
                systolic_bp=134,
                diastolic_bp=86,
                chol=205.0,
                thalach=148.0,
                oldpeak=0.6,
                cp=1,
                fbs=0,
                restecg=0,
                exang=0,
                slope=1,
                ca=0.0,
                thal=3.0,
                smoking=False,
                diabetes=False,
                family_history=True,
            )
            session.add(vitals2)

            blood2 = BloodReport(
                visit_id=v2.id,
                total_cholesterol=205.0,
                ldl=125.0,
                hdl=48.0,
                triglycerides=145.0,
                glucose=98.0,
                hba1c=5.5,
                crp=1.2,
                source_file_url="sample_blood_report_moderate.pdf",
                extraction_method="native_text",
                is_confirmed_by_doctor=True,
            )
            session.add(blood2)
            # ECG is deliberately omitted for Patient B
            print("Seeded Patient B (Sarah Jenkins) with Missing ECG showcase scenario.")

        # 5. Patient C: David Miller (Vitals only, baseline intake)
        res_p3 = await session.execute(select(Patient).where(Patient.name == "David Miller"))
        p3 = res_p3.scalar_one_or_none()
        if not p3:
            p3 = Patient(
                name="David Miller",
                age=48,
                sex="M",
                medical_record_number="MRN-66105",
                created_by=user.id,
            )
            session.add(p3)
            await session.flush()

            v3 = Visit(patient_id=p3.id, notes="New patient registration. Blood labs and ECG pending.")
            session.add(v3)
            await session.flush()

            vitals3 = PatientVitals(
                visit_id=v3.id,
                systolic_bp=124,
                diastolic_bp=80,
                chol=190.0,
                thalach=158.0,
                oldpeak=0.2,
                cp=1,
                fbs=0,
                restecg=0,
                exang=0,
                slope=1,
                ca=0.0,
                thal=3.0,
                smoking=False,
                diabetes=False,
                family_history=False,
            )
            session.add(vitals3)
            print("Seeded Patient C (David Miller) with Vitals-only intake.")

        await session.commit()
    print("Database seeding completed successfully!")


if __name__ == "__main__":
    asyncio.run(seed())
