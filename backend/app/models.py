"""
SQLAlchemy 2.0 Declarative Models matching the Database Schema in Section 17 of Build Manual.
"""
import uuid
from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import relationship
from backend.app.db import Base


def generate_uuid() -> str:
    return str(uuid.uuid4())


class User(Base):
    __tablename__ = "users"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    email = Column(String(255), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    name = Column(String(255), nullable=True, default="Dr. Clinician")
    role = Column(String(50), nullable=False, default="doctor")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    patients = relationship("Patient", back_populates="doctor")


class Patient(Base):
    __tablename__ = "patients"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    created_by = Column(String(36), ForeignKey("users.id"), nullable=True)
    name = Column(String(255), nullable=False)
    age = Column(Integer, nullable=False)
    sex = Column(String(10), nullable=False)  # 'M', 'F', or '1', '0'
    medical_record_number = Column(String(50), nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    doctor = relationship("User", back_populates="patients")
    visits = relationship("Visit", back_populates="patient", cascade="all, delete-orphan", order_by="desc(Visit.visit_date)")


class Visit(Base):
    __tablename__ = "visits"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    patient_id = Column(String(36), ForeignKey("patients.id", ondelete="CASCADE"), nullable=False, index=True)
    visit_date = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    notes = Column(Text, nullable=True)

    patient = relationship("Patient", back_populates="visits")
    vitals = relationship("PatientVitals", back_populates="visit", uselist=False, cascade="all, delete-orphan")
    blood_report = relationship("BloodReport", back_populates="visit", uselist=False, cascade="all, delete-orphan")
    ecg_record = relationship("ECGRecord", back_populates="visit", uselist=False, cascade="all, delete-orphan")
    predictions = relationship("RiskPrediction", back_populates="visit", cascade="all, delete-orphan", order_by="desc(RiskPrediction.created_at)")


class PatientVitals(Base):
    __tablename__ = "patient_vitals"

    visit_id = Column(String(36), ForeignKey("visits.id", ondelete="CASCADE"), primary_key=True)
    systolic_bp = Column(Integer, nullable=True)      # trestbps
    diastolic_bp = Column(Integer, nullable=True)
    chol = Column(Float, nullable=True)               # serum cholesterol
    thalach = Column(Float, nullable=True)            # max heart rate
    oldpeak = Column(Float, nullable=True)            # ST depression
    cp = Column(Integer, nullable=True, default=1)    # chest pain type 1..4
    fbs = Column(Integer, nullable=True, default=0)   # fasting blood sugar > 120 (1/0)
    restecg = Column(Integer, nullable=True, default=0) # resting ECG summary 0..2
    exang = Column(Integer, nullable=True, default=0) # exercise induced angina
    slope = Column(Integer, nullable=True, default=1) # slope of peak exercise ST segment
    ca = Column(Float, nullable=True, default=0.0)    # number of major vessels
    thal = Column(Float, nullable=True, default=3.0)  # thalassemia
    smoking = Column(Boolean, nullable=True, default=False)
    diabetes = Column(Boolean, nullable=True, default=False)
    family_history = Column(Boolean, nullable=True, default=False)

    visit = relationship("Visit", back_populates="vitals")


class BloodReport(Base):
    __tablename__ = "blood_reports"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    visit_id = Column(String(36), ForeignKey("visits.id", ondelete="CASCADE"), nullable=False, index=True)
    total_cholesterol = Column(Float, nullable=True)
    ldl = Column(Float, nullable=True)
    hdl = Column(Float, nullable=True)
    triglycerides = Column(Float, nullable=True)
    glucose = Column(Float, nullable=True)
    hba1c = Column(Float, nullable=True)
    crp = Column(Float, nullable=True)
    source_file_url = Column(Text, nullable=True)
    extraction_method = Column(String(50), nullable=True, default="native_text")
    raw_extracted_json = Column(JSON, nullable=True)
    is_confirmed_by_doctor = Column(Boolean, default=True)

    visit = relationship("Visit", back_populates="blood_report")


class ECGRecord(Base):
    __tablename__ = "ecg_records"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    visit_id = Column(String(36), ForeignKey("visits.id", ondelete="CASCADE"), nullable=False, index=True)
    signal_file_url = Column(Text, nullable=True)
    sampling_rate = Column(Integer, default=100)
    estimated_heart_rate = Column(Float, nullable=True)
    signal_quality = Column(String(50), default="good")
    leads_detected = Column(Integer, default=1)
    signal_preview_data = Column(JSON, nullable=True)  # Downsampled points for UI charting

    visit = relationship("Visit", back_populates="ecg_record")


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    model_name = Column(String(100), nullable=False)
    version = Column(String(50), nullable=False)
    trained_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    dataset_version = Column(String(100), nullable=True)
    metrics = Column(JSON, nullable=True)

    predictions = relationship("RiskPrediction", back_populates="model_version")


class RiskPrediction(Base):
    __tablename__ = "risk_predictions"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    visit_id = Column(String(36), ForeignKey("visits.id", ondelete="CASCADE"), nullable=False, index=True)
    model_version_id = Column(String(36), ForeignKey("model_versions.id"), nullable=True)
    risk_level = Column(String(20), nullable=False)      # 'Low', 'Moderate', 'High'
    probability = Column(Float, nullable=False)          # Model probability [0, 1]
    confidence = Column(Float, nullable=True)            # Temperature scaled certainty [0, 1]
    modalities_used = Column(JSON, nullable=False)       # ["patient", "blood", ...]
    modalities_missing = Column(JSON, nullable=False)    # ["ecg"]
    modality_weights = Column(JSON, nullable=True)       # {"patient": 0.45, "blood": 0.55}
    top_factors = Column(JSON, nullable=True)            # [{"feature": "ldl", "contribution": 0.18}]
    ecg_saliency = Column(JSON, nullable=True)           # Saliency profile for ECG waveform
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    visit = relationship("Visit", back_populates="predictions")
    model_version = relationship("ModelVersion", back_populates="predictions")
    recommendations = relationship("Recommendation", back_populates="prediction", cascade="all, delete-orphan")


class Recommendation(Base):
    __tablename__ = "recommendations"

    id = Column(String(36), primary_key=True, default=generate_uuid)
    prediction_id = Column(String(36), ForeignKey("risk_predictions.id", ondelete="CASCADE"), nullable=False, index=True)
    text = Column(Text, nullable=False)

    prediction = relationship("RiskPrediction", back_populates="recommendations")
