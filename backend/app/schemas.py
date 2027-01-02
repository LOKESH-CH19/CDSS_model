"""
Pydantic v2 Request/Response Schemas for API contracts.
"""
from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, EmailStr, Field


# Auth Schemas
class UserLogin(BaseModel):
    email: EmailStr
    password: str


class UserRegister(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=6, max_length=72, description="Minimum 6 characters")
    name: str = Field(..., min_length=2, max_length=120)
    role: str = "doctor"


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_email: str
    user_name: Optional[str] = None


# Patient Schemas
class PatientCreate(BaseModel):
    name: str = Field(..., min_length=1, json_schema_extra={"example": "Robert Chen"})
    age: int = Field(..., ge=1, le=120, json_schema_extra={"example": 58})
    sex: str = Field(..., json_schema_extra={"example": "M"})  # 'M' or 'F'
    medical_record_number: Optional[str] = "MRN-10023"


class PatientResponse(BaseModel):
    id: str
    name: str
    age: int
    sex: str
    medical_record_number: Optional[str]
    created_at: datetime
    active_visit_id: Optional[str] = None

    model_config = ConfigDict(from_attributes=True)


# Vitals / Assessment Schemas
class VitalsInput(BaseModel):
    patient_id: str
    systolic_bp: int = Field(130, ge=60, le=260, description="Resting blood pressure (mmHg)")
    diastolic_bp: Optional[int] = Field(85, ge=40, le=160)
    chol: Optional[float] = Field(215.0, description="Serum cholesterol (mg/dL)")
    thalach: Optional[float] = Field(145.0, description="Max heart rate achieved")
    oldpeak: Optional[float] = Field(1.2, description="ST depression induced by exercise")
    cp: Optional[int] = Field(2, ge=1, le=4, description="Chest pain type 1..4")
    fbs: Optional[int] = Field(0, ge=0, le=1, description="Fasting blood sugar > 120 mg/dL (1=True, 0=False)")
    restecg: Optional[int] = Field(0, ge=0, le=2, description="Resting ECG results 0..2")
    exang: Optional[int] = Field(0, ge=0, le=1, description="Exercise induced angina")
    slope: Optional[int] = Field(1, ge=1, le=3, description="Slope of peak exercise ST segment")
    ca: Optional[float] = Field(0.0, ge=0.0, le=3.0, description="Number of major vessels (0-3)")
    thal: Optional[float] = Field(3.0, description="Thalassemia 3=normal, 6=fixed, 7=reversable")
    smoking: Optional[bool] = False
    diabetes: Optional[bool] = False
    family_history: Optional[bool] = False
    notes: Optional[str] = None


class AssessmentCreateResponse(BaseModel):
    visit_id: str
    patient_id: str
    status: str = "vitals_recorded"
    modalities_available: List[str]


# Blood Report Schemas
class BloodReportUpdate(BaseModel):
    visit_id: str
    total_cholesterol: Optional[float] = None
    ldl: Optional[float] = None
    hdl: Optional[float] = None
    triglycerides: Optional[float] = None
    glucose: Optional[float] = None
    hba1c: Optional[float] = None
    crp: Optional[float] = None


class BloodReportResponse(BaseModel):
    id: str
    visit_id: str
    extraction_method: str
    values: Dict[str, Any]
    warnings: List[str]
    is_confirmed: bool = True


# ECG Schemas
class ECGUploadResponse(BaseModel):
    id: str
    visit_id: str
    sampling_rate: int
    estimated_heart_rate: float
    signal_quality: str
    preview_samples: List[float]


# Risk Prediction Schemas
class PredictRequest(BaseModel):
    visit_id: str


class TopFactor(BaseModel):
    feature: str
    contribution: float
    direction: str = "increases_risk"
    shap_value: Optional[float] = None


class ECGSaliencyInfo(BaseModel):
    has_ecg: bool = False
    attribution_summary: Optional[str] = None
    peak_window_sec: Optional[str] = None
    peak_sample_index: Optional[int] = None
    sampled_saliency: List[float] = []


class PredictResponse(BaseModel):
    prediction_id: str
    visit_id: str
    patient_name: str
    patient_age: int
    patient_sex: str
    risk_level: str  # 'Low', 'Moderate', 'High'
    probability: float  # [0, 1]
    confidence: float   # [0, 1]
    modalities_used: List[str]
    modalities_missing: List[str]
    modality_weights: Dict[str, float]
    top_factors: List[TopFactor]
    ecg_saliency: Optional[ECGSaliencyInfo] = None
    recommendations: List[str]
    model_version: str
    data_mode: str = "synthetic_paired_demo"
    mask_key: Optional[str] = None
    calibration_temp: Optional[float] = None
    operating_threshold: Optional[float] = None
    recommended_next_test: Optional[str] = None
    triage_priority: Optional[str] = None
    created_at: datetime
    disclaimer: str = (
        "This is an educational decision-support research prototype, NOT a medical diagnosis. "
        "All predictions require comprehensive evaluation by a qualified medical professional."
    )


# Patient History Response
class AssessmentHistoryItem(BaseModel):
    prediction_id: str
    visit_id: str
    visit_date: datetime
    risk_level: str
    probability: float
    confidence: float
    modalities_used: List[str]
    modalities_missing: List[str]
    recommendations_count: int
