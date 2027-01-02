/**
 * API Client for Adaptive Multimodal CDSS FastAPI Backend.
 */

export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

function getAuthHeader(): Record<string, string> {
  const token = localStorage.getItem('cdss_token');
  if (token) {
    return { Authorization: `Bearer ${token}` };
  }
  return {};
}

export async function apiRequest<T>(endpoint: string, options: RequestInit = {}): Promise<T> {
  const url = `${API_BASE_URL}${endpoint}`;
  const headers: Record<string, string> = {
    ...getAuthHeader(),
    ...(options.headers as Record<string, string> | undefined),
  };

  let response: Response;
  try {
    response = await fetch(url, {
      ...options,
      headers,
    });
  } catch {
    throw new Error(`Cannot reach backend API at ${API_BASE_URL}. Make sure FastAPI is running on port 8000.`);
  }

  if (!response.ok) {
    if (
      response.status === 401 &&
      !endpoint.startsWith('/auth/login') &&
      !endpoint.startsWith('/auth/register')
    ) {
      localStorage.removeItem('cdss_token');
      localStorage.removeItem('cdss_user');
      window.dispatchEvent(new Event('cdss:unauthorized'));
    }
    let errorDetail = `Request failed (${response.status})`;
    try {
      const errJson = await response.json();
      if (typeof errJson.detail === 'string') {
        errorDetail = errJson.detail;
      } else if (Array.isArray(errJson.detail) && errJson.detail[0]?.msg) {
        errorDetail = errJson.detail[0].msg;
      }
    } catch {
      // non-JSON error body
    }
    throw new Error(errorDetail);
  }

  return response.json();
}

// Health check
export async function checkHealth(): Promise<{ status: string; service: string; environment: string }> {
  return apiRequest('/health');
}

// Auth API
export interface AuthUser {
  id?: string;
  email: string;
  name: string;
  role?: string;
}

export async function login(email: string, password: string) {
  const res = await apiRequest<{ access_token: string; user_email: string; user_name: string }>('/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password }),
  });
  localStorage.setItem('cdss_token', res.access_token);
  localStorage.setItem('cdss_user', JSON.stringify({ email: res.user_email, name: res.user_name || res.user_email }));
  return res;
}

export async function registerDoctor(name: string, email: string, password: string) {
  const res = await apiRequest<{ access_token: string; user_email: string; user_name: string }>('/auth/register', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, email, password, role: 'doctor' }),
  });
  localStorage.setItem('cdss_token', res.access_token);
  localStorage.setItem('cdss_user', JSON.stringify({ email: res.user_email, name: res.user_name || name }));
  return res;
}

export async function fetchMe(): Promise<{ id: string; email: string; name: string; role: string }> {
  return apiRequest('/auth/me');
}

export function getAuthToken(): string | null {
  return localStorage.getItem('cdss_token');
}

export function getCurrentUser(): AuthUser | null {
  const raw = localStorage.getItem('cdss_user');
  if (!raw) return null;
  try {
    return JSON.parse(raw);
  } catch {
    return null;
  }
}

export function logout() {
  localStorage.removeItem('cdss_token');
  localStorage.removeItem('cdss_user');
}

// Patient API
export interface PatientItem {
  id: string;
  name: string;
  age: number;
  sex: string;
  medical_record_number?: string;
  created_at: string;
  active_visit_id?: string;
}

export interface PatientDetailVisit {
  visit_id: string;
  visit_date: string;
  notes?: string;
  modalities: {
    patient: boolean;
    blood: boolean;
    ecg: boolean;
  };
  latest_prediction: {
    id: string;
    risk_level: 'Low' | 'Moderate' | 'High';
    probability: number;
    confidence: number;
    created_at: string;
  } | null;
}

export interface PatientDetail {
  id: string;
  name: string;
  age: number;
  sex: string;
  medical_record_number?: string;
  created_at: string;
  visits: PatientDetailVisit[];
}

export async function fetchPatients(): Promise<PatientItem[]> {
  return apiRequest<PatientItem[]>('/patients');
}

export async function createPatient(data: {
  name: string;
  age: number;
  sex: string;
  medical_record_number?: string;
}) {
  return apiRequest<PatientItem>('/patients', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });
}

export async function seedDemoPatients(): Promise<{ created: string[]; count: number }> {
  return apiRequest<{ created: string[]; count: number }>('/patients/seed-demo', {
    method: 'POST',
  });
}

export async function fetchPatientDetail(patientId: string): Promise<PatientDetail> {
  return apiRequest<PatientDetail>(`/patients/${patientId}`);
}

export interface HistoryItem {
  prediction_id: string;
  visit_id: string;
  visit_date: string;
  risk_level: 'Low' | 'Moderate' | 'High';
  probability: number;
  confidence: number;
  modalities_used: string[];
  modalities_missing: string[];
  recommendations_count: number;
}

export async function fetchPatientHistory(patientId: string): Promise<HistoryItem[]> {
  return apiRequest<HistoryItem[]>(`/patients/${patientId}/history`);
}

// Assessment & Vitals API
export interface AssessmentDetail {
  visit_id: string;
  visit_date: string;
  patient: {
    id: string;
    name: string;
    age: number;
    sex: string;
    medical_record_number?: string;
  };
  vitals: {
    systolic_bp: number;
    diastolic_bp: number;
    chol: number;
    thalach: number;
    oldpeak: number;
    cp: number;
    fbs: number;
    restecg: number;
    exang: number;
    slope: number;
    ca: number;
    thal: number;
    smoking?: boolean;
    diabetes?: boolean;
    family_history?: boolean;
  } | null;
  blood_report: {
    total_cholesterol: number | null;
    ldl: number | null;
    hdl: number | null;
    triglycerides: number | null;
    glucose: number | null;
    hba1c: number | null;
    crp: number | null;
    extraction_method: string;
    is_confirmed: boolean;
  } | null;
  ecg_record: {
    sampling_rate: number;
    estimated_heart_rate: number;
    signal_quality: string;
    preview_samples: number[];
  } | null;
  prediction: {
    id: string;
    risk_level: 'Low' | 'Moderate' | 'High';
    probability: number;
    confidence: number;
    created_at: string;
  } | null;
  modalities_status: {
    patient: boolean;
    blood: boolean;
    ecg: boolean;
  };
}

export async function recordVitals(data: Record<string, unknown>) {
  return apiRequest<{ visit_id: string; patient_id: string; modalities_available: string[] }>('/assessments', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });
}

export async function fetchAssessmentDetail(visitId: string): Promise<AssessmentDetail> {
  return apiRequest<AssessmentDetail>(`/assessment/${visitId}`);
}

// Blood Report API
export async function uploadBloodReport(visitId: string, file: File) {
  const formData = new FormData();
  formData.append('visit_id', visitId);
  formData.append('file', file);

  return apiRequest('/blood-report/upload', {
    method: 'POST',
    body: formData,
  });
}

export async function confirmBloodValues(visitId: string, values: Record<string, number | null>) {
  return apiRequest('/blood-report/confirm', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ visit_id: visitId, ...values }),
  });
}

// ECG API
export async function uploadECG(visitId: string, file: File) {
  const formData = new FormData();
  formData.append('visit_id', visitId);
  formData.append('file', file);

  return apiRequest('/ecg/upload', {
    method: 'POST',
    body: formData,
  });
}

export async function simulateECG(visitId: string) {
  const formData = new FormData();
  formData.append('visit_id', visitId);

  return apiRequest('/ecg/simulate', {
    method: 'POST',
    body: formData,
  });
}

// Risk Prediction API
export interface TopFactor {
  feature: string;
  contribution: number;
  direction: string;
  shap_value?: number | null;
}

export interface ECGSaliencyInfo {
  has_ecg: boolean;
  attribution_summary?: string | null;
  peak_window_sec?: string | null;
  peak_sample_index?: number | null;
  sampled_saliency?: number[];
}

export interface PredictResult {
  prediction_id: string;
  visit_id: string;
  patient_name: string;
  patient_age: number;
  patient_sex: string;
  risk_level: 'Low' | 'Moderate' | 'High';
  probability: number;
  confidence: number;
  modalities_used: string[];
  modalities_missing: string[];
  modality_weights: Record<string, number>;
  top_factors: TopFactor[];
  ecg_saliency?: ECGSaliencyInfo | null;
  recommendations: string[];
  model_version: string;
  data_mode?: string;
  mask_key?: string | null;
  calibration_temp?: number | null;
  operating_threshold?: number | null;
  recommended_next_test?: string | null;
  triage_priority?: string | null;
  created_at: string;
  disclaimer: string;
}

function normalizePrediction(raw: any): PredictResult {
  const patient = raw.patient || {};
  return {
    prediction_id: raw.prediction_id,
    visit_id: raw.visit_id,
    patient_name: raw.patient_name ?? patient.name ?? 'Unknown Patient',
    patient_age: raw.patient_age ?? patient.age ?? 0,
    patient_sex: raw.patient_sex ?? patient.sex ?? '',
    risk_level: raw.risk_level,
    probability: Number(raw.probability ?? 0),
    confidence: Number(raw.confidence ?? 0),
    modalities_used: Array.isArray(raw.modalities_used) ? raw.modalities_used : [],
    modalities_missing: Array.isArray(raw.modalities_missing) ? raw.modalities_missing : [],
    modality_weights: raw.modality_weights || { patient: 0, blood: 0, ecg: 0 },
    top_factors: Array.isArray(raw.top_factors) ? raw.top_factors : [],
    ecg_saliency: raw.ecg_saliency || null,
    recommendations: Array.isArray(raw.recommendations) ? raw.recommendations : [],
    model_version: raw.model_version || 'fusion-v1.0',
    data_mode: raw.data_mode || 'synthetic_paired_demo',
    mask_key: raw.mask_key ?? null,
    calibration_temp: raw.calibration_temp ?? null,
    operating_threshold: raw.operating_threshold ?? null,
    recommended_next_test: raw.recommended_next_test ?? null,
    triage_priority: raw.triage_priority ?? null,
    created_at: raw.created_at,
    disclaimer:
      raw.disclaimer ||
      'This is an educational decision-support research prototype, NOT a medical diagnosis. All predictions require evaluation by a qualified medical professional.',
  };
}

export async function predictRisk(visitId: string): Promise<PredictResult> {
  const raw = await apiRequest<any>('/risk/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ visit_id: visitId }),
  });
  return normalizePrediction(raw);
}

export async function fetchPredictionDetail(predictionId: string): Promise<PredictResult> {
  const raw = await apiRequest<any>(`/risk/prediction/${predictionId}`);
  return normalizePrediction(raw);
}

// Model Information API
export async function fetchModelInfo() {
  return apiRequest<any>('/model/info');
}
