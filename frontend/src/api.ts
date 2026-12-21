/**
 * API Client for Adaptive Multimodal CDSS FastAPI Backend.
 */

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

function getAuthHeader(): Record<string, string> {
  const token = localStorage.getItem('cdss_token');
  if (token) {
    return { Authorization: `Bearer ${token}` };
  }
  return {};
}

export async function apiRequest<T>(endpoint: string, options: RequestInit = {}): Promise<T> {
  const url = `${API_BASE_URL}${endpoint}`;
  const headers = {
    ...getAuthHeader(),
    ...options.headers,
  };

  const response = await fetch(url, {
    ...options,
    headers,
  });

  if (!response.ok) {
    let errorDetail = 'API request failed';
    try {
      const errJson = await response.json();
      errorDetail = errJson.detail || errorDetail;
    } catch {
      // raw error
    }
    throw new Error(errorDetail);
  }

  return response.json();
}

// Auth API
export async function login(email: string, password: string) {
  const res = await apiRequest<{ access_token: string; user_email: string; user_name: string }>('/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password }),
  });
  localStorage.setItem('cdss_token', res.access_token);
  localStorage.setItem('cdss_user', JSON.stringify({ email: res.user_email, name: res.user_name }));
  return res;
}

export function getCurrentUser() {
  const raw = localStorage.getItem('cdss_user');
  if (raw) {
    try { return JSON.parse(raw); } catch { return null; }
  }
  return { name: 'Dr. Eleanor Vance, MD', email: 'doctor@hospital.org' };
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

export async function fetchPatients(): Promise<PatientItem[]> {
  return apiRequest<PatientItem[]>('/patients');
}

export async function createPatient(data: { name: string; age: number; sex: string; medical_record_number?: string }) {
  return apiRequest<PatientItem>('/patients', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });
}

export async function fetchPatientDetail(patientId: string) {
  return apiRequest<any>(`/patients/${patientId}`);
}

export async function fetchPatientHistory(patientId: string) {
  return apiRequest<any[]>(`/patients/${patientId}/history`);
}

// Assessment & Vitals API
export async function recordVitals(data: any) {
  return apiRequest<{ visit_id: string; patient_id: string; modalities_available: string[] }>('/assessments', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });
}

export async function fetchAssessmentDetail(visitId: string) {
  return apiRequest<any>(`/assessment/${visitId}`);
}

// Blood Report API
export async function uploadBloodReport(visitId: string, file: File) {
  const formData = new FormData();
  formData.append('visit_id', visitId);
  formData.append('file', file);

  const url = `${API_BASE_URL}/blood-report/upload`;
  const res = await fetch(url, {
    method: 'POST',
    headers: getAuthHeader(),
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || 'Blood report upload failed');
  }
  return res.json();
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

  const url = `${API_BASE_URL}/ecg/upload`;
  const res = await fetch(url, {
    method: 'POST',
    headers: getAuthHeader(),
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || 'ECG upload failed');
  }
  return res.json();
}

export async function simulateECG(visitId: string) {
  const formData = new FormData();
  formData.append('visit_id', visitId);

  const url = `${API_BASE_URL}/ecg/simulate`;
  const res = await fetch(url, {
    method: 'POST',
    headers: getAuthHeader(),
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || 'ECG simulation failed');
  }
  return res.json();
}

// Risk Prediction API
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
  top_factors: Array<{ feature: string; contribution: number; direction: string }>;
  recommendations: string[];
  model_version: string;
  created_at: string;
  disclaimer: string;
}

export async function predictRisk(visitId: string): Promise<PredictResult> {
  return apiRequest<PredictResult>('/risk/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ visit_id: visitId }),
  });
}

export async function fetchPredictionDetail(predictionId: string): Promise<PredictResult> {
  return apiRequest<PredictResult>(`/risk/prediction/${predictionId}`);
}

// Model Information API
export async function fetchModelInfo() {
  return apiRequest<any>('/model/info');
}
