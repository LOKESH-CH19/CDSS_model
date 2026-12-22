import React, { useCallback, useEffect, useState } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  FileText,
  Heart,
  Sliders,
  Sparkles,
  Upload,
  Waves,
} from 'lucide-react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  AssessmentDetail,
  confirmBloodValues,
  fetchAssessmentDetail,
  predictRisk,
  recordVitals,
  simulateECG,
  uploadBloodReport,
  uploadECG,
} from '../api';
import { useToast } from '../components/Toast';

function analyteStatus(key: string, value: number | null): { label: string; cls: string } {
  if (value === null || value === undefined) return { label: 'N/A', cls: 'badge-slate' };
  switch (key) {
    case 'total_cholesterol':
      return value < 200
        ? { label: 'Desirable', cls: 'badge-emerald' }
        : value < 240
        ? { label: 'Borderline', cls: 'badge-amber' }
        : { label: 'High', cls: 'badge-rose' };
    case 'ldl':
      return value < 100
        ? { label: 'Optimal', cls: 'badge-emerald' }
        : value < 160
        ? { label: 'Elevated', cls: 'badge-amber' }
        : { label: 'High', cls: 'badge-rose' };
    case 'hdl':
      return value >= 50
        ? { label: 'Protective', cls: 'badge-emerald' }
        : value >= 40
        ? { label: 'Borderline', cls: 'badge-amber' }
        : { label: 'Low', cls: 'badge-rose' };
    case 'triglycerides':
      return value < 150
        ? { label: 'Normal', cls: 'badge-emerald' }
        : value < 200
        ? { label: 'Borderline', cls: 'badge-amber' }
        : { label: 'High', cls: 'badge-rose' };
    case 'glucose':
      return value < 100
        ? { label: 'Normal', cls: 'badge-emerald' }
        : value < 126
        ? { label: 'Impaired', cls: 'badge-amber' }
        : { label: 'High', cls: 'badge-rose' };
    case 'hba1c':
      return value < 5.7
        ? { label: 'Normal', cls: 'badge-emerald' }
        : value < 6.5
        ? { label: 'Prediabetes', cls: 'badge-amber' }
        : { label: 'Elevated', cls: 'badge-rose' };
    case 'crp':
      return value < 1.0
        ? { label: 'Low', cls: 'badge-emerald' }
        : value < 3.0
        ? { label: 'Moderate', cls: 'badge-amber' }
        : { label: 'High', cls: 'badge-rose' };
    default:
      return { label: 'Recorded', cls: 'badge-slate' };
  }
}

export const AssessmentView: React.FC = () => {
  const { visitId } = useParams<{ visitId: string }>();
  const navigate = useNavigate();
  const { showToast } = useToast();

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [assessment, setAssessment] = useState<AssessmentDetail | null>(null);
  const [activeTab, setActiveTab] = useState<'vitals' | 'blood' | 'ecg'>('vitals');

  const [savingVitals, setSavingVitals] = useState(false);
  const [bloodUploading, setBloodUploading] = useState(false);
  const [ecgUploading, setEcgUploading] = useState(false);
  const [predicting, setPredicting] = useState(false);

  const [vitals, setVitals] = useState({
    systolic_bp: 138,
    diastolic_bp: 88,
    chol: 220,
    thalach: 152,
    oldpeak: 1.2,
    cp: 2,
    fbs: 0,
    restecg: 0,
    exang: 0,
    slope: 1,
    ca: 0,
    thal: 3,
    smoking: false,
    diabetes: false,
    family_history: false,
  });

  const [bloodManual, setBloodManual] = useState({
    total_cholesterol: 210,
    ldl: 130,
    hdl: 45,
    triglycerides: 150,
    glucose: 100,
    hba1c: 5.6,
    crp: 1.5,
  });

  const loadAssessment = useCallback(async (id: string) => {
    try {
      setLoading(true);
      setError(null);
      const data = await fetchAssessmentDetail(id);
      setAssessment(data);
      if (data.vitals) {
        setVitals({
          systolic_bp: data.vitals.systolic_bp ?? 135,
          diastolic_bp: data.vitals.diastolic_bp ?? 85,
          chol: data.vitals.chol ?? 220,
          thalach: data.vitals.thalach ?? 150,
          oldpeak: data.vitals.oldpeak ?? 1.0,
          cp: data.vitals.cp ?? 1,
          fbs: data.vitals.fbs ?? 0,
          restecg: data.vitals.restecg ?? 0,
          exang: data.vitals.exang ?? 0,
          slope: data.vitals.slope ?? 1,
          ca: data.vitals.ca ?? 0,
          thal: data.vitals.thal ?? 3,
          smoking: Boolean(data.vitals.smoking),
          diabetes: Boolean(data.vitals.diabetes),
          family_history: Boolean(data.vitals.family_history),
        });
      }
      if (data.blood_report) {
        setBloodManual({
          total_cholesterol: data.blood_report.total_cholesterol ?? 210,
          ldl: data.blood_report.ldl ?? 130,
          hdl: data.blood_report.hdl ?? 45,
          triglycerides: data.blood_report.triglycerides ?? 150,
          glucose: data.blood_report.glucose ?? 100,
          hba1c: data.blood_report.hba1c ?? 5.6,
          crp: data.blood_report.crp ?? 1.5,
        });
      }
    } catch (err: any) {
      setError(err.message || 'Failed to load assessment encounter.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (visitId) {
      loadAssessment(visitId);
    }
  }, [visitId, loadAssessment]);

  const handleSaveVitals = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!assessment) return;
    try {
      setSavingVitals(true);
      await recordVitals({
        patient_id: assessment.patient.id,
        ...vitals,
      });
      await loadAssessment(visitId!);
      showToast('Patient vitals saved successfully.', 'success');
    } catch (err: any) {
      showToast(err.message || 'Error saving vitals.', 'error');
    } finally {
      setSavingVitals(false);
    }
  };

  const handleBloodUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !visitId) return;
    try {
      setBloodUploading(true);
      await uploadBloodReport(visitId, file);
      await loadAssessment(visitId);
      showToast(`Parsed blood report: ${file.name}`, 'success');
    } catch (err: any) {
      showToast(err.message || 'Error parsing blood report.', 'error');
    } finally {
      setBloodUploading(false);
      e.target.value = '';
    }
  };

  const handleSimulateBlood = async (riskType: 'high' | 'moderate') => {
    if (!visitId) return;
    try {
      setBloodUploading(true);
      const vals =
        riskType === 'high'
          ? { total_cholesterol: 245, ldl: 165, hdl: 35, triglycerides: 210, glucose: 135, hba1c: 6.8, crp: 4.5 }
          : { total_cholesterol: 205, ldl: 125, hdl: 48, triglycerides: 145, glucose: 98, hba1c: 5.5, crp: 1.2 };
      await confirmBloodValues(visitId, vals);
      await loadAssessment(visitId);
      showToast(
        riskType === 'high' ? 'Loaded high-risk sample blood panel.' : 'Loaded normal sample blood panel.',
        'success'
      );
    } catch (err: any) {
      showToast(err.message || 'Simulation error.', 'error');
    } finally {
      setBloodUploading(false);
    }
  };

  const handleSaveManualBlood = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!visitId) return;
    try {
      setBloodUploading(true);
      await confirmBloodValues(visitId, { ...bloodManual });
      await loadAssessment(visitId);
      showToast('Blood panel values saved.', 'success');
    } catch (err: any) {
      showToast(err.message || 'Error saving blood panel.', 'error');
    } finally {
      setBloodUploading(false);
    }
  };

  const handleECGUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !visitId) return;
    try {
      setEcgUploading(true);
      await uploadECG(visitId, file);
      await loadAssessment(visitId);
      showToast(`Processed ECG waveform: ${file.name}`, 'success');
    } catch (err: any) {
      showToast(err.message || 'Error uploading ECG signal.', 'error');
    } finally {
      setEcgUploading(false);
      e.target.value = '';
    }
  };

  const handleSimulateECG = async () => {
    if (!visitId) return;
    try {
      setEcgUploading(true);
      await simulateECG(visitId);
      await loadAssessment(visitId);
      showToast('Generated synthetic 10-second ECG waveform.', 'success');
    } catch (err: any) {
      showToast(err.message || 'Error generating ECG.', 'error');
    } finally {
      setEcgUploading(false);
    }
  };

  const handlePredict = async () => {
    if (!visitId) return;
    try {
      setPredicting(true);
      const res = await predictRisk(visitId);
      showToast('Multimodal risk prediction complete.', 'success');
      navigate(`/result/${res.prediction_id}`);
    } catch (err: any) {
      showToast(err.message || 'Prediction failed.', 'error');
    } finally {
      setPredicting(false);
    }
  };

  if (loading) {
    return (
      <div className="page-container">
        <div className="card state-panel">
          <div className="spinner" />
          <span>Loading clinical assessment environment...</span>
        </div>
      </div>
    );
  }

  if (error || !assessment) {
    return (
      <div className="page-container">
        <button type="button" onClick={() => navigate('/')} className="back-link">
          <ArrowLeft size={15} /> Back to Dashboard
        </button>
        <div className="alert alert-rose">
          <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div style={{ flex: 1 }}>
            <div className="alert-title">Unable to Load Assessment</div>
            <div>{error || 'Visit record not found.'}</div>
          </div>
          {visitId && (
            <button type="button" onClick={() => loadAssessment(visitId)} className="btn btn-secondary btn--sm">
              Retry
            </button>
          )}
        </div>
      </div>
    );
  }

  const { patient, modalities_status } = assessment;
  const availCount =
    (modalities_status.patient ? 1 : 0) +
    (modalities_status.blood ? 1 : 0) +
    (modalities_status.ecg ? 1 : 0);

  const ecgData =
    assessment.ecg_record?.preview_samples?.map((val: number, idx: number) => ({
      time: Number((idx * 0.01).toFixed(2)),
      amplitude: val,
    })) || [];

  const bloodEntries = assessment.blood_report
    ? [
        { key: 'total_cholesterol', label: 'Total Cholesterol', value: assessment.blood_report.total_cholesterol, unit: 'mg/dL' },
        { key: 'ldl', label: 'LDL Cholesterol', value: assessment.blood_report.ldl, unit: 'mg/dL' },
        { key: 'hdl', label: 'HDL Cholesterol', value: assessment.blood_report.hdl, unit: 'mg/dL' },
        { key: 'triglycerides', label: 'Triglycerides', value: assessment.blood_report.triglycerides, unit: 'mg/dL' },
        { key: 'glucose', label: 'Fasting Glucose', value: assessment.blood_report.glucose, unit: 'mg/dL' },
        { key: 'hba1c', label: 'HbA1c', value: assessment.blood_report.hba1c, unit: '%' },
        { key: 'crp', label: 'hs-CRP', value: assessment.blood_report.crp, unit: 'mg/L' },
      ]
    : [];

  return (
    <div className="page-container">
      <div className="row-between">
        <button type="button" onClick={() => navigate('/')} className="back-link">
          <ArrowLeft size={15} /> Back to Dashboard
        </button>
        {assessment.prediction && (
          <button
            type="button"
            onClick={() => navigate(`/result/${assessment.prediction!.id}`)}
            className="btn btn-secondary btn--sm"
          >
            <span>View Latest Result ({assessment.prediction.risk_level})</span>
            <ArrowRight size={13} />
          </button>
        )}
      </div>

      {/* Patient Banner & Execute CTA */}
      <section className="card">
        <div className="row-between" style={{ gap: 20 }}>
          <div className="row" style={{ gap: 16 }}>
            <div className="patient-avatar patient-avatar--lg">
              {patient.name.charAt(0).toUpperCase()}
            </div>
            <div>
              <div className="row-wrap" style={{ gap: 10 }}>
                <h1 style={{ fontSize: '1.5rem', fontWeight: 800 }}>{patient.name}</h1>
                <span className="badge badge-slate mono">{patient.medical_record_number || 'NO-MRN'}</span>
              </div>
              <p className="section-desc" style={{ marginTop: 4 }}>
                Age <strong style={{ color: 'var(--text-primary)' }}>{patient.age}</strong> &bull;{' '}
                {patient.sex === 'M' || patient.sex === '1' ? 'Male' : 'Female'} &bull; Encounter{' '}
                <span className="mono">{visitId?.slice(0, 8)}</span> &bull; Mask{' '}
                <span className="mask-tag">
                  [{modalities_status.patient ? 1 : 0}, {modalities_status.blood ? 1 : 0}, {modalities_status.ecg ? 1 : 0}]
                </span>
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={handlePredict}
            disabled={predicting || availCount === 0}
            className="btn btn-danger btn--lg"
          >
            <Sparkles size={16} />
            <span>
              {predicting
                ? 'Running Attention Fusion...'
                : `Execute Prediction (${availCount}/3 Modalities)`}
            </span>
          </button>
        </div>
      </section>

      {/* Modality Availability Tracker (clickable to jump to tab) */}
      <div className="grid grid-cols-3">
        <button
          type="button"
          onClick={() => setActiveTab('vitals')}
          className={`modality-card ${
            modalities_status.patient ? 'modality-card--available' : 'modality-card--missing'
          }${activeTab === 'vitals' ? ' modality-card--selected' : ''}`}
        >
          <div className={`kpi-icon ${modalities_status.patient ? 'kpi-icon--emerald' : 'kpi-icon--amber'}`}>
            <Heart size={19} />
          </div>
          <div className="modality-card-body">
            <div className="modality-card-title-row">
              <span className="modality-card-title">1. Vitals</span>
              <span className={`badge badge--xs ${modalities_status.patient ? 'badge-emerald' : 'badge-amber'}`}>
                {modalities_status.patient ? 'Active' : 'Pending'}
              </span>
            </div>
            <div className="modality-card-sub">Demographics &amp; clinical vitals vector</div>
          </div>
        </button>

        <button
          type="button"
          onClick={() => setActiveTab('blood')}
          className={`modality-card ${
            modalities_status.blood ? 'modality-card--available' : 'modality-card--missing'
          }${activeTab === 'blood' ? ' modality-card--selected' : ''}`}
        >
          <div className={`kpi-icon ${modalities_status.blood ? 'kpi-icon--emerald' : 'kpi-icon--amber'}`}>
            <FileText size={19} />
          </div>
          <div className="modality-card-body">
            <div className="modality-card-title-row">
              <span className="modality-card-title">2. Blood OCR</span>
              <span className={`badge badge--xs ${modalities_status.blood ? 'badge-emerald' : 'badge-amber'}`}>
                {modalities_status.blood ? 'Ready' : 'Missing'}
              </span>
            </div>
            <div className="modality-card-sub">7-analyte lipid &amp; metabolic panel</div>
          </div>
        </button>

        <button
          type="button"
          onClick={() => setActiveTab('ecg')}
          className={`modality-card ${
            modalities_status.ecg ? 'modality-card--available' : 'modality-card--missing'
          }${activeTab === 'ecg' ? ' modality-card--selected' : ''}`}
        >
          <div className={`kpi-icon ${modalities_status.ecg ? 'kpi-icon--emerald' : 'kpi-icon--amber'}`}>
            <Waves size={19} />
          </div>
          <div className="modality-card-body">
            <div className="modality-card-title-row">
              <span className="modality-card-title">3. ECG Waveform</span>
              <span className={`badge badge--xs ${modalities_status.ecg ? 'badge-emerald' : 'badge-amber'}`}>
                {modalities_status.ecg ? 'Validated' : 'Absent'}
              </span>
            </div>
            <div className="modality-card-sub">10-second 100 Hz 1D-CNN input</div>
          </div>
        </button>
      </div>

      {/* Segmented Tab Strip */}
      <div className="tab-bar" role="tablist">
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'vitals'}
          onClick={() => setActiveTab('vitals')}
          className={`tab-btn${activeTab === 'vitals' ? ' tab-btn--active' : ''}`}
        >
          <Sliders size={15} />
          <span>1. Patient Vitals Form</span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'blood'}
          onClick={() => setActiveTab('blood')}
          className={`tab-btn${activeTab === 'blood' ? ' tab-btn--active' : ''}`}
        >
          <FileText size={15} />
          <span>2. Blood Report OCR ({modalities_status.blood ? 'Ready' : 'Upload'})</span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'ecg'}
          onClick={() => setActiveTab('ecg')}
          className={`tab-btn${activeTab === 'ecg' ? ' tab-btn--active' : ''}`}
        >
          <Waves size={15} />
          <span>3. ECG Signal ({modalities_status.ecg ? 'Ready' : 'Optional'})</span>
        </button>
      </div>

      {/* Tab 1: Vitals */}
      {activeTab === 'vitals' && (
        <form onSubmit={handleSaveVitals} className="card stack-lg">
          <div>
            <h2 className="section-title">Clinical Vitals &amp; Demographics</h2>
            <p className="section-desc">
              Anchored to UCI Cleveland features and normalized through the patient scaling pipeline.
            </p>
          </div>

          <div className="stack-md">
            <div className="form-group-title">Hemodynamics &amp; Core Labs</div>
            <div className="grid grid-cols-3">
              <div className="form-field">
                <label className="form-label" htmlFor="v-sbp">Systolic Blood Pressure (mmHg)</label>
                <input
                  id="v-sbp"
                  type="number"
                  min={60}
                  max={260}
                  value={vitals.systolic_bp}
                  onChange={(e) => setVitals({ ...vitals, systolic_bp: parseInt(e.target.value, 10) || 120 })}
                  className="form-input tabular"
                />
              </div>
              <div className="form-field">
                <label className="form-label" htmlFor="v-dbp">Diastolic Blood Pressure (mmHg)</label>
                <input
                  id="v-dbp"
                  type="number"
                  min={40}
                  max={160}
                  value={vitals.diastolic_bp}
                  onChange={(e) => setVitals({ ...vitals, diastolic_bp: parseInt(e.target.value, 10) || 80 })}
                  className="form-input tabular"
                />
              </div>
              <div className="form-field">
                <label className="form-label" htmlFor="v-chol">Serum Cholesterol (mg/dL)</label>
                <input
                  id="v-chol"
                  type="number"
                  min={100}
                  max={500}
                  value={vitals.chol}
                  onChange={(e) => setVitals({ ...vitals, chol: parseFloat(e.target.value) || 200 })}
                  className="form-input tabular"
                />
              </div>
              <div className="form-field">
                <label className="form-label" htmlFor="v-thalach">Max Heart Rate (thalach, BPM)</label>
                <input
                  id="v-thalach"
                  type="number"
                  min={60}
                  max={220}
                  value={vitals.thalach}
                  onChange={(e) => setVitals({ ...vitals, thalach: parseFloat(e.target.value) || 150 })}
                  className="form-input tabular"
                />
              </div>
              <div className="form-field">
                <label className="form-label" htmlFor="v-oldpeak">ST Depression (oldpeak)</label>
                <input
                  id="v-oldpeak"
                  type="number"
                  step="0.1"
                  min={0}
                  max={6.5}
                  value={vitals.oldpeak}
                  onChange={(e) => setVitals({ ...vitals, oldpeak: parseFloat(e.target.value) || 0 })}
                  className="form-input tabular"
                />
              </div>
              <div className="form-field">
                <label className="form-label" htmlFor="v-fbs">Fasting Blood Sugar &gt; 120 mg/dL</label>
                <select
                  id="v-fbs"
                  value={vitals.fbs}
                  onChange={(e) => setVitals({ ...vitals, fbs: parseInt(e.target.value, 10) })}
                  className="form-input form-select"
                >
                  <option value={0}>0: No (&le; 120 mg/dL)</option>
                  <option value={1}>1: Yes (&gt; 120 mg/dL)</option>
                </select>
              </div>
            </div>
          </div>

          <div className="stack-md">
            <div className="form-group-title">Clinical Presentation &amp; Stress Parameters</div>
            <div className="grid grid-cols-3">
              <div className="form-field">
                <label className="form-label" htmlFor="v-cp">Chest Pain Type (cp)</label>
                <select
                  id="v-cp"
                  value={vitals.cp}
                  onChange={(e) => setVitals({ ...vitals, cp: parseInt(e.target.value, 10) })}
                  className="form-input form-select"
                >
                  <option value={1}>1: Typical Angina</option>
                  <option value={2}>2: Atypical Angina</option>
                  <option value={3}>3: Non-Anginal Pain</option>
                  <option value={4}>4: Asymptomatic</option>
                </select>
              </div>
              <div className="form-field">
                <label className="form-label" htmlFor="v-restecg">Resting ECG (restecg)</label>
                <select
                  id="v-restecg"
                  value={vitals.restecg}
                  onChange={(e) => setVitals({ ...vitals, restecg: parseInt(e.target.value, 10) })}
                  className="form-input form-select"
                >
                  <option value={0}>0: Normal</option>
                  <option value={1}>1: ST-T Wave Abnormality</option>
                  <option value={2}>2: LV Hypertrophy</option>
                </select>
              </div>
              <div className="form-field">
                <label className="form-label" htmlFor="v-exang">Exercise-Induced Angina (exang)</label>
                <select
                  id="v-exang"
                  value={vitals.exang}
                  onChange={(e) => setVitals({ ...vitals, exang: parseInt(e.target.value, 10) })}
                  className="form-input form-select"
                >
                  <option value={0}>0: No</option>
                  <option value={1}>1: Yes</option>
                </select>
              </div>
              <div className="form-field">
                <label className="form-label" htmlFor="v-slope">Peak Exercise ST Slope</label>
                <select
                  id="v-slope"
                  value={vitals.slope}
                  onChange={(e) => setVitals({ ...vitals, slope: parseInt(e.target.value, 10) })}
                  className="form-input form-select"
                >
                  <option value={1}>1: Upsloping</option>
                  <option value={2}>2: Flat</option>
                  <option value={3}>3: Downsloping</option>
                </select>
              </div>
              <div className="form-field">
                <label className="form-label" htmlFor="v-ca">Major Vessels Colored (ca, 0&ndash;3)</label>
                <select
                  id="v-ca"
                  value={vitals.ca}
                  onChange={(e) => setVitals({ ...vitals, ca: parseFloat(e.target.value) })}
                  className="form-input form-select"
                >
                  <option value={0}>0</option>
                  <option value={1}>1</option>
                  <option value={2}>2</option>
                  <option value={3}>3</option>
                </select>
              </div>
              <div className="form-field">
                <label className="form-label" htmlFor="v-thal">Thalassemia (thal)</label>
                <select
                  id="v-thal"
                  value={vitals.thal}
                  onChange={(e) => setVitals({ ...vitals, thal: parseFloat(e.target.value) })}
                  className="form-input form-select"
                >
                  <option value={3}>3: Normal</option>
                  <option value={6}>6: Fixed Defect</option>
                  <option value={7}>7: Reversible Defect</option>
                </select>
              </div>
            </div>
          </div>

          <div className="stack-md">
            <div className="form-group-title">Additional Clinical Risk Factors</div>
            <div className="grid grid-cols-3">
              <label className={`checkbox-card${vitals.smoking ? ' checkbox-card--checked' : ''}`}>
                <input
                  type="checkbox"
                  checked={vitals.smoking}
                  onChange={(e) => setVitals({ ...vitals, smoking: e.target.checked })}
                />
                <span>Smoking History</span>
              </label>
              <label className={`checkbox-card${vitals.diabetes ? ' checkbox-card--checked' : ''}`}>
                <input
                  type="checkbox"
                  checked={vitals.diabetes}
                  onChange={(e) => setVitals({ ...vitals, diabetes: e.target.checked })}
                />
                <span>Diabetes Mellitus</span>
              </label>
              <label className={`checkbox-card${vitals.family_history ? ' checkbox-card--checked' : ''}`}>
                <input
                  type="checkbox"
                  checked={vitals.family_history}
                  onChange={(e) => setVitals({ ...vitals, family_history: e.target.checked })}
                />
                <span>Family History of CVD</span>
              </label>
            </div>
          </div>

          <div className="form-actions">
            <button type="submit" disabled={savingVitals} className="btn btn-primary">
              {savingVitals ? 'Saving Vitals...' : 'Save Vitals Configuration'}
            </button>
          </div>
        </form>
      )}

      {/* Tab 2: Blood Report OCR */}
      {activeTab === 'blood' && (
        <div className="card stack-lg">
          <div className="section-header">
            <div>
              <h2 className="section-title">Blood Report Ingestion &amp; OCR Extraction</h2>
              <p className="section-desc">
                Upload a digital PDF or scanned lab image, load a sample panel, or enter values manually.
              </p>
            </div>
            <div className="row-wrap">
              <button
                type="button"
                onClick={() => handleSimulateBlood('high')}
                disabled={bloodUploading}
                className="btn btn-secondary btn--sm"
              >
                Sample High-Risk Panel
              </button>
              <button
                type="button"
                onClick={() => handleSimulateBlood('moderate')}
                disabled={bloodUploading}
                className="btn btn-secondary btn--sm"
              >
                Sample Normal Panel
              </button>
            </div>
          </div>

          <div className="dropzone">
            <div className="dropzone-icon">
              <Upload size={22} />
            </div>
            <div className="dropzone-title">Upload Diagnostic Lab Report (PDF / Image)</div>
            <div className="dropzone-sub">
              Extracts lipid and metabolic markers with automatic unit canonicalization to mg/dL.
            </div>
            <label className="btn btn-outline-sky" style={{ marginTop: 4 }}>
              <span>{bloodUploading ? 'Processing...' : 'Select PDF or Image'}</span>
              <input
                type="file"
                accept=".pdf,image/*"
                onChange={handleBloodUpload}
                className="sr-only"
                disabled={bloodUploading}
              />
            </label>
          </div>

          <hr className="divider" />

          <form onSubmit={handleSaveManualBlood} className="stack-md">
            <div className="section-header">
              <div className="section-kicker">Manual Entry / Clinician Override</div>
              <button type="submit" disabled={bloodUploading} className="btn btn-primary btn--sm">
                {bloodUploading ? 'Saving...' : 'Save Blood Panel'}
              </button>
            </div>

            <div className="grid grid-cols-4">
              {[
                { key: 'total_cholesterol', label: 'Total Chol (mg/dL)', step: '1' },
                { key: 'ldl', label: 'LDL (mg/dL)', step: '1' },
                { key: 'hdl', label: 'HDL (mg/dL)', step: '1' },
                { key: 'triglycerides', label: 'Triglycerides (mg/dL)', step: '1' },
                { key: 'glucose', label: 'Glucose (mg/dL)', step: '1' },
                { key: 'hba1c', label: 'HbA1c (%)', step: '0.1' },
                { key: 'crp', label: 'hs-CRP (mg/L)', step: '0.1' },
              ].map(({ key, label, step }) => (
                <div className="form-field" key={key}>
                  <label className="form-label" htmlFor={`b-${key}`}>{label}</label>
                  <input
                    id={`b-${key}`}
                    type="number"
                    step={step}
                    value={(bloodManual as Record<string, number>)[key]}
                    onChange={(e) =>
                      setBloodManual({
                        ...bloodManual,
                        [key]: parseFloat(e.target.value) || 0,
                      })
                    }
                    className="form-input tabular"
                  />
                </div>
              ))}
            </div>
          </form>

          {assessment.blood_report && (
            <>
              <hr className="divider" />
              <div className="stack-md">
                <div className="section-header">
                  <div className="section-kicker">Stored Encounter Analytes</div>
                  <span className="badge badge-sky">
                    Method: {assessment.blood_report.extraction_method}
                  </span>
                </div>

                <div className="grid grid-cols-4">
                  {bloodEntries.map((entry) => {
                    const status = analyteStatus(entry.key, entry.value);
                    return (
                      <div className="subcard" key={entry.key}>
                        <div className="row-between" style={{ gap: 8 }}>
                          <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                            {entry.label}
                          </span>
                          <span className={`badge badge--xs ${status.cls}`}>{status.label}</span>
                        </div>
                        <div
                          className="tabular"
                          style={{
                            fontSize: '1.15rem',
                            fontWeight: 700,
                            color: 'var(--text-primary)',
                            marginTop: 8,
                          }}
                        >
                          {entry.value !== null ? `${entry.value} ${entry.unit}` : 'N/A'}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </>
          )}
        </div>
      )}

      {/* Tab 3: ECG */}
      {activeTab === 'ecg' && (
        <div className="card stack-lg">
          <div className="section-header">
            <div>
              <h2 className="section-title">ECG Signal Acquisition (100 Hz, 10s Window)</h2>
              <p className="section-desc">
                Optional modality. Leave absent to demonstrate adaptive missing-modality masking.
              </p>
            </div>
            <div className="row-wrap">
              <label className="btn btn-primary btn--sm">
                <Upload size={14} />
                <span>Upload CSV / TXT / NPY</span>
                <input
                  type="file"
                  accept=".csv,.txt,.npy"
                  onChange={handleECGUpload}
                  className="sr-only"
                  disabled={ecgUploading}
                />
              </label>
              <button
                type="button"
                onClick={handleSimulateECG}
                disabled={ecgUploading}
                className="btn btn-outline-sky btn--sm"
              >
                <Waves size={14} />
                <span>{ecgUploading ? 'Generating...' : '1-Click Simulate ECG'}</span>
              </button>
            </div>
          </div>

          {ecgData.length > 0 ? (
            <div className="stack-sm">
              <div className="row-between">
                <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                  Lead I Waveform Tracing (Bandpass Filtered, Z-Score Normalized)
                </span>
                <div className="row-wrap">
                  <span className="badge badge-sky">
                    {assessment.ecg_record?.sampling_rate || 100} Hz
                  </span>
                  <span className="badge badge-emerald">
                    HR: {assessment.ecg_record?.estimated_heart_rate || 72} BPM
                  </span>
                  <span className="badge badge-slate">
                    Quality: {assessment.ecg_record?.signal_quality || 'good'}
                  </span>
                </div>
              </div>

              <div className="chart-box chart-box--ecg">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={ecgData} margin={{ top: 10, right: 12, left: 0, bottom: 0 }}>
                    <CartesianGrid stroke="rgba(56, 189, 248, 0.08)" strokeDasharray="3 3" />
                    <XAxis
                      dataKey="time"
                      stroke="#64748b"
                      fontSize={11}
                      tickFormatter={(v) => `${v}s`}
                    />
                    <YAxis stroke="#64748b" fontSize={11} width={36} domain={[-2.5, 3.5]} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0f1729',
                        borderColor: 'rgba(148,163,184,0.25)',
                        borderRadius: '8px',
                        fontSize: '12px',
                      }}
                      labelFormatter={(v) => `Time: ${v}s`}
                      formatter={(val: any) => [`${Number(val).toFixed(3)}`, 'Amplitude']}
                    />
                    <Line
                      type="monotone"
                      dataKey="amplitude"
                      stroke="#38bdf8"
                      strokeWidth={2}
                      dot={false}
                      isAnimationActive={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          ) : (
            <div className="dropzone">
              <div className="dropzone-icon dropzone-icon--amber">
                <Waves size={22} />
              </div>
              <div className="dropzone-title">No ECG Waveform Linked to This Encounter</div>
              <div className="dropzone-sub">
                Leaving ECG absent lets you evaluate adaptive masked fusion using only Patient Vitals and Blood Report data.
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
