import React, { useEffect, useState } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { 
  Heart, FileText, Waves, AlertCircle, CheckCircle2, 
  ArrowRight, Sparkles, Upload, Play, Sliders, RefreshCw, XCircle 
} from 'lucide-react';
import { 
  fetchAssessmentDetail, recordVitals, uploadBloodReport, 
  confirmBloodValues, uploadECG, simulateECG, predictRisk 
} from '../api';
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts';

export const AssessmentView: React.FC = () => {
  const { visitId } = useParams<{ visitId: string }>();
  const navigate = useNavigate();

  const [loading, setLoading] = useState(true);
  const [assessment, setAssessment] = useState<any>(null);
  const [activeTab, setActiveTab] = useState<'vitals' | 'blood' | 'ecg'>('vitals');
  const [predicting, setPredicting] = useState(false);

  // Vitals State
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
  });

  // Blood Upload & Manual Entry State
  const [bloodUploading, setBloodUploading] = useState(false);
  const [bloodManual, setBloodManual] = useState({
    total_cholesterol: 210,
    ldl: 130,
    hdl: 45,
    triglycerides: 150,
    glucose: 100,
    hba1c: 5.6,
    crp: 1.5,
  });

  // ECG Upload State
  const [ecgUploading, setEcgUploading] = useState(false);

  useEffect(() => {
    if (visitId) {
      loadAssessment(visitId);
    }
  }, [visitId]);

  const loadAssessment = async (id: string) => {
    try {
      setLoading(true);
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
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const handleSaveVitals = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!assessment) return;
    try {
      await recordVitals({
        patient_id: assessment.patient.id,
        ...vitals,
      });
      await loadAssessment(visitId!);
      alert('Patient vitals saved successfully.');
    } catch (err: any) {
      alert(err.message || 'Error saving vitals');
    }
  };

  const handleBloodUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !visitId) return;
    try {
      setBloodUploading(true);
      await uploadBloodReport(visitId, file);
      await loadAssessment(visitId);
    } catch (err: any) {
      alert(err.message || 'Error parsing report');
    } finally {
      setBloodUploading(false);
    }
  };

  const handleSimulateBlood = async (riskType: 'high' | 'moderate') => {
    if (!visitId) return;
    try {
      setBloodUploading(true);
      const vals = riskType === 'high' 
        ? { total_cholesterol: 245, ldl: 165, hdl: 35, triglycerides: 210, glucose: 135, hba1c: 6.8, crp: 4.5 }
        : { total_cholesterol: 205, ldl: 125, hdl: 48, triglycerides: 145, glucose: 98, hba1c: 5.5, crp: 1.2 };
      await confirmBloodValues(visitId, vals);
      await loadAssessment(visitId);
    } catch (err: any) {
      alert(err.message || 'Simulation error');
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
    } catch (err: any) {
      alert(err.message || 'Error saving blood panel values');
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
    } catch (err: any) {
      alert(err.message || 'Error uploading ECG signal');
    } finally {
      setEcgUploading(false);
    }
  };

  const handleSimulateECG = async () => {
    if (!visitId) return;
    try {
      setEcgUploading(true);
      await simulateECG(visitId);
      await loadAssessment(visitId);
    } catch (err: any) {
      alert(err.message || 'Error generating ECG');
    } finally {
      setEcgUploading(false);
    }
  };

  const handlePredict = async () => {
    if (!visitId) return;
    try {
      setPredicting(true);
      const res = await predictRisk(visitId);
      navigate(`/result/${res.prediction_id}`);
    } catch (err: any) {
      alert(err.message || 'Prediction failed');
    } finally {
      setPredicting(false);
    }
  };

  if (loading || !assessment) {
    return <div className="py-20 text-center text-slate-400">Loading clinical assessment environment...</div>;
  }

  const { patient, modalities_status } = assessment;
  const availCount = (modalities_status.patient ? 1 : 0) + (modalities_status.blood ? 1 : 0) + (modalities_status.ecg ? 1 : 0);

  // Prepare ECG preview chart data
  const ecgData = assessment.ecg_record?.preview_samples?.map((val: number, idx: number) => ({
    time: (idx * 0.01).toFixed(2),
    amplitude: val,
  })) || [];

  return (
    <div className="max-w-7xl mx-auto px-6 py-8 space-y-8">
      {/* Patient Header Banner */}
      <div className="glass-panel p-6 flex flex-col md:flex-row md:items-center justify-between gap-6 border-white/10">
        <div className="flex items-center gap-4">
          <div className="w-14 h-14 rounded-2xl bg-gradient-to-tr from-sky-600 to-sky-400 flex items-center justify-center font-bold text-xl text-white shadow-lg shadow-sky-500/20">
            {patient.name.charAt(0)}
          </div>
          <div>
            <div className="flex items-center gap-3">
              <h1 className="text-2xl font-bold text-white">{patient.name}</h1>
              <span className="badge badge-slate">{patient.medical_record_number}</span>
            </div>
            <p className="text-xs text-slate-400 mt-1">
              Age: <strong className="text-slate-200">{patient.age}</strong> • Biological Sex: <strong className="text-slate-200">{patient.sex === 'M' || patient.sex === '1' ? 'Male' : 'Female'}</strong> • Encounter ID: <span className="font-mono text-slate-400">{visitId?.slice(0, 8)}...</span>
            </p>
          </div>
        </div>

        {/* Action Button to Trigger Prediction */}
        <div className="flex flex-col sm:flex-row items-center gap-3">
          <button
            onClick={handlePredict}
            disabled={predicting || availCount === 0}
            className="w-full sm:w-auto btn btn-danger text-sm py-3 px-6 shadow-xl shadow-rose-500/20 pulse-glow flex items-center justify-center gap-2"
          >
            <Sparkles className="w-4 h-4 text-white" />
            {predicting ? 'Computing Attention Fusion...' : `Execute Multimodal Prediction (${availCount}/3 Modalities)`}
          </button>
        </div>
      </div>

      {/* Dynamic Modality Availability Tracker */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {/* Modality 1: Patient Vitals */}
        <div className={`modality-card ${modalities_status.patient ? 'available' : 'missing'}`}>
          <div className={`w-9 h-9 rounded-xl flex items-center justify-center ${modalities_status.patient ? 'bg-emerald-500/20 text-emerald-400' : 'bg-slate-700 text-slate-400'}`}>
            <Heart className="w-5 h-5" />
          </div>
          <div className="flex-1">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-white uppercase tracking-wider">Modality 1: Vitals</span>
              {modalities_status.patient ? (
                <span className="badge badge-emerald text-[10px]">Active</span>
              ) : (
                <span className="badge badge-slate text-[10px]">Pending</span>
              )}
            </div>
            <p className="text-[11px] text-slate-400 mt-0.5">Demographics & clinical vitals vector</p>
          </div>
        </div>

        {/* Modality 2: Blood Report */}
        <div className={`modality-card ${modalities_status.blood ? 'available' : 'missing'}`}>
          <div className={`w-9 h-9 rounded-xl flex items-center justify-center ${modalities_status.blood ? 'bg-emerald-500/20 text-emerald-400' : 'bg-amber-500/20 text-amber-400'}`}>
            <FileText className="w-5 h-5" />
          </div>
          <div className="flex-1">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-white uppercase tracking-wider">Modality 2: Blood OCR</span>
              {modalities_status.blood ? (
                <span className="badge badge-emerald text-[10px]">Extracted</span>
              ) : (
                <span className="badge badge-amber text-[10px]">Missing</span>
              )}
            </div>
            <p className="text-[11px] text-slate-400 mt-0.5">7-analyte lipid & metabolic panel</p>
          </div>
        </div>

        {/* Modality 3: ECG Record */}
        <div className={`modality-card ${modalities_status.ecg ? 'available' : 'missing'}`}>
          <div className={`w-9 h-9 rounded-xl flex items-center justify-center ${modalities_status.ecg ? 'bg-emerald-500/20 text-emerald-400' : 'bg-amber-500/20 text-amber-400'}`}>
            <Waves className="w-5 h-5" />
          </div>
          <div className="flex-1">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-white uppercase tracking-wider">Modality 3: ECG Waveform</span>
              {modalities_status.ecg ? (
                <span className="badge badge-emerald text-[10px]">Validated</span>
              ) : (
                <span className="badge badge-amber text-[10px]">Skipped / Absent</span>
              )}
            </div>
            <p className="text-[11px] text-slate-400 mt-0.5">10-second 100Hz 1D-CNN input</p>
          </div>
        </div>
      </div>

      {/* Workflow Navigation Tabs */}
      <div className="flex items-center gap-2 border-b border-white/10 pb-2">
        <button
          onClick={() => setActiveTab('vitals')}
          className={`flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-semibold transition-all ${
            activeTab === 'vitals' ? 'bg-sky-500/20 text-sky-400 border border-sky-500/30' : 'text-slate-400 hover:text-white'
          }`}
        >
          <Sliders className="w-4 h-4" /> 1. Patient Vitals Form
        </button>
        <button
          onClick={() => setActiveTab('blood')}
          className={`flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-semibold transition-all ${
            activeTab === 'blood' ? 'bg-sky-500/20 text-sky-400 border border-sky-500/30' : 'text-slate-400 hover:text-white'
          }`}
        >
          <FileText className="w-4 h-4" /> 2. Blood Report OCR ({modalities_status.blood ? 'Ready' : 'Upload'})
        </button>
        <button
          onClick={() => setActiveTab('ecg')}
          className={`flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-semibold transition-all ${
            activeTab === 'ecg' ? 'bg-sky-500/20 text-sky-400 border border-sky-500/30' : 'text-slate-400 hover:text-white'
          }`}
        >
          <Waves className="w-4 h-4" /> 3. ECG Signal Processing ({modalities_status.ecg ? 'Ready' : 'Optional'})
        </button>
      </div>

      {/* Tab 1: Vitals Form */}
      {activeTab === 'vitals' && (
        <form onSubmit={handleSaveVitals} className="glass-panel p-6 space-y-6">
          <div>
            <h3 className="text-base font-bold text-white">Clinical Vitals & Demographics Parameters</h3>
            <p className="text-xs text-slate-400 mt-0.5">Anchored to UCI Cleveland features; normalized through standard scaling pipeline</p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-5">
            <div>
              <label className="form-label">Resting Blood Pressure (Systolic mmHg)</label>
              <input
                type="number"
                min="80"
                max="240"
                value={vitals.systolic_bp}
                onChange={(e) => setVitals({ ...vitals, systolic_bp: parseInt(e.target.value) || 120 })}
                className="form-input"
              />
            </div>

            <div>
              <label className="form-label">Diastolic BP (mmHg)</label>
              <input
                type="number"
                min="50"
                max="140"
                value={vitals.diastolic_bp}
                onChange={(e) => setVitals({ ...vitals, diastolic_bp: parseInt(e.target.value) || 80 })}
                className="form-input"
              />
            </div>

            <div>
              <label className="form-label">Serum Cholesterol (mg/dL)</label>
              <input
                type="number"
                min="100"
                max="500"
                value={vitals.chol}
                onChange={(e) => setVitals({ ...vitals, chol: parseFloat(e.target.value) || 200 })}
                className="form-input"
              />
            </div>

            <div>
              <label className="form-label">Max Heart Rate (thalach, BPM)</label>
              <input
                type="number"
                min="60"
                max="220"
                value={vitals.thalach}
                onChange={(e) => setVitals({ ...vitals, thalach: parseFloat(e.target.value) || 150 })}
                className="form-input"
              />
            </div>

            <div>
              <label className="form-label">ST Depression Induced by Exercise (oldpeak)</label>
              <input
                type="number"
                step="0.1"
                min="0.0"
                max="6.0"
                value={vitals.oldpeak}
                onChange={(e) => setVitals({ ...vitals, oldpeak: parseFloat(e.target.value) || 0.0 })}
                className="form-input"
              />
            </div>

            <div>
              <label className="form-label">Chest Pain Type (cp)</label>
              <select
                value={vitals.cp}
                onChange={(e) => setVitals({ ...vitals, cp: parseInt(e.target.value) })}
                className="form-input"
              >
                <option value={1}>1: Typical Angina</option>
                <option value={2}>2: Atypical Angina</option>
                <option value={3}>3: Non-Anginal Pain</option>
                <option value={4}>4: Asymptomatic</option>
              </select>
            </div>

            <div>
              <label className="form-label">Fasting Blood Sugar &gt; 120 mg/dL (fbs)</label>
              <select
                value={vitals.fbs}
                onChange={(e) => setVitals({ ...vitals, fbs: parseInt(e.target.value) })}
                className="form-input"
              >
                <option value={0}>0: No (≤ 120 mg/dL)</option>
                <option value={1}>1: Yes (&gt; 120 mg/dL)</option>
              </select>
            </div>

            <div>
              <label className="form-label">Resting ECG Result (restecg)</label>
              <select
                value={vitals.restecg}
                onChange={(e) => setVitals({ ...vitals, restecg: parseInt(e.target.value) })}
                className="form-input"
              >
                <option value={0}>0: Normal</option>
                <option value={1}>1: ST-T Wave Abnormality</option>
                <option value={2}>2: Left Ventricular Hypertrophy</option>
              </select>
            </div>

            <div>
              <label className="form-label">Exercise-Induced Angina (exang)</label>
              <select
                value={vitals.exang}
                onChange={(e) => setVitals({ ...vitals, exang: parseInt(e.target.value) })}
                className="form-input"
              >
                <option value={0}>0: No</option>
                <option value={1}>1: Yes</option>
              </select>
            </div>

            <div>
              <label className="form-label">Peak Exercise ST Slope (slope)</label>
              <select
                value={vitals.slope}
                onChange={(e) => setVitals({ ...vitals, slope: parseInt(e.target.value) })}
                className="form-input"
              >
                <option value={1}>1: Upsloping</option>
                <option value={2}>2: Flat</option>
                <option value={3}>3: Downsloping</option>
              </select>
            </div>

            <div>
              <label className="form-label">Major Vessels Colored (ca, 0–3)</label>
              <select
                value={vitals.ca}
                onChange={(e) => setVitals({ ...vitals, ca: parseFloat(e.target.value) })}
                className="form-input"
              >
                <option value={0}>0</option>
                <option value={1}>1</option>
                <option value={2}>2</option>
                <option value={3}>3</option>
              </select>
            </div>

            <div>
              <label className="form-label">Thalassemia (thal)</label>
              <select
                value={vitals.thal}
                onChange={(e) => setVitals({ ...vitals, thal: parseFloat(e.target.value) })}
                className="form-input"
              >
                <option value={3}>3: Normal</option>
                <option value={6}>6: Fixed Defect</option>
                <option value={7}>7: Reversible Defect</option>
              </select>
            </div>
          </div>

          <div className="flex justify-end pt-4 border-t border-white/10">
            <button type="submit" className="btn btn-primary text-xs">
              Save Vitals Configuration
            </button>
          </div>
        </form>
      )}

      {/* Tab 2: Blood Report OCR */}
      {activeTab === 'blood' && (
        <div className="glass-panel p-6 space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <div>
              <h3 className="text-base font-bold text-white">Blood Report Ingestion & OCR Candidate Extraction</h3>
              <p className="text-xs text-slate-400 mt-0.5">Supports PDF lab reports with digital text parsing and OCR fallback</p>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => handleSimulateBlood('high')}
                disabled={bloodUploading}
                className="btn btn-secondary text-xs"
              >
                Load Sample High-Risk Panel
              </button>
              <button
                type="button"
                onClick={() => handleSimulateBlood('moderate')}
                disabled={bloodUploading}
                className="btn btn-secondary text-xs"
              >
                Load Sample Normal Panel
              </button>
            </div>
          </div>

          {/* Upload Drop Area */}
          <div className="p-8 border-2 border-dashed border-white/15 hover:border-sky-500/50 rounded-2xl text-center transition-colors">
            <Upload className="w-8 h-8 text-sky-400 mx-auto mb-2" />
            <p className="text-sm font-semibold text-white">Upload Diagnostic Lab Report (PDF / Image)</p>
            <p className="text-xs text-slate-400 mt-1 mb-4">Digital PDF text extraction with automatic unit canonicalization (mg/dL)</p>
            <label className="btn btn-outline-cyan text-xs cursor-pointer inline-flex">
              Select PDF File
              <input type="file" accept=".pdf,image/*" onChange={handleBloodUpload} className="hidden" />
            </label>
          </div>

          {/* Manual Blood Panel Entry */}
          <form onSubmit={handleSaveManualBlood} className="space-y-4 pt-4 border-t border-white/10">
            <div className="flex items-center justify-between">
              <h4 className="text-xs font-bold text-sky-400 uppercase tracking-wider">Or Enter Custom Lab Values Manually</h4>
              <button type="submit" disabled={bloodUploading} className="btn btn-primary text-xs py-1.5 px-4">
                {bloodUploading ? 'Saving...' : 'Save Blood Panel'}
              </button>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              {[
                { key: 'total_cholesterol', label: 'Total Chol (mg/dL)', step: '1' },
                { key: 'ldl', label: 'LDL (mg/dL)', step: '1' },
                { key: 'hdl', label: 'HDL (mg/dL)', step: '1' },
                { key: 'triglycerides', label: 'Triglycerides (mg/dL)', step: '1' },
                { key: 'glucose', label: 'Glucose (mg/dL)', step: '1' },
                { key: 'hba1c', label: 'HbA1c (%)', step: '0.1' },
                { key: 'crp', label: 'hs-CRP (mg/L)', step: '0.1' },
              ].map(({ key, label, step }) => (
                <div key={key}>
                  <label className="form-label text-[11px]">{label}</label>
                  <input
                    type="number"
                    step={step}
                    value={(bloodManual as any)[key]}
                    onChange={(e) => setBloodManual({ ...bloodManual, [key]: parseFloat(e.target.value) || 0 })}
                    className="form-input text-xs"
                  />
                </div>
              ))}
            </div>
          </form>

          {/* Extracted Values Table */}
          {assessment.blood_report && (
            <div className="space-y-3 pt-4 border-t border-white/10">
              <div className="flex items-center justify-between">
                <h4 className="text-xs font-bold text-sky-400 uppercase tracking-wider">Candidate Extracted Analytes</h4>
                <span className="badge badge-cyan text-[10px]">Method: {assessment.blood_report.extraction_method}</span>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                {Object.entries({
                  'Total Cholesterol': assessment.blood_report.total_cholesterol ? `${assessment.blood_report.total_cholesterol} mg/dL` : 'N/A',
                  'LDL Cholesterol': assessment.blood_report.ldl ? `${assessment.blood_report.ldl} mg/dL` : 'N/A',
                  'HDL Cholesterol': assessment.blood_report.hdl ? `${assessment.blood_report.hdl} mg/dL` : 'N/A',
                  'Triglycerides': assessment.blood_report.triglycerides ? `${assessment.blood_report.triglycerides} mg/dL` : 'N/A',
                  'Fasting Glucose': assessment.blood_report.glucose ? `${assessment.blood_report.glucose} mg/dL` : 'N/A',
                  'HbA1c': assessment.blood_report.hba1c ? `${assessment.blood_report.hba1c} %` : 'N/A',
                  'hs-CRP': assessment.blood_report.crp ? `${assessment.blood_report.crp} mg/L` : 'N/A',
                }).map(([k, v]) => (
                  <div key={k} className="p-3 rounded-xl bg-white/5 border border-white/5">
                    <p className="text-[11px] text-slate-400">{k}</p>
                    <p className="text-sm font-bold text-white mt-0.5">{v}</p>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Tab 3: ECG Processing */}
      {activeTab === 'ecg' && (
        <div className="glass-panel p-6 space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <div>
              <h3 className="text-base font-bold text-white">ECG Signal Acquisition (100Hz, 10s Window)</h3>
              <p className="text-xs text-slate-400 mt-0.5">
                Optional modality. Skip to demonstrate adaptive missing-modality degradation.
              </p>
            </div>

            <div className="flex items-center gap-2">
              <label className="btn btn-primary text-xs cursor-pointer inline-flex items-center gap-1.5">
                <Upload className="w-3.5 h-3.5" />
                Upload ECG (CSV/TXT/NPY)
                <input type="file" accept=".csv,.txt,.npy" onChange={handleECGUpload} className="hidden" />
              </label>
              <button
                onClick={handleSimulateECG}
                disabled={ecgUploading}
                className="btn btn-outline-cyan text-xs flex items-center gap-1.5"
              >
                <Waves className="w-3.5 h-3.5" />
                1-Click Simulate Synthetic ECG
              </button>
            </div>
          </div>

          {/* Interactive Recharts ECG Waveform */}
          {ecgData.length > 0 ? (
            <div className="space-y-3">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Signal Waveform Tracing (Lead I, Normalized Z-Score)</span>
                <span className="badge badge-emerald text-[10px]">
                  Heart Rate: {assessment.ecg_record?.estimated_heart_rate || 72} BPM • Quality: {assessment.ecg_record?.signal_quality}
                </span>
              </div>
              <div className="h-44 w-full bg-[#050811] rounded-xl p-2 border border-white/10">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={ecgData}>
                    <XAxis dataKey="time" hide />
                    <YAxis hide domain={[-2.5, 3.5]} />
                    <Tooltip 
                      contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '8px', fontSize: '11px' }}
                      formatter={(val: any) => [`${Number(val).toFixed(3)}`, 'Amplitude']}
                    />
                    <Line type="monotone" dataKey="amplitude" stroke="#38bdf8" strokeWidth={1.8} dot={false} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          ) : (
            <div className="p-8 border-2 border-dashed border-white/15 rounded-2xl text-center">
              <Waves className="w-8 h-8 text-amber-400/80 mx-auto mb-2" />
              <p className="text-sm font-semibold text-white">No ECG Waveform Linked to Current Encounter</p>
              <p className="text-xs text-slate-400 mt-1 max-w-md mx-auto">
                Leaving ECG absent allows you to test the adaptive fusion mechanism where the model continues reliably with only Patient & Blood data.
              </p>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
