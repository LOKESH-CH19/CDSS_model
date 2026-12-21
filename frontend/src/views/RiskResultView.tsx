import React, { useEffect, useState } from 'react';
import { useParams, useNavigate, Link } from 'react-router-dom';
import { 
  Heart, Shield, AlertTriangle, CheckCircle2, XCircle, 
  ArrowLeft, BarChart3, Clock, Sparkles, AlertOctagon, HelpCircle, Activity 
} from 'lucide-react';
import { fetchPredictionDetail, PredictResult } from '../api';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts';

export const RiskResultView: React.FC = () => {
  const { predictionId } = useParams<{ predictionId: string }>();
  const navigate = useNavigate();
  const [result, setResult] = useState<PredictResult | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (predictionId) {
      loadPrediction(predictionId);
    }
  }, [predictionId]);

  const loadPrediction = async (id: string) => {
    try {
      setLoading(true);
      const data = await fetchPredictionDetail(id);
      setResult(data);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  if (loading || !result) {
    return <div className="py-20 text-center text-slate-400">Loading risk prediction synthesis...</div>;
  }

  const { 
    risk_level, probability, confidence, modalities_used, 
    modalities_missing, modality_weights, top_factors, recommendations 
  } = result;

  const isHigh = risk_level === 'High';
  const isModerate = risk_level === 'Moderate';

  // Badge and theme colors
  const badgeClass = isHigh ? 'badge-rose' : isModerate ? 'badge-amber' : 'badge-emerald';
  const borderTheme = isHigh ? 'border-rose-500/40' : isModerate ? 'border-amber-500/40' : 'border-emerald-500/40';

  // Factors data for horizontal Recharts
  const chartData = top_factors.map(f => ({
    name: f.feature,
    contribution: Math.round(f.contribution * 100),
  }));

  return (
    <div className="max-w-5xl mx-auto px-6 py-8 space-y-6">
      {/* Back navigation */}
      <div className="flex items-center justify-between">
        <button
          onClick={() => navigate(`/assessment/${result.visit_id}`)}
          className="flex items-center gap-2 text-xs font-semibold text-slate-400 hover:text-white transition-colors"
        >
          <ArrowLeft className="w-4 h-4" /> Back to Assessment Workflow
        </button>
        <div className="flex items-center gap-2">
          <Link
            to={`/explainability/${result.prediction_id}`}
            className="btn btn-secondary text-xs py-1.5 px-3 flex items-center gap-1.5"
          >
            <BarChart3 className="w-3.5 h-3.5 text-sky-400" /> Explainability Deep-Dive
          </Link>
          <button
            onClick={() => window.print()}
            className="btn btn-secondary text-xs py-1.5 px-3"
          >
            Export Report
          </button>
        </div>
      </div>

      {/* Main Showcase Panel */}
      <div className={`glass-panel p-8 space-y-8 ${borderTheme}`}>
        {/* Header: Patient Info & Modalities Badge Row */}
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-6 border-b border-white/10">
          <div>
            <span className="text-xs uppercase tracking-wider text-slate-400">Cardiovascular Risk Assessment Result</span>
            <h1 className="text-2xl font-bold text-white mt-0.5">{result.patient_name}</h1>
            <p className="text-xs text-slate-400">
              Age: {result.patient_age} yrs • Sex: {result.patient_sex === 'M' || result.patient_sex === '1' ? 'Male' : 'Female'} • Model: <span className="font-mono text-sky-300">{result.model_version}</span>
            </p>
          </div>

          {/* Modalities Used Badge Row */}
          <div className="flex items-center gap-2 bg-black/40 px-3.5 py-2 rounded-xl border border-white/5">
            <span className="text-[11px] text-slate-400 mr-1">Modalities Used:</span>
            <span className={`badge ${modalities_used.includes('patient') ? 'badge-emerald' : 'badge-slate'} text-[11px]`}>
              {modalities_used.includes('patient') ? <CheckCircle2 className="w-3 h-3" /> : <XCircle className="w-3 h-3" />}
              Patient
            </span>
            <span className={`badge ${modalities_used.includes('blood') ? 'badge-emerald' : 'badge-amber'} text-[11px]`}>
              {modalities_used.includes('blood') ? <CheckCircle2 className="w-3 h-3" /> : <XCircle className="w-3 h-3" />}
              Blood OCR
            </span>
            <span className={`badge ${modalities_used.includes('ecg') ? 'badge-emerald' : 'badge-amber'} text-[11px]`}>
              {modalities_used.includes('ecg') ? <CheckCircle2 className="w-3 h-3" /> : <XCircle className="w-3 h-3" />}
              ECG
            </span>
          </div>
        </div>

        {/* Primary Metrics: Risk Badge + Probability + Calibrated Confidence */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          {/* Card 1: Risk Level */}
          <div className="p-6 rounded-2xl bg-white/[0.02] border border-white/5 flex flex-col justify-between">
            <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Stratified Risk Category</span>
            <div className="my-4">
              <span className={`text-4xl font-extrabold ${isHigh ? 'text-rose-400' : isModerate ? 'text-amber-400' : 'text-emerald-400'}`}>
                {risk_level} Risk
              </span>
            </div>
            <p className="text-[11px] text-slate-400">
              Derived from model probability thresholding (&lt;33% Low, 33-66% Mod, &gt;66% High).
            </p>
          </div>

          {/* Card 2: Calibrated Probability */}
          <div className="p-6 rounded-2xl bg-white/[0.02] border border-white/5 flex flex-col justify-between">
            <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Disease Presence Probability</span>
            <div className="my-4 flex items-baseline gap-2">
              <span className="text-4xl font-extrabold text-white">
                {(probability * 100).toFixed(1)}%
              </span>
              <span className="text-xs text-slate-400">calibrated</span>
            </div>
            <div className="w-full bg-slate-800 rounded-full h-2 overflow-hidden">
              <div 
                className={`h-full ${isHigh ? 'bg-rose-500' : isModerate ? 'bg-amber-500' : 'bg-emerald-500'}`}
                style={{ width: `${Math.min(probability * 100, 100)}%` }}
              />
            </div>
          </div>

          {/* Card 3: Dynamic Confidence Score */}
          <div className="p-6 rounded-2xl bg-white/[0.02] border border-white/5 flex flex-col justify-between">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Inference Confidence</span>
              <span className="badge badge-purple text-[10px]">T-Scaled</span>
            </div>
            <div className="my-4 flex items-baseline gap-2">
              <span className="text-4xl font-extrabold text-purple-300">
                {(confidence * 100).toFixed(1)}%
              </span>
              <span className="text-xs text-slate-400">certainty</span>
            </div>
            <p className="text-[11px] text-slate-400">
              Uncertainty estimate calibrated via post-hoc temperature scaling (Guo et al.).
            </p>
          </div>
        </div>

        {/* Attention Weights Allocation Breakdown */}
        {modality_weights && (
          <div className="p-5 rounded-2xl bg-white/[0.02] border border-white/5 space-y-3">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-white flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5 text-sky-400" />
                Adaptive Attention Weight Allocation ($w_m$ Normalized)
              </span>
              <span className="text-slate-400 text-[11px]">Sum over available modalities = 1.0</span>
            </div>

            <div className="grid grid-cols-3 gap-3 text-xs">
              <div className="p-3 rounded-xl bg-slate-900/60 border border-white/5">
                <p className="text-[11px] text-slate-400">Patient Vitals Weight</p>
                <p className="text-base font-bold text-sky-400 mt-0.5">
                  {(modality_weights.patient * 100).toFixed(1)}%
                </p>
              </div>

              <div className="p-3 rounded-xl bg-slate-900/60 border border-white/5">
                <p className="text-[11px] text-slate-400">Blood Report Weight</p>
                <p className="text-base font-bold text-rose-400 mt-0.5">
                  {(modality_weights.blood * 100).toFixed(1)}%
                </p>
              </div>

              <div className="p-3 rounded-xl bg-slate-900/60 border border-white/5">
                <p className="text-[11px] text-slate-400">ECG Signal Weight</p>
                <p className="text-base font-bold text-emerald-400 mt-0.5">
                  {(modality_weights.ecg * 100).toFixed(1)}%
                </p>
              </div>
            </div>
          </div>
        )}

        {/* Contributing Risk Factors Chart */}
        <div className="space-y-4">
          <div>
            <h3 className="text-base font-bold text-white">Top Contributing Risk Factors</h3>
            <p className="text-xs text-slate-400">Feature contributions derived from patient biomarker deviations relative to clinical reference intervals</p>
          </div>

          <div className="h-56 w-full bg-[#050811] rounded-2xl p-4 border border-white/10">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} layout="vertical" margin={{ top: 5, right: 30, left: 120, bottom: 5 }}>
                <XAxis type="number" unit="%" stroke="#64748b" fontSize={11} />
                <YAxis dataKey="name" type="category" stroke="#cbd5e1" fontSize={11} width={140} tickLine={false} />
                <Tooltip 
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '8px', fontSize: '11px' }}
                  formatter={(val: any) => [`${val}%`, 'Risk Contribution']}
                />
                <Bar dataKey="contribution" radius={[0, 6, 6, 0]}>
                  {chartData.map((entry, index) => (
                    <Cell key={`cell-${index}`} fill={index === 0 ? '#f43f5e' : index === 1 ? '#fb7185' : '#38bdf8'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Evidence-Based Clinical Recommendations */}
        <div className="space-y-3">
          <h3 className="text-base font-bold text-white">Guideline-Based Decision Support Recommendations</h3>
          <div className="space-y-2">
            {recommendations.map((rec, idx) => (
              <div key={idx} className="p-3.5 rounded-xl bg-white/[0.03] border border-white/5 flex items-start gap-3">
                <div className="w-5 h-5 rounded-full bg-sky-500/10 text-sky-400 flex items-center justify-center shrink-0 mt-0.5 text-xs font-bold">
                  {idx + 1}
                </div>
                <p className="text-xs text-slate-200 leading-relaxed">{rec}</p>
              </div>
            ))}
          </div>
        </div>

        {/* Regulatory & Educational Disclaimer */}
        <div className="p-4 rounded-xl bg-amber-500/10 border border-amber-500/20 text-xs text-amber-200/90 flex items-start gap-3">
          <AlertOctagon className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
          <div>
            <p className="font-semibold text-amber-300">Clinical Safety & Regulatory Boundary</p>
            <p className="mt-0.5 leading-relaxed">{result.disclaimer}</p>
          </div>
        </div>
      </div>
    </div>
  );
};
