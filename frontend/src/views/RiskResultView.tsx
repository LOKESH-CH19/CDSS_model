import React, { useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import {
  AlertCircle,
  AlertOctagon,
  ArrowLeft,
  BarChart3,
  CheckCircle2,
  Printer,
  Sparkles,
  XCircle,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { fetchPredictionDetail, PredictResult } from '../api';

export const RiskResultView: React.FC = () => {
  const { predictionId } = useParams<{ predictionId: string }>();
  const navigate = useNavigate();

  const [result, setResult] = useState<PredictResult | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!predictionId) return;
    setLoading(true);
    setError(null);
    fetchPredictionDetail(predictionId)
      .then(setResult)
      .catch((err) => setError(err.message || 'Failed to load prediction record.'))
      .finally(() => setLoading(false));
  }, [predictionId]);

  if (loading) {
    return (
      <div className="page-container page-container--narrow">
        <div className="card state-panel">
          <div className="spinner" />
          <span>Loading risk prediction synthesis...</span>
        </div>
      </div>
    );
  }

  if (error || !result) {
    return (
      <div className="page-container page-container--narrow">
        <button type="button" onClick={() => navigate('/')} className="back-link">
          <ArrowLeft size={15} /> Back to Dashboard
        </button>
        <div className="alert alert-rose">
          <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <div className="alert-title">Prediction Unavailable</div>
            <div>{error || 'Record not found.'}</div>
          </div>
        </div>
      </div>
    );
  }

  const {
    risk_level,
    probability,
    confidence,
    modalities_used,
    modality_weights,
    top_factors,
    recommendations,
  } = result;

  const isHigh = risk_level === 'High';
  const isModerate = risk_level === 'Moderate';
  const accentCard = isHigh
    ? 'card--accent-rose'
    : isModerate
    ? 'card--accent-amber'
    : 'card--accent-emerald';
  const valueClass = isHigh
    ? 'metric-value--rose'
    : isModerate
    ? 'metric-value--amber'
    : 'metric-value--emerald';
  const barClass = isHigh
    ? 'progress-fill--rose'
    : isModerate
    ? 'progress-fill--amber'
    : 'progress-fill--emerald';

  const chartData = top_factors.map((f) => ({
    name: f.feature,
    contribution: Math.round(f.contribution * 100),
  }));

  const weights = [
    { key: 'patient', label: 'Patient Vitals', pct: (modality_weights.patient || 0) * 100, color: 'var(--accent-sky)', fill: 'progress-fill--sky' },
    { key: 'blood', label: 'Blood Report', pct: (modality_weights.blood || 0) * 100, color: 'var(--accent-rose)', fill: 'progress-fill--rose' },
    { key: 'ecg', label: 'ECG Waveform', pct: (modality_weights.ecg || 0) * 100, color: 'var(--accent-emerald)', fill: 'progress-fill--emerald' },
  ];

  return (
    <div className="page-container page-container--narrow">
      <div className="row-between no-print">
        <button
          type="button"
          onClick={() => navigate(`/assessment/${result.visit_id}`)}
          className="back-link"
        >
          <ArrowLeft size={15} /> Back to Assessment Workflow
        </button>

        <div className="row-wrap">
          <Link
            to={`/explainability/${result.prediction_id}`}
            className="btn btn-secondary btn--sm"
          >
            <BarChart3 size={14} style={{ color: 'var(--accent-sky)' }} />
            <span>Explainability Deep-Dive</span>
          </Link>
          <button
            type="button"
            onClick={() => window.print()}
            className="btn btn-secondary btn--sm"
          >
            <Printer size={14} />
            <span>Export / Print</span>
          </button>
        </div>
      </div>

      <article className={`card ${accentCard} stack-lg`}>
        {/* Header */}
        <div className="row-between" style={{ paddingBottom: 20, borderBottom: '1px solid var(--border-subtle)' }}>
          <div className="stack-sm" style={{ gap: 4 }}>
            <span className="section-kicker">Cardiovascular Risk Assessment Result</span>
            <h1 style={{ fontSize: '1.65rem', fontWeight: 800 }}>{result.patient_name}</h1>
            <p className="section-desc">
              Age {result.patient_age} yrs &bull;{' '}
              {result.patient_sex === 'M' || result.patient_sex === '1' ? 'Male' : 'Female'} &bull; Model{' '}
              <span className="mono" style={{ color: 'var(--accent-sky)' }}>{result.model_version}</span>
            </p>
          </div>

          <div className="subcard" style={{ padding: '10px 14px' }}>
            <div className="row-wrap" style={{ gap: 8 }}>
              <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginRight: 2 }}>
                Modalities:
              </span>
              {(['patient', 'blood', 'ecg'] as const).map((mod) => {
                const used = modalities_used.includes(mod);
                const label = mod === 'patient' ? 'Patient' : mod === 'blood' ? 'Blood OCR' : 'ECG';
                return (
                  <span key={mod} className={`badge ${used ? 'badge-emerald' : 'badge-amber'}`}>
                    {used ? <CheckCircle2 size={12} /> : <XCircle size={12} />}
                    <span>{label}</span>
                  </span>
                );
              })}
            </div>
          </div>
        </div>

        {/* 3 Primary Metric Cards */}
        <div className="grid grid-cols-3">
          <div className="metric-card">
            <span className="metric-label">Stratified Risk Category</span>
            <div className={`metric-value ${valueClass}`}>{risk_level} Risk</div>
            <p className="metric-foot">
              Thresholded from calibrated disease probability (&lt;33% Low, 33&ndash;66% Moderate, &gt;66% High).
            </p>
          </div>

          <div className="metric-card">
            <span className="metric-label">Disease Presence Probability</span>
            <div>
              <span className="metric-value">{(probability * 100).toFixed(1)}%</span>
              <span className="metric-unit">calibrated</span>
            </div>
            <div className="progress-track">
              <div
                className={`progress-fill ${barClass}`}
                style={{ width: `${Math.min(Math.max(probability * 100, 0), 100)}%` }}
              />
            </div>
          </div>

          <div className="metric-card">
            <div className="row-between">
              <span className="metric-label">Inference Confidence</span>
              <span className="badge badge-violet badge--xs">T-Scaled</span>
            </div>
            <div>
              <span className="metric-value metric-value--violet">
                {(confidence * 100).toFixed(1)}%
              </span>
              <span className="metric-unit">certainty</span>
            </div>
            <p className="metric-foot">
              Uncertainty estimate calibrated via post-hoc temperature scaling (Guo et al.).
            </p>
          </div>
        </div>

        {/* Adaptive Attention Weight Allocation */}
        <section className="subcard stack-md">
          <div className="row-between">
            <span className="row" style={{ fontSize: '0.84rem', fontWeight: 700, color: 'var(--text-primary)' }}>
              <Sparkles size={15} style={{ color: 'var(--accent-sky)' }} />
              Adaptive Attention Weight Allocation (wₘ Normalized)
            </span>
            <span style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>
              Sum over available modalities = 100%
            </span>
          </div>

          <div className="grid grid-cols-3">
            {weights.map((w) => {
              const active = modalities_used.includes(w.key);
              return (
                <div className="subcard--inset stack-sm" key={w.key}>
                  <div className="row-between" style={{ gap: 8 }}>
                    <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>{w.label}</span>
                    {!active && <span className="badge badge-amber badge--xs">Masked</span>}
                  </div>
                  <div
                    className="tabular"
                    style={{
                      fontFamily: 'var(--font-heading)',
                      fontSize: '1.35rem',
                      fontWeight: 700,
                      color: active ? w.color : 'var(--text-dim)',
                    }}
                  >
                    {w.pct.toFixed(1)}%
                  </div>
                  <div className="progress-track">
                    <div
                      className={`progress-fill ${w.fill}`}
                      style={{ width: `${Math.min(w.pct, 100)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        {/* Top Contributing Risk Factors */}
        <section className="stack-sm">
          <div>
            <h2 className="section-title">Top Contributing Risk Factors</h2>
            <p className="section-desc">
              Relative biomarker deviations from clinical reference intervals driving this prediction.
            </p>
          </div>

          {chartData.length > 0 ? (
            <div className="chart-box chart-box--bar">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={chartData}
                  layout="vertical"
                  margin={{ top: 8, right: 24, left: 12, bottom: 8 }}
                >
                  <CartesianGrid stroke="rgba(148,163,184,0.08)" horizontal={false} />
                  <XAxis type="number" unit="%" stroke="#64748b" fontSize={11} />
                  <YAxis
                    dataKey="name"
                    type="category"
                    stroke="#cbd5e1"
                    fontSize={12}
                    width={155}
                    tickLine={false}
                    axisLine={false}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f1729',
                      borderColor: 'rgba(148,163,184,0.25)',
                      borderRadius: '8px',
                      fontSize: '12px',
                    }}
                    formatter={(val: any) => [`${val}%`, 'Risk Contribution']}
                  />
                  <Bar dataKey="contribution" radius={[0, 6, 6, 0]} maxBarSize={26}>
                    {chartData.map((_, index) => (
                      <Cell
                        key={`cell-${index}`}
                        fill={index === 0 ? '#f43f5e' : index === 1 ? '#fb7185' : '#38bdf8'}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="subcard state-panel" style={{ padding: 28 }}>
              No factor attribution data available for this run.
            </div>
          )}
        </section>

        {/* Recommendations */}
        <section className="stack-sm">
          <h2 className="section-title">Guideline-Based Decision Support Recommendations</h2>
          <div className="rec-list">
            {recommendations.map((rec, idx) => (
              <div key={idx} className="rec-item">
                <div className="rec-index">{idx + 1}</div>
                <p className="rec-text">{rec}</p>
              </div>
            ))}
          </div>
        </section>

        {/* Disclaimer */}
        <div className="alert alert-amber">
          <AlertOctagon size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <div className="alert-title">Clinical Safety &amp; Regulatory Boundary</div>
            <div>{result.disclaimer}</div>
          </div>
        </div>
      </article>
    </div>
  );
};
