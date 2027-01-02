import React, { useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import {
  AlertCircle,
  AlertOctagon,
  ArrowLeft,
  ArrowRight,
  BarChart3,
  CheckCircle2,
  ClipboardCheck,
  Printer,
  Sparkles,
  Stethoscope,
  TrendingDown,
  TrendingUp,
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
import { useAuth } from '../context/AuthContext';

export const RiskResultView: React.FC = () => {
  const { predictionId } = useParams<{ predictionId: string }>();
  const navigate = useNavigate();
  const { user } = useAuth();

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
          <ArrowLeft size={15} /> Back to Patient Worklist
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
    modalities_missing,
    modality_weights,
    top_factors,
    recommendations,
    triage_priority,
    recommended_next_test,
    mask_key,
    calibration_temp,
    operating_threshold,
    data_mode,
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
    direction: f.direction,
  }));

  const weights = [
    { key: 'patient', label: 'Patient Vitals', pct: (modality_weights.patient || 0) * 100, color: 'var(--accent-sky)', fill: 'progress-fill--sky' },
    { key: 'blood', label: 'Blood Report', pct: (modality_weights.blood || 0) * 100, color: 'var(--accent-rose)', fill: 'progress-fill--rose' },
    { key: 'ecg', label: 'ECG Waveform', pct: (modality_weights.ecg || 0) * 100, color: 'var(--accent-emerald)', fill: 'progress-fill--emerald' },
  ];

  const completedCount = modalities_used.length;
  const formattedDate = result.created_at
    ? new Date(result.created_at).toLocaleString()
    : '—';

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
            <span>Print Clinical Summary</span>
          </button>
        </div>
      </div>

      <article className={`card ${accentCard} stack-lg`}>
        {/* Clinical Patient Banner */}
        <div className="row-between" style={{ paddingBottom: 20, borderBottom: '1px solid var(--border-subtle)', alignItems: 'flex-start', gap: 16 }}>
          <div className="stack-sm" style={{ gap: 6 }}>
            <div className="row-wrap">
              <span className="section-kicker">Cardiovascular Risk Assessment</span>
              {triage_priority && (
                <span className={`badge ${isHigh ? 'badge-rose' : isModerate ? 'badge-amber' : 'badge-emerald'} badge--xs`}>
                  {triage_priority}
                </span>
              )}
              <span className="badge badge-amber badge--xs">
                {data_mode === 'synthetic_paired_demo' ? 'Prototype Demo Model' : 'Real-Cohort Model'}
              </span>
            </div>
            <h1 style={{ fontSize: '1.65rem', fontWeight: 800 }}>{result.patient_name}</h1>
            <p className="section-desc">
              Age {result.patient_age} yrs &bull;{' '}
              {result.patient_sex === 'M' || result.patient_sex === '1' ? 'Male' : 'Female'} &bull; Assessed{' '}
              {formattedDate} &bull; Model{' '}
              <span className="mono" style={{ color: 'var(--accent-sky)' }}>{result.model_version}</span>
            </p>
          </div>

          <div className="subcard" style={{ padding: '10px 14px' }}>
            <div className="row-wrap" style={{ gap: 8 }}>
              <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginRight: 2 }}>
                Evidence ({completedCount}/3):
              </span>
              {(['patient', 'blood', 'ecg'] as const).map((mod) => {
                const used = modalities_used.includes(mod);
                const label = mod === 'patient' ? 'Vitals' : mod === 'blood' ? 'Blood' : 'ECG';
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

        {/* 4 Primary Clinical Snapshot Metrics */}
        <div className="grid grid-cols-4">
          <div className="metric-card">
            <span className="metric-label">Risk Tier</span>
            <div className={`metric-value ${valueClass}`} style={{ fontSize: '1.55rem' }}>
              {risk_level}
            </div>
            <p className="metric-foot">&lt;33% Low &bull; 33&ndash;66% Mod &bull; &ge;66% High</p>
          </div>

          <div className="metric-card">
            <span className="metric-label">Calibrated Prob.</span>
            <div>
              <span className="metric-value" style={{ fontSize: '1.55rem' }}>
                {(probability * 100).toFixed(1)}%
              </span>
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
              <span className="metric-label">Confidence</span>
              <span className="badge badge-violet badge--xs">T-Scaled</span>
            </div>
            <div>
              <span className="metric-value metric-value--violet" style={{ fontSize: '1.55rem' }}>
                {(confidence * 100).toFixed(1)}%
              </span>
            </div>
            <p className="metric-foot">
              {calibration_temp !== null && calibration_temp !== undefined
                ? `Mask T = ${calibration_temp.toFixed(3)}`
                : 'Entropy certainty'}
            </p>
          </div>

          <div className="metric-card">
            <span className="metric-label">Operating Cutoff</span>
            <div>
              <span className="metric-value" style={{ fontSize: '1.55rem', color: 'var(--accent-sky)' }}>
                {operating_threshold !== null && operating_threshold !== undefined
                  ? `${(operating_threshold * 100).toFixed(1)}%`
                  : '50.0%'}
              </span>
            </div>
            <p className="metric-foot mono">
              Mask [{mask_key || '1,0,0'}]
            </p>
          </div>
        </div>

        {/* Next Best Diagnostic Action Callout (only shown when modalities are missing) */}
        {recommended_next_test && modalities_missing.length > 0 && (
          <section className="next-test-banner no-print">
            <div className="row" style={{ alignItems: 'flex-start', gap: 12, flex: 1 }}>
              <div className="kpi-icon kpi-icon--sky" style={{ width: 38, height: 38 }}>
                <ClipboardCheck size={18} />
              </div>
              <div className="stack-sm" style={{ gap: 2 }}>
                <span style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--accent-sky)', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                  Next Best Diagnostic Action &bull; Missing {modalities_missing.join(' + ').toUpperCase()}
                </span>
                <p style={{ fontSize: '0.84rem', color: 'var(--text-primary)', lineHeight: 1.5 }}>
                  {recommended_next_test}
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => navigate(`/assessment/${result.visit_id}`)}
              className="btn btn-outline-sky btn--sm"
            >
              <span>Add Missing Test</span>
              <ArrowRight size={14} />
            </button>
          </section>
        )}

        {/* Adaptive Attention Weight Allocation */}
        <section className="subcard stack-md">
          <div className="row-between">
            <span className="row" style={{ fontSize: '0.84rem', fontWeight: 700, color: 'var(--text-primary)' }}>
              <Sparkles size={15} style={{ color: 'var(--accent-sky)' }} />
              Adaptive Attention Weight Allocation (wₘ Normalized)
            </span>
            <span style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>
              Sum across available modalities = 100%
            </span>
          </div>

          <div className="grid grid-cols-3">
            {weights.map((w) => {
              const active = modalities_used.includes(w.key);
              return (
                <div className="subcard--inset stack-sm" key={w.key}>
                  <div className="row-between" style={{ gap: 8 }}>
                    <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>{w.label}</span>
                    {!active && <span className="badge badge-amber badge--xs">Masked (0%)</span>}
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

        {/* Top Contributing Risk Factors (Chart + Structured Clinical Table) */}
        <section className="stack-md">
          <div>
            <h2 className="section-title">Key Clinical Risk Drivers</h2>
            <p className="section-desc">
              SHAP feature attributions and biomarker deviations ordered by magnitude of influence on this prediction.
            </p>
          </div>

          {chartData.length > 0 ? (
            <div className="grid grid-cols-2" style={{ gap: 16 }}>
              <div className="chart-box chart-box--bar" style={{ height: 240 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={chartData}
                    layout="vertical"
                    margin={{ top: 8, right: 20, left: 8, bottom: 8 }}
                  >
                    <CartesianGrid stroke="rgba(148,163,184,0.08)" horizontal={false} />
                    <XAxis type="number" unit="%" stroke="#64748b" fontSize={11} />
                    <YAxis
                      dataKey="name"
                      type="category"
                      stroke="#cbd5e1"
                      fontSize={11}
                      width={135}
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
                      formatter={(val: any) => [`${val}%`, 'Impact Magnitude']}
                    />
                    <Bar dataKey="contribution" radius={[0, 6, 6, 0]} maxBarSize={24}>
                      {chartData.map((item, index) => (
                        <Cell
                          key={`cell-${index}`}
                          fill={item.direction === 'decreases_risk' ? '#34d399' : '#fb7185'}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>

              <div className="subcard" style={{ padding: 0, overflow: 'hidden' }}>
                <table className="data-table" style={{ fontSize: '0.8rem' }}>
                  <thead>
                    <tr>
                      <th>Biomarker / Feature</th>
                      <th>Effect</th>
                      <th className="col-right">Impact</th>
                    </tr>
                  </thead>
                  <tbody>
                    {top_factors.map((f, idx) => {
                      const protective = f.direction === 'decreases_risk';
                      return (
                        <tr key={idx}>
                          <td className="cell-primary" style={{ fontSize: '0.8rem' }}>
                            {f.feature}
                          </td>
                          <td>
                            <span className={`badge badge--xs ${protective ? 'badge-emerald' : 'badge-rose'}`}>
                              {protective ? <TrendingDown size={11} /> : <TrendingUp size={11} />}
                              {protective ? 'Protective' : 'Increases'}
                            </span>
                          </td>
                          <td className="col-right mono">
                            {(f.contribution * 100).toFixed(1)}%
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <div className="subcard state-panel" style={{ padding: 28 }}>
              No factor attribution data available for this run.
            </div>
          )}
        </section>

        {/* Actionable Recommendations */}
        <section className="stack-sm">
          <h2 className="section-title">Guideline-Based Decision Support Plan</h2>
          <div className="rec-list">
            {recommendations.map((rec, idx) => (
              <div key={idx} className="rec-item">
                <div className="rec-index">{idx + 1}</div>
                <p className="rec-text">{rec}</p>
              </div>
            ))}
          </div>
        </section>

        {/* Clinician Sign-Off Block (visible in app & print) */}
        <div className="subcard row-between" style={{ padding: '12px 16px', fontSize: '0.78rem', color: 'var(--text-muted)' }}>
          <div className="row" style={{ gap: 8 }}>
            <Stethoscope size={15} style={{ color: 'var(--accent-sky)' }} />
            <span>
              Prepared for: <strong style={{ color: 'var(--text-primary)' }}>{user?.name || 'Attending Physician'}</strong>{' '}
              {user?.email ? `(${user.email})` : ''}
            </span>
          </div>
          <span className="mono">{result.prediction_id.slice(0, 8)}</span>
        </div>

        {/* Disclaimer */}
        <div className="alert alert-amber">
          <AlertOctagon size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <div className="alert-title">Clinical Safety &amp; Regulatory Boundary</div>
            <div>
              {result.disclaimer}{' '}
              {data_mode === 'synthetic_paired_demo' &&
                'Live prototype predictions use synthetic-paired blood/ECG fixtures for workflow demonstration; refer to Model & Benchmarks for real PTB-XL (N = 18,845) validation metrics.'}
            </div>
          </div>
        </div>
      </article>
    </div>
  );
};
