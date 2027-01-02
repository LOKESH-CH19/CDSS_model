import React, { useEffect, useState } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import { AlertCircle, ArrowLeft, Cpu, ShieldCheck, Waves } from 'lucide-react';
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
import { fetchModelInfo, fetchPredictionDetail, PredictResult } from '../api';

export const ExplainabilityView: React.FC = () => {
  const { predictionId } = useParams<{ predictionId: string }>();
  const navigate = useNavigate();

  const [result, setResult] = useState<PredictResult | null>(null);
  const [modelInfo, setModelInfo] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!predictionId) return;
    setLoading(true);
    setError(null);
    Promise.all([
      fetchPredictionDetail(predictionId),
      fetchModelInfo().catch(() => null),
    ])
      .then(([pred, info]) => {
        setResult(pred);
        setModelInfo(info);
      })
      .catch((err) => setError(err.message || 'Failed to load explainability data.'))
      .finally(() => setLoading(false));
  }, [predictionId]);

  if (loading) {
    return (
      <div className="page-container page-container--narrow">
        <div className="card state-panel">
          <div className="spinner" />
          <span>Loading explainability module...</span>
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
            <div className="alert-title">Explainability Unavailable</div>
            <div>{error || 'Prediction not found.'}</div>
          </div>
        </div>
      </div>
    );
  }

  const chartData = result.top_factors.map((f) => ({
    name: f.feature,
    contribution: Math.round(f.contribution * 100),
  }));

  const learnedTemp =
    result.calibration_temp !== null && result.calibration_temp !== undefined
      ? Number(result.calibration_temp).toFixed(4)
      : modelInfo?.learned_temperature !== undefined
      ? Number(modelInfo.learned_temperature).toFixed(4)
      : 'N/A';
  const validationEce =
    modelInfo?.validation_ece !== undefined
      ? Number(modelInfo.validation_ece).toFixed(4)
      : 'N/A';
  const activeMask = result.mask_key || modelInfo?.mask_key || null;

  return (
    <div className="page-container page-container--narrow">
      <button
        type="button"
        onClick={() => navigate(`/result/${predictionId}`)}
        className="back-link"
      >
        <ArrowLeft size={15} /> Back to Risk Summary
      </button>

      <article className="card stack-lg">
        <div className="stack-sm" style={{ gap: 6 }}>
          <span className="badge badge-violet badge--xs" style={{ alignSelf: 'flex-start' }}>
            Explainability Module
          </span>
          <h1 style={{ fontSize: '1.65rem', fontWeight: 800 }}>
            Inference Attribution &amp; Fusion Explainability
          </h1>
          <p className="page-subtitle" style={{ fontSize: '0.86rem' }}>
            Patient: <strong style={{ color: 'var(--text-primary)' }}>{result.patient_name}</strong> &bull;
            Transparent breakdown of masked attention fusion, feature attributions, and temperature calibration.
          </p>
        </div>

        {/* Section 1: Fusion Math */}
        <section className="subcard stack-md">
          <div className="row" style={{ color: 'var(--accent-sky)', fontWeight: 700, fontSize: '0.9rem' }}>
            <Cpu size={16} />
            <span>Adaptive Masked Attention Formulation</span>
          </div>
          <p style={{ fontSize: '0.83rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
            Available modalities are controlled by the binary availability mask{' '}
            <span className="mono" style={{ color: 'var(--accent-sky)' }}>a_m &isin; {'{0, 1}'}</span>:
          </p>
          <div className="formula-box">
            F = &Sigma;(a_m &middot; w_m &middot; E_m) / &Sigma;(a_m &middot; w_m)
          </div>
          <p style={{ fontSize: '0.81rem', color: 'var(--text-muted)', lineHeight: 1.6 }}>
            Where <span className="mono" style={{ color: 'var(--text-primary)' }}>E_m</span> is the 32-dim latent
            embedding from encoder <span className="mono">m</span>, and{' '}
            <span className="mono" style={{ color: 'var(--text-primary)' }}>w_m</span> is its learned attention
            weight. When ECG is absent (<span className="mono" style={{ color: 'var(--accent-amber)' }}>a_ECG = 0</span>),
            its contribution is zero in both numerator and denominator, renormalizing weights over present modalities without zero-imputation distortion.
          </p>
        </section>

        {/* Section 2: Attributions Chart */}
        <section className="stack-sm">
          <h2 className="section-title">Biomarker &amp; Demographic Attributions</h2>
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
                    formatter={(val: any) => [`${val}%`, 'Relative Attribution']}
                  />
                  <Bar dataKey="contribution" radius={[0, 6, 6, 0]} maxBarSize={26}>
                    {chartData.map((_, index) => (
                      <Cell key={`cell-${index}`} fill={index === 0 ? '#f43f5e' : '#38bdf8'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="subcard state-panel" style={{ padding: 28 }}>
              No feature attribution breakdown available for this prediction.
            </div>
          )}
        </section>

        {/* Section 3: ECG Saliency (if available from backend) */}
        {result.ecg_saliency?.has_ecg && (
          <section className="subcard stack-sm">
            <div className="row-between">
              <div className="row" style={{ color: 'var(--accent-emerald)', fontWeight: 700, fontSize: '0.9rem' }}>
                <Waves size={16} />
                <span>ECG Temporal Saliency</span>
              </div>
              {result.ecg_saliency.peak_window_sec && (
                <span className="badge badge-emerald mono">
                  Peak window: {result.ecg_saliency.peak_window_sec}
                </span>
              )}
            </div>
            <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.55 }}>
              {result.ecg_saliency.attribution_summary ||
                '1D-CNN temporal gradient attribution identified waveform segments contributing most strongly to the risk logit.'}
            </p>
          </section>
        )}

        {/* Section 4: Calibration */}
        <section className="subcard stack-md">
          <div className="row-between">
            <div className="row" style={{ color: 'var(--accent-violet)', fontWeight: 700, fontSize: '0.9rem' }}>
              <ShieldCheck size={16} />
              <span>Confidence Calibration (Guo et al. 2017)</span>
            </div>
            <div className="row-wrap">
              {activeMask && <span className="badge badge-sky mono">Mask [{activeMask}]</span>}
              <span className="badge badge-violet mono">T = {learnedTemp}</span>
              <span className="badge badge-emerald mono">Val ECE = {validationEce}</span>
            </div>
          </div>
          <p style={{ fontSize: '0.83rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
            Neural classifiers trained with cross-entropy loss can be overconfident. Post-hoc temperature scaling rescales raw logits before sigmoid conversion using a learned scalar parameter fitted on the held-out validation partition:
          </p>
          <div className="formula-box formula-box--violet">
            Calibrated Logits = Logits / T
          </div>
          <p style={{ fontSize: '0.81rem', color: 'var(--text-muted)', lineHeight: 1.6 }}>
            The reported confidence score (<strong style={{ color: 'var(--text-primary)' }}>{(result.confidence * 100).toFixed(1)}%</strong>) reflects calibrated certainty entropy rather than raw logit magnitude.
          </p>
        </section>
      </article>
    </div>
  );
};
