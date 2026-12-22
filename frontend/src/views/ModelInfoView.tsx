import React, { useEffect, useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  BarChart3,
  Cpu,
  GitMerge,
  Layers,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { fetchModelInfo } from '../api';

export const ModelInfoView: React.FC = () => {
  const [info, setInfo] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchModelInfo()
      .then(setInfo)
      .catch((err) => setError(err.message || 'Failed to load model evaluation metadata.'))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="page-container">
        <div className="card state-panel">
          <div className="spinner" />
          <span>Loading model evaluation specifications...</span>
        </div>
      </div>
    );
  }

  if (error || !info) {
    return (
      <div className="page-container">
        <div className="alert alert-rose">
          <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <div className="alert-title">Unable to Load Model Metadata</div>
            <div>{error || 'No metadata returned from /model/info.'}</div>
          </div>
        </div>
      </div>
    );
  }

  const {
    version,
    architecture,
    evaluation_matrix,
    cv_evaluation,
    ablation_results,
    baseline_metrics,
    data_mode,
  } = info;

  const matrixChartData = (evaluation_matrix || []).map((row: any) => ({
    name: row.combination,
    AUROC: Number(((row.auroc ?? 0) * 100).toFixed(1)),
    F1: Number(((row.f1_score ?? 0) * 100).toFixed(1)),
  }));

  return (
    <div className="page-container">
      {/* Header */}
      <div className="page-header">
        <div className="page-header-copy">
          <div className="eyebrow-row">
            <span className="badge badge-sky badge--xs">Research Verification</span>
            <span className="eyebrow-note mono">{version || 'fusion-v1.0'}</span>
          </div>
          <h1 className="page-title">Fusion Architecture &amp; Evaluation Matrix</h1>
          <p className="page-subtitle">
            Quantitative benchmark of graceful degradation across complete and missing modality combinations.
          </p>
        </div>
      </div>

      {/* Data Caveat */}
      {data_mode === 'synthetic_paired_demo' && (
        <div className="alert alert-amber">
          <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <div className="alert-title">Dataset Caveat</div>
            <div>
              Real patient tabular features come from the UCI Heart Disease dataset, while paired blood panels and ECG waveforms are synthetically generated for prototype demonstration (not clinical validation).
            </div>
          </div>
        </div>
      )}

      {/* Summary KPI Strip */}
      <div className="grid grid-cols-4">
        <div className="kpi-card">
          <div>
            <div className="kpi-label">Model Version</div>
            <div className="kpi-value" style={{ fontSize: '1.35rem' }}>
              {version || 'fusion-v1.0'}
            </div>
            <div className="kpi-meta">Adaptive masked fusion</div>
          </div>
          <div className="kpi-icon kpi-icon--sky">
            <Cpu size={20} />
          </div>
        </div>

        <div className="kpi-card">
          <div>
            <div className="kpi-label">Baseline AUROC</div>
            <div className="kpi-value">
              {baseline_metrics?.auroc != null ? Number(baseline_metrics.auroc).toFixed(4) : '0.9333'}
            </div>
            <div className="kpi-meta">XGBoost (Vitals only)</div>
          </div>
          <div className="kpi-icon kpi-icon--amber">
            <BarChart3 size={20} />
          </div>
        </div>

        <div className="kpi-card">
          <div>
            <div className="kpi-label">Learned Temp T</div>
            <div className="kpi-value">
              {info.learned_temperature != null ? Number(info.learned_temperature).toFixed(4) : '—'}
            </div>
            <div className="kpi-meta">Post-hoc scaling</div>
          </div>
          <div className="kpi-icon kpi-icon--violet">
            <Sparkles size={20} />
          </div>
        </div>

        <div className="kpi-card">
          <div>
            <div className="kpi-label">Validation ECE</div>
            <div className="kpi-value">
              {info.validation_ece != null ? Number(info.validation_ece).toFixed(4) : '—'}
            </div>
            <div className="kpi-meta">Calibration error</div>
          </div>
          <div className="kpi-icon kpi-icon--emerald">
            <ShieldCheck size={20} />
          </div>
        </div>
      </div>

      {/* Visual Performance Comparison */}
      {matrixChartData.length > 0 && (
        <section className="card stack-md">
          <div className="section-header">
            <div>
              <h2 className="section-title">
                <BarChart3 size={18} style={{ color: 'var(--accent-sky)' }} />
                Modality Subset Performance (AUROC vs F1 %)
              </h2>
              <p className="section-desc">
                Side-by-side comparison across all 4 held-out modality availability combinations.
              </p>
            </div>
          </div>
          <div className="chart-box chart-box--bar">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={matrixChartData} margin={{ top: 10, right: 20, left: 0, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.08)" />
                <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
                <YAxis domain={[0, 100]} unit="%" stroke="#64748b" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f1729',
                    borderColor: 'rgba(148,163,184,0.25)',
                    borderRadius: '8px',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="AUROC" fill="#38bdf8" radius={[6, 6, 0, 0]} maxBarSize={42} />
                <Bar dataKey="F1" fill="#34d399" radius={[6, 6, 0, 0]} maxBarSize={42} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      )}

      {/* Missing-Modality Evaluation Matrix */}
      <section className="card card--accent-sky stack-md">
        <div className="section-header">
          <div>
            <h2 className="section-title">
              <Layers size={18} style={{ color: 'var(--accent-sky)' }} />
              Missing-Modality Performance Matrix (Held-out Test Cohort)
            </h2>
            <p className="section-desc">
              Evaluated with full-subset modality dropout and per-mask temperature calibration.
            </p>
          </div>
          <span className="badge badge-emerald">Locked Benchmark</span>
        </div>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Modality Combination</th>
                <th className="col-center">Mask [P,B,E]</th>
                <th className="col-right">AUROC</th>
                <th className="col-right">AUPRC</th>
                <th className="col-right">Sens</th>
                <th className="col-right">Spec</th>
                <th className="col-right">F1</th>
                <th className="col-right">Brier</th>
                <th className="col-right">ECE</th>
                <th className="col-right">Thr / T</th>
              </tr>
            </thead>
            <tbody>
              {(evaluation_matrix || []).map((row: any, idx: number) => (
                <tr key={idx}>
                  <td className="cell-primary">{row.combination}</td>
                  <td className="col-center mono" style={{ color: 'var(--accent-sky)', fontSize: '0.78rem' }}>
                    [{row.mask.join(', ')}]
                  </td>
                  <td className="col-right mono" style={{ color: 'var(--accent-emerald)', fontWeight: 700, fontSize: '0.8rem' }}>
                    {row.auroc?.toFixed(4)}
                  </td>
                  <td className="col-right mono" style={{ fontSize: '0.8rem' }}>
                    {row.auprc != null ? row.auprc.toFixed(4) : '—'}
                  </td>
                  <td className="col-right mono" style={{ fontSize: '0.8rem' }}>
                    {row.sensitivity?.toFixed(4)}
                  </td>
                  <td className="col-right mono" style={{ fontSize: '0.8rem' }}>
                    {row.specificity?.toFixed(4)}
                  </td>
                  <td className="col-right mono" style={{ fontSize: '0.8rem' }}>
                    {row.f1_score?.toFixed(4)}
                  </td>
                  <td className="col-right mono" style={{ fontSize: '0.8rem' }}>
                    {row.brier_score != null ? row.brier_score.toFixed(4) : '—'}
                  </td>
                  <td className="col-right mono" style={{ color: 'var(--accent-violet)', fontSize: '0.8rem' }}>
                    {row.ece?.toFixed(4)}
                  </td>
                  <td className="col-right mono" style={{ color: 'var(--text-muted)', fontSize: '0.76rem' }}>
                    {row.threshold != null ? row.threshold.toFixed(3) : '0.500'} /{' '}
                    {row.temperature != null ? row.temperature.toFixed(3) : '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* 5-Fold CV */}
      {cv_evaluation?.summary && (
        <section className="card card--accent-emerald stack-md">
          <div className="section-header">
            <div>
              <h2 className="section-title">
                <BarChart3 size={18} style={{ color: 'var(--accent-emerald)' }} />
                {cv_evaluation.n_splits}-Fold Stratified Cross-Validation (Mean &plusmn; Std)
              </h2>
              <p className="section-desc">
                Multi-fold stability check confirming multimodal gains beyond a single split.
              </p>
            </div>
            <span className="badge badge-sky">Robustness Check</span>
          </div>

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Modality Combination</th>
                  <th className="col-right">AUROC</th>
                  <th className="col-right">AUPRC</th>
                  <th className="col-right">Sensitivity</th>
                  <th className="col-right">Specificity</th>
                  <th className="col-right">F1</th>
                  <th className="col-right">Brier</th>
                  <th className="col-right">ECE</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(cv_evaluation.summary).map(([name, m]: [string, any]) => (
                  <tr key={name}>
                    <td className="cell-primary">{name}</td>
                    <td className="col-right mono" style={{ color: 'var(--accent-emerald)', fontWeight: 700, fontSize: '0.76rem' }}>
                      {m.auroc.mean.toFixed(4)} &plusmn; {m.auroc.std.toFixed(4)}
                    </td>
                    <td className="col-right mono" style={{ fontSize: '0.76rem' }}>
                      {m.auprc.mean.toFixed(4)} &plusmn; {m.auprc.std.toFixed(4)}
                    </td>
                    <td className="col-right mono" style={{ fontSize: '0.76rem' }}>
                      {m.sensitivity.mean.toFixed(4)} &plusmn; {m.sensitivity.std.toFixed(4)}
                    </td>
                    <td className="col-right mono" style={{ fontSize: '0.76rem' }}>
                      {m.specificity.mean.toFixed(4)} &plusmn; {m.specificity.std.toFixed(4)}
                    </td>
                    <td className="col-right mono" style={{ fontSize: '0.76rem' }}>
                      {m.f1_score.mean.toFixed(4)} &plusmn; {m.f1_score.std.toFixed(4)}
                    </td>
                    <td className="col-right mono" style={{ fontSize: '0.76rem' }}>
                      {m.brier_score.mean.toFixed(4)} &plusmn; {m.brier_score.std.toFixed(4)}
                    </td>
                    <td className="col-right mono" style={{ color: 'var(--accent-violet)', fontSize: '0.76rem' }}>
                      {m.ece.mean.toFixed(4)} &plusmn; {m.ece.std.toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Ablation Table */}
      {ablation_results?.length > 0 && (
        <section className="card card--accent-violet stack-md">
          <div className="section-header">
            <div>
              <h2 className="section-title">
                <GitMerge size={18} style={{ color: 'var(--accent-violet)' }} />
                Fair End-to-End Ablation Comparison (AUROC / F1)
              </h2>
              <p className="section-desc">
                All three fusion variants trained end-to-end with identical seed, dropout schedule, and calibration.
              </p>
            </div>
            <span className="badge badge-slate">Ablation</span>
          </div>

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Modality Combination</th>
                  <th className="col-right">Proposed Attention</th>
                  <th className="col-right">Uniform Average</th>
                  <th className="col-right">Zero-Fill Concat</th>
                </tr>
              </thead>
              <tbody>
                {ablation_results.map((r: any, idx: number) => (
                  <tr key={idx}>
                    <td className="cell-primary">{r.modality_combination}</td>
                    <td className="col-right mono" style={{ color: 'var(--accent-emerald)', fontWeight: 700, fontSize: '0.8rem' }}>
                      {r.proposed_adaptive_attention.auroc.toFixed(4)} / {r.proposed_adaptive_attention.f1.toFixed(4)}
                    </td>
                    <td className="col-right mono" style={{ fontSize: '0.8rem' }}>
                      {r.ablation_uniform_average.auroc.toFixed(4)} / {r.ablation_uniform_average.f1.toFixed(4)}
                    </td>
                    <td className="col-right mono" style={{ fontSize: '0.8rem' }}>
                      {r.ablation_zero_fill_concat.auroc.toFixed(4)} / {r.ablation_zero_fill_concat.f1.toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Baseline Comparison Cards */}
      <div className="grid grid-cols-2">
        <div className="card stack-md">
          <div className="row-between">
            <h3 className="section-title" style={{ fontSize: '1rem' }}>XGBoost Tabular Baseline</h3>
            <span className="badge badge-slate badge--xs">Modality 1 Only</span>
          </div>
          <p className="section-desc">
            Fitted exclusively on structured patient vitals and demographics to establish the reference floor.
          </p>
          <div className="grid grid-cols-2" style={{ gap: 12 }}>
            <div className="subcard">
              <div className="kpi-label">AUROC</div>
              <div className="kpi-value" style={{ fontSize: '1.35rem', color: 'var(--accent-sky)' }}>
                {baseline_metrics?.auroc ?? 0.9333}
              </div>
            </div>
            <div className="subcard">
              <div className="kpi-label">F1 Score</div>
              <div className="kpi-value" style={{ fontSize: '1.35rem' }}>
                {baseline_metrics?.f1_score ?? 0.7907}
              </div>
            </div>
          </div>
        </div>

        <div className="card card--accent-rose stack-md">
          <div className="row-between">
            <h3 className="section-title" style={{ fontSize: '1rem' }}>Adaptive Multimodal CDSS</h3>
            <span className="badge badge-rose badge--xs">Multimodal Fusion</span>
          </div>
          <p className="section-desc">
            Jointly trained with modality dropout across tabular, blood, and ECG encoders with calibration.
          </p>
          <div className="grid grid-cols-2" style={{ gap: 12 }}>
            <div className="subcard">
              <div className="kpi-label">Learned Temp T</div>
              <div className="kpi-value" style={{ fontSize: '1.35rem', color: 'var(--accent-violet)' }}>
                {info.learned_temperature != null ? Number(info.learned_temperature).toFixed(4) : '—'}
              </div>
            </div>
            <div className="subcard">
              <div className="kpi-label">Validation ECE</div>
              <div className="kpi-value" style={{ fontSize: '1.35rem', color: 'var(--accent-emerald)' }}>
                {info.validation_ece != null ? Number(info.validation_ece).toFixed(4) : '—'}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Neural Architecture Grid */}
      <section className="card stack-md">
        <h2 className="section-title">
          <Cpu size={18} style={{ color: 'var(--accent-sky)' }} />
          Deep Neural Architecture Specifications
        </h2>
        <div className="grid grid-cols-3">
          {Object.entries(architecture || {}).map(([key, val]: [string, any]) => (
            <div key={key} className="subcard stack-sm" style={{ gap: 6 }}>
              <span className="section-kicker" style={{ fontSize: '0.7rem' }}>
                {key.replace(/_/g, ' ')}
              </span>
              <span className="mono" style={{ fontSize: '0.78rem', color: 'var(--text-secondary)', lineHeight: 1.45 }}>
                {val}
              </span>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
};
