import React, { useEffect, useState } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import { AlertCircle, ArrowLeft, ArrowRight, TrendingUp } from 'lucide-react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { fetchPatientDetail, fetchPatientHistory, HistoryItem, PatientDetail } from '../api';

export const HistoryView: React.FC = () => {
  const { patientId } = useParams<{ patientId: string }>();
  const navigate = useNavigate();

  const [patient, setPatient] = useState<PatientDetail | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!patientId) return;
    setLoading(true);
    setError(null);
    Promise.all([fetchPatientDetail(patientId), fetchPatientHistory(patientId)])
      .then(([p, h]) => {
        setPatient(p);
        setHistory(h);
      })
      .catch((err) => setError(err.message || 'Failed to load patient history.'))
      .finally(() => setLoading(false));
  }, [patientId]);

  if (loading) {
    return (
      <div className="page-container page-container--narrow">
        <div className="card state-panel">
          <div className="spinner" />
          <span>Loading patient longitudinal history...</span>
        </div>
      </div>
    );
  }

  if (error || !patient) {
    return (
      <div className="page-container page-container--narrow">
        <button type="button" onClick={() => navigate('/')} className="back-link">
          <ArrowLeft size={15} /> Back to Dashboard
        </button>
        <div className="alert alert-rose">
          <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <div className="alert-title">History Unavailable</div>
            <div>{error || 'Patient not found.'}</div>
          </div>
        </div>
      </div>
    );
  }

  const activeVisitId = patient.visits?.[0]?.visit_id;
  const chartData = history.map((item, idx) => ({
    encounter: `Visit ${idx + 1}`,
    date: new Date(item.visit_date).toLocaleDateString(),
    probability: Math.round(item.probability * 100),
    confidence: Math.round(item.confidence * 100),
  }));

  const riskBadgeClass = (level: string) =>
    level === 'High' ? 'badge-rose' : level === 'Moderate' ? 'badge-amber' : 'badge-emerald';

  return (
    <div className="page-container page-container--narrow">
      <div className="row-between">
        <button type="button" onClick={() => navigate('/')} className="back-link">
          <ArrowLeft size={15} /> Back to Dashboard
        </button>
        {activeVisitId && (
          <button
            type="button"
            onClick={() => navigate(`/assessment/${activeVisitId}`)}
            className="btn btn-primary btn--sm"
          >
            <span>Open Assessment</span>
            <ArrowRight size={13} />
          </button>
        )}
      </div>

      <article className="card stack-lg">
        {/* Header */}
        <div className="row-between" style={{ paddingBottom: 20, borderBottom: '1px solid var(--border-subtle)' }}>
          <div className="row" style={{ gap: 14 }}>
            <div className="patient-avatar patient-avatar--lg">
              {patient.name.charAt(0).toUpperCase()}
            </div>
            <div>
              <span className="badge badge-sky badge--xs">Longitudinal Trajectory</span>
              <h1 style={{ fontSize: '1.5rem', fontWeight: 800, marginTop: 4 }}>{patient.name}</h1>
              <p className="section-desc">
                MRN: <span className="mono">{patient.medical_record_number || 'N/A'}</span> &bull; Age{' '}
                {patient.age} yrs &bull; {patient.sex === 'M' || patient.sex === '1' ? 'Male' : 'Female'}
              </p>
            </div>
          </div>

          <div className="subcard" style={{ padding: '12px 18px', textAlign: 'right' }}>
            <div className="kpi-label">Recorded Runs</div>
            <div className="kpi-value" style={{ fontSize: '1.5rem' }}>
              {history.length}
            </div>
          </div>
        </div>

        {/* Trajectory Chart */}
        {chartData.length > 0 ? (
          <section className="stack-sm">
            <h2 className="section-title">
              <TrendingUp size={17} style={{ color: 'var(--accent-sky)' }} />
              Cardiovascular Risk Trajectory
            </h2>
            <div className="chart-box chart-box--line">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData} margin={{ top: 12, right: 20, left: 0, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                  <XAxis dataKey="encounter" stroke="#64748b" fontSize={11} />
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
                  <Line
                    type="monotone"
                    dataKey="probability"
                    name="Risk Probability (%)"
                    stroke="#f43f5e"
                    strokeWidth={2.5}
                    dot={{ r: 5 }}
                  />
                  <Line
                    type="monotone"
                    dataKey="confidence"
                    name="Confidence (%)"
                    stroke="#c084fc"
                    strokeWidth={2}
                    strokeDasharray="4 4"
                    dot={{ r: 4 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </section>
        ) : (
          <div className="subcard state-panel">
            No predictions have been executed for this patient yet. Open the assessment workflow to generate the first risk estimate.
          </div>
        )}

        {/* History Table */}
        {history.length > 0 && (
          <section className="stack-sm">
            <h2 className="section-title">Historical Assessment Records</h2>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Encounter</th>
                    <th>Date</th>
                    <th>Modalities</th>
                    <th>Risk Estimate</th>
                    <th className="col-right">Confidence</th>
                    <th className="col-right">Action</th>
                  </tr>
                </thead>
                <tbody>
                  {history.map((h, idx) => (
                    <tr key={h.prediction_id}>
                      <td className="cell-primary">Run #{idx + 1}</td>
                      <td className="mono" style={{ fontSize: '0.78rem' }}>
                        {new Date(h.visit_date).toLocaleDateString()}
                      </td>
                      <td>
                        <div className="row-wrap" style={{ gap: 6 }}>
                          {h.modalities_used.map((m) => (
                            <span key={m} className="badge badge-emerald badge--xs">
                              {m}
                            </span>
                          ))}
                          {h.modalities_missing.map((m) => (
                            <span key={m} className="badge badge-amber badge--xs">
                              -{m}
                            </span>
                          ))}
                        </div>
                      </td>
                      <td>
                        <span className={`badge ${riskBadgeClass(h.risk_level)}`}>
                          {h.risk_level} ({(h.probability * 100).toFixed(0)}%)
                        </span>
                      </td>
                      <td className="col-right mono" style={{ fontSize: '0.8rem' }}>
                        {(h.confidence * 100).toFixed(1)}%
                      </td>
                      <td className="col-right">
                        <button
                          type="button"
                          onClick={() => navigate(`/result/${h.prediction_id}`)}
                          className="btn btn-secondary btn--sm"
                        >
                          View Report
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </article>
    </div>
  );
};
