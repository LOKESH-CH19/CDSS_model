import React, { useEffect, useState } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { ArrowLeft, Clock, TrendingUp, Heart, CheckCircle2, XCircle } from 'lucide-react';
import { fetchPatientDetail, fetchPatientHistory } from '../api';
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid } from 'recharts';

export const HistoryView: React.FC = () => {
  const { patientId } = useParams<{ patientId: string }>();
  const navigate = useNavigate();
  const [patient, setPatient] = useState<any>(null);
  const [history, setHistory] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    if (patientId) {
      Promise.all([fetchPatientDetail(patientId), fetchPatientHistory(patientId)])
        .then(([p, h]) => {
          setPatient(p);
          setHistory(h);
        })
        .catch(console.error)
        .finally(() => setLoading(false));
    }
  }, [patientId]);

  if (loading || !patient) {
    return <div className="py-20 text-center text-slate-400">Loading patient longitudinal history...</div>;
  }

  const chartData = history.map((item, idx) => ({
    encounter: `Visit ${idx + 1}`,
    date: new Date(item.visit_date).toLocaleDateString(),
    probability: Math.round(item.probability * 100),
    confidence: Math.round(item.confidence * 100),
  }));

  return (
    <div className="max-w-5xl mx-auto px-6 py-8 space-y-6">
      <button
        onClick={() => navigate('/')}
        className="flex items-center gap-2 text-xs font-semibold text-slate-400 hover:text-white transition-colors"
      >
        <ArrowLeft className="w-4 h-4" /> Back to Dashboard
      </button>

      <div className="glass-panel p-8 space-y-8">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-6 border-b border-white/10">
          <div>
            <span className="badge badge-cyan mb-2">Longitudinal Trajectory</span>
            <h1 className="text-2xl font-bold text-white">{patient.name}</h1>
            <p className="text-xs text-slate-400 mt-1">
              MRN: <span className="font-mono text-slate-300">{patient.medical_record_number}</span> • Age: {patient.age} yrs • Biological Sex: {patient.sex === 'M' || patient.sex === '1' ? 'Male' : 'Female'}
            </p>
          </div>
          <div className="text-right">
            <span className="text-xs text-slate-400">Total Encounters</span>
            <p className="text-2xl font-bold text-white">{history.length}</p>
          </div>
        </div>

        {/* Longitudinal Risk Trajectory Graph */}
        {chartData.length > 0 ? (
          <div className="space-y-3">
            <h3 className="text-base font-bold text-white flex items-center gap-2">
              <TrendingUp className="w-4 h-4 text-sky-400" /> Cardiovascular Risk Trajectory
            </h3>
            <div className="h-64 w-full bg-[#050811] rounded-2xl p-4 border border-white/10">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData} margin={{ top: 10, right: 30, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="encounter" stroke="#64748b" fontSize={11} />
                  <YAxis domain={[0, 100]} unit="%" stroke="#64748b" fontSize={11} />
                  <Tooltip 
                    contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '8px', fontSize: '11px' }}
                  />
                  <Line type="monotone" dataKey="probability" name="Risk Probability" stroke="#f43f5e" strokeWidth={2.5} dot={{ r: 5 }} />
                  <Line type="monotone" dataKey="confidence" name="Inference Confidence" stroke="#a855f7" strokeWidth={2} strokeDasharray="4 4" />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        ) : (
          <div className="py-12 text-center text-slate-400 text-sm">
            No past predictions recorded for this patient yet. Execute an assessment from the dashboard.
          </div>
        )}

        {/* Encounters Table */}
        <div className="space-y-4">
          <h3 className="text-base font-bold text-white">Historical Assessment Records</h3>
          <div className="space-y-3">
            {history.map((h, idx) => (
              <div key={h.prediction_id} className="p-4 rounded-xl bg-white/[0.02] border border-white/5 flex items-center justify-between hover:bg-white/[0.04] transition-colors">
                <div>
                  <div className="flex items-center gap-2">
                    <span className="font-semibold text-sm text-white">Encounter #{idx + 1}</span>
                    <span className="text-xs text-slate-400">{new Date(h.visit_date).toLocaleDateString()}</span>
                  </div>
                  <div className="flex items-center gap-2 mt-1.5 text-xs text-slate-400">
                    <span>Modalities Used: {h.modalities_used.join(', ')}</span>
                    {h.modalities_missing.length > 0 && (
                      <span className="text-amber-400/90">(Missing: {h.modalities_missing.join(', ')})</span>
                    )}
                  </div>
                </div>

                <div className="flex items-center gap-4">
                  <div className="text-right">
                    <span className={`badge ${h.risk_level === 'High' ? 'badge-rose' : h.risk_level === 'Moderate' ? 'badge-amber' : 'badge-emerald'}`}>
                      {h.risk_level} ({(h.probability * 100).toFixed(0)}%)
                    </span>
                    <p className="text-[10px] text-slate-400 mt-1">Conf: {(h.confidence * 100).toFixed(0)}%</p>
                  </div>
                  <button
                    onClick={() => navigate(`/result/${h.prediction_id}`)}
                    className="btn btn-secondary text-xs py-1.5 px-3"
                  >
                    View
                  </button>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
