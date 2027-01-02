import React, { useCallback, useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Activity,
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  Heart,
  Layers,
  Plus,
  RefreshCw,
  Search,
  ShieldAlert,
  Sparkles,
  Users,
  X,
  XCircle,
} from 'lucide-react';
import {
  createPatient,
  fetchPatientDetail,
  fetchPatients,
  PatientDetail,
  PatientItem,
  seedDemoPatients,
} from '../api';
import { useAuth } from '../context/AuthContext';
import { useToast } from '../components/Toast';

type TriageFilter = 'all' | 'High' | 'Moderate' | 'Low' | 'partial' | 'pending';

interface EnrichedPatient extends PatientItem {
  modalities: { patient: boolean; blood: boolean; ecg: boolean };
  latestPrediction: {
    id: string;
    risk_level: 'Low' | 'Moderate' | 'High';
    probability: number;
    confidence: number;
  } | null;
}

export const Dashboard: React.FC = () => {
  const navigate = useNavigate();
  const { showToast } = useToast();
  const { user } = useAuth();

  const [patients, setPatients] = useState<EnrichedPatient[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [searchTerm, setSearchTerm] = useState('');
  const [triageFilter, setTriageFilter] = useState<TriageFilter>('all');
  const [seeding, setSeeding] = useState(false);

  const [showModal, setShowModal] = useState(false);
  const [newPatient, setNewPatient] = useState({
    name: '',
    age: 55,
    sex: 'M',
    medical_record_number: '',
  });
  const [creating, setCreating] = useState(false);

  const loadPatients = useCallback(async () => {
    try {
      setLoading(true);
      setError(null);
      const list = await fetchPatients();

      const details = await Promise.all(
        list.map(async (p): Promise<PatientDetail | null> => {
          try {
            return await fetchPatientDetail(p.id);
          } catch {
            return null;
          }
        })
      );

      const enriched: EnrichedPatient[] = list.map((p, idx) => {
        const detail = details[idx];
        const visit =
          detail?.visits?.find((v) => v.visit_id === p.active_visit_id) ||
          detail?.visits?.[0];
        return {
          ...p,
          modalities: visit?.modalities || { patient: false, blood: false, ecg: false },
          latestPrediction: visit?.latest_prediction || null,
        };
      });

      setPatients(enriched);
    } catch (err: any) {
      setError(err.message || 'Failed to load patient records from backend.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadPatients();
  }, [loadPatients]);

  useEffect(() => {
    if (!showModal) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setShowModal(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [showModal]);

  const handleCreatePatient = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newPatient.name.trim()) return;
    try {
      setCreating(true);
      const res = await createPatient({
        name: newPatient.name.trim(),
        age: Number(newPatient.age),
        sex: newPatient.sex,
        medical_record_number:
          newPatient.medical_record_number.trim() ||
          `MRN-${Math.floor(10000 + Math.random() * 90000)}`,
      });
      setShowModal(false);
      setNewPatient({ name: '', age: 55, sex: 'M', medical_record_number: '' });
      showToast(`Registered ${res.name}. Opening assessment workflow.`, 'success');
      await loadPatients();
      if (res.active_visit_id) {
        navigate(`/assessment/${res.active_visit_id}`);
      }
    } catch (err: any) {
      showToast(err.message || 'Error registering patient.', 'error');
    } finally {
      setCreating(false);
    }
  };

  const handleSeedDemo = async () => {
    try {
      setSeeding(true);
      const res = await seedDemoPatients();
      if (res.count > 0) {
        showToast(`Added ${res.count} demo patient(s) to your private panel.`, 'success');
      } else {
        showToast('Demo cases are already present in your panel.', 'info');
      }
      await loadPatients();
    } catch (err: any) {
      showToast(err.message || 'Could not load demo patients.', 'error');
    } finally {
      setSeeding(false);
    }
  };

  const riskRank = (p: EnrichedPatient): number => {
    if (!p.latestPrediction) return 3;
    if (p.latestPrediction.risk_level === 'High') return 0;
    if (p.latestPrediction.risk_level === 'Moderate') return 1;
    return 2;
  };

  const isPartial = (p: EnrichedPatient) =>
    !p.modalities.patient || !p.modalities.blood || !p.modalities.ecg;

  const filteredPatients = patients
    .filter((p) => {
      const matchesQuery =
        p.name.toLowerCase().includes(searchTerm.toLowerCase()) ||
        (p.medical_record_number &&
          p.medical_record_number.toLowerCase().includes(searchTerm.toLowerCase()));
      if (!matchesQuery) return false;
      if (triageFilter === 'all') return true;
      if (triageFilter === 'partial') return isPartial(p);
      if (triageFilter === 'pending') return !p.latestPrediction;
      return p.latestPrediction?.risk_level === triageFilter;
    })
    .sort((a, b) => {
      const diff = riskRank(a) - riskRank(b);
      if (diff !== 0) return diff;
      const probA = a.latestPrediction?.probability ?? -1;
      const probB = b.latestPrediction?.probability ?? -1;
      return probB - probA;
    });

  // Dynamic KPIs derived from backend data
  const totalPatients = patients.length;
  const highRiskCount = patients.filter((p) => p.latestPrediction?.risk_level === 'High').length;
  const moderateRiskCount = patients.filter((p) => p.latestPrediction?.risk_level === 'Moderate').length;
  const lowRiskCount = patients.filter((p) => p.latestPrediction?.risk_level === 'Low').length;
  const pendingCount = patients.filter((p) => !p.latestPrediction).length;
  const activeEncounters = patients.filter((p) => Boolean(p.active_visit_id)).length;
  const completeModalities = patients.filter((p) => !isPartial(p)).length;
  const missingModalityCases = patients.filter((p) => isPartial(p)).length;

  const robert = patients.find((p) => p.name === 'Robert Chen');
  const sarah = patients.find((p) => p.name === 'Sarah Jenkins');

  const riskBadgeClass = (level?: string) =>
    level === 'High' ? 'badge-rose' : level === 'Moderate' ? 'badge-amber' : 'badge-emerald';

  return (
    <div className="page-container">
      {/* Header */}
      <div className="page-header">
        <div className="page-header-copy">
          <div className="eyebrow-row">
            <span className="badge badge-sky badge--xs">Private Doctor Panel</span>
            <span className="badge badge-amber badge--xs">Demo Inference (Synthetic-Paired)</span>
          </div>
          <h1 className="page-title">
            {user?.name ? `${user.name} — Cardiology Worklist` : 'Cardiology Triage Worklist'}
          </h1>
          <p className="page-subtitle">
            Prioritized by cardiovascular risk tier. Missing diagnostic modalities are masked dynamically without blocking triage.
          </p>
        </div>

        <div className="row-wrap">
          <button
            type="button"
            onClick={loadPatients}
            className="btn btn-secondary"
            title="Refresh records"
          >
            <RefreshCw size={15} />
            Refresh
          </button>
          <button
            type="button"
            onClick={() => setShowModal(true)}
            className="btn btn-primary"
          >
            <Plus size={16} />
            Register Patient
          </button>
        </div>
      </div>

      {/* Backend error banner */}
      {error && (
        <div className="alert alert-rose" role="alert">
          <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div style={{ flex: 1 }}>
            <div className="alert-title">Backend Connection Issue</div>
            <div>{error}</div>
          </div>
          <button type="button" onClick={loadPatients} className="btn btn-secondary btn--sm">
            Retry
          </button>
        </div>
      )}

      {/* KPI Summary Strip */}
      <div className="grid grid-cols-4">
        <div className="kpi-card">
          <div>
            <div className="kpi-label">Registered Patients</div>
            <div className="kpi-value">{loading ? '—' : totalPatients}</div>
            <div className="kpi-meta">Synced with backend DB</div>
          </div>
          <div className="kpi-icon kpi-icon--sky">
            <Users size={20} />
          </div>
        </div>

        <div className="kpi-card">
          <div>
            <div className="kpi-label">High-Risk Priority</div>
            <div className="kpi-value" style={{ color: highRiskCount > 0 ? 'var(--accent-rose)' : undefined }}>
              {loading ? '—' : highRiskCount}
            </div>
            <div className="kpi-meta">Needs urgent review</div>
          </div>
          <div className="kpi-icon kpi-icon--rose">
            <Activity size={20} />
          </div>
        </div>

        <div className="kpi-card">
          <div>
            <div className="kpi-label">Complete (3/3)</div>
            <div className="kpi-value">{loading ? '—' : completeModalities}</div>
            <div className="kpi-meta">Vitals + Blood + ECG</div>
          </div>
          <div className="kpi-icon kpi-icon--emerald">
            <Layers size={20} />
          </div>
        </div>

        <div className="kpi-card">
          <div>
            <div className="kpi-label">Partial Modalities</div>
            <div className="kpi-value">{loading ? '—' : missingModalityCases}</div>
            <div className="kpi-meta">{activeEncounters} active encounters</div>
          </div>
          <div className="kpi-icon kpi-icon--amber">
            <ShieldAlert size={20} />
          </div>
        </div>
      </div>

      {/* Featured Evaluation Personas (only shown when present in this doctor's panel) */}
      {(robert || sarah) && (
      <section className="stack-sm">
        <div className="section-kicker">
          <Sparkles size={15} />
          <span>Featured Evaluation Cases</span>
        </div>

        <div className="grid grid-cols-2">
          {/* Robert Chen */}
          {robert && (
          <div className="card card--interactive card--accent-sky persona-card">
            <div className="persona-top">
              <div className="persona-body">
                <div className="row-wrap">
                  <span className="badge badge-sky badge--xs">Upper Bound Benchmark</span>
                  {robert?.latestPrediction && (
                    <span className={`badge ${riskBadgeClass(robert.latestPrediction.risk_level)} badge--xs`}>
                      {robert.latestPrediction.risk_level} ({(robert.latestPrediction.probability * 100).toFixed(0)}%)
                    </span>
                  )}
                </div>
                <h2 className="persona-name">Robert Chen (Age 62, M)</h2>
                <p className="persona-desc">
                  Complete multimodal dataset available: clinical vitals, high-risk blood panel, and 12-lead ischemic ECG waveform.
                </p>
              </div>
              <div className="kpi-icon kpi-icon--sky">
                <Heart size={20} />
              </div>
            </div>

            <div className="persona-footer">
              <div className="modality-strip">
                <div className="modality-pills">
                  <span className={`modality-chip ${robert?.modalities.patient ? 'modality-chip--ok' : 'modality-chip--missing'}`}>
                    {robert?.modalities.patient ? <CheckCircle2 size={13} /> : <XCircle size={13} />} Vitals
                  </span>
                  <span className={`modality-chip ${robert?.modalities.blood ? 'modality-chip--ok' : 'modality-chip--missing'}`}>
                    {robert?.modalities.blood ? <CheckCircle2 size={13} /> : <XCircle size={13} />} Blood
                  </span>
                  <span className={`modality-chip ${robert?.modalities.ecg ? 'modality-chip--ok' : 'modality-chip--missing'}`}>
                    {robert?.modalities.ecg ? <CheckCircle2 size={13} /> : <XCircle size={13} />} ECG
                  </span>
                </div>
                <span className="mask-tag">
                  Mask: [{robert?.modalities.patient ? 1 : 0}, {robert?.modalities.blood ? 1 : 0}, {robert?.modalities.ecg ? 1 : 0}]
                </span>
              </div>

              <button
                type="button"
                disabled={!robert?.active_visit_id}
                onClick={() => robert?.active_visit_id && navigate(`/assessment/${robert.active_visit_id}`)}
                className="btn btn-secondary btn--full"
              >
                <span>Launch Assessment Workflow</span>
                <ArrowRight size={15} />
              </button>
            </div>
          </div>
          )}

          {/* Sarah Jenkins */}
          {sarah && (
          <div className="card card--interactive card--accent-rose persona-card">
            <div className="persona-top">
              <div className="persona-body">
                <div className="row-wrap">
                  <span className="badge badge-rose badge--xs">Primary Research Showcase</span>
                  {sarah?.latestPrediction && (
                    <span className={`badge ${riskBadgeClass(sarah.latestPrediction.risk_level)} badge--xs`}>
                      {sarah.latestPrediction.risk_level} ({(sarah.latestPrediction.probability * 100).toFixed(0)}%)
                    </span>
                  )}
                </div>
                <h2 className="persona-name">Sarah Jenkins (Age 55, F)</h2>
                <p className="persona-desc">
                  <strong style={{ color: '#fda4af' }}>ECG deliberately omitted.</strong> System dynamically masks absent ECG embedding, renormalizes attention weights, and flags ECG in recommendations.
                </p>
              </div>
              <div className="kpi-icon kpi-icon--rose">
                <ShieldAlert size={20} />
              </div>
            </div>

            <div className="persona-footer">
              <div className="modality-strip">
                <div className="modality-pills">
                  <span className={`modality-chip ${sarah?.modalities.patient ? 'modality-chip--ok' : 'modality-chip--missing'}`}>
                    {sarah?.modalities.patient ? <CheckCircle2 size={13} /> : <XCircle size={13} />} Vitals
                  </span>
                  <span className={`modality-chip ${sarah?.modalities.blood ? 'modality-chip--ok' : 'modality-chip--missing'}`}>
                    {sarah?.modalities.blood ? <CheckCircle2 size={13} /> : <XCircle size={13} />} Blood
                  </span>
                  <span className={`modality-chip ${sarah?.modalities.ecg ? 'modality-chip--ok' : 'modality-chip--missing'}`}>
                    {sarah?.modalities.ecg ? <CheckCircle2 size={13} /> : <XCircle size={13} />} ECG{!sarah?.modalities.ecg ? ' (Missing)' : ''}
                  </span>
                </div>
                <span className="mask-tag">
                  Mask: [{sarah?.modalities.patient ? 1 : 0}, {sarah?.modalities.blood ? 1 : 0}, {sarah?.modalities.ecg ? 1 : 0}]
                </span>
              </div>

              <button
                type="button"
                disabled={!sarah?.active_visit_id}
                onClick={() => sarah?.active_visit_id && navigate(`/assessment/${sarah.active_visit_id}`)}
                className="btn btn-primary btn--full"
              >
                <span>Demonstrate Missing-ECG Adaptation</span>
                <ArrowRight size={15} />
              </button>
            </div>
          </div>
          )}
        </div>
      </section>
      )}

      {/* Registered Patient Directory */}
      <section className="card stack-md">
        <div className="section-header">
          <div>
            <h2 className="section-title">Patient Triage Queue</h2>
            <p className="section-desc">
              Sorted by risk priority (High &rarr; Moderate &rarr; Low &rarr; Pending). Shows modality completeness and recommended next actions.
            </p>
          </div>
          <div className="search-box">
            <Search size={15} className="search-box-icon" />
            <input
              type="text"
              placeholder="Search name or MRN..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              className="form-input form-input--search"
              aria-label="Search patients by name or MRN"
            />
          </div>
        </div>

        {/* Triage Filter Bar */}
        {patients.length > 0 && (
          <div className="filter-chips" role="tablist" aria-label="Filter patients by triage status">
            {(
              [
                { key: 'all', label: `All (${totalPatients})` },
                { key: 'High', label: `High Risk (${highRiskCount})` },
                { key: 'Moderate', label: `Moderate (${moderateRiskCount})` },
                { key: 'Low', label: `Low (${lowRiskCount})` },
                { key: 'partial', label: `Missing Modality (${missingModalityCases})` },
                { key: 'pending', label: `Pending (${pendingCount})` },
              ] as { key: TriageFilter; label: string }[]
            ).map((chip) => (
              <button
                key={chip.key}
                type="button"
                role="tab"
                aria-selected={triageFilter === chip.key}
                onClick={() => setTriageFilter(chip.key)}
                className={`filter-chip${triageFilter === chip.key ? ' filter-chip--active' : ''}`}
              >
                {chip.label}
              </button>
            ))}
          </div>
        )}

        {loading ? (
          <div className="state-panel">
            <div className="spinner" />
            <span>Loading clinical records...</span>
          </div>
        ) : filteredPatients.length === 0 ? (
          <div className="state-panel" style={{ gap: 14 }}>
            <span>
              {patients.length === 0
                ? 'Your private patient panel is empty. Register your first patient or load the 3 showcase demo cases.'
                : 'No patient records match your current search or triage filter.'}
            </span>
            {patients.length === 0 && (
              <div className="row-wrap" style={{ justifyContent: 'center' }}>
                <button
                  type="button"
                  onClick={() => setShowModal(true)}
                  className="btn btn-primary btn--sm"
                >
                  <Plus size={14} /> Register First Patient
                </button>
                <button
                  type="button"
                  disabled={seeding}
                  onClick={handleSeedDemo}
                  className="btn btn-secondary btn--sm"
                >
                  <Sparkles size={14} style={{ color: 'var(--accent-sky)' }} />
                  {seeding ? 'Loading...' : 'Load 3 Demo Cases'}
                </button>
              </div>
            )}
          </div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Patient</th>
                  <th>MRN</th>
                  <th>Demographics</th>
                  <th>Modalities (P / B / E)</th>
                  <th>Latest Risk</th>
                  <th className="col-right">Actions</th>
                </tr>
              </thead>
              <tbody>
                {filteredPatients.map((patient) => (
                  <tr key={patient.id}>
                    <td>
                      <div className="patient-cell">
                        <div className="patient-avatar">{patient.name.charAt(0).toUpperCase()}</div>
                        <div>
                          <div className="cell-primary">{patient.name}</div>
                          <div style={{ fontSize: '0.72rem', color: 'var(--text-dim)' }}>
                            {patient.active_visit_id ? 'Encounter Active' : 'No Active Visit'}
                          </div>
                        </div>
                      </div>
                    </td>
                    <td className="mono" style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                      {patient.medical_record_number || 'N/A'}
                    </td>
                    <td style={{ fontSize: '0.82rem' }}>
                      {patient.age} yrs &bull; {patient.sex === 'M' || patient.sex === '1' ? 'Male' : 'Female'}
                    </td>
                    <td>
                      <div className="mod-dots" title="Patient Vitals / Blood Report / ECG Waveform">
                        <span className={`mod-dot ${patient.modalities.patient ? 'mod-dot--on' : 'mod-dot--off'}`}>
                          P
                        </span>
                        <span className={`mod-dot ${patient.modalities.blood ? 'mod-dot--on' : 'mod-dot--off'}`}>
                          B
                        </span>
                        <span className={`mod-dot ${patient.modalities.ecg ? 'mod-dot--on' : 'mod-dot--off'}`}>
                          E
                        </span>
                      </div>
                    </td>
                    <td>
                      {patient.latestPrediction ? (
                        <button
                          type="button"
                          onClick={() => navigate(`/result/${patient.latestPrediction!.id}`)}
                          className={`badge ${riskBadgeClass(patient.latestPrediction.risk_level)}`}
                          style={{ cursor: 'pointer' }}
                        >
                          {patient.latestPrediction.risk_level} &bull; {(patient.latestPrediction.probability * 100).toFixed(0)}%
                        </button>
                      ) : (
                        <span className="badge badge-slate">Pending Run</span>
                      )}
                    </td>
                    <td className="col-right">
                      <div className="table-actions">
                        <button
                          type="button"
                          onClick={() => navigate(`/history/${patient.id}`)}
                          className="btn btn-secondary btn--sm"
                        >
                          History
                        </button>
                        {patient.active_visit_id && (
                          <button
                            type="button"
                            onClick={() => navigate(`/assessment/${patient.active_visit_id}`)}
                            className="btn btn-outline-sky btn--sm"
                          >
                            <span>Assessment</span>
                            <ArrowRight size={13} />
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Register Patient Modal */}
      {showModal && (
        <div
          className="modal-backdrop"
          onClick={(e) => {
            if (e.target === e.currentTarget) setShowModal(false);
          }}
        >
          <div className="modal-dialog" role="dialog" aria-modal="true" aria-labelledby="register-modal-title">
            <div className="modal-header">
              <h3 id="register-modal-title" className="modal-title">
                Register Clinical Patient
              </h3>
              <button
                type="button"
                className="icon-btn"
                aria-label="Close modal"
                onClick={() => setShowModal(false)}
              >
                <X size={18} />
              </button>
            </div>

            <form onSubmit={handleCreatePatient} className="stack-md">
              <div className="form-field">
                <label className="form-label" htmlFor="patient-name">
                  Full Name *
                </label>
                <input
                  id="patient-name"
                  type="text"
                  required
                  autoFocus
                  placeholder="e.g. Thomas Wayne"
                  value={newPatient.name}
                  onChange={(e) => setNewPatient({ ...newPatient, name: e.target.value })}
                  className="form-input"
                />
              </div>

              <div className="grid grid-cols-2" style={{ gap: 14 }}>
                <div className="form-field">
                  <label className="form-label" htmlFor="patient-age">
                    Age (years) *
                  </label>
                  <input
                    id="patient-age"
                    type="number"
                    min={1}
                    max={120}
                    required
                    value={newPatient.age}
                    onChange={(e) =>
                      setNewPatient({ ...newPatient, age: parseInt(e.target.value, 10) || 50 })
                    }
                    className="form-input"
                  />
                </div>
                <div className="form-field">
                  <label className="form-label" htmlFor="patient-sex">
                    Biological Sex *
                  </label>
                  <select
                    id="patient-sex"
                    value={newPatient.sex}
                    onChange={(e) => setNewPatient({ ...newPatient, sex: e.target.value })}
                    className="form-input form-select"
                  >
                    <option value="M">Male (M)</option>
                    <option value="F">Female (F)</option>
                  </select>
                </div>
              </div>

              <div className="form-field">
                <label className="form-label" htmlFor="patient-mrn">
                  Medical Record Number (MRN)
                </label>
                <input
                  id="patient-mrn"
                  type="text"
                  placeholder="Leave blank to auto-generate"
                  value={newPatient.medical_record_number}
                  onChange={(e) =>
                    setNewPatient({ ...newPatient, medical_record_number: e.target.value })
                  }
                  className="form-input mono"
                />
              </div>

              <div className="form-actions">
                <button
                  type="button"
                  onClick={() => setShowModal(false)}
                  className="btn btn-secondary"
                >
                  Cancel
                </button>
                <button type="submit" disabled={creating} className="btn btn-primary">
                  {creating ? 'Saving...' : 'Register & Start Assessment'}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
};
