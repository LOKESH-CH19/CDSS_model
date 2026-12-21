import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { 
  Users, Activity, Heart, FileText, Waves, AlertTriangle, 
  ArrowRight, Plus, Search, Sparkles, CheckCircle2, XCircle, ShieldAlert 
} from 'lucide-react';
import { fetchPatients, PatientItem, createPatient } from '../api';

export const Dashboard: React.FC = () => {
  const navigate = useNavigate();
  const [patients, setPatients] = useState<PatientItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [searchTerm, setSearchTerm] = useState('');
  const [showModal, setShowModal] = useState(false);
  const [newPatient, setNewPatient] = useState({ name: '', age: 55, sex: 'M', medical_record_number: '' });
  const [creating, setCreating] = useState(false);

  useEffect(() => {
    loadPatients();
  }, []);

  const loadPatients = async () => {
    try {
      setLoading(true);
      const data = await fetchPatients();
      setPatients(data);
    } catch (err) {
      console.error('Failed to load patients', err);
    } finally {
      setLoading(false);
    }
  };

  const handleCreatePatient = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newPatient.name.trim()) return;
    try {
      setCreating(true);
      const res = await createPatient({
        name: newPatient.name,
        age: Number(newPatient.age),
        sex: newPatient.sex,
        medical_record_number: newPatient.medical_record_number || `MRN-${Math.floor(10000 + Math.random() * 90000)}`,
      });
      setShowModal(false);
      setNewPatient({ name: '', age: 55, sex: 'M', medical_record_number: '' });
      await loadPatients();
      if (res.active_visit_id) {
        navigate(`/assessment/${res.active_visit_id}`);
      }
    } catch (err: any) {
      alert(err.message || 'Error registering patient');
    } finally {
      setCreating(false);
    }
  };

  const filteredPatients = patients.filter(p => 
    p.name.toLowerCase().includes(searchTerm.toLowerCase()) || 
    (p.medical_record_number && p.medical_record_number.toLowerCase().includes(searchTerm.toLowerCase()))
  );

  return (
    <div className="max-w-7xl mx-auto px-6 py-8 space-y-8">
      {/* Top Banner & Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 mb-1">
            <span className="badge badge-rose">Research Prototype</span>
            <span className="text-xs text-slate-400">IEEE / B.Tech Implementation</span>
          </div>
          <h1 className="text-3xl font-extrabold text-white">Clinical Decision Support Portal</h1>
          <p className="text-sm text-slate-400 mt-1">
            Adaptive attention-weighted multimodal fusion across Patient Vitals, Blood Reports, and ECG signals.
          </p>
        </div>
        <button
          onClick={() => setShowModal(true)}
          className="btn btn-primary self-start md:self-auto shadow-lg"
        >
          <Plus className="w-4 h-4" />
          Register New Patient
        </button>
      </div>

      {/* Featured Demonstration Showcase Cards */}
      <div className="space-y-3">
        <h2 className="text-sm font-bold uppercase tracking-wider text-sky-400 flex items-center gap-2">
          <Sparkles className="w-4 h-4" />
          Featured Evaluation Personas (Section 28 Demonstration)
        </h2>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
          {/* Persona 1: Complete Modalities */}
          <div className="glass-panel p-5 relative overflow-hidden border-sky-500/20 hover:border-sky-500/40 transition-all">
            <div className="flex items-start justify-between">
              <div>
                <span className="badge badge-cyan text-[11px] mb-2">Upper Bound Benchmark</span>
                <h3 className="text-lg font-bold text-white">Robert Chen (Age 62, M)</h3>
                <p className="text-xs text-slate-300 mt-1">
                  Complete multimodal dataset available: Clinical vitals, high-risk blood panel, and 12-lead ischemic ECG waveform.
                </p>
              </div>
              <div className="w-10 h-10 rounded-xl bg-sky-500/10 flex items-center justify-center text-sky-400">
                <Heart className="w-5 h-5" />
              </div>
            </div>

            <div className="flex items-center gap-2 mt-4 pt-3 border-t border-white/5 text-xs text-slate-400">
              <span className="flex items-center gap-1 text-emerald-400"><CheckCircle2 className="w-3.5 h-3.5" /> Vitals [1]</span>
              <span className="flex items-center gap-1 text-emerald-400"><CheckCircle2 className="w-3.5 h-3.5" /> Blood [1]</span>
              <span className="flex items-center gap-1 text-emerald-400"><CheckCircle2 className="w-3.5 h-3.5" /> ECG [1]</span>
              <span className="ml-auto font-mono text-[11px] text-sky-300">Mask: [1, 1, 1]</span>
            </div>

            <button
              onClick={() => {
                const p = patients.find(x => x.name === "Robert Chen");
                if (p?.active_visit_id) navigate(`/assessment/${p.active_visit_id}`);
              }}
              className="mt-4 w-full btn btn-secondary text-xs py-2 flex items-center justify-center gap-2"
            >
              Launch Assessment Workflow <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>

          {/* Persona 2: Missing ECG - The Core Showcase */}
          <div className="glass-panel p-5 relative overflow-hidden border-rose-500/30 hover:border-rose-500/50 transition-all bg-gradient-to-br from-rose-950/20 via-transparent to-transparent">
            <div className="flex items-start justify-between">
              <div>
                <span className="badge badge-rose text-[11px] mb-2">Primary Research Showcase</span>
                <h3 className="text-lg font-bold text-white">Sarah Jenkins (Age 55, F)</h3>
                <p className="text-xs text-slate-300 mt-1">
                  <strong className="text-rose-300">ECG deliberately omitted.</strong> System dynamically masks absent ECG embedding, renormalizes weights, and flags ECG in clinical suggestions.
                </p>
              </div>
              <div className="w-10 h-10 rounded-xl bg-rose-500/10 flex items-center justify-center text-rose-400">
                <ShieldAlert className="w-5 h-5" />
              </div>
            </div>

            <div className="flex items-center gap-2 mt-4 pt-3 border-t border-white/5 text-xs text-slate-400">
              <span className="flex items-center gap-1 text-emerald-400"><CheckCircle2 className="w-3.5 h-3.5" /> Vitals [1]</span>
              <span className="flex items-center gap-1 text-emerald-400"><CheckCircle2 className="w-3.5 h-3.5" /> Blood [1]</span>
              <span className="flex items-center gap-1 text-amber-400"><XCircle className="w-3.5 h-3.5" /> ECG [0] (Missing)</span>
              <span className="ml-auto font-mono text-[11px] text-rose-300">Mask: [1, 1, 0]</span>
            </div>

            <button
              onClick={() => {
                const p = patients.find(x => x.name === "Sarah Jenkins");
                if (p?.active_visit_id) navigate(`/assessment/${p.active_visit_id}`);
              }}
              className="mt-4 w-full btn btn-primary text-xs py-2 flex items-center justify-center gap-2"
            >
              Demonstrate Missing-ECG Adaptation <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      </div>

      {/* Directory Section */}
      <div className="glass-panel p-6 space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <h2 className="text-lg font-bold text-white">Registered Patient Directory</h2>
            <p className="text-xs text-slate-400">Manage patient intake, upload multimodal diagnostic assets, and view clinical histories</p>
          </div>
          <div className="relative w-full sm:w-72">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-3" />
            <input
              type="text"
              placeholder="Search by patient name or MRN..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              className="form-input pl-9 text-xs"
            />
          </div>
        </div>

        {loading ? (
          <div className="py-12 text-center text-slate-400 text-sm">Loading clinical records...</div>
        ) : filteredPatients.length === 0 ? (
          <div className="py-12 text-center text-slate-400 text-sm">No patient records found matching your query.</div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-white/10 text-xs uppercase tracking-wider text-slate-400">
                  <th className="pb-3 font-semibold">Patient Name</th>
                  <th className="pb-3 font-semibold">MRN</th>
                  <th className="pb-3 font-semibold">Age / Sex</th>
                  <th className="pb-3 font-semibold">Encounter Status</th>
                  <th className="pb-3 font-semibold text-right">Clinical Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5">
                {filteredPatients.map((patient) => (
                  <tr key={patient.id} className="hover:bg-white/[0.02] transition-colors">
                    <td className="py-3.5 font-medium text-white flex items-center gap-3">
                      <div className="w-8 h-8 rounded-full bg-slate-800 border border-white/10 flex items-center justify-center text-xs font-bold text-sky-400">
                        {patient.name.charAt(0)}
                      </div>
                      {patient.name}
                    </td>
                    <td className="py-3.5 text-xs font-mono text-slate-400">
                      {patient.medical_record_number || 'N/A'}
                    </td>
                    <td className="py-3.5 text-xs text-slate-300">
                      {patient.age} yrs • {patient.sex === 'M' || patient.sex === '1' ? 'Male' : 'Female'}
                    </td>
                    <td className="py-3.5">
                      <span className="badge badge-emerald text-[11px]">Encounter Active</span>
                    </td>
                    <td className="py-3.5 text-right space-x-2">
                      <button
                        onClick={() => navigate(`/history/${patient.id}`)}
                        className="btn btn-secondary text-xs py-1.5 px-3"
                      >
                        History
                      </button>
                      {patient.active_visit_id && (
                        <button
                          onClick={() => navigate(`/assessment/${patient.active_visit_id}`)}
                          className="btn btn-outline-cyan text-xs py-1.5 px-3"
                        >
                          Assessment <ArrowRight className="w-3 h-3 ml-1" />
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Modal for New Patient */}
      {showModal && (
        <div className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="glass-panel-elevated p-6 w-full max-w-md space-y-5 animate-in fade-in zoom-in-95 duration-200">
            <div className="flex items-center justify-between border-b border-white/10 pb-3">
              <h3 className="text-lg font-bold text-white">Register Clinical Patient</h3>
              <button onClick={() => setShowModal(false)} className="text-slate-400 hover:text-white">✕</button>
            </div>

            <form onSubmit={handleCreatePatient} className="space-y-4">
              <div>
                <label className="form-label">Full Name *</label>
                <input
                  type="text"
                  required
                  placeholder="e.g. Thomas Wayne"
                  value={newPatient.name}
                  onChange={(e) => setNewPatient({ ...newPatient, name: e.target.value })}
                  className="form-input"
                />
              </div>

              <div className="grid grid-cols-2 gap-4">
                <div>
                  <label className="form-label">Age (years) *</label>
                  <input
                    type="number"
                    min="1"
                    max="120"
                    required
                    value={newPatient.age}
                    onChange={(e) => setNewPatient({ ...newPatient, age: parseInt(e.target.value) || 50 })}
                    className="form-input"
                  />
                </div>
                <div>
                  <label className="form-label">Biological Sex *</label>
                  <select
                    value={newPatient.sex}
                    onChange={(e) => setNewPatient({ ...newPatient, sex: e.target.value })}
                    className="form-input"
                  >
                    <option value="M">Male (M)</option>
                    <option value="F">Female (F)</option>
                  </select>
                </div>
              </div>

              <div>
                <label className="form-label">Medical Record Number (MRN)</label>
                <input
                  type="text"
                  placeholder="Leave blank to auto-generate"
                  value={newPatient.medical_record_number}
                  onChange={(e) => setNewPatient({ ...newPatient, medical_record_number: e.target.value })}
                  className="form-input text-xs font-mono"
                />
              </div>

              <div className="flex justify-end gap-3 pt-3 border-t border-white/10">
                <button
                  type="button"
                  onClick={() => setShowModal(false)}
                  className="btn btn-secondary text-xs"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={creating}
                  className="btn btn-primary text-xs"
                >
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
