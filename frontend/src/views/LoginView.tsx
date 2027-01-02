import React, { useState } from 'react';
import { Navigate, useNavigate } from 'react-router-dom';
import {
  AlertCircle,
  ArrowRight,
  Heart,
  Lock,
  Mail,
  ShieldCheck,
  Sparkles,
  Stethoscope,
  UserPlus,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { useToast } from '../components/Toast';

export const LoginView: React.FC = () => {
  const { user, loading, login, register } = useAuth();
  const { showToast } = useToast();
  const navigate = useNavigate();

  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!loading && user) {
    return <Navigate to="/" replace />;
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);

    if (mode === 'register' && name.trim().length < 2) {
      setError('Please enter your full clinician name (at least 2 characters).');
      return;
    }
    if (password.length < 6) {
      setError('Password must be at least 6 characters.');
      return;
    }

    try {
      setSubmitting(true);
      if (mode === 'login') {
        await login(email.trim(), password);
        showToast('Signed in to your doctor workspace.', 'success');
      } else {
        await register(name.trim(), email.trim(), password);
        showToast('Doctor account created. Your private workspace is ready.', 'success');
      }
      navigate('/', { replace: true });
    } catch (err: any) {
      setError(err.message || 'Authentication failed. Please check your credentials.');
    } finally {
      setSubmitting(false);
    }
  };

  const fillDemoCredentials = () => {
    setMode('login');
    setEmail('doctor@hospital.org');
    setPassword('doctor123');
    setError(null);
  };

  return (
    <div className="auth-shell">
      <div className="auth-grid">
        {/* Left Clinical Briefing Panel */}
        <section className="auth-briefing">
          <div className="brand" style={{ marginBottom: 8 }}>
            <div className="brand-icon" style={{ width: 44, height: 44 }}>
              <Heart size={22} strokeWidth={2.2} />
            </div>
            <div className="brand-text">
              <div className="brand-title-row">
                <span className="brand-title" style={{ fontSize: '1.15rem' }}>
                  Adaptive Multimodal CDSS
                </span>
                <span className="badge badge-sky badge--xs">Clinical Portal</span>
              </div>
              <span className="brand-subtitle">Cardiovascular Risk Decision Support</span>
            </div>
          </div>

          <div className="stack-sm">
            <h1 className="auth-hero-title">
              Evidence-backed triage, even when diagnostic tests are missing.
            </h1>
            <p className="auth-hero-copy">
              Each physician signs into an isolated patient workspace powered by masked attention
              multimodal fusion across structured vitals, OCR blood panels, and ECG waveforms.
            </p>
          </div>

          <div className="auth-stats">
            <div className="auth-stat">
              <span className="auth-stat-value tabular">18,845</span>
              <span className="auth-stat-label">Real PTB-XL 12-Lead ECGs Validated</span>
            </div>
            <div className="auth-stat">
              <span className="auth-stat-value tabular">0.958</span>
              <span className="auth-stat-label">Held-Out Fold 10 AUROC</span>
            </div>
            <div className="auth-stat">
              <span className="auth-stat-value tabular">0.019</span>
              <span className="auth-stat-label">Calibration Error (ECE)</span>
            </div>
          </div>

          <div className="auth-feature-list">
            <div className="auth-feature">
              <ShieldCheck size={16} style={{ color: 'var(--accent-emerald)', flexShrink: 0, marginTop: 2 }} />
              <span>
                <strong>Per-Doctor Panel Isolation:</strong> JWT-authenticated sessions ensure each
                clinician manages only their own patient encounters and longitudinal history.
              </span>
            </div>
            <div className="auth-feature">
              <Sparkles size={16} style={{ color: 'var(--accent-sky)', flexShrink: 0, marginTop: 2 }} />
              <span>
                <strong>Graceful Missing-Modality Fusion:</strong> Dynamically adapts to{' '}
                <span className="mono">[1,0,0]</span>, <span className="mono">[1,1,0]</span>,{' '}
                <span className="mono">[1,0,1]</span>, or <span className="mono">[1,1,1]</span>{' '}
                without retraining or zero-imputation collapse.
              </span>
            </div>
          </div>

          <p className="auth-disclaimer">
            Educational research prototype only. Not FDA/CE-cleared or approved for autonomous
            clinical diagnosis.
          </p>
        </section>

        {/* Right Auth Card */}
        <section className="card auth-card stack-md">
          <div className="auth-tabs" role="tablist" aria-label="Authentication Mode">
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'login'}
              onClick={() => {
                setMode('login');
                setError(null);
              }}
              className={`auth-tab${mode === 'login' ? ' auth-tab--active' : ''}`}
            >
              <Stethoscope size={15} />
              <span>Doctor Sign In</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'register'}
              onClick={() => {
                setMode('register');
                setError(null);
              }}
              className={`auth-tab${mode === 'register' ? ' auth-tab--active' : ''}`}
            >
              <UserPlus size={15} />
              <span>Register Account</span>
            </button>
          </div>

          <div className="stack-sm" style={{ gap: 4 }}>
            <h2 style={{ fontSize: '1.35rem', fontWeight: 700 }}>
              {mode === 'login' ? 'Welcome back, Doctor' : 'Create Clinician Account'}
            </h2>
            <p className="section-desc">
              {mode === 'login'
                ? 'Sign in with your credentials to access your private patient worklist.'
                : 'Register a dedicated doctor account with an isolated patient panel.'}
            </p>
          </div>

          {error && (
            <div className="alert alert-rose" role="alert">
              <AlertCircle size={17} style={{ flexShrink: 0, marginTop: 1 }} />
              <span>{error}</span>
            </div>
          )}

          <form onSubmit={handleSubmit} className="stack-md">
            {mode === 'register' && (
              <div className="form-field">
                <label className="form-label" htmlFor="auth-name">
                  Full Name &amp; Title
                </label>
                <div className="input-icon-wrap">
                  <Stethoscope size={15} className="input-icon" />
                  <input
                    id="auth-name"
                    type="text"
                    required
                    placeholder="e.g. Dr. Priya Sharma, MD"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    className="form-input form-input--icon"
                  />
                </div>
              </div>
            )}

            <div className="form-field">
              <label className="form-label" htmlFor="auth-email">
                Institutional Email
              </label>
              <div className="input-icon-wrap">
                <Mail size={15} className="input-icon" />
                <input
                  id="auth-email"
                  type="email"
                  required
                  autoComplete="email"
                  placeholder="doctor@hospital.org"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  className="form-input form-input--icon"
                />
              </div>
            </div>

            <div className="form-field">
              <label className="form-label" htmlFor="auth-password">
                Password
              </label>
              <div className="input-icon-wrap">
                <Lock size={15} className="input-icon" />
                <input
                  id="auth-password"
                  type="password"
                  required
                  minLength={6}
                  autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
                  placeholder={mode === 'login' ? 'Enter password' : 'Minimum 6 characters'}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className="form-input form-input--icon"
                />
              </div>
            </div>

            <button
              type="submit"
              disabled={submitting}
              className="btn btn-primary btn--full"
              style={{ padding: '12px 18px', fontSize: '0.92rem' }}
            >
              <span>
                {submitting
                  ? mode === 'login'
                    ? 'Signing in...'
                    : 'Creating account...'
                  : mode === 'login'
                  ? 'Sign In to Clinical Portal'
                  : 'Create Doctor Account'}
              </span>
              <ArrowRight size={16} />
            </button>
          </form>

          {mode === 'login' && (
            <div className="demo-hint-box">
              <div className="demo-hint-text">
                <span className="demo-hint-label">Pre-seeded Evaluation Account</span>
                <span className="mono" style={{ fontSize: '0.74rem', color: 'var(--text-secondary)' }}>
                  doctor@hospital.org / doctor123
                </span>
              </div>
              <button
                type="button"
                onClick={fillDemoCredentials}
                className="btn btn-outline-sky btn--sm"
              >
                Use Demo
              </button>
            </div>
          )}
        </section>
      </div>
    </div>
  );
};
