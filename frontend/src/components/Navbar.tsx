import React, { useEffect, useState } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { BarChart3, Heart, LogOut, Stethoscope, Users } from 'lucide-react';
import { checkHealth } from '../api';
import { useAuth } from '../context/AuthContext';

export const Navbar: React.FC = () => {
  const location = useLocation();
  const navigate = useNavigate();
  const { user, logout } = useAuth();
  const [apiStatus, setApiStatus] = useState<'checking' | 'online' | 'offline'>('checking');

  useEffect(() => {
    let active = true;
    const check = async () => {
      try {
        await checkHealth();
        if (active) setApiStatus('online');
      } catch {
        if (active) setApiStatus('offline');
      }
    };
    check();
    const timer = window.setInterval(check, 30000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, []);

  const navItems = [
    { path: '/', label: 'Patient Worklist', icon: Users },
    { path: '/model-info', label: 'Model & Benchmarks', icon: BarChart3 },
  ];

  const isRouteActive = (path: string) =>
    path === '/' ? location.pathname === '/' : location.pathname.startsWith(path);

  const handleSignOut = () => {
    logout();
    navigate('/login', { replace: true });
  };

  return (
    <header className="navbar">
      <div className="navbar-inner">
        <Link to="/" className="brand">
          <div className="brand-icon">
            <Heart size={20} strokeWidth={2.2} />
          </div>
          <div className="brand-text">
            <div className="brand-title-row">
              <span className="brand-title">Adaptive Multimodal CDSS</span>
              <span className="badge badge-sky badge--xs">Demo Model v1.0</span>
            </div>
            <span className="brand-subtitle">Cardiovascular Risk Decision Support</span>
          </div>
        </Link>

        <nav className="nav-links" aria-label="Primary Navigation">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = isRouteActive(item.path);
            return (
              <Link
                key={item.path}
                to={item.path}
                className={`nav-link${active ? ' nav-link--active' : ''}`}
              >
                <Icon size={16} />
                <span>{item.label}</span>
              </Link>
            );
          })}
        </nav>

        <div className="nav-right">
          <div
            className={`status-pill${
              apiStatus === 'online'
                ? ' status-pill--online'
                : apiStatus === 'offline'
                ? ' status-pill--offline'
                : ''
            }`}
            title={
              apiStatus === 'online'
                ? 'FastAPI backend connected'
                : apiStatus === 'offline'
                ? 'Backend unreachable on port 8000'
                : 'Checking backend connection'
            }
          >
            <span className="status-dot" />
            <span className="status-pill-text">
              {apiStatus === 'online'
                ? 'API Online'
                : apiStatus === 'offline'
                ? 'API Offline'
                : 'Connecting'}
            </span>
          </div>

          <div className="clinician-chip" title={user?.email || ''}>
            <div className="clinician-avatar">
              <Stethoscope size={16} />
            </div>
            <div className="clinician-meta">
              <span className="clinician-name">{user?.name || user?.email || 'Clinician'}</span>
              <span className="clinician-role">{user?.email || 'Private Panel'}</span>
            </div>
          </div>

          <button
            type="button"
            onClick={handleSignOut}
            className="btn btn-secondary btn--sm"
            title="Sign out"
            aria-label="Sign out"
          >
            <LogOut size={14} />
            <span className="signout-label">Sign Out</span>
          </button>
        </div>
      </div>

      <nav className="navbar-mobile-nav" aria-label="Mobile Navigation">
        {navItems.map((item) => {
          const Icon = item.icon;
          const active = isRouteActive(item.path);
          return (
            <Link
              key={item.path}
              to={item.path}
              className={`nav-link${active ? ' nav-link--active' : ''}`}
              style={{ flex: 1, justifyContent: 'center' }}
            >
              <Icon size={15} />
              <span>{item.label}</span>
            </Link>
          );
        })}
      </nav>
    </header>
  );
};
