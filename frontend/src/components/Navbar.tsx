import React, { useEffect, useState } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { BarChart3, Heart, Stethoscope, Users } from 'lucide-react';
import { checkHealth, fetchMe, getCurrentUser } from '../api';

export const Navbar: React.FC = () => {
  const location = useLocation();
  const [userName, setUserName] = useState<string>(getCurrentUser()?.name || 'Dr. Eleanor Vance, MD');
  const [apiStatus, setApiStatus] = useState<'checking' | 'online' | 'offline'>('checking');

  useEffect(() => {
    let active = true;
    const check = async () => {
      try {
        await checkHealth();
        if (!active) return;
        setApiStatus('online');
        try {
          const me = await fetchMe();
          if (active && me?.name) setUserName(me.name);
        } catch {
          // keep cached user label
        }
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
    { path: '/', label: 'Dashboard', icon: Users },
    { path: '/model-info', label: 'Evaluation Matrix', icon: BarChart3 },
  ];

  const isRouteActive = (path: string) =>
    path === '/' ? location.pathname === '/' : location.pathname.startsWith(path);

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
              <span className="badge badge-sky badge--xs">v1.0 Research</span>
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

          <div className="clinician-chip">
            <div className="clinician-avatar">
              <Stethoscope size={16} />
            </div>
            <div className="clinician-meta">
              <span className="clinician-name">{userName}</span>
              <span className="clinician-role">Cardiology Specialist</span>
            </div>
          </div>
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
