import React from 'react';
import { Link, useLocation } from 'react-router-dom';
import { Activity, Heart, Shield, Users, BarChart3, Stethoscope, LogOut } from 'lucide-react';
import { getCurrentUser } from '../api';

export const Navbar: React.FC = () => {
  const location = useLocation();
  const user = getCurrentUser();

  const navItems = [
    { path: '/', label: 'Dashboard', icon: Users },
    { path: '/model-info', label: 'Evaluation Matrix', icon: BarChart3 },
  ];

  return (
    <header className="sticky top-0 z-50 bg-[#070a12]/80 backdrop-blur-xl border-b border-white/10 px-6 py-3.5">
      <div className="max-w-7xl mx-auto flex items-center justify-between">
        {/* Logo */}
        <Link to="/" className="flex items-center gap-3 group text-decoration-none">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-rose-600 to-rose-400 flex items-center justify-center shadow-lg shadow-rose-500/25 group-hover:scale-105 transition-transform">
            <Heart className="w-5 h-5 text-white animate-pulse" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="font-bold text-lg text-white font-['Outfit'] tracking-tight">Adaptive Multimodal CDSS</span>
              <span className="badge badge-cyan text-[10px] py-0.5 px-2">v1.0 RESEARCH</span>
            </div>
            <p className="text-[11px] text-slate-400">Cardiovascular Risk Decision Support</p>
          </div>
        </Link>

        {/* Navigation Links */}
        <nav className="hidden md:flex items-center gap-1.5">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = location.pathname === item.path;
            return (
              <Link
                key={item.path}
                to={item.path}
                className={`flex items-center gap-2 px-3.5 py-2 rounded-xl text-sm font-medium transition-all ${
                  active
                    ? 'bg-white/10 text-white shadow-inner'
                    : 'text-slate-400 hover:text-white hover:bg-white/5'
                }`}
              >
                <Icon className={`w-4 h-4 ${active ? 'text-sky-400' : ''}`} />
                {item.label}
              </Link>
            );
          })}
        </nav>

        {/* User profile & Clinician tag */}
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2.5 px-3 py-1.5 rounded-xl bg-white/5 border border-white/10">
            <div className="w-7 h-7 rounded-lg bg-sky-500/20 text-sky-400 flex items-center justify-center">
              <Stethoscope className="w-4 h-4" />
            </div>
            <div className="text-left hidden sm:block">
              <p className="text-xs font-semibold text-slate-200">{user?.name || 'Dr. Clinician'}</p>
              <p className="text-[10px] text-slate-400">Cardiology Specialist</p>
            </div>
          </div>
        </div>
      </div>
    </header>
  );
};
