import React, { createContext, useCallback, useContext, useEffect, useState } from 'react';
import {
  AuthUser,
  fetchMe,
  getAuthToken,
  getCurrentUser,
  login as apiLogin,
  logout as apiLogout,
  registerDoctor as apiRegister,
} from '../api';

interface AuthContextValue {
  user: AuthUser | null;
  loading: boolean;
  login: (email: string, password: string) => Promise<void>;
  register: (name: string, email: string, password: string) => Promise<void>;
  logout: () => void;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [user, setUser] = useState<AuthUser | null>(() => (getAuthToken() ? getCurrentUser() : null));
  const [loading, setLoading] = useState<boolean>(Boolean(getAuthToken()));

  const handleLogout = useCallback(() => {
    apiLogout();
    setUser(null);
  }, []);

  useEffect(() => {
    const token = getAuthToken();
    if (!token) {
      setUser(null);
      setLoading(false);
      return;
    }

    let active = true;
    fetchMe()
      .then((me) => {
        if (!active) return;
        const normalized: AuthUser = {
          id: me.id,
          email: me.email,
          name: me.name || me.email,
          role: me.role,
        };
        localStorage.setItem('cdss_user', JSON.stringify(normalized));
        setUser(normalized);
      })
      .catch(() => {
        if (!active) return;
        apiLogout();
        setUser(null);
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const onUnauthorized = () => {
      setUser(null);
    };
    window.addEventListener('cdss:unauthorized', onUnauthorized);
    return () => window.removeEventListener('cdss:unauthorized', onUnauthorized);
  }, []);

  const login = useCallback(async (email: string, password: string) => {
    const res = await apiLogin(email, password);
    setUser({
      email: res.user_email,
      name: res.user_name || res.user_email,
      role: 'doctor',
    });
  }, []);

  const register = useCallback(async (name: string, email: string, password: string) => {
    const res = await apiRegister(name, email, password);
    setUser({
      email: res.user_email,
      name: res.user_name || name,
      role: 'doctor',
    });
  }, []);

  return (
    <AuthContext.Provider value={{ user, loading, login, register, logout: handleLogout }}>
      {children}
    </AuthContext.Provider>
  );
};

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error('useAuth must be used inside AuthProvider');
  }
  return ctx;
}
