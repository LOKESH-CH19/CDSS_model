import React from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { Navbar } from './components/Navbar';
import { ToastProvider } from './components/Toast';
import { AuthProvider, useAuth } from './context/AuthContext';
import { LoginView } from './views/LoginView';
import { Dashboard } from './views/Dashboard';
import { AssessmentView } from './views/AssessmentView';
import { RiskResultView } from './views/RiskResultView';
import { ExplainabilityView } from './views/ExplainabilityView';
import { HistoryView } from './views/HistoryView';
import { ModelInfoView } from './views/ModelInfoView';

const ProtectedLayout: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const { user, loading } = useAuth();

  if (loading) {
    return (
      <div className="auth-shell">
        <div className="card state-panel" style={{ minWidth: 280 }}>
          <div className="spinner" />
          <span>Verifying clinician session...</span>
        </div>
      </div>
    );
  }

  if (!user) {
    return <Navigate to="/login" replace />;
  }

  return (
    <div className="app-shell">
      <Navbar />
      <main className="app-main">{children}</main>
      <footer className="app-footer">
        <div className="footer-inner">
          <span>Adaptive Multimodal Clinical Decision Support Framework &bull; B.Tech Implementation</span>
          <span className="footer-disclaimer">
            Educational research prototype only. Not approved for autonomous clinical diagnostics.
          </span>
        </div>
      </footer>
    </div>
  );
};

export const App: React.FC = () => {
  return (
    <ToastProvider>
      <AuthProvider>
        <BrowserRouter>
          <Routes>
            <Route path="/login" element={<LoginView />} />
            <Route
              path="/"
              element={
                <ProtectedLayout>
                  <Dashboard />
                </ProtectedLayout>
              }
            />
            <Route
              path="/assessment/:visitId"
              element={
                <ProtectedLayout>
                  <AssessmentView />
                </ProtectedLayout>
              }
            />
            <Route
              path="/result/:predictionId"
              element={
                <ProtectedLayout>
                  <RiskResultView />
                </ProtectedLayout>
              }
            />
            <Route
              path="/explainability/:predictionId"
              element={
                <ProtectedLayout>
                  <ExplainabilityView />
                </ProtectedLayout>
              }
            />
            <Route
              path="/history/:patientId"
              element={
                <ProtectedLayout>
                  <HistoryView />
                </ProtectedLayout>
              }
            />
            <Route
              path="/model-info"
              element={
                <ProtectedLayout>
                  <ModelInfoView />
                </ProtectedLayout>
              }
            />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </BrowserRouter>
      </AuthProvider>
    </ToastProvider>
  );
};

export default App;
