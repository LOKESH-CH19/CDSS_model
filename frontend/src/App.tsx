import React from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { Navbar } from './components/Navbar';
import { ToastProvider } from './components/Toast';
import { Dashboard } from './views/Dashboard';
import { AssessmentView } from './views/AssessmentView';
import { RiskResultView } from './views/RiskResultView';
import { ExplainabilityView } from './views/ExplainabilityView';
import { HistoryView } from './views/HistoryView';
import { ModelInfoView } from './views/ModelInfoView';

export const App: React.FC = () => {
  return (
    <ToastProvider>
      <BrowserRouter>
        <div className="app-shell">
          <Navbar />
          <main className="app-main">
            <Routes>
              <Route path="/" element={<Dashboard />} />
              <Route path="/assessment/:visitId" element={<AssessmentView />} />
              <Route path="/result/:predictionId" element={<RiskResultView />} />
              <Route path="/explainability/:predictionId" element={<ExplainabilityView />} />
              <Route path="/history/:patientId" element={<HistoryView />} />
              <Route path="/model-info" element={<ModelInfoView />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </main>

          <footer className="app-footer">
            <div className="footer-inner">
              <span>Adaptive Multimodal Clinical Decision Support Framework &bull; B.Tech Implementation</span>
              <span className="footer-disclaimer">
                Educational research prototype only. Not approved for autonomous clinical diagnostics.
              </span>
            </div>
          </footer>
        </div>
      </BrowserRouter>
    </ToastProvider>
  );
};

export default App;
