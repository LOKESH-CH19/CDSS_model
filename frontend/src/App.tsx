import React from 'react';
import { BrowserRouter, Routes, Route } from 'react-router-dom';
import { Navbar } from './components/Navbar';
import { Dashboard } from './views/Dashboard';
import { AssessmentView } from './views/AssessmentView';
import { RiskResultView } from './views/RiskResultView';
import { ExplainabilityView } from './views/ExplainabilityView';
import { HistoryView } from './views/HistoryView';
import { ModelInfoView } from './views/ModelInfoView';

export const App: React.FC = () => {
  return (
    <BrowserRouter>
      <div className="min-h-screen flex flex-col bg-[#070a12] text-slate-100">
        <Navbar />
        <main className="flex-1 pb-16">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/assessment/:visitId" element={<AssessmentView />} />
            <Route path="/result/:predictionId" element={<RiskResultView />} />
            <Route path="/explainability/:predictionId" element={<ExplainabilityView />} />
            <Route path="/history/:patientId" element={<HistoryView />} />
            <Route path="/model-info" element={<ModelInfoView />} />
          </Routes>
        </main>

        <footer className="border-t border-white/5 py-6 px-6 text-center text-xs text-slate-400 bg-black/40">
          <div className="max-w-7xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-4">
            <p>
              Adaptive Multimodal Clinical Decision Support Framework • Final-Year B.Tech Implementation
            </p>
            <p className="text-[11px] text-slate-400">
              Educational research prototype only. Not approved for autonomous clinical diagnostics.
            </p>
          </div>
        </footer>
      </div>
    </BrowserRouter>
  );
};

export default App;
