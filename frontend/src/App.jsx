import { useEffect, useState } from 'react';
import Navbar from './components/Navbar';
import AnalyzePage from './pages/AnalyzePage';
import ModelsPage from './pages/ModelsPage';
import HistoryPage from './pages/HistoryPage';
import AboutPage from './pages/AboutPage';
import { fetchHealth } from './api';

export default function App() {
  const [activeTab, setActiveTab] = useState('analyze');
  const [backendOnline, setBackendOnline] = useState(null);
  const [availableModels, setAvailableModels] = useState([]);
  const [defaultModel, setDefaultModel] = useState('xception_freq');

  useEffect(() => {
    let active = true;
    const check = () => {
      fetchHealth()
        .then((res) => {
          if (!active) return;
          setBackendOnline(true);
          setAvailableModels(res.available_models || []);
          if (res.default_model) setDefaultModel(res.default_model);
        })
        .catch(() => {
          if (active) setBackendOnline(false);
        });
    };
    check();
    const timer = setInterval(check, 4000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, []);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      <Navbar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        backendOnline={backendOnline}
      />

      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-6">
        {activeTab === 'analyze' && (
          <AnalyzePage availableModels={availableModels} defaultModel={defaultModel} />
        )}
        {activeTab === 'models' && <ModelsPage />}
        {activeTab === 'history' && <HistoryPage />}
        {activeTab === 'about' && <AboutPage />}
      </main>

      <footer className="border-t border-slate-800/80 py-4 text-center text-xs text-slate-500">
        VeriFace Forensics • Outputs are statistical indicators of possible manipulation, never definitive proof.
      </footer>
    </div>
  );
}

