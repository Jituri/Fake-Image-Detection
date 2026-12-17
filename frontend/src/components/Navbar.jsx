import { ShieldAlert, BarChart3, History, Info, ScanFace } from 'lucide-react';

const NAV_ITEMS = [
  { id: 'analyze', label: 'Analyze Media', icon: ScanFace },
  { id: 'models', label: 'Model Comparison', icon: BarChart3 },
  { id: 'history', label: 'History', icon: History },
  { id: 'about', label: 'About', icon: Info },
];

export default function Navbar({ activeTab, setActiveTab, backendOnline }) {
  return (
    <header className="sticky top-0 z-30 border-b border-slate-800 bg-slate-950/90 backdrop-blur">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3">
        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-600/20 text-indigo-400 ring-1 ring-indigo-500/40">
            <ShieldAlert className="h-5 w-5" />
          </div>
          <div>
            <div className="text-sm font-semibold tracking-tight text-white sm:text-base">
              VeriFace Forensics
            </div>
            <div className="text-xs text-slate-400">
              AI &amp; Deepfake Indicator
            </div>
          </div>
        </div>

        <nav className="flex flex-wrap items-center gap-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition sm:text-sm cursor-pointer ${
                  active
                    ? 'bg-indigo-600 text-white shadow-sm'
                    : 'text-slate-300 hover:bg-slate-800/80 hover:text-white'
                }`}
              >
                <Icon className="h-4 w-4" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="flex items-center gap-2 rounded-full border border-slate-800 bg-slate-900 px-3 py-1 text-xs">
          <span
            className={`h-2 w-2 rounded-full ${
              backendOnline === true
                ? 'bg-emerald-400'
                : backendOnline === false
                  ? 'bg-rose-400'
                  : 'bg-amber-400 animate-pulse'
            }`}
          />
          <span className="text-slate-300">
            {backendOnline === true
              ? 'API Online'
              : backendOnline === false
                ? 'API Offline'
                : 'Checking API...'}
          </span>
        </div>
      </div>
    </header>
  );
}

