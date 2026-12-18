import { useState } from 'react';
import {
  LayoutDashboard,
  MessageSquareText,
  Network,
  Library,
  DatabaseZap,
  BarChart3,
  Menu,
  X,
  Stethoscope,
} from 'lucide-react';
import { DashboardPage } from './pages/DashboardPage';
import { ClinicalQAPage } from './pages/ClinicalQAPage';
import { GraphExplorerPage } from './pages/GraphExplorerPage';
import { GuidelineLibraryPage } from './pages/GuidelineLibraryPage';
import { IngestionCenterPage } from './pages/IngestionCenterPage';
import { EvaluationCenterPage } from './pages/EvaluationCenterPage';

type TabId = 'dashboard' | 'qa' | 'graph' | 'library' | 'ingestion' | 'evaluation';

const NAV_ITEMS: { id: TabId; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'qa', label: 'Clinical Q&A', icon: MessageSquareText },
  { id: 'graph', label: 'Knowledge Graph', icon: Network },
  { id: 'library', label: 'Guideline Library', icon: Library },
  { id: 'ingestion', label: 'Ingestion Center', icon: DatabaseZap },
  { id: 'evaluation', label: 'Evaluation Center', icon: BarChart3 },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('dashboard');
  const [mobileOpen, setMobileOpen] = useState(false);

  const currentItem = NAV_ITEMS.find((i) => i.id === activeTab)!;

  return (
    <div className="min-h-screen flex bg-slate-50 text-slate-900">
      {/* Navy-blue Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 w-64 bg-navy-900 text-white transform transition-transform lg:translate-x-0 lg:static lg:inset-auto flex flex-col ${
          mobileOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="p-5 border-b border-white/10 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <div className="p-2 rounded-lg bg-blue-600">
              <Stethoscope className="h-5 w-5 text-white" />
            </div>
            <div>
              <h1 className="text-sm font-bold leading-tight">ICMR Clinical KG</h1>
              <p className="text-[11px] text-blue-200">Research QA System</p>
            </div>
          </div>
          <button onClick={() => setMobileOpen(false)} className="lg:hidden text-slate-300">
            <X className="h-5 w-5" />
          </button>
        </div>

        <nav className="flex-1 p-3 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => {
                  setActiveTab(item.id);
                  setMobileOpen(false);
                }}
                className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-lg text-sm font-medium transition ${
                  active ? 'bg-blue-600 text-white' : 'text-blue-100 hover:bg-white/10'
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-white/10 text-[11px] text-blue-200/80">
          Research & Evaluation Prototype · Grounded in Official ICMR STWs
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="bg-white border-b border-slate-200 px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setMobileOpen(true)}
              className="lg:hidden p-1.5 rounded-lg border border-slate-200 text-slate-600"
              aria-label="Open menu"
            >
              <Menu className="h-5 w-5" />
            </button>
            <h2 className="text-lg font-bold text-slate-900">{currentItem.label}</h2>
          </div>
          <span className="hidden sm:inline-block text-xs bg-blue-50 text-blue-800 border border-blue-200 px-3 py-1 rounded-full font-medium">
            ICMR STW Evidence Pipeline
          </span>
        </header>

        <main className="flex-1 p-6 overflow-y-auto">
          {activeTab === 'dashboard' && <DashboardPage />}
          {activeTab === 'qa' && <ClinicalQAPage />}
          {activeTab === 'graph' && <GraphExplorerPage />}
          {activeTab === 'library' && <GuidelineLibraryPage />}
          {activeTab === 'ingestion' && <IngestionCenterPage />}
          {activeTab === 'evaluation' && <EvaluationCenterPage />}
        </main>
      </div>
    </div>
  );
}
