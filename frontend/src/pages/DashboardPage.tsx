import { useEffect, useState } from 'react';
import {
  Activity,
  CheckCircle2,
  AlertTriangle,
  Database,
  FileText,
  Cpu,
  Layers,
  Clock,
} from 'lucide-react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Cell,
} from 'recharts';
import { api } from '../services/api';
import type { SystemStats } from '../types/api';

const COLORS = ['#1e40af', '#2563eb', '#3b82f6', '#0284c7', '#0ea5e9', '#0d9488', '#4f46e5', '#6366f1'];

export function DashboardPage() {
  const [stats, setStats] = useState<SystemStats | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .getStats()
      .then(setStats)
      .catch((e) => setError(e.message));
  }, []);

  if (error) {
    return (
      <div className="rounded-xl border border-red-200 bg-red-50 p-6 text-red-800">
        <p className="font-semibold">Unable to load dashboard metrics</p>
        <p className="text-sm mt-1">{error}</p>
      </div>
    );
  }

  if (!stats) {
    return <div className="p-8 text-slate-500">Loading clinical knowledge graph metrics...</div>;
  }

  const nodeDist = Object.entries(stats.graph.node_counts_by_type || {})
    .map(([name, count]) => ({ name, count }))
    .sort((a, b) => b.count - a.count)
    .slice(0, 12);

  const docStatusData = [
    { name: 'Processed', count: stats.documents.processed },
    { name: 'Downloaded', count: stats.documents.downloaded },
    { name: 'Failed/Corrupt', count: stats.documents.failed },
    { name: 'Duplicates', count: stats.documents.duplicates },
  ];

  return (
    <div className="space-y-6">
      {/* 14,000+ Node Threshold Status Banner */}
      <div
        className={`rounded-xl border p-4 flex items-center justify-between gap-4 ${
          stats.graph.threshold_achieved
            ? 'bg-emerald-50 border-emerald-200 text-emerald-900'
            : 'bg-amber-50 border-amber-200 text-amber-900'
        }`}
      >
        <div className="flex items-center gap-3">
          {stats.graph.threshold_achieved ? (
            <CheckCircle2 className="h-6 w-6 text-emerald-600 shrink-0" />
          ) : (
            <AlertTriangle className="h-6 w-6 text-amber-600 shrink-0" />
          )}
          <div>
            <p className="font-semibold text-sm">
              {stats.graph.threshold_achieved
                ? `14,000+ Genuine Node Requirement Achieved (${stats.graph.total_nodes.toLocaleString()} nodes)`
                : `Knowledge Graph Shortfall: ${stats.graph.total_nodes.toLocaleString()} / 14,001 nodes (${stats.graph.node_shortfall.toLocaleString()} remaining)`}
            </p>
            <p className="text-xs opacity-80">
              Graph Backend: {stats.graph.backend} · Source-grounded passages:{' '}
              {stats.graph.source_grounded_passages.toLocaleString()}
            </p>
          </div>
        </div>
      </div>

      {/* KPI Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <KpiCard
          title="Knowledge Graph Nodes"
          value={stats.graph.total_nodes.toLocaleString()}
          sub={`${Object.keys(stats.graph.node_counts_by_type).length} node types`}
          icon={<Database className="h-5 w-5 text-blue-600" />}
        />
        <KpiCard
          title="Graph Relationships"
          value={stats.graph.total_relationships.toLocaleString()}
          sub={`${Object.keys(stats.graph.relationship_counts_by_type).length} relation types`}
          icon={<Activity className="h-5 w-5 text-indigo-600" />}
        />
        <KpiCard
          title="Guidelines Ingested"
          value={`${stats.documents.processed} / ${stats.documents.total}`}
          sub={`${stats.documents.failed} failed · ${stats.documents.duplicates} dup`}
          icon={<FileText className="h-5 w-5 text-sky-600" />}
        />
        <KpiCard
          title="Indexed Passages"
          value={stats.vector_index.indexed_passages.toLocaleString()}
          sub={stats.vector_index.ready ? `FAISS (${stats.vector_index.embedding_backend})` : 'Index not built'}
          icon={<Layers className="h-5 w-5 text-teal-600" />}
        />
      </div>

      {/* Infrastructure Status Row */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <StatusPill
          label="Neo4j Connection"
          ok={stats.graph.neo4j_connected}
          detail={stats.graph.neo4j_connected ? 'Connected (Bolt)' : 'Using SQLite Fallback'}
        />
        <StatusPill
          label="Vector Index"
          ok={stats.vector_index.ready}
          detail={stats.vector_index.ready ? 'FAISS Ready' : 'Not Built'}
        />
        <StatusPill
          label="Local LLM (Ollama)"
          ok={stats.llm.connected}
          detail={stats.llm.connected ? stats.llm.configured_model : 'Extractive Fallback Active'}
        />
        <div className="rounded-xl bg-white border border-slate-200 p-4 flex items-center gap-3 shadow-sm">
          <Clock className="h-5 w-5 text-slate-500 shrink-0" />
          <div className="min-w-0">
            <p className="text-xs font-medium text-slate-500">Last Ingestion</p>
            <p className="text-xs font-semibold text-slate-800 truncate">
              {stats.last_ingestion_time ? new Date(stats.last_ingestion_time).toLocaleString() : 'Never'}
            </p>
          </div>
        </div>
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-xl bg-white border border-slate-200 p-5 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-800 mb-4">Node Distribution by Type</h3>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={nodeDist} layout="vertical" margin={{ left: 30, right: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" tick={{ fontSize: 12 }} />
                <YAxis type="category" dataKey="name" width={130} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="count" radius={[0, 4, 4, 0]}>
                  {nodeDist.map((_, idx) => (
                    <Cell key={idx} fill={COLORS[idx % COLORS.length]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl bg-white border border-slate-200 p-5 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-800 mb-4">Document Ingestion Status</h3>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={docStatusData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 12 }} />
                <YAxis tick={{ fontSize: 12 }} />
                <Tooltip />
                <Bar dataKey="count" fill="#2563eb" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}

function KpiCard({ title, value, sub, icon }: { title: string; value: string; sub: string; icon: React.ReactNode }) {
  return (
    <div className="rounded-xl bg-white border border-slate-200 p-5 shadow-sm">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium text-slate-500 uppercase tracking-wide">{title}</span>
        <div className="p-2 rounded-lg bg-blue-50">{icon}</div>
      </div>
      <p className="mt-2 text-2xl font-bold text-slate-900">{value}</p>
      <p className="mt-1 text-xs text-slate-500 truncate">{sub}</p>
    </div>
  );
}

function StatusPill({ label, ok, detail }: { label: string; ok: boolean; detail: string }) {
  return (
    <div className="rounded-xl bg-white border border-slate-200 p-4 flex items-center gap-3 shadow-sm">
      <Cpu className={`h-5 w-5 shrink-0 ${ok ? 'text-emerald-600' : 'text-amber-500'}`} />
      <div className="min-w-0">
        <p className="text-xs font-medium text-slate-500">{label}</p>
        <p className="text-xs font-semibold text-slate-800 truncate">{detail}</p>
      </div>
    </div>
  );
}
