import { useEffect, useState } from 'react';
import { Play, RefreshCw, Database, Layers, Terminal } from 'lucide-react';
import { api } from '../services/api';
import type { GraphStats } from '../types/api';

export function IngestionCenterPage() {
  const [graphStats, setGraphStats] = useState<GraphStats | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const refresh = async () => {
    const [gs, lg] = await Promise.all([api.getGraphStats(), api.getIngestionLogs()]);
    setGraphStats(gs);
    setLogs(lg.logs);
  };

  useEffect(() => {
    refresh().catch(console.error);
  }, []);

  const runAction = async (label: string, fn: () => Promise<unknown>) => {
    setBusy(true);
    setStatusMsg(`${label}...`);
    try {
      await fn();
      setStatusMsg(`${label} completed.`);
      await refresh();
    } catch (e: unknown) {
      setStatusMsg(e instanceof Error ? e.message : `${label} failed`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="rounded-xl bg-white border border-slate-200 p-6 shadow-sm">
        <h3 className="text-sm font-semibold text-slate-800 mb-4">Pipeline Controls</h3>
        <div className="flex flex-wrap gap-3">
          <button
            disabled={busy}
            onClick={() => runAction('Starting Official ICMR Ingestion', () => api.startIngestion())}
            className="inline-flex items-center gap-2 rounded-lg bg-blue-700 px-4 py-2 text-sm font-semibold text-white hover:bg-blue-800 disabled:opacity-50"
          >
            <Play className="h-4 w-4" /> Start Ingestion
          </button>
          <button
            disabled={busy}
            onClick={() => runAction('Reprocessing Documents & Rebuilding Graph', () => api.rebuildIngestion())}
            className="inline-flex items-center gap-2 rounded-lg bg-indigo-700 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-800 disabled:opacity-50"
          >
            <Database className="h-4 w-4" /> Reprocess & Rebuild Graph
          </button>
          <button
            disabled={busy}
            onClick={() => runAction('Rebuilding Vector Index', () => api.rebuildIndex())}
            className="inline-flex items-center gap-2 rounded-lg bg-teal-700 px-4 py-2 text-sm font-semibold text-white hover:bg-teal-800 disabled:opacity-50"
          >
            <Layers className="h-4 w-4" /> Rebuild Vector Index
          </button>
          <button
            disabled={busy}
            onClick={() => refresh()}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50"
          >
            <RefreshCw className="h-4 w-4" /> Refresh Status
          </button>
        </div>
        {statusMsg && <p className="mt-3 text-xs font-medium text-blue-700">{statusMsg}</p>}
      </div>

      {graphStats && (
        <div className="rounded-xl bg-white border border-slate-200 p-6 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-800 mb-3">Actual Knowledge Graph Counts</h3>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-sm">
            <div>
              <span className="text-xs text-slate-500">Total Nodes</span>
              <p className="font-bold text-lg text-slate-900">{graphStats.total_nodes.toLocaleString()}</p>
            </div>
            <div>
              <span className="text-xs text-slate-500">Total Relationships</span>
              <p className="font-bold text-lg text-slate-900">{graphStats.total_relationships.toLocaleString()}</p>
            </div>
            <div>
              <span className="text-xs text-slate-500">14,001+ Requirement</span>
              <p className={`font-bold text-lg ${graphStats.threshold_achieved ? 'text-emerald-700' : 'text-amber-700'}`}>
                {graphStats.threshold_achieved ? 'Achieved' : `Short by ${graphStats.node_shortfall}`}
              </p>
            </div>
            <div>
              <span className="text-xs text-slate-500">Processed / Failed Docs</span>
              <p className="font-bold text-lg text-slate-900">
                {graphStats.processed_documents} / {graphStats.failed_documents}
              </p>
            </div>
          </div>
        </div>
      )}

      <div className="rounded-xl bg-slate-900 text-slate-100 p-5 shadow-sm">
        <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
          <Terminal className="h-4 w-4" /> Ingestion & Pipeline Logs
        </div>
        <pre className="text-xs font-mono overflow-x-auto max-h-80 leading-relaxed text-slate-300">
          {logs.length > 0 ? logs.join('\n') : 'No log lines recorded yet.'}
        </pre>
      </div>
    </div>
  );
}
