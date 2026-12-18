import { useEffect, useState } from 'react';
import { BarChart3, Play, AlertTriangle } from 'lucide-react';
import { api } from '../services/api';
import type { EvaluationResults } from '../types/api';

export function EvaluationCenterPage() {
  const [results, setResults] = useState<EvaluationResults | null>(null);
  const [running, setRunning] = useState(false);

  useEffect(() => {
    api.getEvaluationResults().then(setResults).catch(console.error);
  }, []);

  const handleRun = async () => {
    setRunning(true);
    try {
      const res = await api.runEvaluation();
      setResults(res);
    } finally {
      setRunning(false);
    }
  };

  const hasMetrics = results && results.total_questions !== undefined;

  return (
    <div className="space-y-6">
      <div className="rounded-xl bg-white border border-slate-200 p-5 shadow-sm flex flex-wrap items-center justify-between gap-4">
        <div>
          <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
            <BarChart3 className="h-4 w-4 text-blue-600" />
            Independent Retrieval & Groundedness Evaluation
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Metrics are computed directly from verified ICMR guideline test questions.
          </p>
        </div>
        <button
          onClick={handleRun}
          disabled={running}
          className="inline-flex items-center gap-2 rounded-lg bg-blue-700 px-4 py-2 text-sm font-semibold text-white hover:bg-blue-800 disabled:opacity-50"
        >
          <Play className="h-4 w-4" />
          {running ? 'Running Evaluation...' : 'Run Evaluation'}
        </button>
      </div>

      {!hasMetrics ? (
        <div className="rounded-xl bg-white border border-slate-200 p-8 text-center text-sm text-slate-500">
          Evaluation has not been executed yet. Click "Run Evaluation" after ingesting ICMR guidelines.
        </div>
      ) : (
        <>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            <MetricCard label="Test Questions" value={String(results.total_questions)} />
            <MetricCard label="Hit@5" value={`${((results.hit_at_5 ?? 0) * 100).toFixed(1)}%`} />
            <MetricCard label="Recall@5" value={`${((results.recall_at_5 ?? 0) * 100).toFixed(1)}%`} />
            <MetricCard label="Precision@5" value={`${((results.precision_at_5 ?? 0) * 100).toFixed(1)}%`} />
            <MetricCard label="Mean Reciprocal Rank" value={(results.mrr ?? 0).toFixed(3)} />
            <MetricCard label="Citation Coverage" value={`${((results.citation_coverage ?? 0) * 100).toFixed(1)}%`} />
            <MetricCard label="Abstention Rate" value={`${((results.abstention_rate ?? 0) * 100).toFixed(1)}%`} />
            <MetricCard
              label="Abstention Correctness"
              value={`${((results.abstention_correctness ?? 0) * 100).toFixed(1)}%`}
            />
          </div>

          <div className="rounded-xl bg-white border border-slate-200 p-5 shadow-sm">
            <h4 className="text-sm font-semibold text-slate-800 mb-3 flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 text-amber-500" />
              Retrieval Failures ({results.retrieval_failures?.length ?? 0})
            </h4>
            {!results.retrieval_failures || results.retrieval_failures.length === 0 ? (
              <p className="text-xs text-emerald-700">No retrieval failures recorded in the latest evaluation run.</p>
            ) : (
              <div className="space-y-2">
                {results.retrieval_failures.map((f) => (
                  <div key={f.id} className="rounded-lg bg-slate-50 border border-slate-200 p-3 text-xs">
                    <span className="font-semibold text-slate-800">{f.id}:</span> {f.question}
                    {f.reason && <p className="text-red-600 mt-1">{f.reason}</p>}
                  </div>
                ))}
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}

function MetricCard({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl bg-white border border-slate-200 p-4 shadow-sm">
      <p className="text-xs text-slate-500 font-medium">{label}</p>
      <p className="text-2xl font-bold text-slate-900 mt-1">{value}</p>
    </div>
  );
}
