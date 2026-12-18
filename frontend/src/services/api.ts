import type {
  ClinicalAnswerResponse,
  DocumentRecord,
  EvaluationResults,
  GraphEdge,
  GraphNode,
  GraphStats,
  SystemStats,
} from '../types/api';

const BASE = '/api';

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API ${res.status}: ${text}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getStats: () => request<SystemStats>('/stats'),
  getDocuments: () => request<{ total: number; documents: DocumentRecord[] }>('/documents'),
  getGraphStats: () => request<GraphStats>('/graph/statistics'),
  searchGraph: (q: string, label?: string) => {
    const params = new URLSearchParams({ q, limit: '30' });
    if (label) params.set('label', label);
    return request<{ query: string; count: number; nodes: GraphNode[] }>(`/graph/search?${params.toString()}`);
  },
  getNeighbors: (nodeId: string) =>
    request<{ center: GraphNode | null; nodes: GraphNode[]; edges: GraphEdge[] }>(
      `/graph/neighbors/${encodeURIComponent(nodeId)}`
    ),
  askQuestion: (question: string, top_k = 5) =>
    request<ClinicalAnswerResponse>('/ask', {
      method: 'POST',
      body: JSON.stringify({ question, top_k }),
    }),
  startIngestion: (max_pdfs?: number, reprocess = false) =>
    request<{ status: string; message: string }>('/ingestion/start', {
      method: 'POST',
      body: JSON.stringify({ max_pdfs: max_pdfs || null, reprocess }),
    }),
  rebuildIngestion: () => request<Record<string, unknown>>('/ingestion/rebuild', { method: 'POST' }),
  rebuildIndex: () => request<Record<string, unknown>>('/index/rebuild', { method: 'POST' }),
  getIngestionLogs: () =>
    request<{ logs: string[]; ingestion_state: Record<string, unknown> }>('/ingestion/logs'),
  getEvaluationResults: () => request<EvaluationResults>('/evaluation/results'),
  runEvaluation: () => request<EvaluationResults>('/evaluation/run', { method: 'POST' }),
};
