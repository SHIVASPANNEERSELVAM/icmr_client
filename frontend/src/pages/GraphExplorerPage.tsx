import { useState } from 'react';
import { Search, Network, ExternalLink } from 'lucide-react';
import { api } from '../services/api';
import type { GraphEdge, GraphNode } from '../types/api';

const LABEL_FILTERS = [
  '',
  'Disease',
  'Symptom',
  'ClinicalSign',
  'Investigation',
  'LaboratoryTest',
  'Medication',
  'Treatment',
  'Procedure',
  'GuidelineDocument',
  'Specialty',
];

const LABEL_COLORS: Record<string, string> = {
  Disease: '#dc2626',
  Symptom: '#ea580c',
  Investigation: '#0284c7',
  LaboratoryTest: '#0891b2',
  Medication: '#059669',
  Treatment: '#16a34a',
  GuidelineDocument: '#1d4ed8',
  GuidelinePassage: '#64748b',
  Specialty: '#7c3aed',
};

export function GraphExplorerPage() {
  const [query, setQuery] = useState('hypertension');
  const [label, setLabel] = useState('');
  const [searchResults, setSearchResults] = useState<GraphNode[]>([]);
  const [centerNode, setCenterNode] = useState<GraphNode | null>(null);
  const [nodes, setNodes] = useState<GraphNode[]>([]);
  const [edges, setEdges] = useState<GraphEdge[]>([]);
  const [selectedNode, setSelectedNode] = useState<GraphNode | null>(null);
  const [loading, setLoading] = useState(false);

  const handleSearch = async () => {
    if (!query.trim()) return;
    setLoading(true);
    try {
      const res = await api.searchGraph(query, label || undefined);
      setSearchResults(res.nodes);
      if (res.nodes.length > 0) {
        await loadNeighbors(res.nodes[0].node_id);
      }
    } finally {
      setLoading(false);
    }
  };

  const loadNeighbors = async (nodeId: string) => {
    const res = await api.getNeighbors(nodeId);
    setCenterNode(res.center);
    setNodes(res.nodes);
    setEdges(res.edges);
    setSelectedNode(res.center);
  };

  // Compute radial layout around centerNode
  const outerNodes = nodes.filter((n) => n.node_id !== centerNode?.node_id).slice(0, 24);
  const cx = 320;
  const cy = 220;
  const radius = 165;
  const coords: Record<string, { x: number; y: number }> = {};
  if (centerNode) coords[centerNode.node_id] = { x: cx, y: cy };
  outerNodes.forEach((n, idx) => {
    const angle = (2 * Math.PI * idx) / Math.max(1, outerNodes.length);
    coords[n.node_id] = {
      x: cx + radius * Math.cos(angle),
      y: cy + radius * Math.sin(angle),
    };
  });

  return (
    <div className="space-y-6">
      {/* Search Bar */}
      <div className="rounded-xl bg-white border border-slate-200 p-4 shadow-sm flex flex-col sm:flex-row gap-3">
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && handleSearch()}
          placeholder="Search clinical entities (e.g., hypertension, dengue, metformin, chest x-ray)..."
          className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-600"
        />
        <select
          value={label}
          onChange={(e) => setLabel(e.target.value)}
          className="rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white"
        >
          {LABEL_FILTERS.map((l) => (
            <option key={l || 'all'} value={l}>
              {l || 'All Node Types'}
            </option>
          ))}
        </select>
        <button
          onClick={handleSearch}
          disabled={loading}
          className="inline-flex items-center justify-center gap-2 rounded-lg bg-blue-700 px-5 py-2 text-sm font-semibold text-white hover:bg-blue-800"
        >
          <Search className="h-4 w-4" />
          Search Graph
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Matching Nodes List */}
        <div className="lg:col-span-3 rounded-xl bg-white border border-slate-200 p-4 shadow-sm max-h-[520px] overflow-y-auto">
          <h3 className="text-xs font-bold uppercase tracking-wide text-slate-500 mb-3">
            Matching Nodes ({searchResults.length})
          </h3>
          {searchResults.length === 0 ? (
            <p className="text-xs text-slate-400">Run a search to explore Knowledge Graph nodes.</p>
          ) : (
            <div className="space-y-1.5">
              {searchResults.map((n) => (
                <button
                  key={n.node_id}
                  onClick={() => loadNeighbors(n.node_id)}
                  className={`w-full text-left rounded-lg px-3 py-2 text-xs border transition ${
                    centerNode?.node_id === n.node_id
                      ? 'bg-blue-50 border-blue-300 text-blue-900 font-semibold'
                      : 'bg-slate-50 border-slate-200 hover:bg-slate-100 text-slate-700'
                  }`}
                >
                  <div className="truncate">{n.name || n.title || n.node_id}</div>
                  <div className="text-[10px] text-slate-500">{n.labels.join(', ')}</div>
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Interactive Graph Canvas */}
        <div className="lg:col-span-6 rounded-xl bg-white border border-slate-200 p-4 shadow-sm">
          <div className="flex items-center justify-between mb-2">
            <h3 className="text-xs font-bold uppercase tracking-wide text-slate-500 flex items-center gap-1.5">
              <Network className="h-4 w-4 text-blue-600" />
              Neighborhood Subgraph
            </h3>
            <span className="text-xs text-slate-400">{nodes.length} nodes · {edges.length} edges</span>
          </div>
          {!centerNode ? (
            <div className="h-96 flex items-center justify-center text-sm text-slate-400">
              Select or search a node to visualize its clinical relationships.
            </div>
          ) : (
            <svg viewBox="0 0 640 440" className="w-full h-[420px] bg-slate-50 rounded-lg border border-slate-100">
              {edges.map((e, idx) => {
                const s = coords[e.source];
                const t = coords[e.target];
                if (!s || !t) return null;
                return (
                  <g key={idx}>
                    <line x1={s.x} y1={s.y} x2={t.x} y2={t.y} stroke="#cbd5e1" strokeWidth={1.5} />
                    <text
                      x={(s.x + t.x) / 2}
                      y={(s.y + t.y) / 2}
                      fontSize="8"
                      fill="#64748b"
                      textAnchor="middle"
                    >
                      {e.type}
                    </text>
                  </g>
                );
              })}

              {[centerNode, ...outerNodes].map((n) => {
                const pos = coords[n.node_id];
                if (!pos) return null;
                const lbl = n.labels[0] || 'ClinicalConcept';
                const color = LABEL_COLORS[lbl] || '#2563eb';
                const isCenter = n.node_id === centerNode.node_id;
                const display = (n.name || n.title || n.node_id).slice(0, 18);
                return (
                  <g
                    key={n.node_id}
                    onClick={() => setSelectedNode(n)}
                    onDoubleClick={() => loadNeighbors(n.node_id)}
                    className="cursor-pointer"
                  >
                    <circle
                      cx={pos.x}
                      cy={pos.y}
                      r={isCenter ? 22 : 14}
                      fill={color}
                      stroke={selectedNode?.node_id === n.node_id ? '#0f172a' : '#ffffff'}
                      strokeWidth={selectedNode?.node_id === n.node_id ? 3 : 2}
                    />
                    <text
                      x={pos.x}
                      y={pos.y + (isCenter ? 34 : 25)}
                      fontSize="10"
                      fontWeight={isCenter ? 'bold' : 'normal'}
                      fill="#1e293b"
                      textAnchor="middle"
                    >
                      {display}
                    </text>
                  </g>
                );
              })}
            </svg>
          )}
          <p className="text-[11px] text-slate-400 mt-2">
            Click a node to inspect provenance; double-click a node to recenter the subgraph.
          </p>
        </div>

        {/* Node Detail & Source Provenance Panel */}
        <div className="lg:col-span-3 rounded-xl bg-white border border-slate-200 p-4 shadow-sm max-h-[520px] overflow-y-auto">
          <h3 className="text-xs font-bold uppercase tracking-wide text-slate-500 mb-3">
            Node & Source Provenance
          </h3>
          {!selectedNode ? (
            <p className="text-xs text-slate-400">Click any node in the graph to view details.</p>
          ) : (
            <div className="space-y-3 text-xs">
              <div>
                <span className="inline-block bg-blue-100 text-blue-800 px-2 py-0.5 rounded font-semibold">
                  {selectedNode.labels.join(', ')}
                </span>
                <h4 className="text-sm font-bold text-slate-900 mt-1.5">
                  {selectedNode.name || selectedNode.title || selectedNode.node_id}
                </h4>
                <p className="text-[11px] text-slate-400 break-all">{selectedNode.node_id}</p>
              </div>
              {selectedNode.doc_title && (
                <div>
                  <span className="font-semibold text-slate-600">Guideline:</span>{' '}
                  <span className="text-slate-800">{selectedNode.doc_title}</span>
                </div>
              )}
              {selectedNode.page_number && (
                <div>
                  <span className="font-semibold text-slate-600">Page:</span> {selectedNode.page_number}
                </div>
              )}
              {selectedNode.section_title && (
                <div>
                  <span className="font-semibold text-slate-600">Section:</span> {selectedNode.section_title}
                </div>
              )}
              {selectedNode.passage_text && (
                <div className="rounded bg-slate-50 border border-slate-200 p-2.5 text-slate-700 leading-relaxed">
                  {selectedNode.passage_text}
                </div>
              )}
              {selectedNode.description && (
                <div className="rounded bg-slate-50 border border-slate-200 p-2.5 text-slate-700">
                  {selectedNode.description}
                </div>
              )}
              {selectedNode.official_url && (
                <a
                  href={selectedNode.official_url}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 text-blue-700 hover:underline font-medium"
                >
                  Official Source <ExternalLink className="h-3 w-3" />
                </a>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
