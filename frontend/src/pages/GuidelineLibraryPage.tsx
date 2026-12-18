import { useEffect, useState } from 'react';
import { ExternalLink, Search } from 'lucide-react';
import { api } from '../services/api';
import type { DocumentRecord } from '../types/api';

export function GuidelineLibraryPage() {
  const [docs, setDocs] = useState<DocumentRecord[]>([]);
  const [search, setSearch] = useState('');
  const [statusFilter, setStatusFilter] = useState('all');

  useEffect(() => {
    api.getDocuments().then((r) => setDocs(r.documents)).catch(console.error);
  }, []);

  const filtered = docs.filter((d) => {
    const matchesSearch =
      !search.trim() ||
      d.title.toLowerCase().includes(search.toLowerCase()) ||
      d.specialty.toLowerCase().includes(search.toLowerCase());
    const matchesStatus = statusFilter === 'all' || d.status === statusFilter;
    return matchesSearch && matchesStatus;
  });

  return (
    <div className="space-y-4">
      <div className="rounded-xl bg-white border border-slate-200 p-4 shadow-sm flex flex-col sm:flex-row gap-3">
        <div className="relative flex-1">
          <Search className="h-4 w-4 text-slate-400 absolute left-3 top-2.5" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Filter guidelines by title or specialty..."
            className="w-full rounded-lg border border-slate-300 pl-9 pr-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-600"
          />
        </div>
        <select
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
          className="rounded-lg border border-slate-300 px-3 py-2 text-sm bg-white"
        >
          <option value="all">All Statuses ({docs.length})</option>
          <option value="processed">Processed</option>
          <option value="failed">Failed</option>
          <option value="corrupted">Corrupted</option>
          <option value="duplicate">Duplicate</option>
        </select>
      </div>

      <div className="rounded-xl bg-white border border-slate-200 shadow-sm overflow-x-auto">
        <table className="min-w-full divide-y divide-slate-200 text-sm">
          <thead className="bg-slate-50 text-left text-xs font-semibold uppercase text-slate-500">
            <tr>
              <th className="px-4 py-3">Document Title</th>
              <th className="px-4 py-3">Category / Specialty</th>
              <th className="px-4 py-3">Status</th>
              <th className="px-4 py-3">Pages</th>
              <th className="px-4 py-3">Source URL</th>
              <th className="px-4 py-3">Errors / Notes</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {filtered.map((d) => (
              <tr key={d.doc_id} className="hover:bg-slate-50">
                <td className="px-4 py-3 font-medium text-slate-900">{d.title}</td>
                <td className="px-4 py-3 text-slate-600">{d.specialty}</td>
                <td className="px-4 py-3">
                  <span
                    className={`inline-block px-2 py-0.5 rounded-full text-xs font-semibold ${
                      d.status === 'processed'
                        ? 'bg-emerald-100 text-emerald-800'
                        : d.status === 'duplicate'
                        ? 'bg-slate-100 text-slate-700'
                        : 'bg-red-100 text-red-800'
                    }`}
                  >
                    {d.status}
                  </span>
                </td>
                <td className="px-4 py-3 text-slate-600">{d.page_count}</td>
                <td className="px-4 py-3">
                  <a
                    href={d.official_url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 text-blue-700 hover:underline text-xs"
                  >
                    ICMR PDF <ExternalLink className="h-3 w-3" />
                  </a>
                </td>
                <td className="px-4 py-3 text-xs text-red-600 max-w-xs truncate">
                  {d.error_message || '—'}
                </td>
              </tr>
            ))}
            {filtered.length === 0 && (
              <tr>
                <td colSpan={6} className="px-4 py-8 text-center text-slate-400">
                  No documents match the current filter.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
