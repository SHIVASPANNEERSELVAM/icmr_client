import { useState } from 'react';
import { Send, Loader2, ExternalLink, AlertCircle, BookOpen, ShieldAlert } from 'lucide-react';
import { api } from '../services/api';
import type { ClinicalAnswerResponse } from '../types/api';

const EXAMPLE_QUESTIONS = [
  'What are the ICMR diagnostic investigations and first-line management for acute myocardial infarction / STEMI?',
  'How should dengue fever with warning signs be managed according to ICMR guidelines?',
  'What is the ICMR Standard Treatment Workflow for essential hypertension in adults?',
  'What are the investigations and treatment for community acquired pneumonia in children?',
  'How is diabetic ketoacidosis managed in emergency care?',
];

export function ClinicalQAPage() {
  const [question, setQuestion] = useState('');
  const [loading, setLoading] = useState(false);
  const [answer, setAnswer] = useState<ClinicalAnswerResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleAsk = async (qText?: string) => {
    const query = (qText ?? question).trim();
    if (!query) return;
    if (qText) setQuestion(qText);
    setLoading(true);
    setError(null);
    try {
      const res = await api.askQuestion(query, 5);
      setAnswer(res);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : 'Failed to retrieve answer');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6 max-w-5xl">
      {/* Question Input */}
      <div className="rounded-xl bg-white border border-slate-200 p-6 shadow-sm">
        <label htmlFor="clinical-question" className="block text-sm font-semibold text-slate-800 mb-2">
          Ask a Clinical Research Question (Grounded in Official ICMR STWs)
        </label>
        <div className="flex flex-col sm:flex-row gap-3">
          <textarea
            id="clinical-question"
            rows={3}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="e.g., What are the ICMR recommended investigations and treatment for acute severe asthma in adults?"
            className="flex-1 rounded-lg border border-slate-300 px-4 py-3 text-sm focus:outline-none focus:ring-2 focus:ring-blue-600"
          />
          <button
            onClick={() => handleAsk()}
            disabled={loading || !question.trim()}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-blue-700 px-6 py-3 text-sm font-semibold text-white hover:bg-blue-800 disabled:opacity-50 shrink-0"
          >
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
            {loading ? 'Retrieving...' : 'Ask Question'}
          </button>
        </div>

        <div className="mt-4">
          <p className="text-xs font-medium text-slate-500 mb-2">Example Clinical Questions:</p>
          <div className="flex flex-wrap gap-2">
            {EXAMPLE_QUESTIONS.map((eq, idx) => (
              <button
                key={idx}
                onClick={() => handleAsk(eq)}
                className="text-left text-xs rounded-full bg-blue-50 hover:bg-blue-100 text-blue-800 px-3 py-1.5 border border-blue-200 transition"
              >
                {eq}
              </button>
            ))}
          </div>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800 flex items-center gap-2">
          <AlertCircle className="h-4 w-4 shrink-0" />
          {error}
        </div>
      )}

      {/* Answer Panel */}
      {answer && (
        <div className="space-y-5">
          {/* Disclaimer */}
          <div className="rounded-xl bg-slate-100 border border-slate-300 p-3 text-xs text-slate-700 flex items-center gap-2">
            <ShieldAlert className="h-4 w-4 text-slate-600 shrink-0" />
            <span>{answer.disclaimer}</span>
          </div>

          {answer.abstained ? (
            <div className="rounded-xl bg-amber-50 border border-amber-200 p-6 text-amber-900">
              <h3 className="font-semibold text-base">System Abstained</h3>
              <p className="text-sm mt-1">{answer.direct_answer}</p>
              {answer.abstention_reason && (
                <p className="text-xs mt-2 text-amber-700">Reason: {answer.abstention_reason}</p>
              )}
            </div>
          ) : (
            <div className="rounded-xl bg-white border border-slate-200 p-6 shadow-sm space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-4">
                <div>
                  <span className="text-xs font-semibold uppercase tracking-wider text-blue-700">
                    Primary Source Guideline
                  </span>
                  <h3 className="text-lg font-bold text-slate-900">{answer.source_guideline_title}</h3>
                  <p className="text-xs text-slate-500 mt-0.5">
                    Page {answer.page_number ?? 'N/A'} · Section: {answer.relevant_section || 'General'} ·
                    Population: {answer.population_detected} ·{' '}
                    <span
                      className={`font-semibold ${
                        answer.llm_backend.startsWith('ollama_llm') ? 'text-emerald-700' : 'text-amber-700'
                      }`}
                    >
                      {answer.llm_backend === 'extractive_grounded_fallback'
                        ? 'Extractive Grounded Fallback (Ollama offline)'
                        : answer.llm_backend}
                    </span>
                  </p>
                </div>
                {answer.original_source_url && (
                  <a
                    href={answer.original_source_url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1.5 text-xs font-medium text-blue-700 hover:underline bg-blue-50 px-3 py-1.5 rounded-lg"
                  >
                    Official ICMR PDF <ExternalLink className="h-3.5 w-3.5" />
                  </a>
                )}
              </div>

              <SectionBlock title="1. Direct Answer" content={answer.direct_answer} />
              <SectionBlock title="2. Relevant Clinical Workflow" content={answer.clinical_workflow} />
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <SectionBlock title="3. Diagnostic Investigations" content={answer.diagnostic_investigations} />
                <SectionBlock title="4. Treatment Information" content={answer.treatment_information} />
              </div>
              <SectionBlock title="5. Follow-Up Information" content={answer.follow_up_information} />

              {answer.query_entities.length > 0 && (
                <div>
                  <p className="text-xs font-semibold text-slate-500 uppercase mb-1.5">Extracted Query Entities</p>
                  <div className="flex flex-wrap gap-1.5">
                    {answer.query_entities.map((ent, idx) => (
                      <span
                        key={idx}
                        className="text-xs bg-slate-100 text-slate-700 px-2.5 py-1 rounded-md border border-slate-200"
                      >
                        <strong className="text-blue-700">{ent.label}:</strong> {ent.name}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Retrieved Evidence Excerpts */}
          {answer.evidence_excerpts.length > 0 && (
            <div className="rounded-xl bg-white border border-slate-200 p-6 shadow-sm">
              <h4 className="text-sm font-semibold text-slate-800 flex items-center gap-2 mb-4">
                <BookOpen className="h-4 w-4 text-blue-600" />
                Retrieved ICMR Evidence Excerpts (Top {answer.evidence_excerpts.length})
              </h4>
              <div className="space-y-3">
                {answer.evidence_excerpts.map((ev, idx) => (
                  <div key={ev.passage_id} className="rounded-lg border border-slate-200 bg-slate-50 p-4">
                    <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                      <div className="text-xs font-semibold text-slate-800">
                        #{idx + 1} · {ev.doc_title} (Page {ev.page_number})
                      </div>
                      <div className="flex items-center gap-2 text-[11px]">
                        <span className="bg-blue-100 text-blue-800 px-2 py-0.5 rounded font-medium">
                          Hybrid: {ev.hybrid_score.toFixed(3)}
                        </span>
                        <span className="bg-slate-200 text-slate-700 px-2 py-0.5 rounded">
                          Vector: {ev.vector_score.toFixed(3)}
                        </span>
                        <span className="bg-indigo-100 text-indigo-800 px-2 py-0.5 rounded">
                          Graph: {ev.graph_score.toFixed(3)}
                        </span>
                      </div>
                    </div>
                    <p className="text-xs text-slate-500 mb-1.5">Section: {ev.section_title}</p>
                    <p className="text-xs text-slate-700 leading-relaxed whitespace-pre-line">{ev.passage_text}</p>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function SectionBlock({ title, content }: { title: string; content: string }) {
  return (
    <div className="rounded-lg bg-slate-50 border border-slate-200 p-4">
      <h4 className="text-xs font-bold uppercase tracking-wide text-slate-700 mb-1.5">{title}</h4>
      <p className="text-sm text-slate-800 leading-relaxed whitespace-pre-line">{content}</p>
    </div>
  );
}
