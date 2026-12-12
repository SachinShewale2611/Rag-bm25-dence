import { useState, type FormEvent } from 'react';
import { Loader2, Play, Plus, Trash2 } from 'lucide-react';
import type {
  ChunkingConfig,
  CorpusDocument,
  EvalCase,
  EvalRunSummary,
  RetrievalMode,
} from '../types/rag';

interface EvalViewProps {
  documents: CorpusDocument[];
  evalCases: EvalCase[];
  onAddEvalCase: (item: Omit<EvalCase, 'id'>) => void;
  onDeleteEvalCase: (id: string) => void;
  onRunBenchmark: () => void;
  isRunningEval: boolean;
  latestSummary: EvalRunSummary | null;
  history: EvalRunSummary[];
  retrievalMode: RetrievalMode;
  topK: number;
  chunking: ChunkingConfig;
  denseIndexReady: boolean;
}

export function EvalView({
  documents,
  evalCases,
  onAddEvalCase,
  onDeleteEvalCase,
  onRunBenchmark,
  isRunningEval,
  latestSummary,
  history,
  retrievalMode,
  topK,
  chunking,
  denseIndexReady,
}: EvalViewProps) {
  const [showAddForm, setShowAddForm] = useState(false);
  const [newQuestion, setNewQuestion] = useState('');
  const [newDocId, setNewDocId] = useState(documents[0]?.id ?? '');
  const [newTerms, setNewTerms] = useState('');

  const docTitleById = new Map(documents.map((d) => [d.id, d.title]));

  const handleAdd = (e: FormEvent) => {
    e.preventDefault();
    if (!newQuestion.trim() || !newDocId) return;
    const terms = newTerms
      .split(',')
      .map((t) => t.trim().toLowerCase())
      .filter(Boolean);
    onAddEvalCase({
      question: newQuestion.trim(),
      expectedDocId: newDocId,
      expectedTerms: terms.length > 0 ? terms : ['rag'],
    });
    setNewQuestion('');
    setNewTerms('');
    setShowAddForm(false);
  };

  return (
    <div className="max-w-6xl mx-auto px-6 py-6 space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-slate-900 tracking-tight">
            Retrieval Evaluation Benchmark
          </h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Measure how your chunking parameters and retrieval strategy affect Recall@K, Mean Reciprocal Rank (MRR), and evidence coverage.
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={() => setShowAddForm((v) => !v)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>{showAddForm ? 'Close Form' : 'Add Test Case'}</span>
          </button>
          <button
            type="button"
            onClick={onRunBenchmark}
            disabled={isRunningEval || evalCases.length === 0}
            className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
          >
            {isRunningEval ? (
              <>
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                <span>Evaluating...</span>
              </>
            ) : (
              <>
                <Play className="w-3.5 h-3.5" />
                <span>Run Benchmark ({evalCases.length})</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* Active Configuration Strip */}
      <div className="bg-white border border-slate-200 rounded-xl px-5 py-3.5 flex flex-wrap items-center justify-between gap-3 text-xs">
        <div className="text-slate-500">
          Current experiment configuration
        </div>
        <div className="font-mono tabular-nums text-slate-800 flex flex-wrap items-center gap-x-3 gap-y-1">
          <span>Mode: {retrievalMode.toUpperCase()}</span>
          <span className="text-slate-300" aria-hidden="true">·</span>
          <span>Top-K: {topK}</span>
          <span className="text-slate-300" aria-hidden="true">·</span>
          <span>Splitter: {chunking.strategy}</span>
          <span className="text-slate-300" aria-hidden="true">·</span>
          <span>
            {chunking.chunkSize} / {chunking.chunkOverlap} overlap
          </span>
          <span className="text-slate-300" aria-hidden="true">·</span>
          <span>{denseIndexReady ? 'ONNX 384d' : 'TF-IDF + BM25'}</span>
        </div>
      </div>

      {/* Add Test Case Form */}
      {showAddForm && (
        <form
          onSubmit={handleAdd}
          className="bg-white border border-slate-200 rounded-xl p-5 space-y-4"
        >
          <h2 className="text-sm font-semibold text-slate-900">
            Add Evaluation Question
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <label className="space-y-1 text-xs font-medium text-slate-700 md:col-span-2">
              <span>Test Question</span>
              <input
                type="text"
                required
                value={newQuestion}
                onChange={(e) => setNewQuestion(e.target.value)}
                placeholder="e.g. Which parameters control HNSW graph construction?"
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
              />
            </label>
            <label className="space-y-1 text-xs font-medium text-slate-700">
              <span>Expected Source Document</span>
              <select
                value={newDocId}
                onChange={(e) => setNewDocId(e.target.value)}
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
              >
                {documents.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.title}
                  </option>
                ))}
              </select>
            </label>
            <label className="space-y-1 text-xs font-medium text-slate-700">
              <span>Expected Evidence Terms (comma-separated)</span>
              <input
                type="text"
                value={newTerms}
                onChange={(e) => setNewTerms(e.target.value)}
                placeholder="e.g. efconstruction, efsearch, hnsw"
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
              />
            </label>
          </div>
          <div className="flex justify-end gap-2">
            <button
              type="button"
              onClick={() => setShowAddForm(false)}
              className="px-3.5 py-2 text-xs font-medium text-slate-600 hover:text-slate-900"
            >
              Cancel
            </button>
            <button
              type="submit"
              className="px-4 py-2 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 rounded-lg"
            >
              Add Case
            </button>
          </div>
        </form>
      )}

      {/* KPI Metrics Row */}
      {latestSummary && (
        <section className="grid grid-cols-2 lg:grid-cols-4 bg-white border border-slate-200 rounded-xl divide-y lg:divide-y-0 lg:divide-x divide-slate-200">
          <div className="p-5">
            <div className="text-xs font-medium text-slate-500">
              Recall@{latestSummary.topK}
            </div>
            <div className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-slate-900">
              {(latestSummary.recallAtK * 100).toFixed(1)}%
            </div>
            <div className="mt-1 text-xs text-slate-500">
              Expected document found in top {latestSummary.topK}
            </div>
          </div>
          <div className="p-5">
            <div className="text-xs font-medium text-slate-500">
              Mean Reciprocal Rank
            </div>
            <div className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-slate-900">
              {latestSummary.mrr.toFixed(3)}
            </div>
            <div className="mt-1 text-xs text-slate-500">
              1.000 means rank #1 on every query
            </div>
          </div>
          <div className="p-5">
            <div className="text-xs font-medium text-slate-500">
              Evidence Term Coverage
            </div>
            <div className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-slate-900">
              {(latestSummary.avgTermCoverage * 100).toFixed(1)}%
            </div>
            <div className="mt-1 text-xs text-slate-500">
              Required terms present in context
            </div>
          </div>
          <div className="p-5">
            <div className="text-xs font-medium text-slate-500">
              Average Retrieval Time
            </div>
            <div className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-slate-900">
              {latestSummary.avgLatencyMs.toFixed(1)} ms
            </div>
            <div className="mt-1 text-xs text-slate-500">
              Across {latestSummary.totalCases} benchmark queries
            </div>
          </div>
        </section>
      )}

      {/* Per-Case Benchmark Table */}
      <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-900">
            Evaluation Suite ({evalCases.length} Cases)
          </h2>
          {!latestSummary && (
            <span className="text-xs text-slate-500">
              Click Run Benchmark to score your current RAG configuration.
            </span>
          )}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-500">
                <th className="py-2.5 pl-5 pr-3">Question</th>
                <th className="py-2.5 px-3">Expected Document</th>
                <th className="py-2.5 px-3 text-right">Hit@{topK}</th>
                <th className="py-2.5 px-3 text-right">Recip. Rank</th>
                <th className="py-2.5 px-3 text-right">Term Cov.</th>
                <th className="py-2.5 pl-3 pr-5 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-sm">
              {evalCases.map((ec) => {
                const res = latestSummary?.results.find(
                  (r) => r.evalCase.id === ec.id
                );
                return (
                  <tr key={ec.id} className="hover:bg-slate-50/70">
                    <td className="py-3 pl-5 pr-3 text-slate-800 max-w-md">
                      <div className="font-medium text-xs sm:text-sm leading-snug">
                        {ec.question}
                      </div>
                      <div className="mt-1 text-xs text-slate-400 font-mono">
                        Terms: {ec.expectedTerms.join(', ')}
                      </div>
                    </td>
                    <td className="py-3 px-3 text-xs text-slate-600 max-w-[200px] truncate">
                      {docTitleById.get(ec.expectedDocId) ?? ec.expectedDocId}
                    </td>
                    <td className="py-3 px-3 text-right font-mono text-xs tabular-nums whitespace-nowrap">
                      {res ? (
                        <span
                          className={
                            res.hitAtK
                              ? 'text-emerald-700 font-semibold'
                              : 'text-red-600 font-semibold'
                          }
                        >
                          {res.hitAtK ? `Pass (#${res.matchedRank})` : 'Miss'}
                        </span>
                      ) : (
                        <span className="text-slate-400">—</span>
                      )}
                    </td>
                    <td className="py-3 px-3 text-right font-mono text-xs tabular-nums text-slate-700">
                      {res ? res.reciprocalRank.toFixed(3) : '—'}
                    </td>
                    <td className="py-3 px-3 text-right font-mono text-xs tabular-nums text-slate-700">
                      {res ? `${Math.round(res.termCoverage * 100)}%` : '—'}
                    </td>
                    <td className="py-3 pl-3 pr-5 text-right">
                      <button
                        type="button"
                        onClick={() => onDeleteEvalCase(ec.id)}
                        className="p-1.5 text-slate-400 hover:text-red-600 rounded transition-colors"
                        aria-label="Delete test case"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Run History Comparison */}
      {history.length > 0 && (
        <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-200">
            <h2 className="text-sm font-semibold text-slate-900">
              Experiment Run Comparison ({history.length})
            </h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50/70 text-xs font-medium text-slate-500">
                  <th className="py-2.5 pl-5 pr-3">Run Time</th>
                  <th className="py-2.5 px-3">Mode</th>
                  <th className="py-2.5 px-3">Chunking</th>
                  <th className="py-2.5 px-3 text-right">Top-K</th>
                  <th className="py-2.5 px-3 text-right">Recall@K</th>
                  <th className="py-2.5 px-3 text-right">MRR</th>
                  <th className="py-2.5 pl-3 pr-5 text-right">Latency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-xs font-mono tabular-nums">
                {history.map((run, idx) => (
                  <tr key={`${run.ranAt}-${idx}`} className="hover:bg-slate-50/70">
                    <td className="py-2.5 pl-5 pr-3 text-slate-500">
                      {run.ranAt}
                    </td>
                    <td className="py-2.5 px-3 text-slate-900 font-semibold">
                      {run.retrievalMode.toUpperCase()}
                    </td>
                    <td className="py-2.5 px-3 text-slate-600">
                      {run.strategy} ({run.chunkSize}/{run.chunkOverlap})
                    </td>
                    <td className="py-2.5 px-3 text-right text-slate-700">
                      {run.topK}
                    </td>
                    <td className="py-2.5 px-3 text-right text-slate-900 font-semibold">
                      {(run.recallAtK * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-3 text-right text-slate-800">
                      {run.mrr.toFixed(3)}
                    </td>
                    <td className="py-2.5 pl-3 pr-5 text-right text-slate-500">
                      {run.avgLatencyMs.toFixed(1)} ms
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
