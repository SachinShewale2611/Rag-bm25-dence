import { useState, type FormEvent } from 'react';
import {
  ArrowRight,
  Copy,
  Check,
  Loader2,
  RotateCcw,
  SlidersHorizontal,
} from 'lucide-react';
import { DEFAULT_PROMPT_TEMPLATE, SAMPLE_QUERIES } from '../data/sampleCorpus';
import type {
  GeneratorMode,
  ModelProgressState,
  RagRunOutput,
  RetrievalMode,
} from '../types/rag';

interface QueryLabViewProps {
  query: string;
  onQueryChange: (val: string) => void;
  onRunQuery: (overrideQuery?: string) => void;
  isRunning: boolean;
  retrievalMode: RetrievalMode;
  onRetrievalModeChange: (mode: RetrievalMode) => void;
  topK: number;
  onTopKChange: (k: number) => void;
  generatorMode: GeneratorMode;
  onGeneratorModeChange: (mode: GeneratorMode) => void;
  promptTemplate: string;
  onPromptTemplateChange: (tpl: string) => void;
  denseIndexReady: boolean;
  onLoadEmbedder: () => void;
  embedderState: ModelProgressState;
  generatorState: ModelProgressState;
  lastRun: RagRunOutput | null;
  runError: string | null;
  chunkCount: number;
}

type InspectorTab = 'chunks' | 'prompt' | 'scores';

function highlightTerms(text: string, terms: string[]) {
  if (!terms.length) return text;
  const escaped = terms
    .filter((t) => t.length >= 2)
    .map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  if (!escaped.length) return text;
  const regex = new RegExp(`(${escaped.join('|')})`, 'gi');
  const parts = text.split(regex);
  return parts.map((part, idx) =>
    idx % 2 === 1 ? (
      <mark
        key={idx}
        className="bg-blue-100/90 text-blue-950 rounded-xs px-0.5 font-medium"
      >
        {part}
      </mark>
    ) : (
      part
    )
  );
}

export function QueryLabView({
  query,
  onQueryChange,
  onRunQuery,
  isRunning,
  retrievalMode,
  onRetrievalModeChange,
  topK,
  onTopKChange,
  generatorMode,
  onGeneratorModeChange,
  promptTemplate,
  onPromptTemplateChange,
  denseIndexReady,
  onLoadEmbedder,
  embedderState,
  generatorState,
  lastRun,
  runError,
  chunkCount,
}: QueryLabViewProps) {
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>('chunks');
  const [highlightedRank, setHighlightedRank] = useState<number | null>(null);
  const [copiedPrompt, setCopiedPrompt] = useState(false);

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!query.trim() || isRunning) return;
    onRunQuery();
  };

  const handleCopyPrompt = async () => {
    if (!lastRun?.assembledPrompt) return;
    try {
      await navigator.clipboard.writeText(lastRun.assembledPrompt);
      setCopiedPrompt(true);
      setTimeout(() => setCopiedPrompt(false), 1600);
    } catch {
      // Ignore clipboard failures in restricted contexts
    }
  };

  const renderCitedAnswer = (answer: string) => {
    const tokens = answer.split(/(\[\d+\])/g);
    return tokens.map((tok, i) => {
      const m = tok.match(/^\[(\d+)\]$/);
      if (m) {
        const rankNum = Number(m[1]);
        const isActive = highlightedRank === rankNum;
        return (
          <button
            key={i}
            type="button"
            onClick={() => {
              setInspectorTab('chunks');
              setHighlightedRank(rankNum === highlightedRank ? null : rankNum);
            }}
            className={`inline-flex items-center mx-0.5 px-1.5 py-0.5 text-xs font-mono font-semibold rounded transition-colors align-baseline ${
              isActive
                ? 'bg-blue-600 text-white'
                : 'bg-blue-50 text-blue-700 hover:bg-blue-100'
            }`}
            title={`Inspect retrieved passage [${rankNum}]`}
          >
            [{rankNum}]
          </button>
        );
      }
      return <span key={i}>{tok}</span>;
    });
  };

  return (
    <div className="max-w-6xl mx-auto px-6 py-6 space-y-6">
      {/* Query Input & Retrieval Controls */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 space-y-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <h1 className="text-xl font-semibold text-slate-900 tracking-tight">
              RAG Pipeline Playground
            </h1>
            <p className="text-sm text-slate-500 mt-0.5">
              Query your local index, compare sparse BM25 against neural dense vectors, and inspect every stage before generation.
            </p>
          </div>
          <div className="text-xs text-slate-500 font-mono tabular-nums">
            <span>{chunkCount} indexed chunks</span>
            <span className="mx-1.5 text-slate-300" aria-hidden="true">·</span>
            <span>{denseIndexReady ? 'ONNX 384d ready' : 'Instant TF-IDF / BM25'}</span>
          </div>
        </div>

        <form onSubmit={handleSubmit} className="flex flex-col sm:flex-row gap-2.5">
          <input
            type="text"
            value={query}
            onChange={(e) => onQueryChange(e.target.value)}
            placeholder="Ask a question grounded in your knowledge corpus..."
            className="flex-1 h-11 rounded-lg border border-slate-300 bg-white px-4 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-600/15"
          />
          <button
            type="submit"
            disabled={isRunning || !query.trim() || chunkCount === 0}
            className="h-11 px-5 inline-flex items-center justify-center gap-2 rounded-lg bg-blue-600 text-sm font-medium text-white hover:bg-blue-700 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 focus-visible:ring-offset-2"
          >
            {isRunning ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                <span>Running Pipeline</span>
              </>
            ) : (
              <>
                <span>Run RAG Query</span>
                <ArrowRight className="w-4 h-4" />
              </>
            )}
          </button>
        </form>

        {/* Pipeline Parameter Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-4 pt-3 border-t border-slate-100">
          {/* Retrieval Mode Segmented Control */}
          <div className="flex flex-wrap items-center gap-3">
            <span className="text-xs font-medium text-slate-500 flex items-center gap-1.5">
              <SlidersHorizontal className="w-3.5 h-3.5" />
              Retriever
            </span>
            <div className="inline-flex items-center p-0.5 bg-slate-100 rounded-lg border border-slate-200/70">
              {(
                [
                  { id: 'hybrid', label: 'Hybrid (RRF)' },
                  { id: 'dense', label: 'Dense Vector' },
                  { id: 'bm25', label: 'BM25 Sparse' },
                ] as const
              ).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => onRetrievalModeChange(m.id)}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                    retrievalMode === m.id
                      ? 'bg-white text-slate-900 shadow-2xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>
          </div>

          {/* Top-K and Reader Selector */}
          <div className="flex flex-wrap items-center gap-4">
            <label className="flex items-center gap-2 text-xs text-slate-600">
              <span className="font-medium text-slate-500">Top-K</span>
              <select
                value={topK}
                onChange={(e) => onTopKChange(Number(e.target.value))}
                className="rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-mono text-slate-800 focus:border-blue-600 focus:outline-none"
              >
                {[1, 2, 3, 4, 5, 6, 8].map((k) => (
                  <option key={k} value={k}>
                    {k} chunks
                  </option>
                ))}
              </select>
            </label>

            <label className="flex items-center gap-2 text-xs text-slate-600">
              <span className="font-medium text-slate-500">Reader</span>
              <select
                value={generatorMode}
                onChange={(e) =>
                  onGeneratorModeChange(e.target.value as GeneratorMode)
                }
                className="rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-mono text-slate-800 focus:border-blue-600 focus:outline-none"
              >
                <option value="extractive-local">
                  Local Extractive Synthesizer (Instant)
                </option>
                <option value="Xenova/flan-t5-small">
                  Xenova/flan-t5-small (ONNX 77MB)
                </option>
                <option value="Xenova/distilbert-base-cased-distilled-squad">
                  DistilBERT SQuAD QA (ONNX 65MB)
                </option>
              </select>
            </label>
          </div>
        </div>

        {/* Helpful notice when Dense/Hybrid selected without neural embedder loaded yet */}
        {(retrievalMode === 'dense' || retrievalMode === 'hybrid') &&
          !denseIndexReady && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg bg-slate-50 border border-slate-200 px-3.5 py-2.5 text-xs text-slate-600">
              <span>
                Using local TF-IDF cosine vectors for the dense channel right now. Load the open-source ONNX embedding model to upgrade to true 384-dimensional neural embeddings.
              </span>
              <button
                type="button"
                onClick={onLoadEmbedder}
                disabled={embedderState.status === 'loading'}
                className="font-medium text-blue-700 hover:text-blue-800 underline underline-offset-2 whitespace-nowrap shrink-0"
              >
                {embedderState.status === 'loading'
                  ? `Loading ONNX (${embedderState.progress}%)...`
                  : 'Load ONNX Embedder'}
              </button>
            </div>
          )}

        {/* Sample Practice Queries */}
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-xs pt-1">
          <span className="text-slate-400 font-medium shrink-0">Try asking:</span>
          {SAMPLE_QUERIES.slice(0, 4).map((sample) => (
            <button
              key={sample}
              type="button"
              onClick={() => {
                onQueryChange(sample);
                onRunQuery(sample);
              }}
              className="text-slate-600 hover:text-blue-700 hover:underline underline-offset-2 text-left transition-colors"
            >
              {sample}
            </button>
          ))}
        </div>
      </section>

      {runError && (
        <div
          role="alert"
          className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800"
        >
          <span className="font-semibold">Pipeline Error: </span>
          {runError}
        </div>
      )}

      {/* Grounded Answer Output */}
      {lastRun ? (
        <>
          <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
            <div className="flex flex-wrap items-baseline justify-between gap-2 pb-3 border-b border-slate-100">
              <h2 className="text-base font-semibold text-slate-900">
                Grounded Response
              </h2>
              <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 font-mono tabular-nums">
                <span>
                  {lastRun.generatorMode === 'extractive-local'
                    ? 'Extractive Synthesizer'
                    : lastRun.generatorMode}
                </span>
                <span aria-hidden="true">·</span>
                <span>Retrieval {lastRun.retrievalMs.toFixed(1)} ms</span>
                <span aria-hidden="true">·</span>
                <span>Generation {lastRun.generationMs.toFixed(1)} ms</span>
                {typeof lastRun.confidence === 'number' && (
                  <>
                    <span aria-hidden="true">·</span>
                    <span>
                      Span confidence {(lastRun.confidence * 100).toFixed(1)}%
                    </span>
                  </>
                )}
              </div>
            </div>

            {isRunning && generatorState.status === 'loading' ? (
              <div className="py-4 space-y-2">
                <div className="text-sm text-slate-600">
                  Downloading open-source ONNX reader weights ({generatorState.progress}%)...
                </div>
                <div className="h-1.5 max-w-md rounded-full bg-slate-100 overflow-hidden">
                  <div
                    className="h-full bg-blue-600 transition-all"
                    style={{ width: `${Math.max(8, generatorState.progress)}%` }}
                  />
                </div>
                <div className="text-xs font-mono text-slate-400">
                  {generatorState.detail}
                </div>
              </div>
            ) : (
              <p className="text-[15px] leading-7 text-slate-800 max-w-4xl">
                {renderCitedAnswer(lastRun.answer)}
              </p>
            )}

            <div className="pt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-500">
              <span>
                Retrieved {lastRun.results.length} passage
                {lastRun.results.length === 1 ? '' : 's'} using{' '}
                <strong className="font-medium text-slate-700">
                  {lastRun.retrievalMode.toUpperCase()}
                </strong>
              </span>
              <span aria-hidden="true">·</span>
              <span>Click any inline citation like [1] to focus its source chunk below.</span>
            </div>
          </section>

          {/* Transparent Pipeline Inspector */}
          <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3 border-b border-slate-200 bg-slate-50/70">
              <div className="inline-flex items-center p-0.5 bg-slate-200/60 rounded-lg">
                {(
                  [
                    {
                      id: 'chunks',
                      label: `Retrieved Context (${lastRun.results.length})`,
                    },
                    { id: 'prompt', label: 'Prompt Template' },
                    { id: 'scores', label: 'Scores & Vector Diagnostics' },
                  ] as const
                ).map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setInspectorTab(tab.id)}
                    className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                      inspectorTab === tab.id
                        ? 'bg-white text-slate-900 shadow-2xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>

              {inspectorTab === 'prompt' && (
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => onPromptTemplateChange(DEFAULT_PROMPT_TEMPLATE)}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium text-slate-600 hover:text-slate-900 rounded-md hover:bg-slate-200/60 transition-colors"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    <span>Reset Template</span>
                  </button>
                  <button
                    type="button"
                    onClick={handleCopyPrompt}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 transition-colors"
                  >
                    {copiedPrompt ? (
                      <>
                        <Check className="w-3.5 h-3.5 text-emerald-600" />
                        <span>Copied</span>
                      </>
                    ) : (
                      <>
                        <Copy className="w-3.5 h-3.5" />
                        <span>Copy Prompt</span>
                      </>
                    )}
                  </button>
                </div>
              )}
            </div>

            {/* Tab 1: Retrieved Context Chunks */}
            {inspectorTab === 'chunks' && (
              <div className="divide-y divide-slate-200">
                {lastRun.results.map((res) => {
                  const isFocused = highlightedRank === res.rank;
                  return (
                    <article
                      key={res.chunk.id}
                      onClick={() =>
                        setHighlightedRank(isFocused ? null : res.rank)
                      }
                      className={`p-5 cursor-pointer transition-colors ${
                        isFocused ? 'bg-blue-50/50' : 'hover:bg-slate-50/70'
                      }`}
                    >
                      <div className="flex flex-wrap items-baseline justify-between gap-2 mb-2">
                        <div className="flex flex-wrap items-baseline gap-2">
                          <span className="font-mono text-xs font-semibold text-blue-700 tabular-nums">
                            [{res.rank}]
                          </span>
                          <h3 className="text-sm font-semibold text-slate-900">
                            {res.chunk.docTitle}
                          </h3>
                          {res.chunk.heading &&
                            res.chunk.heading !== res.chunk.docTitle && (
                              <>
                                <span className="text-slate-300" aria-hidden="true">/</span>
                                <span className="text-xs text-slate-600">
                                  {res.chunk.heading}
                                </span>
                              </>
                            )}
                        </div>

                        <div className="flex items-center gap-3 text-xs font-mono tabular-nums text-slate-500">
                          <span>BM25 {res.bm25Score.toFixed(2)}</span>
                          <span className="text-slate-300" aria-hidden="true">·</span>
                          <span>Cosine {res.denseScore.toFixed(3)}</span>
                          <span className="text-slate-300" aria-hidden="true">·</span>
                          <span className="text-slate-800 font-medium">
                            RRF {res.rrfScore.toFixed(4)}
                          </span>
                        </div>
                      </div>

                      <p className="text-sm leading-6 text-slate-700 whitespace-pre-line">
                        {highlightTerms(res.chunk.text, res.matchedTerms)}
                      </p>

                      <div className="mt-2.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-400 font-mono tabular-nums">
                        <span>Chunk {res.chunk.id}</span>
                        <span aria-hidden="true">·</span>
                        <span>
                          Offsets {res.chunk.startOffset}–{res.chunk.endOffset}
                        </span>
                        <span aria-hidden="true">·</span>
                        <span>~{res.chunk.tokenEstimate} tokens</span>
                        {res.matchedTerms.length > 0 && (
                          <>
                            <span aria-hidden="true">·</span>
                            <span className="text-slate-500 font-sans">
                              Matched: {res.matchedTerms.join(', ')}
                            </span>
                          </>
                        )}
                      </div>
                    </article>
                  );
                })}
              </div>
            )}

            {/* Tab 2: Editable Prompt Template + Final Assembled Prompt */}
            {inspectorTab === 'prompt' && (
              <div className="grid grid-cols-1 lg:grid-cols-2 divide-y lg:divide-y-0 lg:divide-x divide-slate-200">
                <div className="p-5 space-y-2.5">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-semibold text-slate-900">
                      Prompt Template (Editable)
                    </h3>
                    <span className="text-xs font-mono text-slate-500">
                      {'{{context}}'} · {'{{question}}'}
                    </span>
                  </div>
                  <textarea
                    value={promptTemplate}
                    onChange={(e) => onPromptTemplateChange(e.target.value)}
                    rows={12}
                    className="w-full rounded-lg border border-slate-200 bg-slate-50 p-3 font-mono text-xs leading-relaxed text-slate-800 focus:border-blue-600 focus:bg-white focus:outline-none"
                  />
                  <p className="text-xs text-slate-500">
                    Re-run your query after editing the template to inspect how the assembled prompt changes.
                  </p>
                </div>

                <div className="p-5 space-y-2.5">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-semibold text-slate-900">
                      Assembled Prompt Sent to Reader
                    </h3>
                    <span className="text-xs font-mono tabular-nums text-slate-500">
                      {lastRun.assembledPrompt.length} chars
                    </span>
                  </div>
                  <pre className="h-[268px] overflow-auto rounded-lg border border-slate-200 bg-slate-900 p-3.5 font-mono text-xs leading-relaxed text-slate-100 whitespace-pre-wrap">
                    {lastRun.assembledPrompt}
                  </pre>
                </div>
              </div>
            )}

            {/* Tab 3: Score Comparison Table & Query Vector */}
            {inspectorTab === 'scores' && (
              <div className="p-5 space-y-6">
                {lastRun.queryEmbeddingPreview && (
                  <div className="space-y-2">
                    <div className="flex items-baseline justify-between gap-2">
                      <h3 className="text-sm font-semibold text-slate-900">
                        Query Vector Preview
                      </h3>
                      <span className="text-xs font-mono text-slate-500">
                        {denseIndexReady
                          ? 'First 12 of 384 normalized ONNX dimensions'
                          : 'First 12 of 256 normalized TF-IDF dimensions'}
                      </span>
                    </div>
                    <div className="rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 font-mono text-xs text-slate-700 overflow-x-auto tabular-nums">
                      [
                      {lastRun.queryEmbeddingPreview
                        .map((v) => v.toFixed(4))
                        .join(', ')}
                      , ...]
                    </div>
                  </div>
                )}

                <div className="overflow-x-auto">
                  <table className="w-full text-left border-collapse">
                    <thead>
                      <tr className="border-b border-slate-200 text-xs font-medium text-slate-500">
                        <th className="py-2.5 pr-4">Rank</th>
                        <th className="py-2.5 pr-4">Chunk</th>
                        <th className="py-2.5 pr-4">Document</th>
                        <th className="py-2.5 px-4 text-right">BM25</th>
                        <th className="py-2.5 px-4 text-right">Dense Cosine</th>
                        <th className="py-2.5 pl-4 text-right">Hybrid RRF</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 text-sm">
                      {lastRun.results.map((r) => (
                        <tr key={r.chunk.id} className="hover:bg-slate-50/70">
                          <td className="py-2.5 pr-4 font-mono text-xs font-semibold text-blue-700 tabular-nums">
                            #{r.rank}
                          </td>
                          <td className="py-2.5 pr-4 font-mono text-xs text-slate-700 whitespace-nowrap">
                            {r.chunk.id}
                          </td>
                          <td className="py-2.5 pr-4 text-slate-800 max-w-xs truncate">
                            {r.chunk.docTitle}
                          </td>
                          <td className="py-2.5 px-4 text-right font-mono text-xs tabular-nums text-slate-700">
                            {r.bm25Score.toFixed(3)}
                          </td>
                          <td className="py-2.5 px-4 text-right font-mono text-xs tabular-nums text-slate-700">
                            {r.denseScore.toFixed(4)}
                          </td>
                          <td className="py-2.5 pl-4 text-right font-mono text-xs font-semibold tabular-nums text-slate-900">
                            {r.rrfScore.toFixed(5)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </section>
        </>
      ) : (
        <section className="bg-white border border-slate-200 rounded-xl p-10 text-center space-y-3">
          <h2 className="text-base font-semibold text-slate-900">
            Ready to inspect your first retrieval
          </h2>
          <p className="text-sm text-slate-500 max-w-md mx-auto">
            Enter a question above or select one of the practice prompts to inspect chunk scoring, prompt assembly, and grounded citations.
          </p>
        </section>
      )}
    </div>
  );
}
