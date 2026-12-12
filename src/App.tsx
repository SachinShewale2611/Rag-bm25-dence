import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Menu } from 'lucide-react';
import {
  DEFAULT_EVAL_CASES,
  DEFAULT_PROMPT_TEMPLATE,
  SAMPLE_DOCUMENTS,
  SAMPLE_QUERIES,
} from './data/sampleCorpus';
import { chunkCorpus } from './lib/chunking';
import {
  assemblePrompt,
  buildSparseIndex,
  embedQueryTfidf,
  projectVectorsTo2D,
  retrieveChunks,
  synthesizeExtractiveAnswer,
} from './lib/retrieval';
import { RagWorkerClient } from './lib/workerClient';
import { Sidebar } from './components/Sidebar';
import { QueryLabView } from './components/QueryLabView';
import { CorpusView } from './components/CorpusView';
import { ChunkVectorView } from './components/ChunkVectorView';
import { EvalView } from './components/EvalView';
import { CodeExportView } from './components/CodeExportView';
import type {
  ChunkingConfig,
  CorpusDocument,
  EmbeddingModelId,
  EvalCase,
  EvalCaseResult,
  EvalRunSummary,
  GeneratorMode,
  ModelProgressState,
  RagRunOutput,
  RetrievalMode,
  WorkbenchView,
} from './types/rag';

const STORAGE_DOCS_KEY = 'ragbench_v1_documents';
const STORAGE_CHUNKING_KEY = 'ragbench_v1_chunking';
const STORAGE_EVAL_KEY = 'ragbench_v1_eval_cases';

function loadStoredJson<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return fallback;
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

const VIEW_LABELS: Record<WorkbenchView, string> = {
  query: 'Query & Inspect',
  corpus: 'Knowledge Corpus',
  chunks: 'Chunking & Vectors',
  eval: 'Retrieval Eval',
  export: 'Export Code',
};

export default function App() {
  const [activeView, setActiveView] = useState<WorkbenchView>('query');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [documents, setDocuments] = useState<CorpusDocument[]>(() =>
    loadStoredJson<CorpusDocument[]>(STORAGE_DOCS_KEY, SAMPLE_DOCUMENTS)
  );
  const [chunking, setChunking] = useState<ChunkingConfig>(() =>
    loadStoredJson<ChunkingConfig>(STORAGE_CHUNKING_KEY, {
      strategy: 'markdown',
      chunkSize: 480,
      chunkOverlap: 60,
    })
  );
  const [evalCases, setEvalCases] = useState<EvalCase[]>(() =>
    loadStoredJson<EvalCase[]>(STORAGE_EVAL_KEY, DEFAULT_EVAL_CASES)
  );

  // Retrieval & generation controls
  const [query, setQuery] = useState<string>(SAMPLE_QUERIES[0]);
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>('hybrid');
  const [topK, setTopK] = useState<number>(3);
  const [embeddingModel, setEmbeddingModel] = useState<EmbeddingModelId>(
    'Xenova/all-MiniLM-L6-v2'
  );
  const [generatorMode, setGeneratorMode] =
    useState<GeneratorMode>('extractive-local');
  const [promptTemplate, setPromptTemplate] = useState<string>(
    DEFAULT_PROMPT_TEMPLATE
  );

  // Worker & ONNX model state
  const [embedderState, setEmbedderState] = useState<ModelProgressState>({
    status: 'idle',
    modelId: 'Xenova/all-MiniLM-L6-v2',
    progress: 0,
    detail: 'Idle',
  });
  const [generatorState, setGeneratorState] = useState<ModelProgressState>({
    status: 'idle',
    modelId: 'Xenova/flan-t5-small',
    progress: 0,
    detail: 'Idle',
  });
  const [embedChunkProgress, setEmbedChunkProgress] = useState<{
    completed: number;
    total: number;
  } | null>(null);

  // Dense embeddings cache keyed to chunk fingerprint
  const [denseVectors, setDenseVectors] = useState<{
    signature: string;
    modelId: EmbeddingModelId;
    vectors: Float32Array[];
  } | null>(null);

  // Query execution state
  const [isRunningQuery, setIsRunningQuery] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);
  const [lastRun, setLastRun] = useState<RagRunOutput | null>(null);
  const [lastQueryVector, setLastQueryVector] = useState<Float32Array | null>(
    null
  );

  // Evaluation state
  const [isRunningEval, setIsRunningEval] = useState(false);
  const [evalHistory, setEvalHistory] = useState<EvalRunSummary[]>([]);

  // Persist user corpus, chunking, and eval cases
  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_DOCS_KEY, JSON.stringify(documents));
    } catch {
      // Ignore storage quota errors
    }
  }, [documents]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_CHUNKING_KEY, JSON.stringify(chunking));
    } catch {
      // Ignore storage quota errors
    }
  }, [chunking]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_EVAL_KEY, JSON.stringify(evalCases));
    } catch {
      // Ignore storage quota errors
    }
  }, [evalCases]);

  // Derived chunks & instant sparse BM25 + TF-IDF index
  const chunks = useMemo(
    () => chunkCorpus(documents, chunking),
    [documents, chunking]
  );

  const sparseIndex = useMemo(() => buildSparseIndex(chunks), [chunks]);

  const chunkSignature = useMemo(
    () =>
      `${chunks.length}:${chunking.strategy}:${chunking.chunkSize}:${chunking.chunkOverlap}:${chunks
        .map((c) => c.id + ':' + c.text.length)
        .join('|')}`,
    [chunks, chunking]
  );

  const activeChunkEmbeddings = useMemo(() => {
    if (
      denseVectors &&
      denseVectors.signature === chunkSignature &&
      denseVectors.modelId === embeddingModel &&
      denseVectors.vectors.length === chunks.length
    ) {
      return denseVectors.vectors;
    }
    return null;
  }, [denseVectors, chunkSignature, embeddingModel, chunks.length]);

  const denseIndexReady = Boolean(activeChunkEmbeddings);

  // Web Worker singleton
  const workerRef = useRef<RagWorkerClient | null>(null);

  const getWorker = useCallback(() => {
    if (!workerRef.current) {
      workerRef.current = new RagWorkerClient({
        onProgress: (evt) => {
          if (evt.target === 'embedder') {
            setEmbedderState({
              status: 'loading',
              modelId: evt.modelId,
              progress: evt.progress,
              detail: evt.detail,
            });
          } else {
            setGeneratorState({
              status: 'loading',
              modelId: evt.modelId,
              progress: evt.progress,
              detail: evt.detail,
            });
          }
        },
        onModelReady: (target, modelId) => {
          if (target === 'embedder') {
            setEmbedderState({
              status: 'ready',
              modelId,
              progress: 100,
              detail: 'Model ready',
            });
          } else {
            setGeneratorState({
              status: 'ready',
              modelId,
              progress: 100,
              detail: 'Model ready',
            });
          }
        },
        onEmbedProgress: (completed, total) => {
          setEmbedChunkProgress({ completed, total });
        },
      });
    }
    return workerRef.current;
  }, []);

  useEffect(() => {
    return () => {
      workerRef.current?.dispose();
      workerRef.current = null;
    };
  }, []);

  const handleLoadAndEmbedCorpus = useCallback(async () => {
    if (chunks.length === 0) return;
    setRunError(null);
    setEmbedderState({
      status: 'loading',
      modelId: embeddingModel,
      progress: 5,
      detail: 'Initializing Transformers.js ONNX runtime...',
    });
    setEmbedChunkProgress(null);

    try {
      const worker = getWorker();
      const texts = chunks.map((c) => c.text);
      const vectors = await worker.embedTexts(embeddingModel, texts);
      setDenseVectors({
        signature: chunkSignature,
        modelId: embeddingModel,
        vectors,
      });
      setEmbedChunkProgress(null);
      setEmbedderState({
        status: 'ready',
        modelId: embeddingModel,
        progress: 100,
        detail: `Indexed ${vectors.length} chunks`,
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setEmbedChunkProgress(null);
      setEmbedderState({
        status: 'error',
        modelId: embeddingModel,
        progress: 0,
        detail: 'Failed to load ONNX embedder',
        error: message,
      });
    }
  }, [chunks, embeddingModel, chunkSignature, getWorker]);

  const handlePreloadGenerator = useCallback(
    async (modelId: Exclude<GeneratorMode, 'extractive-local'>) => {
      setGeneratorState({
        status: 'loading',
        modelId,
        progress: 5,
        detail: 'Initializing Transformers.js reader...',
      });
      try {
        const worker = getWorker();
        await worker.loadGenerator(modelId);
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        setGeneratorState({
          status: 'error',
          modelId,
          progress: 0,
          detail: 'Reader load failed',
          error: message,
        });
      }
    },
    [getWorker]
  );

  const runRagPipeline = useCallback(
    async (overrideQuery?: string) => {
      const activeQuery = (overrideQuery ?? query).trim();
      if (!activeQuery || chunks.length === 0) return;

      setIsRunningQuery(true);
      setRunError(null);

      try {
        const t0 = performance.now();
        let qDenseVec: Float32Array | null = null;

        if (activeChunkEmbeddings) {
          const worker = getWorker();
          const [vec] = await worker.embedTexts(embeddingModel, [activeQuery]);
          qDenseVec = vec;
        }

        const results = retrieveChunks({
          query: activeQuery,
          chunks,
          sparseIndex,
          mode: retrievalMode,
          topK,
          chunkEmbeddings: activeChunkEmbeddings,
          queryEmbedding: qDenseVec,
        });

        const retrievalMs = performance.now() - t0;
        const assembledPrompt = assemblePrompt(
          promptTemplate,
          activeQuery,
          results
        );

        const qVisualVec = qDenseVec ?? embedQueryTfidf(activeQuery, sparseIndex);
        setLastQueryVector(qVisualVec);

        const g0 = performance.now();
        let answer = '';
        let citedChunkIds: string[] = [];
        let confidence: number | undefined;

        if (generatorMode === 'extractive-local') {
          const synth = synthesizeExtractiveAnswer(activeQuery, results);
          answer = synth.answer;
          citedChunkIds = synth.citedChunkIds;
        } else {
          const worker = getWorker();
          const joinedContext = results
            .map((r, i) => `[${i + 1}] ${r.chunk.text}`)
            .join('\n\n');
          const gen = await worker.generateAnswer(
            generatorMode,
            activeQuery,
            joinedContext
          );
          const rawAns = gen.answer?.trim();
          if (rawAns) {
            answer = rawAns.includes('[1]') ? rawAns : `${rawAns} [1]`;
            citedChunkIds = results[0] ? [results[0].chunk.id] : [];
            confidence = gen.confidence;
          } else {
            const fallback = synthesizeExtractiveAnswer(activeQuery, results);
            answer = fallback.answer;
            citedChunkIds = fallback.citedChunkIds;
          }
        }

        const generationMs = performance.now() - g0;

        setLastRun({
          query: activeQuery,
          retrievalMode,
          generatorMode,
          topK,
          results,
          assembledPrompt,
          answer,
          citedChunkIds,
          retrievalMs,
          generationMs,
          queryEmbeddingPreview: Array.from(qVisualVec.slice(0, 12)),
          confidence,
          timestamp: new Date().toLocaleTimeString(),
        });
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        setRunError(message);
      } finally {
        setIsRunningQuery(false);
      }
    },
    [
      query,
      chunks,
      sparseIndex,
      activeChunkEmbeddings,
      embeddingModel,
      retrievalMode,
      topK,
      promptTemplate,
      generatorMode,
      getWorker,
    ]
  );

  // Run one initial local query on first mount so the playground is immediately rich and interactive
  const didInitRef = useRef(false);
  useEffect(() => {
    if (!didInitRef.current && chunks.length > 0) {
      didInitRef.current = true;
      void runRagPipeline(SAMPLE_QUERIES[0]);
    }
  }, [chunks.length, runRagPipeline]);

  // 2D PCA projection of chunk vectors + active query vector
  const projectedPoints = useMemo(() => {
    const vectors = activeChunkEmbeddings ?? sparseIndex.tfidfVectors;
    if (vectors.length === 0) return [];

    const retrievedIds = new Set(lastRun?.results.map((r) => r.chunk.id) ?? []);
    const scoreById = new Map(
      lastRun?.results.map((r) => [r.chunk.id, r.score]) ?? []
    );

    const compatibleQueryVec =
      lastQueryVector && lastQueryVector.length === vectors[0].length
        ? lastQueryVector
        : null;

    return projectVectorsTo2D(
      vectors,
      chunks,
      compatibleQueryVec,
      retrievedIds,
      scoreById
    );
  }, [activeChunkEmbeddings, sparseIndex.tfidfVectors, chunks, lastRun, lastQueryVector]);

  // Benchmark Evaluation Runner
  const handleRunBenchmark = useCallback(async () => {
    if (evalCases.length === 0 || chunks.length === 0) return;
    setIsRunningEval(true);

    try {
      let queryVecs: (Float32Array | null)[] = evalCases.map(() => null);
      if (activeChunkEmbeddings) {
        const worker = getWorker();
        queryVecs = await worker.embedTexts(
          embeddingModel,
          evalCases.map((c) => c.question)
        );
      }

      const caseResults: EvalCaseResult[] = evalCases.map((ec, idx) => {
        const t0 = performance.now();
        const hits = retrieveChunks({
          query: ec.question,
          chunks,
          sparseIndex,
          mode: retrievalMode,
          topK,
          chunkEmbeddings: activeChunkEmbeddings,
          queryEmbedding: queryVecs[idx],
        });
        const latencyMs = performance.now() - t0;

        const matchedIndex = hits.findIndex(
          (h) => h.chunk.docId === ec.expectedDocId
        );
        const hitAtK = matchedIndex >= 0;
        const matchedRank = hitAtK ? matchedIndex + 1 : null;
        const reciprocalRank = matchedRank ? 1 / matchedRank : 0;

        const combinedText = hits
          .map((h) => h.chunk.text.toLowerCase())
          .join(' ');
        const matchedTermCount = ec.expectedTerms.filter((term) =>
          combinedText.includes(term.toLowerCase())
        ).length;
        const termCoverage =
          ec.expectedTerms.length > 0
            ? matchedTermCount / ec.expectedTerms.length
            : 1;

        return {
          evalCase: ec,
          hitAtK,
          reciprocalRank,
          termCoverage,
          topDocTitle: hits[0]?.chunk.docTitle ?? 'None',
          topScore: hits[0]?.score ?? 0,
          latencyMs,
          matchedRank,
        };
      });

      const n = caseResults.length;
      const summary: EvalRunSummary = {
        recallAtK: caseResults.filter((r) => r.hitAtK).length / n,
        mrr: caseResults.reduce((acc, r) => acc + r.reciprocalRank, 0) / n,
        avgTermCoverage:
          caseResults.reduce((acc, r) => acc + r.termCoverage, 0) / n,
        avgLatencyMs:
          caseResults.reduce((acc, r) => acc + r.latencyMs, 0) / n,
        totalCases: n,
        retrievalMode,
        topK,
        chunkSize: chunking.chunkSize,
        chunkOverlap: chunking.chunkOverlap,
        strategy: chunking.strategy,
        results: caseResults,
        ranAt: new Date().toLocaleTimeString(),
      };

      setEvalHistory((prev) => [summary, ...prev].slice(0, 12));
    } finally {
      setIsRunningEval(false);
    }
  }, [
    evalCases,
    chunks,
    sparseIndex,
    activeChunkEmbeddings,
    embeddingModel,
    retrievalMode,
    topK,
    chunking,
    getWorker,
  ]);

  // Corpus mutation handlers
  const handleAddDocument = (doc: Omit<CorpusDocument, 'id' | 'createdAt'>) => {
    const newDoc: CorpusDocument = {
      ...doc,
      id: `doc-${Date.now().toString(36)}`,
      createdAt: new Date().toISOString().slice(0, 10),
    };
    setDocuments((prev) => [newDoc, ...prev]);
  };

  const handleUpdateDocument = (id: string, content: string, title: string) => {
    setDocuments((prev) =>
      prev.map((d) => (d.id === id ? { ...d, content, title } : d))
    );
  };

  const handleDeleteDocument = (id: string) => {
    setDocuments((prev) => prev.filter((d) => d.id !== id));
  };

  const handleResetSampleCorpus = () => {
    setDocuments(SAMPLE_DOCUMENTS);
  };

  const handleAddEvalCase = (item: Omit<EvalCase, 'id'>) => {
    setEvalCases((prev) => [
      ...prev,
      { ...item, id: `eval-${Date.now().toString(36)}` },
    ]);
  };

  const handleDeleteEvalCase = (id: string) => {
    setEvalCases((prev) => prev.filter((c) => c.id !== id));
  };

  return (
    <div className="min-h-screen flex bg-slate-50 text-slate-900">
      <Sidebar
        activeView={activeView}
        onSelectView={setActiveView}
        docCount={documents.length}
        chunkCount={chunks.length}
        embeddingModel={embeddingModel}
        onChangeEmbeddingModel={setEmbeddingModel}
        embedderState={embedderState}
        embedChunkProgress={embedChunkProgress}
        denseIndexReady={denseIndexReady}
        onLoadEmbedder={handleLoadAndEmbedCorpus}
        generatorMode={generatorMode}
        generatorState={generatorState}
        onLoadGenerator={handlePreloadGenerator}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />

      <div className="flex-1 min-w-0 flex flex-col">
        {/* Clean SaaS Workspace Top Bar */}
        <header className="h-14 sticky top-0 z-20 bg-white/95 backdrop-blur-xs border-b border-slate-200 px-6 flex items-center justify-between gap-6">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-1.5 -ml-1.5 text-slate-600 hover:text-slate-900 rounded-md"
              aria-label="Open navigation"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="flex items-center gap-2 text-sm min-w-0 truncate">
              <span className="text-slate-500 whitespace-nowrap">
                RagBench
              </span>
              <span className="text-slate-300" aria-hidden="true">/</span>
              <span className="font-semibold text-slate-900 truncate">
                {VIEW_LABELS[activeView]}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            {activeView !== 'export' ? (
              <button
                type="button"
                onClick={() => setActiveView('export')}
                className="px-3.5 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
              >
                Export Starter Code
              </button>
            ) : (
              <button
                type="button"
                onClick={() => setActiveView('query')}
                className="px-3.5 py-1.5 text-xs font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 transition-colors whitespace-nowrap shrink-0"
              >
                Back to Playground
              </button>
            )}
          </div>
        </header>

        {/* Main Content Viewport */}
        <main className="flex-1">
          {activeView === 'query' && (
            <QueryLabView
              query={query}
              onQueryChange={setQuery}
              onRunQuery={runRagPipeline}
              isRunning={isRunningQuery}
              retrievalMode={retrievalMode}
              onRetrievalModeChange={setRetrievalMode}
              topK={topK}
              onTopKChange={setTopK}
              generatorMode={generatorMode}
              onGeneratorModeChange={setGeneratorMode}
              promptTemplate={promptTemplate}
              onPromptTemplateChange={setPromptTemplate}
              denseIndexReady={denseIndexReady}
              onLoadEmbedder={handleLoadAndEmbedCorpus}
              embedderState={embedderState}
              generatorState={generatorState}
              lastRun={lastRun}
              runError={runError}
              chunkCount={chunks.length}
            />
          )}

          {activeView === 'corpus' && (
            <CorpusView
              documents={documents}
              onAddDocument={handleAddDocument}
              onUpdateDocument={handleUpdateDocument}
              onDeleteDocument={handleDeleteDocument}
              onResetSampleCorpus={handleResetSampleCorpus}
            />
          )}

          {activeView === 'chunks' && (
            <ChunkVectorView
              documents={documents}
              chunks={chunks}
              config={chunking}
              onConfigChange={setChunking}
              projectedPoints={projectedPoints}
              denseIndexReady={denseIndexReady}
              lastQuery={lastRun?.query ?? null}
            />
          )}

          {activeView === 'eval' && (
            <EvalView
              documents={documents}
              evalCases={evalCases}
              onAddEvalCase={handleAddEvalCase}
              onDeleteEvalCase={handleDeleteEvalCase}
              onRunBenchmark={handleRunBenchmark}
              isRunningEval={isRunningEval}
              latestSummary={evalHistory[0] ?? null}
              history={evalHistory}
              retrievalMode={retrievalMode}
              topK={topK}
              chunking={chunking}
              denseIndexReady={denseIndexReady}
            />
          )}

          {activeView === 'export' && (
            <CodeExportView
              documents={documents}
              chunking={chunking}
              retrievalMode={retrievalMode}
              topK={topK}
              embeddingModel={embeddingModel}
            />
          )}
        </main>
      </div>
    </div>
  );
}
