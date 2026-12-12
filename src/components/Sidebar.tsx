import {
  BookOpen,
  Code2,
  Cpu,
  Download,
  FlaskConical,
  Layers,
  Search,
  X,
} from 'lucide-react';
import type {
  EmbeddingModelId,
  GeneratorMode,
  ModelProgressState,
  WorkbenchView,
} from '../types/rag';

interface SidebarProps {
  activeView: WorkbenchView;
  onSelectView: (view: WorkbenchView) => void;
  docCount: number;
  chunkCount: number;
  embeddingModel: EmbeddingModelId;
  onChangeEmbeddingModel: (id: EmbeddingModelId) => void;
  embedderState: ModelProgressState;
  embedChunkProgress: { completed: number; total: number } | null;
  denseIndexReady: boolean;
  onLoadEmbedder: () => void;
  generatorMode: GeneratorMode;
  generatorState: ModelProgressState;
  onLoadGenerator: (id: Exclude<GeneratorMode, 'extractive-local'>) => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

const NAV_ITEMS: {
  id: WorkbenchView;
  label: string;
  icon: typeof Search;
}[] = [
  { id: 'query', label: 'Query & Inspect', icon: Search },
  { id: 'corpus', label: 'Knowledge Corpus', icon: BookOpen },
  { id: 'chunks', label: 'Chunking & Vectors', icon: Layers },
  { id: 'eval', label: 'Retrieval Eval', icon: FlaskConical },
  { id: 'export', label: 'Export Code', icon: Code2 },
];

export function Sidebar({
  activeView,
  onSelectView,
  docCount,
  chunkCount,
  embeddingModel,
  onChangeEmbeddingModel,
  embedderState,
  embedChunkProgress,
  denseIndexReady,
  onLoadEmbedder,
  generatorMode,
  generatorState,
  onLoadGenerator,
  mobileOpen,
  onCloseMobile,
}: SidebarProps) {
  const sidebarBody = (
    <div className="flex h-full flex-col bg-slate-50 border-r border-slate-200">
      {/* Brand header */}
      <div className="flex items-center justify-between h-14 px-5 border-b border-slate-200 shrink-0">
        <button
          type="button"
          onClick={() => {
            onSelectView('query');
            onCloseMobile();
          }}
          className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 rounded"
          style={{ fontFamily: 'var(--font-display)' }}
        >
          RagBench
        </button>
        <button
          type="button"
          onClick={onCloseMobile}
          className="lg:hidden p-1.5 text-slate-500 hover:text-slate-900 rounded-md"
          aria-label="Close navigation"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* Corpus quick summary - unboxed metadata */}
      <div className="px-5 py-3 border-b border-slate-200 text-xs text-slate-500 font-mono tabular-nums">
        <span>{docCount} docs</span>
        <span className="mx-1.5 text-slate-300" aria-hidden="true">·</span>
        <span>{chunkCount} chunks</span>
        <span className="mx-1.5 text-slate-300" aria-hidden="true">·</span>
        <span>{denseIndexReady ? '384d ONNX' : 'BM25 + TF-IDF'}</span>
      </div>

      {/* Navigation */}
      <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto" aria-label="Workbench navigation">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activeView === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => {
                onSelectView(item.id);
                onCloseMobile();
              }}
              className={`w-full flex items-center gap-2.5 px-3 py-2 text-sm font-medium rounded-lg transition-colors whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 ${
                active
                  ? 'bg-white text-slate-900 border border-slate-200 shadow-2xs'
                  : 'text-slate-600 hover:text-slate-900 hover:bg-slate-100/80 border border-transparent'
              }`}
            >
              <Icon
                className={`w-4 h-4 shrink-0 ${
                  active ? 'text-blue-600' : 'text-slate-400'
                }`}
              />
              <span className="truncate">{item.label}</span>
            </button>
          );
        })}
      </nav>

      {/* Real Open-Source Browser Runtime Controls */}
      <div className="p-4 border-t border-slate-200 bg-white space-y-3.5 shrink-0">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-800">
            <Cpu className="w-3.5 h-3.5 text-slate-500" />
            <span>Open-Source Runtime</span>
          </div>
          <span className="text-[11px] font-mono text-slate-500">
            Transformers.js
          </span>
        </div>

        {/* Embedder Model Selector & Loader */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <label htmlFor="sidebar-embed-select" className="text-slate-600 font-medium">
              Embedding Encoder
            </label>
            <span
              className={`font-mono text-[11px] ${
                denseIndexReady
                  ? 'text-emerald-700'
                  : embedderState.status === 'error'
                    ? 'text-red-600'
                    : 'text-slate-500'
              }`}
            >
              {denseIndexReady
                ? 'Indexed'
                : embedderState.status === 'loading'
                  ? `${embedderState.progress}%`
                  : embedderState.status === 'error'
                    ? 'Error'
                    : 'Not loaded'}
            </span>
          </div>
          <select
            id="sidebar-embed-select"
            value={embeddingModel}
            onChange={(e) =>
              onChangeEmbeddingModel(e.target.value as EmbeddingModelId)
            }
            disabled={embedderState.status === 'loading'}
            className="w-full rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-mono text-slate-800 focus:border-blue-600 focus:bg-white focus:outline-none"
          >
            <option value="Xenova/all-MiniLM-L6-v2">all-MiniLM-L6-v2 (23MB)</option>
            <option value="Xenova/bge-small-en-v1.5">bge-small-en-v1.5 (33MB)</option>
          </select>

          {embedderState.status === 'loading' && (
            <div className="space-y-1 pt-0.5">
              <div className="h-1.5 w-full rounded-full bg-slate-100 overflow-hidden">
                <div
                  className="h-full bg-blue-600 transition-all duration-150"
                  style={{
                    width: `${
                      embedChunkProgress
                        ? Math.round(
                            (embedChunkProgress.completed /
                              Math.max(1, embedChunkProgress.total)) *
                              100
                          )
                        : Math.max(8, embedderState.progress)
                    }%`,
                  }}
                />
              </div>
              <p className="text-[11px] text-slate-500 truncate font-mono">
                {embedChunkProgress
                  ? `Embedding chunks ${embedChunkProgress.completed}/${embedChunkProgress.total}`
                  : embedderState.detail}
              </p>
            </div>
          )}

          {embedderState.status === 'error' && embedderState.error && (
            <p className="text-[11px] text-red-600 leading-snug">
              {embedderState.error}
            </p>
          )}

          <button
            type="button"
            onClick={onLoadEmbedder}
            disabled={embedderState.status === 'loading'}
            className="w-full flex items-center justify-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border border-slate-300 bg-white text-slate-800 hover:bg-slate-50 disabled:opacity-50 transition-colors whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5 text-slate-500" />
            <span>
              {denseIndexReady
                ? 'Re-embed Corpus (ONNX)'
                : embedderState.status === 'loading'
                  ? 'Downloading ONNX...'
                  : 'Load Neural Embedder'}
            </span>
          </button>
        </div>

        {/* Generator status */}
        {generatorMode !== 'extractive-local' && (
          <div className="pt-2 border-t border-slate-100 space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="text-slate-600 font-medium">Reader Model</span>
              <span
                className={`font-mono text-[11px] ${
                  generatorState.status === 'ready' &&
                  generatorState.modelId === generatorMode
                    ? 'text-emerald-700'
                    : generatorState.status === 'error'
                      ? 'text-red-600'
                      : 'text-slate-500'
                }`}
              >
                {generatorState.status === 'ready' &&
                generatorState.modelId === generatorMode
                  ? 'Ready'
                  : generatorState.status === 'loading'
                    ? `${generatorState.progress}%`
                    : generatorState.status === 'error'
                      ? 'Error'
                      : 'On-demand'}
              </span>
            </div>
            {generatorState.status === 'loading' && (
              <div className="space-y-1">
                <div className="h-1.5 w-full rounded-full bg-slate-100 overflow-hidden">
                  <div
                    className="h-full bg-blue-600 transition-all duration-150"
                    style={{ width: `${Math.max(8, generatorState.progress)}%` }}
                  />
                </div>
                <p className="text-[11px] text-slate-500 truncate font-mono">
                  {generatorState.detail}
                </p>
              </div>
            )}
            {generatorState.status !== 'ready' ||
            generatorState.modelId !== generatorMode ? (
              <button
                type="button"
                onClick={() => onLoadGenerator(generatorMode)}
                disabled={generatorState.status === 'loading'}
                className="w-full px-3 py-1.5 text-xs font-medium rounded-md border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 disabled:opacity-50 transition-colors whitespace-nowrap"
              >
                {generatorState.status === 'loading'
                  ? 'Loading Reader...'
                  : 'Preload Reader Weights'}
              </button>
            ) : null}
          </div>
        )}
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop persistent sidebar */}
      <aside className="hidden lg:block w-64 shrink-0 h-screen sticky top-0">
        {sidebarBody}
      </aside>

      {/* Mobile drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-40 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-900/40"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <aside className="relative z-10 w-72 max-w-[85vw] h-full">
            {sidebarBody}
          </aside>
        </div>
      )}
    </>
  );
}
