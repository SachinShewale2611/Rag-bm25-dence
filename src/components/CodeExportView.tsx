import { useMemo, useState } from 'react';
import { Check, Copy, Download } from 'lucide-react';
import {
  buildExportStacks,
  type CodeStackId,
} from '../lib/codeTemplates';
import type {
  ChunkingConfig,
  CorpusDocument,
  EmbeddingModelId,
  RetrievalMode,
} from '../types/rag';

interface CodeExportViewProps {
  documents: CorpusDocument[];
  chunking: ChunkingConfig;
  retrievalMode: RetrievalMode;
  topK: number;
  embeddingModel: EmbeddingModelId;
}

export function CodeExportView({
  documents,
  chunking,
  retrievalMode,
  topK,
  embeddingModel,
}: CodeExportViewProps) {
  const [activeStack, setActiveStack] = useState<CodeStackId>('langchain-faiss');
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const stacks = useMemo(
    () =>
      buildExportStacks({
        chunking,
        retrievalMode,
        topK,
        embeddingModel,
        docCount: documents.length,
      }),
    [chunking, retrievalMode, topK, embeddingModel, documents.length]
  );

  const selected =
    stacks.find((s) => s.id === activeStack) ?? stacks[0];

  const copyText = async (key: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      setTimeout(() => setCopiedKey(null), 1600);
    } catch {
      // Ignore clipboard failures
    }
  };

  const downloadFile = (filename: string, content: string, mime: string) => {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="max-w-6xl mx-auto px-6 py-6 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-slate-900 tracking-tight">
            Export Open-Source Practice Code
          </h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Starter code below stays synced with your exact chunking, retrieval, and model settings so you can continue building locally in Python or Node.js.
          </p>
        </div>

        <button
          type="button"
          onClick={() =>
            downloadFile(
              'ragbench_corpus.json',
              JSON.stringify(documents, null, 2),
              'application/json'
            )
          }
          className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
        >
          <Download className="w-3.5 h-3.5" />
          <span>Download Corpus JSON</span>
        </button>
      </div>

      {/* Stack Selector Tabs */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {stacks.map((stack) => {
          const active = stack.id === selected.id;
          return (
            <button
              key={stack.id}
              type="button"
              onClick={() => setActiveStack(stack.id)}
              className={`text-left p-4 rounded-xl border transition-colors ${
                active
                  ? 'bg-white border-blue-600 ring-1 ring-blue-600/20'
                  : 'bg-white border-slate-200 hover:border-slate-300'
              }`}
            >
              <div className="text-sm font-semibold text-slate-900">
                {stack.title}
              </div>
              <p className="mt-1 text-xs leading-5 text-slate-500">
                {stack.subtitle}
              </p>
              <div className="mt-2.5 text-[11px] font-mono text-slate-400">
                {stack.libraries.join(' · ')}
              </div>
            </button>
          );
        })}
      </div>

      {/* Install Command */}
      <section className="bg-white border border-slate-200 rounded-xl p-4 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-xs font-semibold text-slate-700">
            1. Install Open-Source Dependencies
          </h2>
          <button
            type="button"
            onClick={() => copyText('install', selected.installCmd)}
            className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium text-slate-600 hover:text-slate-900 rounded-md hover:bg-slate-100 transition-colors"
          >
            {copiedKey === 'install' ? (
              <>
                <Check className="w-3.5 h-3.5 text-emerald-600" />
                <span>Copied</span>
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5" />
                <span>Copy</span>
              </>
            )}
          </button>
        </div>
        <pre className="rounded-lg bg-slate-900 px-4 py-3 font-mono text-xs text-slate-100 overflow-x-auto">
          {selected.installCmd}
        </pre>
      </section>

      {/* Generated Practice Script */}
      <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3 border-b border-slate-200 bg-slate-50/70">
          <div className="flex items-center gap-2 text-xs">
            <span className="font-mono font-semibold text-slate-900">
              {selected.filename}
            </span>
            <span className="text-slate-300" aria-hidden="true">·</span>
            <span className="text-slate-500 font-mono tabular-nums">
              chunk={chunking.chunkSize} · overlap={chunking.chunkOverlap} · top_k={topK} · {retrievalMode}
            </span>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => copyText('code', selected.code)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 transition-colors"
            >
              {copiedKey === 'code' ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-600" />
                  <span>Copied Script</span>
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" />
                  <span>Copy Script</span>
                </>
              )}
            </button>
            <button
              type="button"
              onClick={() =>
                downloadFile(selected.filename, selected.code, 'text/plain')
              }
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 transition-colors"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Download {selected.filename}</span>
            </button>
          </div>
        </div>

        <pre className="p-5 bg-slate-950 text-slate-100 font-mono text-xs leading-6 overflow-x-auto">
          {selected.code}
        </pre>
      </section>
    </div>
  );
}
