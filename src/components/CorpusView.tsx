import { useRef, useState, type ChangeEvent, type FormEvent } from 'react';
import {
  FileText,
  Plus,
  RotateCcw,
  Trash2,
  Upload,
} from 'lucide-react';
import type { CorpusDocument } from '../types/rag';
import { estimateTokens } from '../lib/chunking';

interface CorpusViewProps {
  documents: CorpusDocument[];
  onAddDocument: (doc: Omit<CorpusDocument, 'id' | 'createdAt'>) => void;
  onUpdateDocument: (id: string, content: string, title: string) => void;
  onDeleteDocument: (id: string) => void;
  onResetSampleCorpus: () => void;
}

export function CorpusView({
  documents,
  onAddDocument,
  onUpdateDocument,
  onDeleteDocument,
  onResetSampleCorpus,
}: CorpusViewProps) {
  const [selectedId, setSelectedId] = useState<string | null>(
    documents[0]?.id ?? null
  );
  const [isCreating, setIsCreating] = useState(false);
  const [draftTitle, setDraftTitle] = useState('');
  const [draftCategory, setDraftCategory] = useState('Custom Notes');
  const [draftContent, setDraftContent] = useState('');
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const selectedDoc =
    documents.find((d) => d.id === selectedId) ?? documents[0] ?? null;

  const handleFileUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;

    let added = 0;
    for (const file of Array.from(files)) {
      const raw = await file.text();
      const cleaned = raw.trim();
      if (!cleaned) continue;

      const baseTitle = file.name.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ');
      onAddDocument({
        title: baseTitle || file.name,
        source: file.name,
        category: 'Uploaded File',
        content: cleaned,
      });
      added += 1;
    }

    if (added > 0) {
      setUploadNotice(
        `Added ${added} file${added === 1 ? '' : 's'} and re-indexed chunks automatically.`
      );
      setTimeout(() => setUploadNotice(null), 4000);
    }
    e.target.value = '';
  };

  const handleCreateSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!draftTitle.trim() || !draftContent.trim()) return;

    onAddDocument({
      title: draftTitle.trim(),
      source: `${draftTitle
        .trim()
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '_')}.md`,
      category: draftCategory.trim() || 'Custom Notes',
      content: draftContent.trim(),
    });
    setDraftTitle('');
    setDraftContent('');
    setIsCreating(false);
  };

  return (
    <div className="max-w-6xl mx-auto px-6 py-6 space-y-6">
      {/* Header Row */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold text-slate-900 tracking-tight">
            Knowledge Corpus
          </h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Upload local Markdown, text, CSV, or JSON files, or edit documents directly to test how indexing responds.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <input
            ref={fileInputRef}
            type="file"
            accept=".txt,.md,.markdown,.json,.csv"
            multiple
            onChange={handleFileUpload}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
          >
            <Upload className="w-3.5 h-3.5" />
            <span>Upload Files</span>
          </button>
          <button
            type="button"
            onClick={() => setIsCreating((v) => !v)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 transition-colors whitespace-nowrap shrink-0"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>{isCreating ? 'Close Form' : 'Add Document'}</span>
          </button>
          <button
            type="button"
            onClick={onResetSampleCorpus}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-600 hover:text-slate-900 rounded-lg hover:bg-slate-200/60 transition-colors whitespace-nowrap shrink-0"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span>Reset Samples</span>
          </button>
        </div>
      </div>

      {uploadNotice && (
        <div className="rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs font-medium text-emerald-800">
          {uploadNotice}
        </div>
      )}

      {/* New Document Form */}
      {isCreating && (
        <form
          onSubmit={handleCreateSubmit}
          className="bg-white border border-slate-200 rounded-xl p-5 space-y-4"
        >
          <h2 className="text-sm font-semibold text-slate-900">
            Add Custom Practice Document
          </h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <label className="space-y-1 text-xs font-medium text-slate-700">
              <span>Document Title</span>
              <input
                type="text"
                required
                value={draftTitle}
                onChange={(e) => setDraftTitle(e.target.value)}
                placeholder="e.g. FastAPI Deployment Runbook"
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
              />
            </label>
            <label className="space-y-1 text-xs font-medium text-slate-700">
              <span>Category</span>
              <input
                type="text"
                value={draftCategory}
                onChange={(e) => setDraftCategory(e.target.value)}
                placeholder="e.g. Engineering Docs"
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
              />
            </label>
          </div>
          <label className="block space-y-1 text-xs font-medium text-slate-700">
            <span>Content (Markdown supported)</span>
            <textarea
              required
              rows={7}
              value={draftContent}
              onChange={(e) => setDraftContent(e.target.value)}
              placeholder="# Section Heading&#10;&#10;Paste technical documentation, study notes, or FAQs here..."
              className="w-full rounded-lg border border-slate-300 p-3 font-mono text-xs leading-relaxed text-slate-800 focus:border-blue-600 focus:outline-none"
            />
          </label>
          <div className="flex items-center justify-end gap-2.5">
            <button
              type="button"
              onClick={() => setIsCreating(false)}
              className="px-4 py-2 text-xs font-medium text-slate-600 hover:text-slate-900 rounded-lg"
            >
              Cancel
            </button>
            <button
              type="submit"
              className="px-4 py-2 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 rounded-lg transition-colors"
            >
              Save & Index Document
            </button>
          </div>
        </form>
      )}

      {/* Split Document List & Editor */}
      {documents.length === 0 ? (
        <div className="bg-white border border-slate-200 rounded-xl p-10 text-center space-y-3">
          <p className="text-sm font-medium text-slate-900">
            Your knowledge corpus is empty.
          </p>
          <p className="text-xs text-slate-500">
            Upload a local text or Markdown file, write a custom document, or restore the built-in practice documents.
          </p>
          <button
            type="button"
            onClick={onResetSampleCorpus}
            className="px-4 py-2 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 rounded-lg"
          >
            Load Sample Corpus
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Document List */}
          <div className="lg:col-span-4 bg-white border border-slate-200 rounded-xl divide-y divide-slate-200 overflow-hidden">
            {documents.map((doc) => {
              const active = selectedDoc?.id === doc.id;
              return (
                <button
                  key={doc.id}
                  type="button"
                  onClick={() => setSelectedId(doc.id)}
                  className={`w-full text-left p-4 transition-colors ${
                    active ? 'bg-blue-50/60' : 'hover:bg-slate-50'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <span
                      className={`text-sm font-semibold leading-snug ${
                        active ? 'text-blue-900' : 'text-slate-900'
                      }`}
                    >
                      {doc.title}
                    </span>
                    <FileText
                      className={`w-4 h-4 shrink-0 mt-0.5 ${
                        active ? 'text-blue-600' : 'text-slate-400'
                      }`}
                    />
                  </div>
                  <div className="mt-1.5 text-xs text-slate-500 font-mono tabular-nums">
                    <span>{doc.category}</span>
                    <span className="mx-1.5 text-slate-300" aria-hidden="true">·</span>
                    <span>{doc.content.length} chars</span>
                    <span className="mx-1.5 text-slate-300" aria-hidden="true">·</span>
                    <span>~{estimateTokens(doc.content)} tok</span>
                  </div>
                </button>
              );
            })}
          </div>

          {/* Document Reader / Live Editor */}
          {selectedDoc && (
            <div className="lg:col-span-8 bg-white border border-slate-200 rounded-xl p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-slate-100">
                <div className="flex-1 min-w-[200px]">
                  <input
                    type="text"
                    value={selectedDoc.title}
                    onChange={(e) =>
                      onUpdateDocument(
                        selectedDoc.id,
                        selectedDoc.content,
                        e.target.value
                      )
                    }
                    aria-label="Document title"
                    className="w-full text-base font-semibold text-slate-900 bg-transparent border-b border-transparent hover:border-slate-200 focus:border-blue-600 focus:outline-none pb-0.5"
                  />
                  <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
                    <span>{selectedDoc.source}</span>
                    <span className="mx-1.5 text-slate-300" aria-hidden="true">·</span>
                    <span>{selectedDoc.category}</span>
                    <span className="mx-1.5 text-slate-300" aria-hidden="true">·</span>
                    <span>Added {selectedDoc.createdAt}</span>
                  </div>
                </div>

                <button
                  type="button"
                  onClick={() => {
                    onDeleteDocument(selectedDoc.id);
                    setSelectedId(null);
                  }}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-red-700 hover:bg-red-50 border border-red-200 rounded-lg transition-colors whitespace-nowrap shrink-0"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  <span>Delete</span>
                </button>
              </div>

              <textarea
                value={selectedDoc.content}
                onChange={(e) =>
                  onUpdateDocument(
                    selectedDoc.id,
                    e.target.value,
                    selectedDoc.title
                  )
                }
                rows={18}
                aria-label="Document content"
                className="w-full rounded-lg border border-slate-200 bg-slate-50/70 p-4 font-mono text-xs leading-6 text-slate-800 focus:border-blue-600 focus:bg-white focus:outline-none"
              />

              <p className="text-xs text-slate-500">
                Edits re-chunk the sparse BM25 index immediately. If you have loaded the ONNX neural embedder, re-embed the corpus from the sidebar to refresh dense vectors.
              </p>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
