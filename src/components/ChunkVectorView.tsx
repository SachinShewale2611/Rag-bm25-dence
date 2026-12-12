import { useMemo, useState } from 'react';
import type {
  ChunkingConfig,
  ChunkingStrategy,
  CorpusDocument,
  DocumentChunk,
  ProjectedPoint,
} from '../types/rag';

interface ChunkVectorViewProps {
  documents: CorpusDocument[];
  chunks: DocumentChunk[];
  config: ChunkingConfig;
  onConfigChange: (next: ChunkingConfig) => void;
  projectedPoints: ProjectedPoint[];
  denseIndexReady: boolean;
  lastQuery: string | null;
}

const DOC_PALETTE = [
  '#2563eb', // Cobalt
  '#0d9488', // Teal
  '#d97706', // Amber
  '#7c3aed', // Violet
  '#e11d48', // Rose
  '#0284c7', // Sky
];

export function ChunkVectorView({
  documents,
  chunks,
  config,
  onConfigChange,
  projectedPoints,
  denseIndexReady,
  lastQuery,
}: ChunkVectorViewProps) {
  const [filterDocId, setFilterDocId] = useState<string>('all');
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null);

  const docColorMap = useMemo(() => {
    const map = new Map<string, string>();
    documents.forEach((doc, idx) => {
      map.set(doc.id, DOC_PALETTE[idx % DOC_PALETTE.length]);
    });
    return map;
  }, [documents]);

  const filteredChunks = useMemo(() => {
    if (filterDocId === 'all') return chunks;
    return chunks.filter((c) => c.docId === filterDocId);
  }, [chunks, filterDocId]);

  const avgTokens = useMemo(() => {
    if (chunks.length === 0) return 0;
    const sum = chunks.reduce((acc, c) => acc + c.tokenEstimate, 0);
    return Math.round(sum / chunks.length);
  }, [chunks]);

  const avgChars = useMemo(() => {
    if (chunks.length === 0) return 0;
    const sum = chunks.reduce((acc, c) => acc + c.text.length, 0);
    return Math.round(sum / chunks.length);
  }, [chunks]);

  const selectedChunk =
    chunks.find((c) => c.id === selectedChunkId) ?? filteredChunks[0] ?? null;

  const queryPoint = projectedPoints.find((p) => p.isQuery);

  return (
    <div className="max-w-6xl mx-auto px-6 py-6 space-y-6">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h1 className="text-xl font-semibold text-slate-900 tracking-tight">
            Chunking & Vector Space Lab
          </h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Tune splitting strategies, inspect character overlap boundaries, and explore how chunks cluster in 2D PCA vector space.
          </p>
        </div>
        <div className="text-xs text-slate-500 font-mono tabular-nums">
          <span>{chunks.length} chunks</span>
          <span className="mx-1.5 text-slate-300" aria-hidden="true">·</span>
          <span>Avg {avgChars} chars</span>
          <span className="mx-1.5 text-slate-300" aria-hidden="true">·</span>
          <span>~{avgTokens} tokens</span>
        </div>
      </div>

      {/* Chunking Controls */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
        <div className="lg:col-span-5 space-y-2">
          <span className="text-xs font-medium text-slate-600 block">
            Splitting Strategy
          </span>
          <div className="inline-flex flex-wrap items-center p-0.5 bg-slate-100 rounded-lg border border-slate-200/70">
            {(
              [
                { id: 'recursive', label: 'Recursive' },
                { id: 'markdown', label: 'Markdown Headers' },
                { id: 'fixed', label: 'Fixed Window' },
              ] as { id: ChunkingStrategy; label: string }[]
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() =>
                  onConfigChange({ ...config, strategy: opt.id })
                }
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  config.strategy === opt.id
                    ? 'bg-white text-slate-900 shadow-2xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
          <p className="text-xs text-slate-500">
            {config.strategy === 'recursive'
              ? 'Splits on paragraphs, line breaks, and sentences before falling back to word boundaries (mirrors LangChain).'
              : config.strategy === 'markdown'
                ? 'Preserves #, ##, and ### section headings as chunk metadata before sub-splitting oversized sections.'
                : 'Slices documents into uniform character windows with strict stride overlap.'}
          </p>
        </div>

        <div className="lg:col-span-4 space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <label htmlFor="chunk-size-range" className="font-medium text-slate-700">
              Chunk Size
            </label>
            <span className="font-mono tabular-nums text-slate-900 font-semibold">
              {config.chunkSize} chars
            </span>
          </div>
          <input
            id="chunk-size-range"
            type="range"
            min={160}
            max={1000}
            step={20}
            value={config.chunkSize}
            onChange={(e) => {
              const nextSize = Number(e.target.value);
              onConfigChange({
                ...config,
                chunkSize: nextSize,
                chunkOverlap: Math.min(config.chunkOverlap, Math.floor(nextSize * 0.45)),
              });
            }}
            className="w-full accent-blue-600 cursor-pointer"
          />
          <div className="flex justify-between text-[11px] font-mono text-slate-400">
            <span>160</span>
            <span>500</span>
            <span>1000</span>
          </div>
        </div>

        <div className="lg:col-span-3 space-y-1.5">
          <div className="flex items-center justify-between text-xs">
            <label htmlFor="chunk-overlap-range" className="font-medium text-slate-700">
              Chunk Overlap
            </label>
            <span className="font-mono tabular-nums text-slate-900 font-semibold">
              {config.chunkOverlap} chars
            </span>
          </div>
          <input
            id="chunk-overlap-range"
            type="range"
            min={0}
            max={Math.min(240, Math.floor(config.chunkSize * 0.45))}
            step={10}
            value={config.chunkOverlap}
            onChange={(e) =>
              onConfigChange({
                ...config,
                chunkOverlap: Number(e.target.value),
              })
            }
            className="w-full accent-blue-600 cursor-pointer"
          />
          <div className="flex justify-between text-[11px] font-mono text-slate-400">
            <span>0</span>
            <span>{Math.min(240, Math.floor(config.chunkSize * 0.45))}</span>
          </div>
        </div>
      </section>

      {/* Interactive 2D PCA Vector Space Explorer */}
      <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3.5 border-b border-slate-200">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              2D Vector Space Projection (PCA)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              {denseIndexReady
                ? 'Live PCA projection of 384-dimensional ONNX embeddings. Dashed lines link your query to Top-K retrieved chunks.'
                : 'Live PCA projection of 256-dimensional TF-IDF vectors. Load the ONNX embedder in the sidebar for neural semantic clustering.'}
            </p>
          </div>
          {lastQuery && (
            <div className="text-xs text-slate-500 max-w-xs truncate">
              Active query: <span className="text-slate-800 font-medium">{lastQuery}</span>
            </div>
          )}
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-slate-200">
          {/* SVG Plot */}
          <div className="lg:col-span-8 p-4 bg-slate-50/40">
            {projectedPoints.length === 0 ? (
              <div className="h-72 flex items-center justify-center text-sm text-slate-500">
                Add documents to visualize chunk vectors.
              </div>
            ) : (
              <div className="space-y-3">
                <svg
                  viewBox="0 0 640 340"
                  className="w-full h-72 rounded-lg bg-white border border-slate-200"
                  role="img"
                  aria-label="2D PCA scatter plot of chunk embeddings"
                >
                  {/* Subtle coordinate grid */}
                  {[0.25, 0.5, 0.75].map((f) => (
                    <g key={f}>
                      <line
                        x1={f * 640}
                        y1={12}
                        x2={f * 640}
                        y2={328}
                        stroke="#f1f5f9"
                        strokeWidth={1}
                      />
                      <line
                        x1={12}
                        y1={f * 340}
                        x2={628}
                        y2={f * 340}
                        stroke="#f1f5f9"
                        strokeWidth={1}
                      />
                    </g>
                  ))}

                  {/* Retrieval edges from query to retrieved top-K points */}
                  {queryPoint &&
                    projectedPoints
                      .filter((pt) => pt.isRetrieved)
                      .map((pt) => (
                        <line
                          key={`edge-${pt.id}`}
                          x1={queryPoint.x * 640}
                          y1={queryPoint.y * 340}
                          x2={pt.x * 640}
                          y2={pt.y * 340}
                          stroke="#2563eb"
                          strokeOpacity={0.45}
                          strokeWidth={1.5}
                          strokeDasharray="4 3"
                        />
                      ))}

                  {/* Chunk points */}
                  {projectedPoints
                    .filter((pt) => !pt.isQuery)
                    .map((pt) => {
                      const cx = pt.x * 640;
                      const cy = pt.y * 340;
                      const color = docColorMap.get(pt.docId) ?? '#475569';
                      const isSelected = selectedChunk?.id === pt.id;
                      const dimmed =
                        filterDocId !== 'all' && pt.docId !== filterDocId;

                      return (
                        <g
                          key={pt.id}
                          onClick={() => setSelectedChunkId(pt.id)}
                          className="cursor-pointer"
                          opacity={dimmed ? 0.2 : 1}
                        >
                          {pt.isRetrieved && (
                            <circle
                              cx={cx}
                              cy={cy}
                              r={11}
                              fill="none"
                              stroke="#2563eb"
                              strokeWidth={1.5}
                              strokeOpacity={0.7}
                            />
                          )}
                          <circle
                            cx={cx}
                            cy={cy}
                            r={isSelected ? 7 : 5.5}
                            fill={color}
                            stroke="#ffffff"
                            strokeWidth={1.5}
                          />
                          {(isSelected || pt.isRetrieved) && (
                            <text
                              x={cx + 9}
                              y={cy + 3}
                              fontSize={10}
                              fontFamily="JetBrains Mono, monospace"
                              fill="#0f172a"
                            >
                              {pt.label}
                            </text>
                          )}
                        </g>
                      );
                    })}

                  {/* Active Query marker (diamond) */}
                  {queryPoint && (
                    <g
                      transform={`translate(${queryPoint.x * 640}, ${
                        queryPoint.y * 340
                      })`}
                    >
                      <polygon
                        points="0,-9 9,0 0,9 -9,0"
                        fill="#0f172a"
                        stroke="#ffffff"
                        strokeWidth={2}
                      />
                      <text
                        x={12}
                        y={4}
                        fontSize={11}
                        fontWeight={600}
                        fontFamily="JetBrains Mono, monospace"
                        fill="#0f172a"
                      >
                        Query
                      </text>
                    </g>
                  )}

                  {/* Axis captions */}
                  <text
                    x={624}
                    y={332}
                    textAnchor="end"
                    fontSize={10}
                    fontFamily="JetBrains Mono, monospace"
                    fill="#94a3b8"
                  >
                    PC1
                  </text>
                  <text
                    x={16}
                    y={22}
                    fontSize={10}
                    fontFamily="JetBrains Mono, monospace"
                    fill="#94a3b8"
                  >
                    PC2
                  </text>
                </svg>

                {/* Document Legend */}
                <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-xs text-slate-600 px-1">
                  {documents.map((doc) => (
                    <button
                      key={doc.id}
                      type="button"
                      onClick={() =>
                        setFilterDocId(filterDocId === doc.id ? 'all' : doc.id)
                      }
                      className={`inline-flex items-center gap-1.5 hover:text-slate-900 transition-opacity ${
                        filterDocId !== 'all' && filterDocId !== doc.id
                          ? 'opacity-40'
                          : 'opacity-100'
                      }`}
                    >
                      <span
                        className="w-2.5 h-2.5 rounded-full shrink-0"
                        style={{ backgroundColor: docColorMap.get(doc.id) }}
                        aria-hidden="true"
                      />
                      <span className="truncate max-w-[180px]">{doc.title}</span>
                    </button>
                  ))}
                  {queryPoint && (
                    <span className="inline-flex items-center gap-1.5 font-medium text-slate-900">
                      <span
                        className="w-2.5 h-2.5 bg-slate-900 rotate-45 inline-block shrink-0"
                        aria-hidden="true"
                      />
                      <span>Query Vector</span>
                    </span>
                  )}
                </div>
              </div>
            )}
          </div>

          {/* Selected Chunk Detail Panel */}
          <div className="lg:col-span-4 p-5 flex flex-col justify-between space-y-4">
            {selectedChunk ? (
              <>
                <div className="space-y-2.5">
                  <div className="flex items-baseline justify-between gap-2">
                    <span className="font-mono text-xs font-semibold text-blue-700">
                      C{selectedChunk.globalIndex + 1} · {selectedChunk.id}
                    </span>
                    <span className="font-mono text-xs text-slate-500 tabular-nums">
                      ~{selectedChunk.tokenEstimate} tokens
                    </span>
                  </div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    {selectedChunk.docTitle}
                  </h3>
                  {selectedChunk.heading && (
                    <p className="text-xs text-slate-500">
                      Section: {selectedChunk.heading}
                    </p>
                  )}

                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5 text-xs leading-6 text-slate-700 max-h-56 overflow-y-auto whitespace-pre-line">
                    {selectedChunk.overlapChars > 0 ? (
                      <>
                        <mark
                          className="bg-amber-100 text-amber-950 rounded-xs px-0.5"
                          title="Overlapping context carried from previous chunk"
                        >
                          {selectedChunk.text.slice(0, selectedChunk.overlapChars)}
                        </mark>
                        {selectedChunk.text.slice(selectedChunk.overlapChars)}
                      </>
                    ) : (
                      selectedChunk.text
                    )}
                  </div>
                </div>

                <div className="text-xs text-slate-500 font-mono tabular-nums pt-2 border-t border-slate-100 space-y-1">
                  <div>
                    Offsets {selectedChunk.startOffset}–{selectedChunk.endOffset} ·{' '}
                    {selectedChunk.text.length} chars
                  </div>
                  {selectedChunk.overlapChars > 0 && (
                    <div className="text-amber-700 font-sans">
                      Amber highlight shows {selectedChunk.overlapChars} overlap chars carried from the previous chunk.
                    </div>
                  )}
                </div>
              </>
            ) : (
              <p className="text-xs text-slate-500">
                Click any point in the scatter plot or any chunk below to inspect its exact text and overlap window.
              </p>
            )}
          </div>
        </div>
      </section>

      {/* Full Chunk Inspector Table / List */}
      <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3.5 border-b border-slate-200">
          <h2 className="text-sm font-semibold text-slate-900">
            Indexed Chunks ({filteredChunks.length})
          </h2>
          <select
            value={filterDocId}
            onChange={(e) => setFilterDocId(e.target.value)}
            aria-label="Filter chunks by document"
            className="rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-700 focus:border-blue-600 focus:outline-none"
          >
            <option value="all">All documents ({chunks.length} chunks)</option>
            {documents.map((doc) => (
              <option key={doc.id} value={doc.id}>
                {doc.title}
              </option>
            ))}
          </select>
        </div>

        <div className="divide-y divide-slate-200 max-h-[460px] overflow-y-auto">
          {filteredChunks.map((chunk) => {
            const active = selectedChunk?.id === chunk.id;
            return (
              <button
                key={chunk.id}
                type="button"
                onClick={() => setSelectedChunkId(chunk.id)}
                className={`w-full text-left px-5 py-3.5 transition-colors ${
                  active ? 'bg-blue-50/50' : 'hover:bg-slate-50/80'
                }`}
              >
                <div className="flex flex-wrap items-baseline justify-between gap-2 mb-1">
                  <div className="flex items-baseline gap-2 text-xs">
                    <span className="font-mono font-semibold text-blue-700 tabular-nums">
                      C{chunk.globalIndex + 1}
                    </span>
                    <span className="font-semibold text-slate-800">
                      {chunk.docTitle}
                    </span>
                    {chunk.heading && chunk.heading !== chunk.docTitle && (
                      <>
                        <span className="text-slate-300" aria-hidden="true">/</span>
                        <span className="text-slate-500">{chunk.heading}</span>
                      </>
                    )}
                  </div>
                  <div className="text-xs font-mono tabular-nums text-slate-400">
                    <span>{chunk.text.length} chars</span>
                    <span className="mx-1.5" aria-hidden="true">·</span>
                    <span>~{chunk.tokenEstimate} tok</span>
                    {chunk.overlapChars > 0 && (
                      <>
                        <span className="mx-1.5" aria-hidden="true">·</span>
                        <span className="text-amber-700">
                          +{chunk.overlapChars} overlap
                        </span>
                      </>
                    )}
                  </div>
                </div>
                <p className="text-xs leading-5 text-slate-600 line-clamp-2">
                  {chunk.overlapChars > 0 ? (
                    <>
                      <span className="bg-amber-100/90 text-amber-950 px-0.5 rounded-xs">
                        {chunk.text.slice(0, chunk.overlapChars)}
                      </span>
                      {chunk.text.slice(selectedChunk?.id === chunk.id ? chunk.overlapChars : chunk.overlapChars)}
                    </>
                  ) : (
                    chunk.text
                  )}
                </p>
              </button>
            );
          })}
        </div>
      </section>
    </div>
  );
}
