export type WorkbenchView =
  | 'query'
  | 'corpus'
  | 'chunks'
  | 'eval'
  | 'export';

export type ChunkingStrategy = 'recursive' | 'fixed' | 'markdown';

export type RetrievalMode = 'bm25' | 'dense' | 'hybrid';

export type EmbeddingModelId =
  | 'Xenova/all-MiniLM-L6-v2'
  | 'Xenova/bge-small-en-v1.5';

export type GeneratorMode =
  | 'extractive-local'
  | 'Xenova/flan-t5-small'
  | 'Xenova/distilbert-base-cased-distilled-squad';

export interface CorpusDocument {
  id: string;
  title: string;
  source: string;
  category: string;
  content: string;
  createdAt: string;
  isSample?: boolean;
}

export interface ChunkingConfig {
  strategy: ChunkingStrategy;
  chunkSize: number;
  chunkOverlap: number;
}

export interface DocumentChunk {
  id: string;
  docId: string;
  docTitle: string;
  docCategory: string;
  indexInDoc: number;
  globalIndex: number;
  heading?: string;
  text: string;
  startOffset: number;
  endOffset: number;
  overlapChars: number;
  tokenEstimate: number;
}

export interface RetrievalResult {
  chunk: DocumentChunk;
  rank: number;
  score: number;
  bm25Score: number;
  denseScore: number;
  rrfScore: number;
  matchedTerms: string[];
}

export interface RagRunOutput {
  query: string;
  retrievalMode: RetrievalMode;
  generatorMode: GeneratorMode;
  topK: number;
  results: RetrievalResult[];
  assembledPrompt: string;
  answer: string;
  citedChunkIds: string[];
  retrievalMs: number;
  generationMs: number;
  queryEmbeddingPreview?: number[];
  confidence?: number;
  timestamp: string;
}

export interface ModelProgressState {
  status: 'idle' | 'loading' | 'ready' | 'error';
  modelId: string;
  progress: number;
  detail: string;
  error?: string;
}

export interface EvalCase {
  id: string;
  question: string;
  expectedDocId: string;
  expectedTerms: string[];
}

export interface EvalCaseResult {
  evalCase: EvalCase;
  hitAtK: boolean;
  reciprocalRank: number;
  termCoverage: number;
  topDocTitle: string;
  topScore: number;
  latencyMs: number;
  matchedRank: number | null;
}

export interface EvalRunSummary {
  recallAtK: number;
  mrr: number;
  avgTermCoverage: number;
  avgLatencyMs: number;
  totalCases: number;
  retrievalMode: RetrievalMode;
  topK: number;
  chunkSize: number;
  chunkOverlap: number;
  strategy: ChunkingStrategy;
  results: EvalCaseResult[];
  ranAt: string;
}

export interface ProjectedPoint {
  id: string;
  label: string;
  docId: string;
  docTitle: string;
  x: number;
  y: number;
  isQuery?: boolean;
  isRetrieved?: boolean;
  score?: number;
}
