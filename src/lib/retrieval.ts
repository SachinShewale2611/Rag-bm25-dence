import type {
  DocumentChunk,
  ProjectedPoint,
  RetrievalMode,
  RetrievalResult,
} from '../types/rag';

const STOP_WORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'has', 'he',
  'in', 'is', 'it', 'its', 'of', 'on', 'or', 'that', 'the', 'to', 'was', 'were',
  'will', 'with', 'what', 'when', 'where', 'which', 'who', 'why', 'how', 'do',
  'does', 'did', 'can', 'could', 'should', 'would', 'this', 'these', 'those',
  'into', 'about', 'than', 'then', 'their', 'there', 'they', 'we', 'you', 'your',
  'i', 'me', 'my', 'our', 'but', 'not', 'no', 'so', 'if', 'only', 'also',
]);

export function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9@#._/-]+/g, ' ')
    .split(/\s+/)
    .map((t) => t.replace(/^[./-]+|[./-]+$/g, ''))
    .filter((t) => t.length > 1 && !STOP_WORDS.has(t));
}

export interface SparseIndex {
  vocab: string[];
  vocabIndex: Map<string, number>;
  idf: Float32Array;
  docFreqs: Map<string, number>;
  chunkTokens: string[][];
  chunkTermFreqs: Map<string, number>[];
  avgDocLen: number;
  tfidfVectors: Float32Array[];
}

export function buildSparseIndex(chunks: DocumentChunk[]): SparseIndex {
  const chunkTokens: string[][] = [];
  const chunkTermFreqs: Map<string, number>[] = [];
  const docFreqs = new Map<string, number>();

  let totalLen = 0;

  for (const chunk of chunks) {
    const tokens = tokenize(`${chunk.docTitle} ${chunk.heading ?? ''} ${chunk.text}`);
    chunkTokens.push(tokens);
    totalLen += tokens.length;

    const tf = new Map<string, number>();
    const seen = new Set<string>();
    for (const token of tokens) {
      tf.set(token, (tf.get(token) ?? 0) + 1);
      if (!seen.has(token)) {
        seen.add(token);
        docFreqs.set(token, (docFreqs.get(token) ?? 0) + 1);
      }
    }
    chunkTermFreqs.push(tf);
  }

  const N = Math.max(1, chunks.length);
  const avgDocLen = totalLen / N || 1;

  // Keep top 256 informative terms for compact TF-IDF vectors (used in instant 2D PCA when dense embeddings aren't loaded)
  const vocab = Array.from(docFreqs.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, 256)
    .map(([term]) => term);

  const vocabIndex = new Map<string, number>();
  const idf = new Float32Array(vocab.length);
  vocab.forEach((term, idx) => {
    vocabIndex.set(term, idx);
    const df = docFreqs.get(term) ?? 0;
    idf[idx] = Math.log((N + 1) / (df + 1)) + 1;
  });

  const tfidfVectors = chunkTermFreqs.map((tf) => {
    const vec = new Float32Array(vocab.length);
    let normSq = 0;
    tf.forEach((count, term) => {
      const idx = vocabIndex.get(term);
      if (idx !== undefined) {
        const w = (1 + Math.log(count)) * idf[idx];
        vec[idx] = w;
        normSq += w * w;
      }
    });
    const norm = Math.sqrt(normSq);
    if (norm > 0) {
      for (let i = 0; i < vec.length; i += 1) {
        vec[i] /= norm;
      }
    }
    return vec;
  });

  return {
    vocab,
    vocabIndex,
    idf,
    docFreqs,
    chunkTokens,
    chunkTermFreqs,
    avgDocLen,
    tfidfVectors,
  };
}

export function embedQueryTfidf(query: string, index: SparseIndex): Float32Array {
  const tokens = tokenize(query);
  const tf = new Map<string, number>();
  for (const t of tokens) {
    tf.set(t, (tf.get(t) ?? 0) + 1);
  }

  const vec = new Float32Array(index.vocab.length);
  let normSq = 0;
  tf.forEach((count, term) => {
    const idx = index.vocabIndex.get(term);
    if (idx !== undefined) {
      const w = (1 + Math.log(count)) * index.idf[idx];
      vec[idx] = w;
      normSq += w * w;
    }
  });
  const norm = Math.sqrt(normSq);
  if (norm > 0) {
    for (let i = 0; i < vec.length; i += 1) {
      vec[i] /= norm;
    }
  }
  return vec;
}

export function cosineSimilarity(
  a: ArrayLike<number>,
  b: ArrayLike<number>
): number {
  const len = Math.min(a.length, b.length);
  if (len === 0) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < len; i += 1) {
    const av = a[i];
    const bv = b[i];
    dot += av * bv;
    normA += av * av;
    normB += bv * bv;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom > 0 ? dot / denom : 0;
}

export function scoreBM25(
  query: string,
  chunks: DocumentChunk[],
  index: SparseIndex,
  k1 = 1.5,
  b = 0.75
): { scores: number[]; matchedTermsPerChunk: string[][] } {
  const queryTokens = Array.from(new Set(tokenize(query)));
  const N = chunks.length;
  const scores: number[] = new Array(N).fill(0);
  const matchedTermsPerChunk: string[][] = new Array(N).fill(null).map(() => []);

  if (queryTokens.length === 0 || N === 0) {
    return { scores, matchedTermsPerChunk };
  }

  for (let i = 0; i < N; i += 1) {
    const docLen = index.chunkTokens[i].length;
    const tfMap = index.chunkTermFreqs[i];
    let score = 0;
    const matched: string[] = [];

    for (const qTerm of queryTokens) {
      let tf = tfMap.get(qTerm) ?? 0;

      // Soft prefix match for plurals/stemming in practice queries
      if (tf === 0 && qTerm.length >= 4) {
        for (const [docTerm, count] of tfMap.entries()) {
          if (docTerm.startsWith(qTerm) || qTerm.startsWith(docTerm)) {
            if (Math.min(docTerm.length, qTerm.length) >= 4) {
              tf += count * 0.7;
            }
          }
        }
      }

      if (tf > 0) {
        matched.push(qTerm);
        const df = index.docFreqs.get(qTerm) ?? 0.5;
        const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
        const numerator = tf * (k1 + 1);
        const denominator = tf + k1 * (1 - b + b * (docLen / index.avgDocLen));
        score += idf * (numerator / denominator);
      }
    }

    scores[i] = score;
    matchedTermsPerChunk[i] = matched;
  }

  return { scores, matchedTermsPerChunk };
}

export function retrieveChunks(params: {
  query: string;
  chunks: DocumentChunk[];
  sparseIndex: SparseIndex;
  mode: RetrievalMode;
  topK: number;
  chunkEmbeddings?: Float32Array[] | null;
  queryEmbedding?: Float32Array | null;
  rrfK?: number;
}): RetrievalResult[] {
  const {
    query,
    chunks,
    sparseIndex,
    mode,
    topK,
    chunkEmbeddings,
    queryEmbedding,
    rrfK = 60,
  } = params;

  if (chunks.length === 0) return [];

  const { scores: bm25Scores, matchedTermsPerChunk } = scoreBM25(
    query,
    chunks,
    sparseIndex
  );

  const hasDense =
    Boolean(chunkEmbeddings) &&
    Boolean(queryEmbedding) &&
    chunkEmbeddings!.length === chunks.length;

  // If dense embeddings aren't loaded yet, fall back cleanly to TF-IDF cosine vectors for the dense channel
  const denseScores: number[] = chunks.map((_, idx) => {
    if (hasDense) {
      return Math.max(0, cosineSimilarity(queryEmbedding!, chunkEmbeddings![idx]));
    }
    const qTfidf = embedQueryTfidf(query, sparseIndex);
    return Math.max(0, cosineSimilarity(qTfidf, sparseIndex.tfidfVectors[idx]));
  });

  // Compute rank positions for Reciprocal Rank Fusion
  const bm25Order = chunks
    .map((_, idx) => idx)
    .sort((a, b) => bm25Scores[b] - bm25Scores[a]);
  const denseOrder = chunks
    .map((_, idx) => idx)
    .sort((a, b) => denseScores[b] - denseScores[a]);

  const bm25Rank = new Int32Array(chunks.length);
  const denseRank = new Int32Array(chunks.length);
  bm25Order.forEach((chunkIdx, r) => {
    bm25Rank[chunkIdx] = r + 1;
  });
  denseOrder.forEach((chunkIdx, r) => {
    denseRank[chunkIdx] = r + 1;
  });

  const maxBm25 = Math.max(0.0001, ...bm25Scores);

  const combined = chunks.map((chunk, idx) => {
    const bm25 = bm25Scores[idx];
    const dense = denseScores[idx];
    const rrf = 1 / (rrfK + bm25Rank[idx]) + 1 / (rrfK + denseRank[idx]);

    let primaryScore = bm25 / maxBm25;
    if (mode === 'dense') {
      primaryScore = dense;
    } else if (mode === 'hybrid') {
      primaryScore = rrf;
    } else {
      primaryScore = bm25;
    }

    return {
      chunk,
      rank: 0,
      score: primaryScore,
      bm25Score: bm25,
      denseScore: dense,
      rrfScore: rrf,
      matchedTerms: matchedTermsPerChunk[idx],
    };
  });

  combined.sort((a, b) => {
    if (b.score !== a.score) return b.score - a.score;
    return b.denseScore - a.denseScore;
  });

  return combined.slice(0, Math.max(1, topK)).map((item, index) => ({
    ...item,
    rank: index + 1,
  }));
}

export function assemblePrompt(
  template: string,
  query: string,
  results: RetrievalResult[]
): string {
  const contextBlock = results
    .map(
      (r, idx) =>
        `[${idx + 1}] (${r.chunk.docTitle}${r.chunk.heading ? ` — ${r.chunk.heading}` : ''})\n${r.chunk.text}`
    )
    .join('\n\n');

  return template
    .replaceAll('{{context}}', contextBlock)
    .replaceAll('{{question}}', query);
}

/**
 * Instant, deterministic extractive synthesizer that runs locally in <2ms
 * before any ONNX model is downloaded, grounding every sentence in retrieved chunks.
 */
export function synthesizeExtractiveAnswer(
  query: string,
  results: RetrievalResult[]
): { answer: string; citedChunkIds: string[] } {
  if (results.length === 0) {
    return {
      answer: 'No relevant passages were retrieved from the current corpus.',
      citedChunkIds: [],
    };
  }

  const queryTerms = new Set(tokenize(query));

  interface ScoredSentence {
    text: string;
    citationNum: number;
    chunkId: string;
    score: number;
  }

  const candidates: ScoredSentence[] = [];

  results.forEach((res, idx) => {
    const cleanText = res.chunk.text.replace(/^#{1,3}\s+.+$/gm, '').trim();
    const sentences = cleanText
      .split(/(?<=[.!?])\s+/)
      .map((s) => s.trim())
      .filter((s) => s.length >= 28);

    for (const sentence of sentences) {
      const sTokens = tokenize(sentence);
      if (sTokens.length === 0) continue;

      let overlap = 0;
      for (const t of sTokens) {
        if (queryTerms.has(t)) overlap += 1;
      }

      const lexicalRatio = overlap / Math.max(1, Math.min(queryTerms.size, 8));
      const rankBonus = (results.length - idx) * 0.14;
      const score = lexicalRatio * 1.6 + rankBonus + Math.min(res.denseScore, 1) * 0.4;

      candidates.push({
        text: sentence,
        citationNum: idx + 1,
        chunkId: res.chunk.id,
        score,
      });
    }
  });

  candidates.sort((a, b) => b.score - a.score);

  const selected: ScoredSentence[] = [];
  const seenPrefixes = new Set<string>();

  for (const cand of candidates) {
    const key = cand.text.slice(0, 48).toLowerCase();
    if (seenPrefixes.has(key)) continue;
    seenPrefixes.add(key);
    selected.push(cand);
    if (selected.length >= 3) break;
  }

  if (selected.length === 0) {
    const top = results[0];
    return {
      answer: `${top.chunk.text.slice(0, 320).trim()} [1]`,
      citedChunkIds: [top.chunk.id],
    };
  }

  const citedSet = new Set<string>();
  const answer = selected
    .map((s) => {
      citedSet.add(s.chunkId);
      const trimmed = s.text.endsWith('.') || s.text.endsWith('?') || s.text.endsWith('!')
        ? s.text
        : `${s.text}.`;
      return `${trimmed} [${s.citationNum}]`;
    })
    .join(' ');

  return {
    answer,
    citedChunkIds: Array.from(citedSet),
  };
}

/**
 * Pure TypeScript 2D PCA via centered power iteration on high-dimensional vectors
 * (works on both 384-d Transformer embeddings and 256-d TF-IDF vectors).
 */
export function projectVectorsTo2D(
  vectors: Float32Array[],
  chunks: DocumentChunk[],
  queryVector?: Float32Array | null,
  retrievedIds?: Set<string>,
  scoreById?: Map<string, number>
): ProjectedPoint[] {
  const n = vectors.length;
  if (n === 0) return [];
  const dim = vectors[0].length;
  if (dim === 0) return [];

  const allVecs = queryVector ? [...vectors, queryVector] : [...vectors];
  const total = allVecs.length;

  // Compute mean vector
  const mean = new Float64Array(dim);
  for (let i = 0; i < total; i += 1) {
    const v = allVecs[i];
    for (let d = 0; d < dim; d += 1) {
      mean[d] += v[d];
    }
  }
  for (let d = 0; d < dim; d += 1) {
    mean[d] /= total;
  }

  // Centered matrix X (total x dim)
  const X: Float64Array[] = allVecs.map((v) => {
    const row = new Float64Array(dim);
    for (let d = 0; d < dim; d += 1) {
      row[d] = v[d] - mean[d];
    }
    return row;
  });

  const powerIteration = (
    matrix: Float64Array[],
    orthogonalTo?: Float64Array
  ): Float64Array => {
    const vec = new Float64Array(dim);
    for (let d = 0; d < dim; d += 1) {
      vec[d] = Math.sin((d + 1) * 1.6180339 + (orthogonalTo ? 2.3 : 0.7));
    }

    const normalize = (v: Float64Array) => {
      let norm = 0;
      for (let d = 0; d < dim; d += 1) norm += v[d] * v[d];
      norm = Math.sqrt(norm) || 1;
      for (let d = 0; d < dim; d += 1) v[d] /= norm;
    };

    normalize(vec);

    for (let iter = 0; iter < 18; iter += 1) {
      // w = X^T (X * vec)
      const xv = new Float64Array(matrix.length);
      for (let i = 0; i < matrix.length; i += 1) {
        let dot = 0;
        const row = matrix[i];
        for (let d = 0; d < dim; d += 1) dot += row[d] * vec[d];
        xv[i] = dot;
      }

      const next = new Float64Array(dim);
      for (let i = 0; i < matrix.length; i += 1) {
        const row = matrix[i];
        const coeff = xv[i];
        for (let d = 0; d < dim; d += 1) {
          next[d] += row[d] * coeff;
        }
      }

      if (orthogonalTo) {
        let proj = 0;
        for (let d = 0; d < dim; d += 1) proj += next[d] * orthogonalTo[d];
        for (let d = 0; d < dim; d += 1) next[d] -= proj * orthogonalTo[d];
      }

      normalize(next);
      vec.set(next);
    }

    return vec;
  };

  const pc1 = powerIteration(X);
  const pc2 = powerIteration(X, pc1);

  const rawCoords = X.map((row) => {
    let x = 0;
    let y = 0;
    for (let d = 0; d < dim; d += 1) {
      x += row[d] * pc1[d];
      y += row[d] * pc2[d];
    }
    return { x, y };
  });

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const pt of rawCoords) {
    if (pt.x < minX) minX = pt.x;
    if (pt.x > maxX) maxX = pt.x;
    if (pt.y < minY) minY = pt.y;
    if (pt.y > maxY) maxY = pt.y;
  }

  const spanX = maxX - minX || 1;
  const spanY = maxY - minY || 1;

  const points: ProjectedPoint[] = chunks.map((chunk, idx) => ({
    id: chunk.id,
    label: `C${chunk.globalIndex + 1}`,
    docId: chunk.docId,
    docTitle: chunk.docTitle,
    x: ((rawCoords[idx].x - minX) / spanX) * 0.84 + 0.08,
    y: ((rawCoords[idx].y - minY) / spanY) * 0.84 + 0.08,
    isRetrieved: retrievedIds?.has(chunk.id) ?? false,
    score: scoreById?.get(chunk.id),
  }));

  if (queryVector) {
    const qCoord = rawCoords[rawCoords.length - 1];
    points.push({
      id: '__query__',
      label: 'Query',
      docId: '__query__',
      docTitle: 'Active Query',
      x: ((qCoord.x - minX) / spanX) * 0.84 + 0.08,
      y: ((qCoord.y - minY) / spanY) * 0.84 + 0.08,
      isQuery: true,
    });
  }

  return points;
}
