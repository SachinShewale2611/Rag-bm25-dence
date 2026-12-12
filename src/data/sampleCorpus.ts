import type { CorpusDocument, EvalCase } from '../types/rag';

export const DEFAULT_PROMPT_TEMPLATE = `Answer the question using only the retrieved context passages below. Cite the supporting passage numbers in square brackets like [1] or [2]. If the context does not contain enough information, state that clearly.

Context:
{{context}}

Question: {{question}}
Answer:`;

export const SAMPLE_DOCUMENTS: CorpusDocument[] = [
  {
    id: 'doc-rag-foundations',
    title: 'Retrieval-Augmented Generation & Hybrid Search',
    source: 'rag_architecture_notes.md',
    category: 'RAG Systems',
    createdAt: '2026-03-14',
    isSample: true,
    content: `# Retrieval-Augmented Generation Foundations

Retrieval-Augmented Generation (RAG) grounds a language model's response in external knowledge retrieved at inference time. Instead of encoding all domain facts into static model weights, a RAG pipeline decouples storage from reasoning: documents are split into chunks, indexed into a searchable store, retrieved by relevance for each user query, and injected into the prompt context.

## Chunking Strategy Trade-offs

Chunk size directly governs the balance between retrieval precision and contextual completeness. Small chunks (150 to 300 characters) yield sharp, focused embeddings that match specific facts, but they risk severing surrounding definitions or negations. Large chunks (800 to 1,500 characters) preserve broader narrative context, yet dilute the embedding vector across multiple topics. Adding a 10% to 20% chunk overlap prevents key sentences from being split cleanly across adjacent boundaries.

## Sparse vs Dense Retrieval

Sparse retrievers such as Okapi BM25 score documents using exact lexical term frequency, inverse document frequency (IDF), and document length normalization (typically k1 = 1.5 and b = 0.75). BM25 excels at rare identifiers, error codes, product SKUs, and acronyms where semantic embeddings can blur distinctions.

Dense retrievers encode both chunks and queries into fixed-length floating-point vectors using open-source bi-encoder models like sentence-transformers/all-MiniLM-L6-v2 (384 dimensions) or BAAI/bge-small-en-v1.5 (384 dimensions). Similarity is measured via cosine similarity or inner product, allowing the retriever to capture synonyms and paraphrased intent even when zero words overlap.

## Reciprocal Rank Fusion (RRF)

Hybrid search combines BM25 and dense vector rankings without requiring brittle score normalization. Reciprocal Rank Fusion computes a fused score for each candidate chunk d as the sum of 1 / (k + rank_i(d)) across each retriever i, where the smoothing constant k is conventionally set to 60. Chunks ranked highly by both lexical and semantic retrieval rise reliably to the top of the context window.`,
  },
  {
    id: 'doc-vector-indexes',
    title: 'Vector Indexing: HNSW, IVF & pgvector',
    source: 'vector_databases_guide.md',
    category: 'Vector Search',
    createdAt: '2026-03-18',
    isSample: true,
    content: `# Approximate Nearest Neighbor Vector Indexing

Exact brute-force k-nearest neighbor (k-NN) search computes the cosine or L2 distance between a query vector and every stored chunk vector. While exact search guarantees 100% recall and runs in milliseconds for corpora under 50,000 chunks, larger production indexes rely on Approximate Nearest Neighbor (ANN) data structures implemented in open-source libraries such as FAISS, hnswlib, Qdrant, Milvus, and PostgreSQL pgvector.

## Hierarchical Navigable Small World (HNSW)

HNSW builds a multi-layered proximity graph where upper layers contain sparse long-range links for rapid coarse navigation and the bottom layer (layer 0) contains dense local connections. Key tuning parameters include M (maximum bi-directional links per node, commonly 16) and efConstruction (candidate list size during index build, commonly 64 to 200). At query time, increasing efSearch improves recall at the expense of higher latency. HNSW requires no training phase and delivers sub-10ms query times, though it consumes more RAM than inverted file indexes.

## Inverted File Index (IVFFlat & IVF-PQ)

IVFFlat partitions the vector space into nlist Voronoi cells using k-means clustering. During retrieval, the engine inspects only the nprobe closest centroids rather than the full corpus. Product Quantization (IVF-PQ) compresses high-dimensional float32 vectors into compact codebook indices, shrinking memory usage by 8x to 32x while trading away a small fraction of recall.

## Open-Source Local Libraries for Practice

For local practice projects, FAISS (Facebook AI Similarity Search) offers in-memory IndexFlatIP for exact inner-product search on normalized vectors and IndexHNSWFlat for graph-based ANN search. ChromaDB and LanceDB provide embedded disk-backed stores with metadata filtering and zero external infrastructure setup.`,
  },
  {
    id: 'doc-open-models',
    title: 'Open-Source Embedding & Small LLM Stack',
    source: 'open_models_reference.md',
    category: 'Open Models',
    createdAt: '2026-03-22',
    isSample: true,
    content: `# Open-Source Models for Local RAG Pipelines

Building a zero-cost, private RAG practice stack requires two distinct open-source model families: an embedding encoder for indexing and retrieval, and a reader or generative model for synthesizing grounded answers.

## Open-Source Bi-Encoder Embeddings

The sentence-transformers library (Apache 2.0) provides lightweight bi-encoders that run comfortably on CPU or consumer GPUs. all-MiniLM-L6-v2 outputs 384-dimensional vectors with a 256-token sequence limit and only 22.7 million parameters, making it ideal for rapid experimentation. BAAI/bge-small-en-v1.5 (33M parameters, 384 dimensions) and nomic-embed-text-v1.5 (768 dimensions with Matryoshka dimension truncation and an 8,192-token window) offer stronger MTEB retrieval benchmarks while remaining fully open source.

## Cross-Encoder Rerankers

Bi-encoders encode query and document independently, which enables fast vector indexing but misses fine-grained token-level interaction. A two-stage pipeline retrieves the top 20 to 50 chunks with a bi-encoder or hybrid search, then passes (query, chunk) pairs through an open-source cross-encoder such as cross-encoder/ms-marco-MiniLM-L-6-v2 or BAAI/bge-reranker-base to re-score and keep only the top 3 to 5 chunks for generation.

## Local Generative & Extractive Readers

For browser-based inference via ONNX Runtime Web and Transformers.js, quantized encoder-decoder models like google/flan-t5-small (80M parameters) and extractive question-answering models like distilbert-base-cased-distilled-squad run entirely client-side without external API keys. On a local workstation or server, Ollama and llama.cpp serve quantized GGUF open-weights models such as Llama 3.2 3B, Qwen 2.5 7B Instruct, and Mistral 7B Instruct over a local HTTP endpoint.`,
  },
  {
    id: 'doc-rag-eval',
    title: 'Evaluating RAG Quality: Recall@K, MRR & Faithfulness',
    source: 'rag_evaluation_playbook.md',
    category: 'Evaluation',
    createdAt: '2026-03-27',
    isSample: true,
    content: `# Systematic RAG Evaluation Playbook

Improving a RAG system without quantitative benchmarks leads to guesswork. Engineers separate evaluation into two independent stages: Retrieval Quality (did the index surface the right chunks?) and Generation Quality (did the model answer faithfully from those chunks?).

## Core Retrieval Metrics

Recall@K measures the fraction of relevant ground-truth documents or passages that appear anywhere within the top K retrieved results. If a relevant chunk sits at rank 4 and K is set to 3, Recall@3 is 0 even though the chunk is close behind.

Mean Reciprocal Rank (MRR) rewards placing the first relevant chunk as high as possible in the ranked list. For a single query, Reciprocal Rank is 1 / rank of the first relevant result (1.0 for rank 1, 0.5 for rank 2, 0.333 for rank 3, and 0 if absent). Averaging across a benchmark set reveals whether tuning chunk size, overlap, or RRF fusion actually pushed key evidence to rank 1.

## Generation Faithfulness & Groundedness

Even with perfect retrieval, generative models can hallucinate unsupported details. Faithfulness checks whether every factual claim in the generated answer is directly entailed by the retrieved context chunks. Context Precision evaluates whether relevant passages are ranked ahead of noisy distractors, while Answer Relevance checks whether the response directly addresses the user's original question. Open-source frameworks like RAGAS and TruLens automate these checks using structured evaluation datasets.`,
  },
];

export const SAMPLE_QUERIES: string[] = [
  'How does Reciprocal Rank Fusion combine BM25 and dense vector scores?',
  'What are the key tuning parameters for an HNSW vector index?',
  'When should I use a cross-encoder reranker in a RAG pipeline?',
  'What is the difference between Recall@K and Mean Reciprocal Rank (MRR)?',
  'Why is chunk overlap important when splitting documents?',
];

export const DEFAULT_EVAL_CASES: EvalCase[] = [
  {
    id: 'eval-1',
    question: 'What smoothing constant k is conventionally used in Reciprocal Rank Fusion?',
    expectedDocId: 'doc-rag-foundations',
    expectedTerms: ['60', 'reciprocal rank fusion', 'bm25'],
  },
  {
    id: 'eval-2',
    question: 'How do M, efConstruction, and efSearch affect an HNSW index?',
    expectedDocId: 'doc-vector-indexes',
    expectedTerms: ['efconstruction', 'efsearch', 'hnsw'],
  },
  {
    id: 'eval-3',
    question: 'How many dimensions does all-MiniLM-L6-v2 produce and what is its token limit?',
    expectedDocId: 'doc-open-models',
    expectedTerms: ['384', '256', 'minilm'],
  },
  {
    id: 'eval-4',
    question: 'How is Mean Reciprocal Rank (MRR) calculated for a retrieved list?',
    expectedDocId: 'doc-rag-eval',
    expectedTerms: ['reciprocal rank', '1 / rank', 'mrr'],
  },
  {
    id: 'eval-5',
    question: 'How does IVF-PQ reduce vector memory footprint?',
    expectedDocId: 'doc-vector-indexes',
    expectedTerms: ['product quantization', 'codebook', 'ivf-pq'],
  },
  {
    id: 'eval-6',
    question: 'Which local tools serve quantized GGUF open-weights models like Llama 3.2 or Qwen 2.5?',
    expectedDocId: 'doc-open-models',
    expectedTerms: ['ollama', 'llama.cpp', 'gguf'],
  },
];
