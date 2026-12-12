import type {
  ChunkingConfig,
  EmbeddingModelId,
  RetrievalMode,
} from '../types/rag';

export interface ExportSnippetConfig {
  chunking: ChunkingConfig;
  retrievalMode: RetrievalMode;
  topK: number;
  embeddingModel: EmbeddingModelId;
  docCount: number;
}

export type CodeStackId = 'langchain-faiss' | 'llamaindex-chroma' | 'transformers-js';

export interface CodeStackSpec {
  id: CodeStackId;
  title: string;
  subtitle: string;
  language: string;
  filename: string;
  installCmd: string;
  libraries: string[];
  code: string;
}

function hfPythonModelName(id: EmbeddingModelId): string {
  if (id === 'Xenova/bge-small-en-v1.5') return 'BAAI/bge-small-en-v1.5';
  return 'sentence-transformers/all-MiniLM-L6-v2';
}

export function buildExportStacks(cfg: ExportSnippetConfig): CodeStackSpec[] {
  const pyEmbedModel = hfPythonModelName(cfg.embeddingModel);
  const useHybrid = cfg.retrievalMode === 'hybrid';
  const useBm25Only = cfg.retrievalMode === 'bm25';

  const langchainCode = `"""
Open-Source Local RAG Practice Pipeline
Stack: LangChain + Sentence-Transformers + FAISS + BM25 + Ollama (Llama 3.2)
Synced from your RagBench settings:
  strategy=${cfg.chunking.strategy}, chunk_size=${cfg.chunking.chunkSize}, overlap=${cfg.chunking.chunkOverlap}, top_k=${cfg.topK}, mode=${cfg.retrievalMode}
"""

from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import ${
    cfg.chunking.strategy === 'markdown'
      ? 'MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter'
      : cfg.chunking.strategy === 'fixed'
        ? 'CharacterTextSplitter'
        : 'RecursiveCharacterTextSplitter'
  }
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

# 1. Load local Markdown / text documents (${cfg.docCount} docs in ./data)
loader = DirectoryLoader("./data", glob="**/*.md", loader_cls=TextLoader)
raw_docs = loader.load()

# 2. Split documents into chunks
splitter = ${
    cfg.chunking.strategy === 'fixed'
      ? `CharacterTextSplitter(
    separator=" ",
    chunk_size=${cfg.chunking.chunkSize},
    chunk_overlap=${cfg.chunking.chunkOverlap},
)`
      : `RecursiveCharacterTextSplitter(
    chunk_size=${cfg.chunking.chunkSize},
    chunk_overlap=${cfg.chunking.chunkOverlap},
    separators=["\\n\\n", "\\n", ". ", " "],
)`
  }
chunks = splitter.split_documents(raw_docs)
print(f"Indexed {len(chunks)} chunks from {len(raw_docs)} documents.")

# 3. Build open-source retriever (${cfg.retrievalMode.toUpperCase()})
${
  useBm25Only
    ? `retriever = BM25Retriever.from_documents(chunks)
retriever.k = ${cfg.topK}`
    : `embeddings = HuggingFaceEmbeddings(
    model_name="${pyEmbedModel}",
    encode_kwargs={"normalize_embeddings": True},
)
vector_store = FAISS.from_documents(chunks, embeddings)
dense_retriever = vector_store.as_retriever(search_kwargs={"k": ${cfg.topK}})
${
  useHybrid
    ? `
bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = ${cfg.topK}

# Reciprocal Rank Fusion (BM25 + Dense Cosine)
retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, dense_retriever],
    weights=[0.45, 0.55],
)`
    : `retriever = dense_retriever`
}`
}

# 4. Run grounded generation with local Ollama open-weights LLM
llm = ChatOllama(model="llama3.2:3b", temperature=0.1)

prompt = ChatPromptTemplate.from_template(
    """Answer using only the retrieved context below. Cite passage numbers like [1].

Context:
{context}

Question: {question}
Answer:"""
)

def ask(question: str) -> str:
    hits = retriever.invoke(question)[:${cfg.topK}]
    context = "\\n\\n".join(
        f"[{i + 1}] ({doc.metadata.get('source', 'doc')})\\n{doc.page_content}"
        for i, doc in enumerate(hits)
    )
    response = llm.invoke(prompt.format(context=context, question=question))
    return response.content

if __name__ == "__main__":
    print(ask("How does Reciprocal Rank Fusion combine BM25 and dense scores?"))
`;

  const llamaIndexCode = `"""
Open-Source Local RAG Practice Pipeline
Stack: LlamaIndex + ChromaDB + HuggingFace Embeddings + Ollama
Synced settings: chunk_size=${cfg.chunking.chunkSize}, overlap=${cfg.chunking.chunkOverlap}, top_k=${cfg.topK}
"""

import chromadb
from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

# 1. Open-source local embedding & LLM models (zero external API keys)
embed_model = HuggingFaceEmbedding(model_name="${pyEmbedModel}")
llm = Ollama(model="qwen2.5:7b-instruct", request_timeout=120.0)

# 2. Load & chunk documents
documents = SimpleDirectoryReader("./data").load_data()
splitter = SentenceSplitter(
    chunk_size=${Math.max(64, Math.round(cfg.chunking.chunkSize / 4))},  # approx tokens
    chunk_overlap=${Math.max(0, Math.round(cfg.chunking.chunkOverlap / 4))},
)

# 3. Persist embeddings in embedded ChromaDB
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection("ragbench_practice")
vector_store = ChromaVectorStore(chroma_collection=collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

index = VectorStoreIndex.from_documents(
    documents,
    storage_context=storage_context,
    embed_model=embed_model,
    transformations=[splitter],
)

# 4. Query with top_k=${cfg.topK}
query_engine = index.as_query_engine(
    llm=llm,
    similarity_top_k=${cfg.topK},
)

response = query_engine.query(
    "What are the key tuning parameters for an HNSW vector index?"
)
print(response)
for node in response.source_nodes:
    print(f"  score={node.score:.3f} | {node.text[:90]}...")
`;

  const transformersJsCode = `/**
 * Pure JavaScript / Node.js Open-Source RAG Practice Script
 * Uses @huggingface/transformers (ONNX Runtime) with zero Python dependencies.
 * Synced settings: model=${cfg.embeddingModel}, chunkSize=${cfg.chunking.chunkSize}, overlap=${cfg.chunking.chunkOverlap}, topK=${cfg.topK}
 */

import fs from "node:fs";
import { pipeline } from "@huggingface/transformers";

const CHUNK_SIZE = ${cfg.chunking.chunkSize};
const CHUNK_OVERLAP = ${cfg.chunking.chunkOverlap};
const TOP_K = ${cfg.topK};

function chunkText(text, size = CHUNK_SIZE, overlap = CHUNK_OVERLAP) {
  const chunks = [];
  let start = 0;
  while (start < text.length) {
    const end = Math.min(text.length, start + size);
    chunks.push(text.slice(start, end).trim());
    if (end >= text.length) break;
    start = Math.max(start + 1, end - overlap);
  }
  return chunks.filter(Boolean);
}

function cosineSimilarity(a, b) {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return dot; // inputs are already L2-normalized
}

async function main() {
  const embedder = await pipeline(
    "feature-extraction",
    "${cfg.embeddingModel}",
    { dtype: "q8" }
  );
  const generator = await pipeline(
    "text2text-generation",
    "Xenova/flan-t5-small",
    { dtype: "q8" }
  );

  const corpus = JSON.parse(fs.readFileSync("./ragbench_corpus.json", "utf8"));
  const chunks = corpus.flatMap((doc) =>
    chunkText(doc.content).map((text, idx) => ({
      id: \`\${doc.id}#c\${idx + 1}\`,
      title: doc.title,
      text,
    }))
  );

  // Embed all chunks locally with ONNX Runtime
  const vectors = [];
  for (const chunk of chunks) {
    const out = await embedder(chunk.text, { pooling: "mean", normalize: true });
    vectors.push(Array.from(out.data));
  }

  const question = "How does Reciprocal Rank Fusion combine BM25 and dense scores?";
  const qOut = await embedder(question, { pooling: "mean", normalize: true });
  const qVec = Array.from(qOut.data);

  const topHits = chunks
    .map((chunk, i) => ({ ...chunk, score: cosineSimilarity(qVec, vectors[i]) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, TOP_K);

  const context = topHits.map((h, i) => \`[\${i + 1}] \${h.text}\`).join("\\n\\n");
  const prompt = \`Answer the question using only the context.\\n\\nContext:\\n\${context}\\n\\nQuestion: \${question}\\nAnswer:\`;
  const [result] = await generator(prompt, { max_new_tokens: 140 });

  console.log("Top Retrieved Chunks:", topHits.map((h) => ({ id: h.id, score: h.score.toFixed(3) })));
  console.log("\\nAnswer:", result.generated_text);
}

main();
`;

  return [
    {
      id: 'langchain-faiss',
      title: 'Python · LangChain + FAISS + Ollama',
      subtitle: 'Industry-standard local RAG stack with Sentence-Transformers, BM25 hybrid fusion, and FAISS.',
      language: 'python',
      filename: 'rag_langchain_faiss.py',
      installCmd:
        'pip install langchain langchain-community langchain-huggingface langchain-ollama faiss-cpu rank-bm25 sentence-transformers',
      libraries: ['LangChain', 'FAISS', 'Sentence-Transformers', 'rank_bm25', 'Ollama'],
      code: langchainCode,
    },
    {
      id: 'llamaindex-chroma',
      title: 'Python · LlamaIndex + ChromaDB',
      subtitle: 'Persistent local vector store with LlamaIndex ingestion transformations and Qwen 2.5 via Ollama.',
      language: 'python',
      filename: 'rag_llamaindex_chroma.py',
      installCmd:
        'pip install llama-index llama-index-embeddings-huggingface llama-index-llms-ollama llama-index-vector-stores-chroma chromadb',
      libraries: ['LlamaIndex', 'ChromaDB', 'HuggingFace', 'Ollama'],
      code: llamaIndexCode,
    },
    {
      id: 'transformers-js',
      title: 'Node.js · Transformers.js (ONNX)',
      subtitle: '100% JavaScript open-source RAG using the exact same ONNX models running live in this workbench.',
      language: 'javascript',
      filename: 'rag_transformers.mjs',
      installCmd: 'npm install @huggingface/transformers',
      libraries: ['@huggingface/transformers', 'ONNX Runtime'],
      code: transformersJsCode,
    },
  ];
}
