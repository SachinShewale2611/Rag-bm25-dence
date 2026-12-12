import type { EmbeddingModelId, GeneratorMode } from '../types/rag';

export interface WorkerProgressEvent {
  target: 'embedder' | 'generator';
  modelId: string;
  progress: number;
  detail: string;
}

export interface WorkerCallbacks {
  onProgress?: (evt: WorkerProgressEvent) => void;
  onModelReady?: (target: 'embedder' | 'generator', modelId: string) => void;
  onEmbedProgress?: (completed: number, total: number) => void;
}

interface PendingRequest {
  resolve: (value: any) => void;
  reject: (err: Error) => void;
}

export class RagWorkerClient {
  private worker: Worker | null = null;
  private pending = new Map<string, PendingRequest>();
  private callbacks: WorkerCallbacks;
  private counter = 0;

  constructor(callbacks: WorkerCallbacks) {
    this.callbacks = callbacks;
  }

  private ensureWorker(): Worker {
    if (!this.worker) {
      this.worker = new Worker(
        new URL('../workers/ragWorker.ts', import.meta.url),
        { type: 'module' }
      );
      this.worker.addEventListener('message', (event: MessageEvent) => {
        const msg = event.data;
        if (!msg) return;

        if (msg.type === 'progress') {
          this.callbacks.onProgress?.({
            target: msg.target,
            modelId: msg.modelId,
            progress: msg.progress,
            detail: msg.detail,
          });
          return;
        }

        if (msg.type === 'model-ready') {
          this.callbacks.onModelReady?.(msg.target, msg.modelId);
          return;
        }

        if (msg.type === 'embed-progress') {
          this.callbacks.onEmbedProgress?.(msg.completed, msg.total);
          return;
        }

        if (msg.type === 'response' && msg.requestId) {
          const entry = this.pending.get(msg.requestId);
          if (!entry) return;
          this.pending.delete(msg.requestId);
          if (msg.ok) {
            entry.resolve(msg);
          } else {
            entry.reject(new Error(msg.error || 'Open-source worker error'));
          }
        }
      });

      this.worker.addEventListener('error', (err) => {
        const message = err.message || 'Worker runtime failed to start';
        this.pending.forEach((p) => p.reject(new Error(message)));
        this.pending.clear();
      });
    }
    return this.worker;
  }

  private send<T>(payload: Record<string, unknown>): Promise<T> {
    const worker = this.ensureWorker();
    const requestId = `req_${++this.counter}_${Date.now()}`;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(requestId, { resolve, reject });
      worker.postMessage({ ...payload, requestId });
    });
  }

  async loadEmbedder(modelId: EmbeddingModelId): Promise<void> {
    await this.send({ type: 'load-embedder', modelId });
  }

  async loadGenerator(modelId: Exclude<GeneratorMode, 'extractive-local'>): Promise<void> {
    await this.send({ type: 'load-generator', modelId });
  }

  async embedTexts(
    modelId: EmbeddingModelId,
    texts: string[]
  ): Promise<Float32Array[]> {
    const res = await this.send<{ vectors: number[][] }>({
      type: 'embed-texts',
      modelId,
      texts,
    });
    return res.vectors.map((arr) => new Float32Array(arr));
  }

  async generateAnswer(
    modelId: Exclude<GeneratorMode, 'extractive-local'>,
    question: string,
    context: string
  ): Promise<{ answer: string; confidence?: number }> {
    const res = await this.send<{ answer: string; confidence?: number }>({
      type: 'generate',
      modelId,
      question,
      context,
    });
    return { answer: res.answer, confidence: res.confidence };
  }

  dispose() {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    this.pending.clear();
  }
}
