import { env, pipeline } from '@huggingface/transformers';

// Configure Transformers.js to fetch ONNX weights directly from Hugging Face Hub in-browser
env.allowLocalModels = false;
env.useBrowserCache = true;

type EmbedderPipeline = (
  inputs: string | string[],
  options?: { pooling?: 'mean' | 'cls'; normalize?: boolean }
) => Promise<{ data: Float32Array; dims: number[] }>;

type Text2TextPipeline = (
  input: string,
  options?: { max_new_tokens?: number; temperature?: number; do_sample?: boolean }
) => Promise<Array<{ generated_text: string }>>;

type QaPipeline = (
  question: string,
  context: string
) => Promise<{ answer: string; score: number; start: number; end: number }>;

let activeEmbedderId: string | null = null;
let embedder: EmbedderPipeline | null = null;

let activeGeneratorId: string | null = null;
let text2TextGen: Text2TextPipeline | null = null;
let qaGen: QaPipeline | null = null;

interface ProgressPayload {
  status?: string;
  file?: string;
  progress?: number;
  loaded?: number;
  total?: number;
}

function forwardProgress(
  target: 'embedder' | 'generator',
  modelId: string,
  info: ProgressPayload
) {
  const pct =
    typeof info.progress === 'number'
      ? Math.round(info.progress)
      : info.status === 'ready'
        ? 100
        : 0;
  const detail = info.file
    ? `${info.status ?? 'loading'} ${info.file}`
    : info.status ?? 'initializing';

  self.postMessage({
    type: 'progress',
    target,
    modelId,
    progress: pct,
    detail,
  });
}

async function ensureEmbedder(modelId: string) {
  if (embedder && activeEmbedderId === modelId) {
    return embedder;
  }

  self.postMessage({
    type: 'progress',
    target: 'embedder',
    modelId,
    progress: 5,
    detail: 'Connecting to Hugging Face Hub...',
  });

  const loaded = await pipeline('feature-extraction', modelId, {
    dtype: 'q8',
    progress_callback: (info: ProgressPayload) =>
      forwardProgress('embedder', modelId, info),
  });

  embedder = loaded as unknown as EmbedderPipeline;
  activeEmbedderId = modelId;

  self.postMessage({
    type: 'model-ready',
    target: 'embedder',
    modelId,
  });

  return embedder;
}

async function ensureGenerator(modelId: string) {
  if (activeGeneratorId === modelId && (text2TextGen || qaGen)) {
    return;
  }

  text2TextGen = null;
  qaGen = null;

  self.postMessage({
    type: 'progress',
    target: 'generator',
    modelId,
    progress: 5,
    detail: 'Connecting to Hugging Face Hub...',
  });

  if (modelId.includes('squad') || modelId.includes('distilbert')) {
    const loaded = await pipeline('question-answering', modelId, {
      dtype: 'q8',
      progress_callback: (info: ProgressPayload) =>
        forwardProgress('generator', modelId, info),
    });
    qaGen = loaded as unknown as QaPipeline;
  } else {
    const loaded = await pipeline('text2text-generation', modelId, {
      dtype: 'q8',
      progress_callback: (info: ProgressPayload) =>
        forwardProgress('generator', modelId, info),
    });
    text2TextGen = loaded as unknown as Text2TextPipeline;
  }

  activeGeneratorId = modelId;

  self.postMessage({
    type: 'model-ready',
    target: 'generator',
    modelId,
  });
}

self.addEventListener('message', async (event: MessageEvent) => {
  const msg = event.data;
  const requestId: string | undefined = msg?.requestId;

  try {
    if (msg.type === 'load-embedder') {
      await ensureEmbedder(msg.modelId);
      self.postMessage({ type: 'response', requestId, ok: true });
      return;
    }

    if (msg.type === 'load-generator') {
      await ensureGenerator(msg.modelId);
      self.postMessage({ type: 'response', requestId, ok: true });
      return;
    }

    if (msg.type === 'embed-texts') {
      const model = await ensureEmbedder(msg.modelId);
      const texts: string[] = msg.texts ?? [];
      const vectors: number[][] = [];

      for (let i = 0; i < texts.length; i += 1) {
        const output = await model(texts[i], {
          pooling: 'mean',
          normalize: true,
        });
        vectors.push(Array.from(output.data));
        if (texts.length > 3) {
          self.postMessage({
            type: 'embed-progress',
            completed: i + 1,
            total: texts.length,
          });
        }
      }

      self.postMessage({
        type: 'response',
        requestId,
        ok: true,
        vectors,
      });
      return;
    }

    if (msg.type === 'generate') {
      await ensureGenerator(msg.modelId);

      if (qaGen) {
        const res = await qaGen(msg.question, msg.context);
        self.postMessage({
          type: 'response',
          requestId,
          ok: true,
          answer: res.answer,
          confidence: res.score,
        });
        return;
      }

      if (text2TextGen) {
        const promptText = `Answer the question based strictly on the context.\n\nContext:\n${msg.context.slice(0, 1800)}\n\nQuestion: ${msg.question}\nAnswer:`;
        const res = await text2TextGen(promptText, {
          max_new_tokens: 140,
          do_sample: false,
        });
        self.postMessage({
          type: 'response',
          requestId,
          ok: true,
          answer: res[0]?.generated_text ?? '',
        });
        return;
      }

      throw new Error('Generator pipeline is not initialized.');
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    self.postMessage({
      type: 'response',
      requestId,
      ok: false,
      error: message,
    });
  }
});
