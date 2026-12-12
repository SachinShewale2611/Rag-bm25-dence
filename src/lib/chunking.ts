import type {
  ChunkingConfig,
  CorpusDocument,
  DocumentChunk,
} from '../types/rag';

export function estimateTokens(text: string): number {
  const words = text.trim().split(/\s+/).filter(Boolean).length;
  return Math.max(1, Math.round(words * 1.32));
}

function splitFixed(
  doc: CorpusDocument,
  chunkSize: number,
  chunkOverlap: number
): Omit<DocumentChunk, 'globalIndex'>[] {
  const text = doc.content.trim();
  if (!text) return [];

  const safeSize = Math.max(80, chunkSize);
  const safeOverlap = Math.min(Math.max(0, chunkOverlap), Math.floor(safeSize * 0.6));
  const step = Math.max(20, safeSize - safeOverlap);

  const chunks: Omit<DocumentChunk, 'globalIndex'>[] = [];
  let start = 0;
  let indexInDoc = 0;

  while (start < text.length) {
    let end = Math.min(text.length, start + safeSize);

    // Try not to cut mid-word if we aren't at the end of the document
    if (end < text.length) {
      const nextSpace = text.lastIndexOf(' ', end);
      if (nextSpace > start + Math.floor(safeSize * 0.65)) {
        end = nextSpace;
      }
    }

    const slice = text.slice(start, end).trim();
    if (slice.length > 0) {
      const overlapChars =
        indexInDoc === 0 ? 0 : Math.max(0, chunks[indexInDoc - 1].endOffset - start);
      chunks.push({
        id: `${doc.id}#c${indexInDoc + 1}`,
        docId: doc.id,
        docTitle: doc.title,
        docCategory: doc.category,
        indexInDoc,
        text: slice,
        startOffset: start,
        endOffset: end,
        overlapChars,
        tokenEstimate: estimateTokens(slice),
      });
      indexInDoc += 1;
    }

    if (end >= text.length) break;
    start = Math.max(start + 1, end - safeOverlap);
    if (start >= text.length) break;
    // Prevent infinite loops on pathological whitespace
    if (step > 0 && chunks.length > 400) break;
  }

  return chunks;
}

function recursiveSplitUnits(text: string, maxLen: number, separators: string[]): string[] {
  if (text.length <= maxLen || separators.length === 0) {
    return [text];
  }

  const [sep, ...restSeps] = separators;
  const parts = sep === '' ? Array.from(text) : text.split(sep);

  if (parts.length === 1) {
    return recursiveSplitUnits(text, maxLen, restSeps);
  }

  const out: string[] = [];
  let buffer = '';

  for (const part of parts) {
    const candidate = buffer ? `${buffer}${sep}${part}` : part;
    if (candidate.length <= maxLen) {
      buffer = candidate;
    } else {
      if (buffer.trim()) out.push(buffer.trim());
      if (part.length > maxLen) {
        out.push(...recursiveSplitUnits(part, maxLen, restSeps));
        buffer = '';
      } else {
        buffer = part;
      }
    }
  }

  if (buffer.trim()) out.push(buffer.trim());
  return out;
}

function splitRecursive(
  doc: CorpusDocument,
  chunkSize: number,
  chunkOverlap: number
): Omit<DocumentChunk, 'globalIndex'>[] {
  const text = doc.content.trim();
  if (!text) return [];

  const safeSize = Math.max(100, chunkSize);
  const safeOverlap = Math.min(Math.max(0, chunkOverlap), Math.floor(safeSize * 0.5));

  const rawUnits = recursiveSplitUnits(text, safeSize, ['\n\n', '\n', '. ', ' ']);
  const chunks: Omit<DocumentChunk, 'globalIndex'>[] = [];
  let cursor = 0;

  for (let i = 0; i < rawUnits.length; i += 1) {
    const baseUnit = rawUnits[i].trim();
    if (!baseUnit) continue;

    let combinedText = baseUnit;
    let overlapChars = 0;

    if (i > 0 && safeOverlap > 0) {
      const prevText = chunks[chunks.length - 1]?.text ?? '';
      if (prevText.length > 0) {
        let tail = prevText.slice(Math.max(0, prevText.length - safeOverlap));
        const firstSpace = tail.indexOf(' ');
        if (firstSpace > 0 && firstSpace < tail.length - 12) {
          tail = tail.slice(firstSpace + 1);
        }
        tail = tail.trim();
        if (tail.length > 0 && !baseUnit.startsWith(tail)) {
          combinedText = `${tail} ${baseUnit}`;
          overlapChars = tail.length;
        }
      }
    }

    const foundAt = text.indexOf(baseUnit.slice(0, Math.min(32, baseUnit.length)), Math.max(0, cursor - 40));
    const startOffset = foundAt >= 0 ? foundAt : cursor;
    const endOffset = Math.min(text.length, startOffset + baseUnit.length);
    cursor = endOffset;

    chunks.push({
      id: `${doc.id}#c${chunks.length + 1}`,
      docId: doc.id,
      docTitle: doc.title,
      docCategory: doc.category,
      indexInDoc: chunks.length,
      text: combinedText,
      startOffset: Math.max(0, startOffset - overlapChars),
      endOffset,
      overlapChars,
      tokenEstimate: estimateTokens(combinedText),
    });
  }

  return chunks;
}

function splitMarkdown(
  doc: CorpusDocument,
  chunkSize: number,
  chunkOverlap: number
): Omit<DocumentChunk, 'globalIndex'>[] {
  const text = doc.content.trim();
  if (!text) return [];

  const lines = text.split('\n');
  const sections: { heading: string; body: string; offset: number }[] = [];
  let currentHeading = doc.title;
  let currentLines: string[] = [];
  let sectionStart = 0;
  let runningOffset = 0;

  for (const line of lines) {
    const headingMatch = line.match(/^(#{1,3})\s+(.+)$/);
    if (headingMatch) {
      if (currentLines.join('\n').trim().length > 0) {
        sections.push({
          heading: currentHeading,
          body: currentLines.join('\n').trim(),
          offset: sectionStart,
        });
      }
      currentHeading = headingMatch[2].trim();
      currentLines = [line];
      sectionStart = runningOffset;
    } else {
      currentLines.push(line);
    }
    runningOffset += line.length + 1;
  }

  if (currentLines.join('\n').trim().length > 0) {
    sections.push({
      heading: currentHeading,
      body: currentLines.join('\n').trim(),
      offset: sectionStart,
    });
  }

  const chunks: Omit<DocumentChunk, 'globalIndex'>[] = [];
  const safeSize = Math.max(120, chunkSize);
  const safeOverlap = Math.min(Math.max(0, chunkOverlap), Math.floor(safeSize * 0.45));

  for (const sec of sections) {
    if (sec.body.length <= safeSize) {
      chunks.push({
        id: `${doc.id}#c${chunks.length + 1}`,
        docId: doc.id,
        docTitle: doc.title,
        docCategory: doc.category,
        indexInDoc: chunks.length,
        heading: sec.heading,
        text: sec.body,
        startOffset: sec.offset,
        endOffset: sec.offset + sec.body.length,
        overlapChars: 0,
        tokenEstimate: estimateTokens(sec.body),
      });
    } else {
      const subDoc: CorpusDocument = { ...doc, content: sec.body };
      const subChunks = splitRecursive(subDoc, safeSize, safeOverlap);
      for (const sc of subChunks) {
        chunks.push({
          ...sc,
          id: `${doc.id}#c${chunks.length + 1}`,
          indexInDoc: chunks.length,
          heading: sec.heading,
          startOffset: sec.offset + sc.startOffset,
          endOffset: sec.offset + sc.endOffset,
        });
      }
    }
  }

  return chunks;
}

export function chunkCorpus(
  documents: CorpusDocument[],
  config: ChunkingConfig
): DocumentChunk[] {
  const allChunks: DocumentChunk[] = [];

  for (const doc of documents) {
    let docChunks: Omit<DocumentChunk, 'globalIndex'>[];
    if (config.strategy === 'fixed') {
      docChunks = splitFixed(doc, config.chunkSize, config.chunkOverlap);
    } else if (config.strategy === 'markdown') {
      docChunks = splitMarkdown(doc, config.chunkSize, config.chunkOverlap);
    } else {
      docChunks = splitRecursive(doc, config.chunkSize, config.chunkOverlap);
    }

    for (const chunk of docChunks) {
      allChunks.push({
        ...chunk,
        globalIndex: allChunks.length,
      });
    }
  }

  return allChunks;
}
