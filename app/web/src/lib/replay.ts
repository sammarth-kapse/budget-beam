import { responseReason } from "./data";
import type { Doc, EmbeddingNotes, Query } from "./types";

export type Replay = Query & {meta?: EmbeddingNotes & {experiment: string; test_index: number; label: string; note?: string; probe_note?: string; date?: string}};

export async function readReplay(doc: Doc, id: number, target: string, signal: AbortSignal): Promise<Replay> {
  const exp = doc.meta.experiment;
  const base = `/data/replays/${exp}`;
  const res = await fetch(`${base}/${id}.json`, {signal});
  let query: Replay | undefined;
  if (res.ok) {
    query = await res.json() as Replay;
    if (query.meta?.experiment !== exp || query.meta.test_index !== id || query.test_index !== id) {
      throw new Error("The replay belongs to a different experiment or test query.");
    }
  } else {
    if (res.status === 404) query = doc.queries?.find(q => q.test_index === id);
    if (!query) {
      throw new Error(await responseReason(res, `Replay request returned HTTP ${res.status}.`));
    }
  }
  let encoding = doc.meta.path_encoding;
  if (!encoding) {
    const index = await fetch(`${base}/index.json`, {signal});
    if (!index.ok) throw new Error(await responseReason(index, `Replay index returned HTTP ${index.status}.`));
    const metadata = await index.json();
    if (metadata.experiment && metadata.experiment !== exp) throw new Error("The replay index belongs to a different experiment.");
    encoding = metadata.path_encoding;
  }
  if (!encoding?.includes("hits as [[L, hits]] change points") || !encoding.includes("cumulative sum decodes")) {
    throw new Error("Missing or unsupported path encoding.");
  }
  if (!query.path?.ndist?.length || !query.path.hits || !query.checkpoints?.dist?.length ||
      !query.checkpoints.best || !query.checkpoints.hits || !query.rules?.[target] || typeof query.decisions?.[target] !== "string") {
    throw new Error("The saved path, stops or decisions are missing for this target.");
  }
  return query;
}
