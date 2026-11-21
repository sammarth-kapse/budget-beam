// The same-night timed pair of Budget Beam and the best tuned one-shot, as the export names
// it. The export carries the pair record's path and provenance, not its ratio, so a ratio is
// shown only for a record whose committed value is quoted here.
import type { Source, Target } from "./types";

/** Ratios quoted from committed pair records, keyed by the record path the export lists. */
const LEVEL: Record<string, string> = {
  // ratio [0.99968, 0.96750, 1.03087], verdict tie
  "results/msmarco1m/tuned/caps_timed/v1_vs_one_shot_best_0.95_seconds.json": "1.00× (0.97–1.03)",
};

export interface PairNote { text: string; quoted: boolean; source?: Source }

export function pairNote(record: Target | undefined): PairNote {
  const row = record?.recorded?.rows.find(r => r.method === "one_shot_best");
  const source = row?.sources.find(s => s.kind === "tuned_caps_timed_best" && s.found);
  if (!row?.time?.ratio || !source) return {text: "No same-night pair with Budget Beam at this target.", quoted: false};
  const level = LEVEL[source.path];
  if (level) return {text: `Timed on the same night as Budget Beam, the two are level: ${level}.`, quoted: true, source};
  return {text: "A same-night timed pair with Budget Beam is recorded at this target; its ratio is not in the app’s data.", quoted: false, source};
}
