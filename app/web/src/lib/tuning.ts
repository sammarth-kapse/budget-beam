// The same-night timed pair of Budget Beam and a tuned one-shot, copied into the groups
// file (`targets[t].groups.all.at_target[method].pair_vs_budget_beam`). The words are
// chosen from the record's verdict and its stated direction; every number is the record's.
import type { GroupRecord, PairMeasure } from "./types";
import type { Mode } from "./data";
import { screenText } from "./wording";

export const PAIRED = ["one_shot_best", "one_shot_chosen"] as const;
const CHEAPER_ABOVE_1 = /above 1 = Budget Beam is cheaper/;

const interval = (m: PairMeasure) => m.low != null && m.high != null
  ? ` (${m.low.toFixed(2)}–${m.high.toFixed(2)})` : ", no interval";

const sentence = (text: string) => {
  const t = screenText(text).trim();
  return `${t.charAt(0).toUpperCase()}${t.slice(1)}${/[.!?]$/.test(t) ? "" : "."}`;
};

/** One sentence from Budget Beam's side in the active mode, or the reason there is none. */
export function pairSentence(record: GroupRecord | undefined, mode: Mode): string {
  if (!record) return "No same-night pair with Budget Beam is in the app’s data for this target.";
  const pair = record.pair_vs_budget_beam;
  if (!pair) return sentence(record.pair_vs_budget_beam_reason ?? "No same-night pair with Budget Beam at this target");
  const m = mode === "time" ? pair.time : pair.dist;
  if (m.ratio == null) return "The same-night pair with Budget Beam has no ratio at this target.";
  const r = `${m.ratio.toFixed(2)}×`;
  const time = mode === "time";
  if (!CHEAPER_ABOVE_1.test(pair.direction)) return `Same-night pair with Budget Beam: ${r}${interval(m)}, ${m.verdict ?? "no verdict"}.`;
  if (m.verdict === "tie") return time
    ? `Timed on the same night as Budget Beam, the two are level: ${r}${interval(m)}.`
    : `Counted on the same night as Budget Beam, the two are level in distances: ${r}${interval(m)}.`;
  if (m.verdict === "win") return time
    ? `Budget Beam is ${r} faster${interval(m)} on the same night.`
    : `Budget Beam needs ${r} fewer distances${interval(m)} on the same night.`;
  if (m.verdict === "loss") return time
    ? `Budget Beam is slower on the same night: ${r}${interval(m)}, the one-shot’s time over Budget Beam’s.`
    : `Budget Beam needs more distances on the same night: ${r}${interval(m)}, the one-shot’s distances over Budget Beam’s.`;
  return time ? `Timed on the same night as Budget Beam: ${r}, no interval.`
    : `Counted on the same night as Budget Beam: ${r} in distances, no interval.`;
}
