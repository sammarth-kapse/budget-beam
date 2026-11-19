import type { Recorded as Rec, Ratio, Target } from "./types";
import { ratioText } from "./data";

interface Line {
  id: string;
  what: string;
  ratio?: Ratio;
  verdict?: string | null;
  source?: Rec;
  tuned?: boolean;
  status?: string;
  best?: boolean;
}

const DEFAULT_RIVALS = new Set(["one_shot", "one_shot_staged", "recall_target", "patience"]);

function provenance(r: Rec): string {
  const made = r.git_sha ?? "?";
  const into = r.committed_in ?? "not committed";
  const step = r.path.replace(/^results\/[^/]+\//, "").split("/").slice(0, -1).join("/");
  return `${step}\nmade ${made}, committed ${into}${r.uncommitted || r.git_dirty ? " · DIRTY" : ""}`;
}

/** Every line copied from the export's `recorded` block for this target: values, intervals,
 * verdicts and commits as the records hold them. No ratio is computed here. */
export function recordedLines(t: Target): Line[] {
  const rec = t.recorded;
  const lines: Line[] = [];
  const pb = rec.pareto_budget_beam;
  if (!pb || pb.path === "none") lines.push({ id: "pareto", what: "time over the fastest plain search" });
  else lines.push({
    id: "pareto", what: `time over the fastest plain search (${pb.baseline ?? "?"})`, source: pb,
    ratio: pb.time_speedup ?? null, verdict: pb.verdicts?.time_speedup_vs_plain?.[pb.baseline ?? ""] ?? null,
  });
  const vr = rec.pareto_vs_rule_seconds;
  if (!vr || vr.path === "none") lines.push({ id: "vs_rule", what: "vs each other stopping rule" });
  else for (const [rival, ratio] of Object.entries(vr.vs_each_rule ?? { [vr.rival ?? "?"]: vr.ratio ?? null })) {
    lines.push({
      id: `vs_${rival}`, what: `vs ${rival}`, source: vr, ratio,
      verdict: vr.verdicts?.vs_each_rule?.[rival] ?? (rival === vr.rival ? vr.verdict : null),
      best: rival === vr.rival,
    });
  }
  const any = rec.tuned_pairs_v1_vs_any_rule_seconds;
  const cap256 = rec.tuned_pairs_v1_vs_one_shot_cap256_seconds;
  if (any && any.path !== "none" && any.vs_each_rule) {
    for (const [rival, ratio] of Object.entries(any.vs_each_rule)) {
      if (DEFAULT_RIVALS.has(rival)) continue;  // the pareto lines above hold the default rivals
      lines.push({ id: `tuned_${rival}`, what: `vs ${rival}`, source: any, ratio, tuned: true,
        verdict: any.verdicts?.vs_each_rule?.[rival] ?? null });
    }
  } else if (cap256 && cap256.path !== "none") {
    lines.push({ id: "tuned_one_shot_cap256", what: "vs one_shot_cap256", source: cap256,
      ratio: cap256.ratio ?? null, verdict: cap256.verdict, tuned: true });
  } else lines.push({ id: "tuned_pairs", what: "vs one_shot_cap256 and one_shot_grid10", tuned: true });
  const chosen = rec.caps_timed_v1_vs_one_shot_chosen_seconds;
  if (!chosen || chosen.path === "none") lines.push({ id: "chosen", what: "vs one_shot at its half-A cap", tuned: true });
  else lines.push({ id: "chosen", what: `vs ${chosen.rival ?? "one_shot"} (half-A cap ${chosen.chosen_cap ?? "none"})`, source: chosen,
    ratio: chosen.ratio ?? null, verdict: chosen.verdict, status: chosen.status, tuned: true });
  const best = rec.caps_timed_v1_vs_one_shot_best_seconds;
  if (!best || best.path === "none") lines.push({ id: "best", what: "vs one_shot_best (R1's strongest one-shot)", tuned: true });
  else lines.push({ id: "best", what: `vs ${best.rival ?? `one_shot_best (${best.best_row}, cap ${best.best_cap})`}`,
    source: best, ratio: best.ratio ?? null, verdict: best.verdict, status: best.best_status, tuned: true });
  return lines;
}

export function RecordedPanel({ t, target }: { t: Target; target: string }) {
  const lines = recordedLines(t);
  const span = new Map<number, number>();  // first row of each record -> rows it spans
  lines.forEach((l, i) => {
    const prev = i > 0 ? lines[i - 1].source : undefined;
    if (l.source && prev && prev.path === l.source.path) {
      let first = i - 1;
      while (!span.has(first)) first--;
      span.set(first, span.get(first)! + 1);
    } else span.set(i, 1);
  });
  return (
    <div className="recorded" data-testid="recorded">
      <div className="recorded-head">
        Recorded at {Number(target).toFixed(2)}: time at equal mean recall, half B ·
        ratio = rival's time / Budget Beam's, above 1: Budget Beam faster
      </div>
      <table><tbody>
        {lines.map((l, i) => (
          <tr key={l.id} data-testid={`recorded-${l.id}`} className={`${l.source ? "" : "none"}${span.has(i) ? " first" : ""}`}>
            <td className="what">{l.what}{l.tuned && <span className="tag">tuned</span>}{l.best && <span className="tag">best other</span>}</td>
            {l.source ? (
              <>
                <td className="num">{l.ratio === null || l.ratio === undefined
                  ? (l.status && l.status !== "timed" ? l.status : "out of range") : ratioText(l.ratio)}</td>
                <td className={`verdict v-${l.verdict ?? "none"}`}>{l.verdict ?? "–"}</td>
              </>
            ) : (
              <td colSpan={2} className="num">no record</td>
            )}
            {span.has(i) && <td className="prov" rowSpan={span.get(i)}>{l.source ? provenance(l.source) : ""}</td>}
          </tr>
        ))}
      </tbody></table>
    </div>
  );
}
