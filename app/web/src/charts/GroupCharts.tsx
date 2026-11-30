// A query group's comparison at exactly the target (groups[g].at_target), in the published
// comparison's layout, with each method's and its reference's mean recall on the group; the
// methods with no estimate follow as a status list, out-of-range ones last.
import { memo } from "react";
import { MatchInfo, NoteInfo, TuningInfo } from "@/features/NoteInfo";
import { STYLE, type Mode } from "@/lib/data";
import type { GroupId, GroupMetric, GroupTarget, Method, Target } from "@/lib/types";
import { MATCHED, MATCH_NOTE, ruleText, screenText } from "@/lib/wording";
import { CompareTable, comparisonName, type CompareRow } from "./SpeedupChart";

/** "Not timed (…)" or "Unavailable · …": the status in words, then the record's plain reason. */
function reasonLine(status: string, detail: string) {
  const text = detail.replace(/\.$/, "");
  if (status === "not_run_for_this_graph") return /^not run for this graph/i.test(text) ? text : `not run for this graph · ${text}`;
  if (status === "not_timed") return /^not timed/i.test(text) ? `${text.charAt(0).toUpperCase()}${text.slice(1)}` : `Not timed · ${text}`;
  return status === "unavailable" ? `Unavailable · ${text}` : text;
}

/** The cost and recall in words (the pre-UI-3 group wording). Groups selected by outcome
 * have unequal recall, so no win / loss / tie verdict is given. */
export function costAndRecall(ratio: number, metric: GroupMetric, mode: Mode): string {
  const cost = mode === "time"
    ? ratio > 1 ? "faster" : ratio < 1 ? "slower" : "same time"
    : ratio > 1 ? "fewer distances" : ratio < 1 ? "more distances" : "same distances";
  const {recall_mean: recall, denominator_recall_mean: reference} = metric;
  if (recall == null || reference == null) return `${cost} · recall unavailable`;
  const difference = recall - reference;
  const change = Math.abs(difference) <= 0.001 + Number.EPSILON ? "same recall"
    : difference > 0 ? "higher recall" : "lower recall";
  return `${cost} · ${change}`;
}

export const GroupComparison = memo(function GroupComparison({block, id, target, mode, record}: {
  block: GroupTarget; id: GroupId; target: string; mode: Mode; record?: Target;
}) {
  const group = block.groups[id];
  // The same-night pairs are recorded for all test queries at equal recall; every group's tuned
  // note quotes them, scoped to all test queries.
  const pairs = block.groups.all?.at_target;
  const matchNote = block.matched.status === "available" ? (block.matched.note ?? MATCH_NOTE) : undefined;
  const rows: CompareRow[] = [];
  const missing = new Map<string, {method: Method; reason: string}[]>();
  let replayReference = false;
  for (const method of block.methods) {
    const entry = group.at_target?.[method];
    const metric = entry?.[mode];
    if (entry?.status === "available" && metric?.status === "available" && typeof metric.ratio === "number" && Number.isFinite(metric.ratio)) {
      const style = STYLE[method];
      rows.push({method, name: comparisonName(method, record), value: [metric.ratio, metric.low ?? null, metric.high ?? null],
        reading: costAndRecall(metric.ratio, metric, mode), tuned: style.tuned, recall: [metric.recall_mean, metric.denominator_recall_mean],
        extra: style.tuned ? <TuningInfo method={method} pair={pairs?.[method]} target={target} mode={mode} />
          : method === "fixed_matched" && matchNote ? <MatchInfo note={matchNote} /> : undefined,
        below: metric.interval_note ? <p className="pb-2 text-sm text-muted">{screenText(metric.interval_note)}</p> : undefined});
      continue;
    }
    let status = (entry?.status === "available" ? metric?.status : entry?.status) ?? "unavailable";
    let reason = (entry?.status === "available" ? metric?.reason : undefined) ?? entry?.reason ?? group.reason;
    if (method === "fixed_matched" && status === "not_a_curve") {
      if (block.matched.status === "available") {
        replayReference = true;
        continue;
      }
      status = "unavailable";
      reason = block.matched.reason ?? group.reason ?? "No eligible match at this target.";
    }
    if (status === "available") status = "unavailable";
    if (!missing.has(status)) missing.set(status, []);
    missing.get(status)!.push({method, reason: reason ?? "This group record has no estimate for this measure."});
  }
  const statusGroups = [...missing].sort(([a], [b]) => Number(a === "out_of_range") - Number(b === "out_of_range"));
  const reference = rows[0] && group.at_target?.[rows[0].method]?.denominator?.what;

  return <div data-testid="group-ratios" data-mode={mode}>
    {rows.length > 0 && <div className="overflow-x-auto" data-box="table-scroll">
      <CompareTable rows={rows} mode={mode} recall testId="group-plot" rowTestId="group-row" />
    </div>}
    {reference && <p className="px-6 pt-3 text-sm text-muted">Reference · {reference}.</p>}
    {statusGroups.length > 0 && <div data-testid="group-statuses" className="mx-6 mt-3 space-y-2 border-t border-line pt-2">
      {statusGroups.map(([status, list]) => <div key={status}>
        {status === "out_of_range" && <h3 className="mb-1 text-sm font-medium text-muted">Out of range</h3>}
        <ul className="grid gap-x-5 gap-y-2 sm:grid-cols-2">{list.map(({method, reason}) => {
          const detail = ruleText(reason.replace(/\s*\(vs_fixed_matched\)/g, ""), block.matched.note);
          return <li key={method} data-method={method} data-status={status} data-testid={`group-row-${method}`} className="text-sm">
            <span className="min-w-0 leading-tight">{comparisonName(method, record)}{STYLE[method].tuned && <span className="whitespace-nowrap text-muted"> · tuned<TuningInfo method={method} pair={pairs?.[method]} target={target} mode={mode} /></span>}
              <span data-testid="status-reason" className="block text-muted">{reasonLine(status, detail)}</span></span>
          </li>;
        })}</ul>
      </div>)}
    </div>}
    {replayReference && <footer data-method="fixed_matched" data-testid="group-reference" className="mx-6 mt-3 flex items-center border-t border-line pt-2 text-sm text-muted">
      Group reference · {MATCHED} <NoteInfo label="How fixed ef is matched">
        <p>{matchNote}</p><p className="mt-2">Hard, Later stop, More work or lower recall and Typical savings are defined against fixed ef at one matched list size. The comparison uses the fixed-ef reference from each method’s record.</p>
      </NoteInfo>
    </footer>}
  </div>;
});
