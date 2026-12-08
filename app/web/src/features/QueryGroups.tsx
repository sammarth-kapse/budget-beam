import { MATCHED, screenText } from "@/lib/wording";
import { Tip, TooltipProvider } from "@/components/ui/tooltip";
import { MatchInfo } from "./NoteInfo";
import { int } from "@/lib/data";
import type { Doc, GroupsDoc, GroupId, PickName, Target } from "@/lib/types";

export type QueryGroup = "all" | PickName;

export type ResultsGroup = QueryGroup | "later_stop";
export const groupId: Record<ResultsGroup, GroupId> = {later_stop: "later_stop", all: "all", hard: "hard", loss: "more_work_or_lower_recall", easy: "easy", typical: "typical_savings"};

// One plain line per group: which test queries it holds (UI-4).
export const GROUPS = [
  { id: "all", label: "All queries", key: "a", definition: "every test query for this graph." },
  { id: "hard", label: "Hard", key: "h", definition: `Budget Beam stops after ${MATCHED} and gains recall.` },
  { id: "loss", label: "More work or lower recall", key: "l", definition: `Budget Beam loses to ${MATCHED} in distances or recall.` },
  { id: "easy", label: "Easy", key: "e", definition: "the quarter of queries plain search finishes with the fewest distances." },
  { id: "typical", label: "Typical savings", key: "t", definition: `the middle half of queries by distances saved against ${MATCHED}.` },
] as const;

const LATER_STOP = { id: "later_stop", label: "Later stop", key: "s", definition: `Budget Beam stops after ${MATCHED}, whatever the recall.` } as const;
export const RESULTS_GROUPS = [...GROUPS.slice(0, 2), LATER_STOP, ...GROUPS.slice(2)] as const;

/** Groups chosen by the outcome they compare: their ratios describe those queries only. */
export const OUTCOME_GROUPS: readonly ResultsGroup[] = ["hard", "later_stop", "loss", "typical"];
export const OUTCOME_NOTE = "Groups are chosen by outcome; ratios describe these queries, not a kind of query.";

/** "Hard: Budget Beam stops after …": a group's one line. */
export function groupLine(item: {label: string; definition: string}) {
  return `${item.label}: ${item.definition}`;
}

export function hasMatch(record: Target) {
  return record.fixed_matched?.budget_beam_in_range && record.fixed_matched.list_size != null;
}

/** Only the Hard and Loss picker pools are group sizes in the current export. */
export function groupCount(doc: Doc, record: Target, group: ResultsGroup) {
  if (group === "all") return doc.meta.n;
  if (!hasMatch(record) || !("picks" in doc.meta)) return undefined;
  if (group === "hard") return record.picks.hard?.pool ?? (record.picks.hard === null ? 0 : undefined);
  if (group === "loss") return record.picks.loss?.pool ?? record.fixed_matched.losses ?? (record.picks.loss === null ? 0 : undefined);
}

function PopulationMeans({ record, k }: { record: Target; k: number }) {
  return <div className="mt-4 overflow-x-auto">
    <table className="data-table" aria-label="Saved whole-population averages">
      <thead><tr><th scope="col">Method</th><th scope="col" className="num">Mean recall@{k}</th>
        <th scope="col" className="num">Mean distances per query</th></tr></thead>
      <tbody>{(["budget_beam", "fixed_matched"] as const).map(method => {
        const measured = method === "budget_beam" ? record.fixed_matched?.budget_beam_in_range : hasMatch(record);
        const mean = measured ? record.aggregates?.[method] : undefined;
        return <tr key={method} data-testid={`group-mean-${method}`}>
          <th scope="row" className="!bg-transparent !py-2 !text-ink">{method === "budget_beam" ? "Budget Beam" : <>{MATCHED} <MatchInfo note={record.fixed_matched?.note} /></>}</th>
          <td className="num">{mean?.recall_mean?.toFixed(4) ?? "Unavailable"}</td>
          <td className="num">{mean?.dist_mean?.toLocaleString("en-US", {maximumFractionDigits: 1}) ?? "Unavailable"}</td>
        </tr>;
      })}</tbody>
    </table>
  </div>;
}

export function QueryGroups({ doc, target, group, onChange, file }: {
  file?: GroupsDoc | null; doc: Doc; target: string; group: ResultsGroup; onChange: (group: ResultsGroup) => void;
}) {
  const record = doc.targets[target];
  const choices = file || group === "later_stop" ? RESULTS_GROUPS : GROUPS;
  const selected = choices.find(item => item.id === group)!;
  const all = group === "all";
  const stats = file?.targets[target]?.groups[groupId[group]];
  const count = file ? stats?.count : groupCount(doc, record, group);
  const title = selected.label;
  return <header className="border-b border-line px-6 pb-3" aria-label="Query group results">
    <div role="group" aria-label="Query group" className="flex max-w-full flex-wrap gap-1">
      <TooltipProvider skipDelayDuration={0}>{choices.map(item => <Tip key={item.id} content={groupLine(item)} side="bottom" delay={2000}><button aria-pressed={group === item.id}
        data-testid={`group-${item.id}`} aria-keyshortcuts={item.key.toUpperCase()}
        className="choice rounded-lg px-3 py-1.5 font-medium motion-reduce:transition-none"
        onClick={() => onChange(item.id)}>{item.label}</button></Tip>)}</TooltipProvider>
    </div>
    <div className="mt-2 flex flex-wrap items-start justify-between gap-x-6 gap-y-1">
      <div aria-live="polite" aria-atomic="true">
        <h2 className="flex flex-wrap items-baseline gap-x-3 font-semibold tracking-tight">
          <span className="text-lg">{title}</span>
          {count != null && <span className="text-accent" data-testid="group-count">
            {int(count)}{all ? " test queries" : ` of ${int(doc.meta.n)} queries`}
          </span>}
        </h2>
        <p className="max-w-[85ch] text-sm text-muted" data-testid="group-line">{groupLine(selected)}</p>
        <div className="text-sm text-muted" data-testid="group-availability">
          {count === 0 && <p>No queries in this group.</p>}
          {stats?.reason && <p>{screenText(stats.reason)}</p>}
          {!file && count == null && <p>This export doesn't include a group count.</p>}
          {!file && !hasMatch(record) && <p>{record.fixed_matched?.budget_beam_in_range
            ? "No fixed-ef list size matched Budget Beam’s mean recall."
            : "Budget Beam is outside its calibrated range at this target."} The matched comparison is unavailable.</p>}
        </div>
      </div>
      {!file && all && <details className="min-w-0 max-w-full text-sm">
        <summary className="w-fit cursor-pointer rounded py-1 font-medium text-muted hover:text-ink">Whole-population averages</summary>
        <PopulationMeans record={record} k={doc.meta.k} />
      </details>}
    </div>
  </header>;
}
