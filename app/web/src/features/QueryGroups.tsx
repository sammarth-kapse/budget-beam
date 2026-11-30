import { MATCHED, POPULATION, screenText } from "@/lib/wording";
import { Tip, TooltipProvider } from "@/components/ui/tooltip";
import { MatchInfo } from "./NoteInfo";
import { int } from "@/lib/data";
import type { Doc, GroupsDoc, GroupId, PickName, Target } from "@/lib/types";
import { StorageNote } from "./bits";

export type QueryGroup = "all" | PickName;

export type ResultsGroup = QueryGroup | "later_stop";
export const groupId: Record<ResultsGroup, GroupId> = {later_stop: "later_stop", all: "all", hard: "hard", loss: "more_work_or_lower_recall", easy: "easy", typical: "typical_savings"};

export const GROUPS = [
  { id: "all", label: "All queries", key: "a", definition: `All ${POPULATION} for this graph.` },
  { id: "hard", label: "Hard", key: "h", definition: "Budget Beam searched longer and found more true neighbours than fixed ef (matched)." },
  { id: "loss", label: "More work or lower recall", key: "l", definition: "Budget Beam computed more distances, retrieved fewer true neighbours, or did both compared with fixed ef (matched). Each query counts once." },
  { id: "easy", label: "Easy", key: "e", definition: "The quarter of queries needing the fewest plain-search distances to reach their best recorded recall. Ties are ordered by test index." },
  { id: "typical", label: "Typical savings", key: "t", definition: "The middle half of queries by distances saved against fixed ef (matched)." },
] as const;

export const LEGACY_GROUPS = GROUPS.map(item => ({
  ...item,
  definition: item.id === "easy" ? "The saved example with the fewest Budget Beam distances."
    : item.id === "typical" ? "The saved example with the median distances saved against fixed ef (matched)." : item.definition,
}));

const LATER_STOP = { id: "later_stop", label: "Later stop", key: "s", definition: "Budget Beam stops at a larger list size than fixed ef (matched), regardless of recall." } as const;
export const RESULTS_GROUPS = [...GROUPS.slice(0, 2), LATER_STOP, ...GROUPS.slice(2)] as const;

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

export function QueryGroups({ doc, target, group, onChange, file, storageNote }: {
  file?: GroupsDoc | null; doc: Doc; target: string; group: ResultsGroup; onChange: (group: ResultsGroup) => void; storageNote?: string;
}) {
  const record = doc.targets[target];
  const choices = file ? RESULTS_GROUPS : group === "later_stop"
    ? [...LEGACY_GROUPS.slice(0, 2), LATER_STOP, ...LEGACY_GROUPS.slice(2)]
    : LEGACY_GROUPS;
  const selected = choices.find(item => item.id === group)!;
  const all = group === "all";
  const stats = file?.targets[target]?.groups[groupId[group]];
  const count = file ? stats?.count : groupCount(doc, record, group);
  const representative = group === "easy" || group === "typical";
  const title = stats ? selected.label : representative ? (group === "easy" ? "Easy example" : "Typical example") : selected.label;
  return <header className="border-b border-line px-6 pb-3" aria-label="Query group results">
    <StorageNote note={storageNote} className="mb-3" />
    <div role="group" aria-label="Query group" className="flex max-w-full flex-wrap gap-1">
      <TooltipProvider skipDelayDuration={0}>{choices.map(item => <Tip key={item.id} content={item.definition} side="bottom" delay={2000}><button aria-pressed={group === item.id}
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
        <p className="max-w-[85ch] text-sm text-muted">{selected.definition}</p>
        <div className="text-sm text-muted" data-testid="group-availability">
          {count === 0 && <p>No queries in this group.</p>}
          {stats?.reason && <p>{screenText(stats.reason)}</p>}
          {!file && count == null && (representative || hasMatch(record) || all) && <p>This export doesn't include a group count.</p>}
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
    <a href="#published-benchmark" className={`${file ? "" : "results-benchmark-link"} mt-2 inline-block rounded text-sm text-muted underline hover:text-ink`}>
      Jump to published benchmark
    </a>
  </header>;
}
