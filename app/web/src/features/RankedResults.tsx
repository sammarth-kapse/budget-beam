import { useState, type ReactNode } from "react";
import { ChevronDown } from "lucide-react";
import { Card, CardHeader } from "@/components/ui/card";
import { LiveMethodOptions } from "./LiveMethodOptions";
import type { LiveAnswer, Method, RankedHit } from "@/lib/types";

import { MatchInfo } from "./NoteInfo";
import { screenText } from "@/lib/wording";

/** Every row reserves the chevron's column, so short and long passages start at one x. */
function Passage({hit}: {hit: RankedHit}) {
  const [open, setOpen] = useState(false);
  const slot = <span aria-hidden="true" className="w-4 shrink-0" />;
  if (!hit.passage) return <div className="flex items-start gap-2">{slot}<span data-testid="passage-text">Unavailable</span></div>;
  const {title, text} = hit.passage;
  if (text.length <= 220) return <div className="flex items-start gap-2">{slot}
    <span data-testid="passage-text">{title && <strong>{title} </strong>}{text}</span></div>;
  return <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} className="flex items-start gap-2 rounded text-left">
    <ChevronDown size={16} aria-hidden className={open ? "mt-0.5 w-4 shrink-0" : "mt-0.5 w-4 shrink-0 -rotate-90"} />
    <span data-testid="passage-text" className={open ? "" : "line-clamp-2"}>{title && <strong>{title} </strong>}{text}</span>
  </button>;
}

function Hits({rows, exact = false}: {rows: RankedHit[]; exact?: boolean}) {
  return <div className="overflow-x-auto"><table className="data-table w-full" data-testid={exact ? "exact-table" : "ranked-table"}>
    <thead><tr><th className="num">Rank</th><th className="num">Base row ID</th><th className="num">Squared L2</th>{!exact && <><th>Tie-aware hit</th><th>In exact list</th></>}<th><span className="pl-6">Passage</span></th></tr></thead>
    <tbody>{rows.map(hit => <tr key={hit.id}><td className="num">{hit.rank}</td><td className="num">{hit.id}</td>
      <td className="num">{hit.distance.toFixed(4)}</td>{!exact && <><td>{hit.within_kth ? "Yes" : "No"}</td><td>{hit.in_exact_list ? "Yes" : "No"}</td></>}
      <td className="min-w-48 max-w-[65ch] !whitespace-normal"><Passage hit={hit} /></td></tr>)}</tbody>
  </table></div>;
}

export function RankedResults({answer, updating, className}: {answer: LiveAnswer; updating?: ReactNode; className?: string}) {
  const [expanded, setExpanded] = useState(false);
  const [picked, setMethod] = useState(answer.result_default);
  // A refreshed answer keeps the picked method where it still has a list.
  const method = answer.results[picked] ? picked : answer.result_default;
  const list = answer.results[method]!;
  return <Card data-testid="ranked-results" className={className}>
    <CardHeader className="pb-4" actions={updating} title={
      <button type="button" aria-expanded={expanded} aria-controls="live-ranked-results"
        onClick={() => setExpanded(value => !value)} className="inline-flex items-center gap-2 rounded text-left hover:text-accent">
        <ChevronDown size={16} aria-hidden="true" className={expanded ? "" : "-rotate-90"} />
        Ranked results
      </button>
    } description={answer.query_text.text ?? screenText(answer.query_text.reason ?? "")} />
    <div id="live-ranked-results" hidden={!expanded}>
      <div className="flex flex-wrap items-center gap-2 px-6">
        <label>Method <select className="query-control" value={method} onChange={e => setMethod(e.target.value as Method)}>
          <LiveMethodOptions answer={answer} />
        </select></label>
        {method === "fixed_matched" && <MatchInfo note={answer.methods.fixed_matched?.note} />}
      </div>
      <p className="px-6 py-3 text-sm text-muted">{list.hits} of {list.k} tie-aware hits · recall {list.recall.toFixed(2)} · list size {list.stop}.
        {" "}Ties at the exact cutoff count toward recall. {answer.text.status !== "available" && screenText(answer.text.reason ?? "Some passages have no text.")}</p>
      {!answer.results.fixed_matched && <p className="px-6 pb-3 text-sm text-muted">{screenText(answer.methods.fixed_matched?.status ?? "")}</p>}
      <Hits rows={list.list} />
      <details className="px-6 py-4"><summary className="cursor-pointer font-medium">Exact nearest by vector</summary>
        <p className="py-2 text-sm text-muted">Exact top {answer.exact.k} · squared L2 cutoff {answer.exact.kth_distance.toFixed(4)}</p>
        <Hits exact rows={answer.exact.list} />
      </details>
    </div>
  </Card>;
}
