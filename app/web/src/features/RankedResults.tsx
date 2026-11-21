import { useState } from "react";
import { ChevronDown } from "lucide-react";
import { Card, CardHeader } from "@/components/ui/card";
import { LiveMethodOptions } from "./LiveMethodOptions";
import type { LiveAnswer, Method, RankedHit } from "@/lib/types";

import { MatchInfo } from "./NoteInfo";
import { screenText } from "@/lib/wording";

function Passage({hit}: {hit: RankedHit}) {
  const [open, setOpen] = useState(false);
  if (!hit.passage) return <>Unavailable</>;
  const {title, text} = hit.passage;
  if (text.length <= 220) return <>{title && <strong>{title} </strong>}{text}</>;
  return <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} className="flex items-start gap-2 text-left">
    <ChevronDown size={16} aria-hidden className={open ? "shrink-0" : "shrink-0 -rotate-90"} />
    <span className={open ? "" : "line-clamp-2"}>{title && <strong>{title} </strong>}{text}</span>
  </button>;
}

function Hits({rows, exact = false}: {rows: RankedHit[]; exact?: boolean}) {
  return <div className="overflow-x-auto"><table className="data-table w-full">
    <thead><tr><th>Rank</th><th>Base row ID</th><th>Squared L2</th>{!exact && <><th>Tie-aware hit</th><th>In exact list</th></>}<th>Passage</th></tr></thead>
    <tbody>{rows.map(hit => <tr key={hit.id}><td className="num">{hit.rank}</td><td className="num">{hit.id}</td>
      <td className="num">{hit.distance.toFixed(4)}</td>{!exact && <><td>{hit.within_kth ? "Yes" : "No"}</td><td>{hit.in_exact_list ? "Yes" : "No"}</td></>}
      <td className="min-w-48 max-w-[65ch] !whitespace-normal"><Passage hit={hit} /></td></tr>)}</tbody>
  </table></div>;
}

export function RankedResults({answer}: {answer: LiveAnswer}) {
  const [expanded, setExpanded] = useState(false);
  const [method, setMethod] = useState(answer.result_default);
  const list = answer.results[method]!;
  return <Card data-testid="ranked-results">
    <CardHeader className="pb-4" title={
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
