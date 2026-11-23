import { useEffect, useMemo, useState, type ReactNode } from "react";
import { ChevronDown, Circle, Plus, Square, Triangle } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardHeader } from "@/components/ui/card";
import { prepareWalk, WalkPlot } from "@/charts/WalkPlot";
import type { LiveAnswer, Method } from "@/lib/types";
import { readWalk, walkReason, type Walk } from "@/lib/walk";
import { targetLabel } from "@/lib/data";
import { LiveMethodOptions } from "./LiveMethodOptions";
import { MatchInfo } from "./NoteInfo";
import { StorageNote } from "./bits";

interface Props {answer: LiveAnswer; submitted: number | string}

export function SearchWalk({answer, submitted, supported, updating, className}: Props & {supported: boolean; updating?: ReactNode; className?: string}) {
  const [open, setOpen] = useState(false);
  const matched = !!answer.methods.fixed_matched?.stop;
  const fallback: Method = matched ? "fixed_matched" : "fixed";
  const [picked, setRight] = useState<Method>(fallback);
  // A refreshed answer keeps the picked method where it still has a stop.
  const right = picked !== "budget_beam" && answer.results[picked] && answer.methods[picked]?.stop ? picked : fallback;
  return <Card data-testid="search-walk" className={className}>
    <CardHeader className="pb-4" actions={updating} description={open && (typeof submitted === "string" ? submitted :
      [answer.experiment === "gist1m" ? `Image descriptor #${submitted}` : `Test query #${submitted}`, answer.query_text.text].filter(Boolean).join(" · "))} title={<button type="button" aria-expanded={open} aria-controls="walk-content"
      className="inline-flex items-center gap-2 rounded hover:text-accent" onClick={() => setOpen(!open)}>
      <ChevronDown size={16} aria-hidden className={open ? "" : "-rotate-90"} /> Search walk
    </button>} />
    {(!open || !supported) && <StorageNote note={answer.storage_note} className="mx-6 mb-4" />}
    <div id="walk-content" hidden={!open} className="space-y-4 px-6 pb-5">
      {open && (supported ? <>
        <div className="flex flex-wrap items-center gap-2"><label>Compare Budget Beam with{" "}
          <select className="query-control" value={right} onChange={e => setRight(e.target.value as Method)}>
            <LiveMethodOptions answer={answer} exclude="budget_beam" />
          </select></label>{right === "fixed_matched" && <MatchInfo note={answer.methods.fixed_matched.note} />}
          {!matched && <span className="text-sm text-muted">{walkReason(answer.methods.fixed_matched?.status ?? "Recall match unavailable.")}</span>}
        </div>
        <WalkRequest key={right} answer={answer} submitted={submitted} right={right} />
      </> : <p>Unavailable. The live engine does not supply search walks.</p>)}
    </div>
  </Card>;
}

function WalkRequest({answer, submitted, right}: Props & {right: Method}) {
  // Each result is kept with the target it was read for: a refreshed answer shows the earlier
  // walk dimmed and labelled until its own walk arrives, never as the new target's walk.
  const [result, setResult] = useState<{target: number; value: Walk | string}>();
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const abort = new AbortController();
    const target = answer.identity.target;
    readWalk(answer.identity, submitted, right, abort.signal).then(walk => {
      if (!abort.signal.aborted) setResult({target, value: walk});
    }).catch(err => {if (!abort.signal.aborted) setResult({target, value: String(err.message ?? err)});});
    return () => abort.abort();
  }, [answer.identity, submitted, right, attempt]);
  const current = result?.target === answer.identity.target;
  if (!result || (!current && typeof result.value === "string")) return <>
    <StorageNote note={answer.storage_note} /><p role="status">Loading search walk…</p>
  </>;
  if (typeof result.value === "string") return <div role="status"><StorageNote note={answer.storage_note} />Walk unavailable. {result.value}{" "}
    <Button variant="outline" onClick={() => {setResult(undefined); setAttempt(attempt + 1);}}>Retry walk</Button></div>;
  if (current) return <Comparison key={result.target} walk={result.value} right={right} />;
  return <div aria-busy="true" data-testid="walk-updating">
    <p role="status" className="text-sm text-muted">Updating the search walk for target {targetLabel(answer.identity.target)}. Showing target {targetLabel(result.target)} until it arrives.</p>
    <div className="opacity-50 motion-safe:transition-opacity"><Comparison key={result.target} walk={result.value} right={right} /></div>
  </div>;
}

function Comparison({walk, right}: {walk: Walk; right: Method}) {
  const pair = [walk.methods.budget_beam!, walk.methods[right]!];
  const last = Math.max(...pair.map(m => m.expansions?.length ?? 0));
  const [step, setStep] = useState(last);
  const scene = useMemo(() => prepareWalk(walk), [walk]);
  return <>
    <StorageNote note={walk.storage_note} />
    {walk.storage_note && <p className="text-sm text-muted">Untimed search walk in RAM.</p>}
    <p className="text-sm text-muted">{walk.projection.label}</p>
    <div className="grid gap-5 md:grid-cols-2">{pair.map(run =>
      <WalkPlot key={run.method} scene={scene} run={run} step={step} k={walk.k} />)}</div>
    <ul aria-label="Walk symbols" className="flex flex-wrap gap-x-5 gap-y-1 text-sm text-muted">
      <li className="inline-flex items-center gap-1"><Plus size={15} aria-hidden />Query</li>
      <li className="inline-flex items-center gap-1"><Circle size={14} aria-hidden />Current expansion</li>
      <li className="inline-flex items-center gap-1"><Square size={14} aria-hidden />Stop</li>
      <li className="inline-flex items-center gap-1"><Circle size={10} aria-hidden />Provisional result</li>
      <li className="inline-flex items-center gap-1"><Triangle size={14} fill="currentColor" className="text-oneshot" aria-hidden />True neighbour returned at stop</li>
    </ul>
    <div className="flex flex-wrap items-center gap-3">
      <label htmlFor="walk-step" className="tabular-nums">Expansion step {step} of {last}</label>
      <input id="walk-step" type="range" min={0} max={last} value={step} disabled={!last}
        onChange={e => setStep(e.target.valueAsNumber)} className="min-w-32 grow accent-accent" />
      <Button variant="outline" disabled={!step} onClick={() => setStep(step - 1)}>Previous</Button>
      <Button variant="outline" disabled={step === last} onClick={() => setStep(step + 1)}>Next</Button>
    </div>
  </>;
}
