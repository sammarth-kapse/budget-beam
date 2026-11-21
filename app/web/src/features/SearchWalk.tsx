import { useEffect, useMemo, useState } from "react";
import { ChevronDown, Circle, Plus, Square, Triangle } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardHeader } from "@/components/ui/card";
import { prepareWalk, WalkPlot } from "@/charts/WalkPlot";
import type { LiveAnswer, Method } from "@/lib/types";
import { readWalk, walkReason, type Walk } from "@/lib/walk";
import { LiveMethodOptions } from "./LiveMethodOptions";
import { MatchInfo } from "./NoteInfo";

interface Props {answer: LiveAnswer; submitted: number | string}

export function SearchWalk({answer, submitted, supported}: Props & {supported: boolean}) {
  const [open, setOpen] = useState(false);
  const matched = !!answer.methods.fixed_matched?.stop;
  const [right, setRight] = useState<Method>(matched ? "fixed_matched" : "fixed");
  return <Card data-testid="search-walk">
    <CardHeader className="pb-4" description={open && (typeof submitted === "string" ? submitted :
      [answer.experiment === "gist1m" ? `Image descriptor #${submitted}` : `Test query #${submitted}`, answer.query_text.text].filter(Boolean).join(" · "))} title={<button type="button" aria-expanded={open} aria-controls="walk-content"
      className="inline-flex items-center gap-2 rounded hover:text-accent" onClick={() => setOpen(!open)}>
      <ChevronDown size={16} aria-hidden className={open ? "" : "-rotate-90"} /> Search walk
    </button>} />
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
  const [result, setResult] = useState<Walk | string>();
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const abort = new AbortController();
    readWalk(answer.identity, submitted, right, abort.signal).then(walk => {
      if (!abort.signal.aborted) setResult(walk);
    }).catch(err => {if (!abort.signal.aborted) setResult(String(err.message ?? err));});
    return () => abort.abort();
  }, [answer.identity, submitted, right, attempt]);
  if (!result) return <p role="status">Loading search walk…</p>;
  if (typeof result === "string") return <div role="status">Walk unavailable. {result}{" "}
    <Button variant="outline" onClick={() => {setResult(undefined); setAttempt(attempt + 1);}}>Retry walk</Button></div>;
  return <Comparison walk={result} right={right} />;
}

function Comparison({walk, right}: {walk: Walk; right: Method}) {
  const pair = [walk.methods.budget_beam!, walk.methods[right]!];
  const last = Math.max(...pair.map(m => m.expansions?.length ?? 0));
  const [step, setStep] = useState(last);
  const scene = useMemo(() => prepareWalk(walk), [walk]);
  return <>
    <p className="text-sm text-muted">{walk.projection.label}</p>
    <div className="grid gap-5 md:grid-cols-2">{pair.map(run =>
      <WalkPlot key={run.method} scene={scene} run={run} step={step} k={walk.k} />)}</div>
    <ul aria-label="Walk symbols" className="flex flex-wrap gap-x-5 gap-y-1 text-sm text-muted">
      <li className="inline-flex items-center gap-1"><Plus size={15} aria-hidden />Query</li>
      <li className="inline-flex items-center gap-1"><Circle size={14} aria-hidden />Current expansion</li>
      <li className="inline-flex items-center gap-1"><Square size={14} aria-hidden />Stop</li>
      <li className="inline-flex items-center gap-1"><Triangle size={14} fill="currentColor" className="text-oneshot" aria-hidden />True neighbour returned at stop</li>
      <li className="inline-flex items-center gap-1"><Circle size={12} fill="currentColor" aria-hidden />Other returned result</li>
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
