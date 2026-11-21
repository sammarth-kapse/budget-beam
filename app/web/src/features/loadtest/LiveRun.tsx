import { useEffect, useRef, useState } from "react";
import { Card, CardHeader } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { useStore } from "@/lib/store";
import { labelOf } from "@/lib/data";
import { HttpError, request, root, type Job } from "./data";
import { RunMeasures } from "./Measurements";

export function LiveRun({experiment}: {experiment: string}) {
  const {server, engine} = useStore();
  const [job, setJob] = useState<Job | null>(null);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState("");
  const [pollError, setPollError] = useState("");
  const lock = useRef(false);
  const active = job?.status === "queued" || job?.status === "running";
  const jobUrl = job && root+"/live/"+encodeURIComponent(job.job);
  const unavailable = engine === "off" ? "Live search is off." : !server ? "Checking the live engine…"
    : server.loading ? "Loading "+labelOf(server.loading) : server.loaded !== experiment ? "Load "+labelOf(experiment)+" in Live Search to start a run."
    : !server.info?.capabilities?.loadtest_live ? "This engine does not support live load tests." : "";

  useEffect(() => {
    if (!active || !jobUrl || sending) return;
    const controller = new AbortController();
    let timer: number;
    async function poll() {
      try {
        const next = await request<Job>(jobUrl!, {signal: controller.signal});
        if (controller.signal.aborted) return;
        setPollError("");
        setJob(next);
        if (next.status !== "queued" && next.status !== "running") return;
      } catch (err) {
        if (controller.signal.aborted) return;
        setPollError(String(err));
        if (err instanceof HttpError && [404,503].includes(err.status)) { setJob(null); return; }
      }
      timer = window.setTimeout(poll, 750);
    }
    timer = window.setTimeout(poll, 450);
    return () => { controller.abort(); clearTimeout(timer); };
  }, [active, jobUrl, sending]);

  async function send(stop: boolean) {
    if (lock.current || (stop ? !active || job?.stop_requested : active || !!unavailable)) return;
    lock.current = true;
    setSending(true); setError(""); setPollError("");
    if (!stop) setJob(null);
    try {
      const next = await request<Job>(stop ? jobUrl+"/stop" : root+"/live", stop ? {method: "POST"} : {
        method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({experiment}),
      });
      setJob(next);
    } catch (err) {
      setError(String(err));
      if (stop && err instanceof HttpError && err.status === 404) setJob(null);
    } finally { lock.current = false; setSending(false); }
  }
  return <Card aria-label="Small live run">
    <CardHeader title="Small live run" description={job?.label ?? "live, this laptop, a few seconds, not a quiet machine"}
      actions={active ? <Button variant="outline" disabled={sending || job.stop_requested} onClick={() => send(true)}>Stop</Button> :
        <Button disabled={sending || !!unavailable} onClick={() => send(false)}>Start live run</Button>}/>
    <div className="px-6 pb-5 pt-3 space-y-3">
      {!active && unavailable && <p className="load-note">{unavailable}</p>}
      {(error || pollError) && <p role="alert">{error || pollError}</p>}
      {job && <>
        <p role="status">{labelOf(job.experiment)} · {job.job} · {job.status} · {job.phase}
          {active && job.stop_requested && " · Stopping after the current run"}{job.reason && " · "+job.reason}</p>
        {active && <progress className="w-full accent-accent" aria-label="Live run progress" value={job.progress} max={1}/>}
        {(job.status === "complete" || job.status === "stopped") && job.result && <>
          {job.result.live && <p>Machine looked busy · {job.result.live.machine_looked_busy ? "Yes" : "No"} {job.result.live.busy_because.join(", ")}</p>}
          <RunMeasures key={job.job} run={job.result}/>
        </>}
      </>}
    </div>
  </Card>;
}
