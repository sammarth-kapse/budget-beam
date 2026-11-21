import { useState } from "react";
import { Card, CardHeader } from "@/components/ui/card";
import { Segmented } from "@/components/ui/toggle-group";
import { TopBar, PageBody } from "@/components/AppShell";
import { useResource, root, type Listing, type Run, type Recorded } from "@/features/loadtest/data";
import { RunMeasures, QuietMeasures } from "@/features/loadtest/Measurements";
import { LiveRun } from "@/features/loadtest/LiveRun";

function StoredRun({experiment, rows}: {experiment: string; rows: Listing[]}) {
  const [picked, setPicked] = useState("");
  const row = rows.find(r => r.run_id === picked) ?? rows.find(r => r.default);
  const result = useResource<Run>(row && root+"/runs/"+encodeURIComponent(experiment)+"/"+encodeURIComponent(row.run_id));
  const run = result?.data;
  return <>
    <CardHeader title="Stored run" description={run?.labels.source ?? "this laptop, real load"}
      actions={rows.length > 0 && <label className="load-field">Run<select aria-label="Run" value={row?.run_id ?? ""} onChange={e => setPicked(e.target.value)}>
        {!row && <option value="">Select a run</option>}{rows.map(r => <option key={r.run_id} value={r.run_id}>{r.run_id} · {r.status}</option>)}</select></label>}/>
    <div className="px-6 pb-5 pt-3">{!row ? <p>{rows.length ? "No default run yet. Select a listed run." : "No run yet"}</p> :
      <>
        {(run?.status_reason || row.status_reason) && <p role="status">{run?.status_reason ?? row.status_reason}</p>}
        {run ? <RunMeasures key={row.run_id} run={run}/> : <p role="status">{result?.error ?? "Loading run…"}</p>}
      </>}</div>
  </>;
}
export function LoadTestPage() {
  const [experiment, setExperiment] = useState("msmarco1m");
  const list = useResource<{runs: Listing[]}>(root+"/runs");
  const archive = useResource<{experiments: Recorded[]; label: string; how: string}>(root+"/recorded");
  const block = archive?.data?.experiments.find(e => e.experiment === experiment);
  return <div data-testid="page-load-test" className="load-page">
    <TopBar title="Load test"><span className="text-muted">engine only, no web server</span>
      <Segmented label="Dataset" value={experiment} onChange={setExperiment} items={[{value:"msmarco1m",label:"MS MARCO"},{value:"gist1m",label:"GIST1M"}]}/></TopBar>
    <PageBody>
      <Card aria-label="Stored run">{list?.data ? <StoredRun key={experiment} experiment={experiment} rows={list.data.runs.filter(r => r.exp === experiment)}/> :
        <><CardHeader title="Stored run" description="this laptop, real load"/><p role="status" className="px-6 py-4">{list?.error ?? "Loading runs…"}</p></>}</Card>
      <Card aria-label="Recorded quiet run"><CardHeader title="Recorded timetable" description={archive?.data?.label ?? "recorded, quiet machine (quiet run 2, Nov 15)"}/>
        <div className="px-6 pb-5 pt-3">{block ? <><QuietMeasures key={experiment} block={block}/><p className="load-note mt-3">{archive?.data?.how}</p></> :
          <p role="status">{archive?.error ?? (archive?.data ? "No recorded measurements for this dataset." : "Loading records…")}</p>}</div></Card>
      <LiveRun experiment={experiment}/>
    </PageBody>
  </div>;
}
