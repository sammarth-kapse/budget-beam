import { useState } from "react";
import { Card, CardHeader } from "@/components/ui/card";
import { Segmented } from "@/components/ui/toggle-group";
import { TopBar, PageBody } from "@/components/AppShell";
import { useResource, root, type Listing, type Run, type Recorded } from "@/features/loadtest/data";
import { RunMeasures, RecordedMeasures } from "@/features/loadtest/Measurements";

function StoredRun({row}: {row: Listing | undefined}) {
  const result = useResource<Run>(row && root+"/runs/"+encodeURIComponent(row.exp)+"/"+encodeURIComponent(row.run_id));
  if (result?.data) return <RunMeasures key={result.data.run_id} run={result.data}/>;
  return <>
    <CardHeader title="Stored run" description="this laptop, real load"/>
    <p role="status" className="px-6 py-4">{row ? result?.error ?? "Loading run…" : "No default run yet"}</p>
  </>;
}
export function LoadTestPage() {
  const [experiment, setExperiment] = useState("msmarco1m");
  const list = useResource<{runs: Listing[]}>(root+"/runs");
  const archive = useResource<{experiments: Recorded[]}>(root+"/recorded");
  const row = list?.data?.runs.find(r => r.exp === experiment && r.default);
  const block = archive?.data?.experiments.find(e => e.experiment === experiment);
  return <div data-testid="page-load-test" className="load-page">
    <TopBar title="Load test"><span className="text-muted">engine only, no web server</span>
      <Segmented label="Dataset" value={experiment} onChange={setExperiment} items={[{value:"msmarco1m",label:"MS MARCO"},{value:"gist1m",label:"GIST1M"}]}/></TopBar>
    <PageBody>
      <Card aria-label="Stored run">{list?.data ? <StoredRun key={experiment} row={row}/> :
        <><CardHeader title="Stored run" description="this laptop, real load"/><p role="status" className="px-6 py-4">{list?.error ?? "Loading runs…"}</p></>}</Card>
      <Card aria-label="Recorded timetable"><CardHeader title="Recorded timetable"/>
        <div className="px-6 pb-5 pt-3">{block ? <RecordedMeasures key={experiment} block={block}/> :
          <p role="status">{archive?.error ?? (archive?.data ? "No recorded measurements for this dataset." : "Loading records…")}</p>}</div></Card>
    </PageBody>
  </div>;
}
