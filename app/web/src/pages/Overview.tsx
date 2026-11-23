// Overview (the recorded summary): what Budget Beam is, and the headline numbers copied
// from the committed pareto records by the server (app/server/overview.py).
import { ArrowRight } from "lucide-react";
import type { OverviewExperiment, OverviewRow } from "@/lib/types";
import { interval, targetLabel, times } from "@/lib/data";
import { useOverview } from "@/lib/overview";
import { useStore } from "@/lib/store";
import { useRoute } from "@/lib/router";
import { PageBody, TopBar } from "@/components/AppShell";
import { Button } from "@/components/ui/button";
import { Card, CardHeader } from "@/components/ui/card";
import { Loading, StorageNote } from "@/features/bits";
import { GraphSelect } from "@/features/controls";

const RIVAL: Record<string, string> = {
  one_shot: "one-shot", one_shot_staged: "one-shot, staged", recall_target: "recall target", patience: "patience", fixed: "fixed ef",
};
function Cells({ row, showVerdict }: { row: OverviewRow; showVerdict: boolean }) {
  if (row.status !== "recorded") return <td colSpan={7} className="text-muted">{row.status}</td>;
  const t = row.time_speedup, d = row.dist_speedup_vs_fixed, v = row.vs_rule;
  return <>
    <td className="num font-semibold">{t ? times(t[0]) : ""}</td>
    <td className="num text-muted">{interval(t)}</td>
    <td className="num">{d ? times(d[0]) : ""}</td>
    <td className="num text-muted">{interval(d)}</td>
    <td>{v ? RIVAL[v.rival] ?? v.rival : <span className="text-muted">no record</span>}</td>
    <td className="num">{v?.ratio ? times(v.ratio[0]) : ""}</td>
    <td className="num text-muted">{v ? interval(v.ratio) : ""}
      {showVerdict && v?.verdict && <span className="block font-sans">{v.verdict}</span>}</td>
  </>;
}

function OverviewTable({experiments, selected, separate = false}: {
  experiments: OverviewExperiment[]; selected: string; separate?: boolean;
}) {
  return <div className="overflow-x-auto pt-3" data-box="table-scroll">
    <table className="data-table" aria-label={separate ? "Separate graph results" : "Headline graph results"}>
      <thead><tr>
        <th scope="col">Graph</th><th scope="col" className="num">Target</th>
        <th scope="col" className="num">Time speedup</th><th scope="col" className="num">95% interval</th>
        <th scope="col" className="num">Distances</th><th scope="col" className="num">95% interval</th>
        <th scope="col">Best other rule</th><th scope="col" className="num">vs. best other rule</th><th scope="col" className="num">95% interval</th>
      </tr></thead>
      <tbody>
        {experiments.flatMap(e => e.rows.map((row, i) =>
          <tr key={`${e.id}-${row.target}`} data-testid={`${separate ? "separate" : "headline"}-${e.id}-${row.target}`}
            data-selected={e.id === selected} className={e.id === selected ? "bg-accent/5" : undefined}
            data-value={row.time_speedup ? row.time_speedup[0].toFixed(4) : ""}>
            <td className="!whitespace-normal font-medium">{i ? "" : e.label}</td>
            <td className="num">{targetLabel(row.target)}</td>
            <Cells row={row} showVerdict={separate} />
          </tr>))}
      </tbody>
    </table>
  </div>;
}

export function OverviewPage() {
  const { go } = useRoute();
  const {exp} = useStore();
  const {doc, error} = useOverview();
  const headline = doc?.experiments.filter(e => e.in_headline !== false) ?? [];
  const separate = doc?.separate ?? [];
  return (
    <div data-testid="page-overview" data-exp={exp}>
      <TopBar title="Overview"><GraphSelect available={doc && [...headline, ...separate].map(e => e.id)} /></TopBar>
      <PageBody>
        <Card className="px-6 py-5" data-testid="overview-intro">
          <h2 className="text-base font-semibold">Budget Beam</h2>
          <p className="mt-1 text-muted">A graph search that pauses at checkpoints. A gradient-boosted decision tree (GBDT) predicts the recall each query would gain by searching further, and the search continues only while that gain per unit of work is worth one shared price. One price for all queries spends work where it buys the most recall, for a target mean recall.</p>
          <div className="mt-4 flex flex-wrap gap-2">
            <Button onClick={() => go("/results")} data-testid="go-results">Results <ArrowRight strokeWidth={1.75} /></Button>
            <Button variant="outline" onClick={() => go("/live")} data-testid="go-live">Live search <ArrowRight strokeWidth={1.75} /></Button>
          </div>
        </Card>
        {!doc ? <Loading text={error || "Reading the committed records…"} error={!!error} /> : <>
          <Card className="pb-2" data-testid="headline">
            <CardHeader title="Headline: time speedup at exactly equal mean recall"
              className="[&>div]:w-full [&>div]:max-w-none" description="Search time compared with plain search at the same mean recall. Source · quiet-machine records." />
            <OverviewTable experiments={headline} selected={exp} />
            <p className="px-6 pb-3 pt-3 text-sm text-muted">How much faster Budget Beam is than the fastest other untuned stopping rule at the same recall, on the same queries (1.21× = 21% faster).</p>
            <p className="px-6 pb-3 text-sm text-muted">Against a one-shot rule tuned per target on calibration queries, Budget Beam is level in time (2–3% slower at 0.90–0.92) and still needs 5–9% fewer distances at 0.95 on MS MARCO HNSW and NSG; see Results.</p>
            <p className="px-6 pb-3 text-sm text-muted">Time is relative to the fastest plain search. Counted distances are relative to fixed ef.</p>
          </Card>
          {separate.map(e => <Card key={e.id} className="pb-2" data-testid={`overview-separate-${e.id}`}>
            <CardHeader title={e.label} description={doc.separate_note} />
            <StorageNote note={e.note} className="mx-6 mt-2" />
            <OverviewTable experiments={[e]} selected={exp} separate />
          </Card>)}
        </>}
      </PageBody>
    </div>
  );
}
