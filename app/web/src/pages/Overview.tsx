// Overview (the recorded summary): what Budget Beam is, the headline numbers, the speedup at
// every recall target on the MS MARCO graphs, and the SSD experiment on its own, all copied
// from the committed pareto records by the server (app/server/overview.py).
import { useMemo } from "react";
import { ArrowRight } from "lucide-react";
import type { OverviewCurve, OverviewExperiment, OverviewRow, Ratio } from "@/lib/types";
import { COLORS, interval, targetLabel, times } from "@/lib/data";
import { graphsSentence, type CurveSeries } from "@/lib/curves";
import { useOverview } from "@/lib/overview";
import { useRoute } from "@/lib/router";
import { PageBody, TopBar } from "@/components/AppShell";
import { Button } from "@/components/ui/button";
import { Card, CardHeader } from "@/components/ui/card";
import { Loading, StorageNote } from "@/features/bits";
import { TargetCurve } from "@/charts/TargetCurve";

const RIVAL: Record<string, string> = {
  one_shot: "one-shot", one_shot_staged: "one-shot, staged", recall_target: "recall target", patience: "patience", fixed: "fixed ef",
};
function Cells({ row }: { row: OverviewRow }) {
  if (row.status !== "recorded") return <td colSpan={7} className="text-muted">{row.status}</td>;
  const t = row.time_speedup, d = row.dist_speedup_vs_fixed, v = row.vs_rule;
  return <>
    <td className="num font-semibold">{t ? times(t[0]) : ""}</td>
    <td className="num text-muted">{interval(t)}</td>
    <td className="num">{d ? times(d[0]) : ""}</td>
    <td className="num text-muted">{interval(d)}</td>
    <td>{v ? RIVAL[v.rival] ?? v.rival : <span className="text-muted">no record</span>}</td>
    <td className="num">{v?.ratio ? times(v.ratio[0]) : ""}</td>
    <td className="num text-muted">{v ? interval(v.ratio) : ""}</td>
  </>;
}

function HeadlineTable({experiments}: {experiments: OverviewExperiment[]}) {
  return <div className="overflow-x-auto pt-3" data-box="table-scroll">
    <table className="data-table" aria-label="Headline graph results">
      <thead><tr>
        <th scope="col">Graph</th><th scope="col" className="num">Target</th>
        <th scope="col" className="num">Time speedup</th><th scope="col" className="num">95% interval</th>
        <th scope="col" className="num">Distances</th><th scope="col" className="num">95% interval</th>
        <th scope="col">Best other rule</th><th scope="col" className="num">vs. best other rule</th><th scope="col" className="num">95% interval</th>
      </tr></thead>
      <tbody>
        {experiments.flatMap(e => e.rows.map((row, i) =>
          <tr key={`${e.id}-${row.target}`} data-testid={`headline-${e.id}-${row.target}`}
            data-value={row.time_speedup ? row.time_speedup[0].toFixed(4) : ""}>
            <td className="!whitespace-normal font-medium">{i ? "" : e.label}</td>
            <td className="num">{targetLabel(row.target)}</td>
            <Cells row={row} />
          </tr>))}
      </tbody>
    </table>
  </div>;
}

/** A value with its interval on the same line, the interval smaller and muted. */
function WithInterval({r}: {r?: Ratio}) {
  if (!r) return <span className="text-muted">–</span>;
  return <>{times(r[0])} <span className="text-sm text-muted">[{interval(r)}]</span></>;
}

/** The SSD experiment's rows: one experiment, so no Graph column; the verdict in its own column. */
function SeparateTable({experiment}: {experiment: OverviewExperiment}) {
  return <div className="overflow-x-auto pt-3" data-box="table-scroll">
    <table className="data-table separate-table" aria-label="Separate graph results">
      <thead><tr>
        <th scope="col" className="num">Target</th><th scope="col" className="num">Time speedup</th>
        <th scope="col" className="num">Distances</th><th scope="col">Best other rule</th>
        <th scope="col" className="num">vs. that rule</th><th scope="col">Verdict</th>
      </tr></thead>
      <tbody>
        {experiment.rows.map(row => {
          const v = row.vs_rule;
          return <tr key={row.target} data-testid={`separate-${experiment.id}-${row.target}`}
            data-value={row.time_speedup ? row.time_speedup[0].toFixed(4) : ""}>
            <td className="num">{targetLabel(row.target)}</td>
            {row.status !== "recorded" ? <td colSpan={5} className="text-muted">{row.status}</td> : <>
              <td className="num font-semibold"><WithInterval r={row.time_speedup} /></td>
              <td className="num"><WithInterval r={row.dist_speedup_vs_fixed} /></td>
              <td>{v ? RIVAL[v.rival] ?? v.rival : <span className="text-muted">no record</span>}</td>
              <td className="num">{v ? <WithInterval r={v.ratio} /> : ""}</td>
              <td data-testid="verdict">{v?.verdict ?? ""}</td>
            </>}
          </tr>;
        })}
      </tbody>
    </table>
  </div>;
}

// Method-free graph names and colours (never a method's); the SSD run is Vamana's, dashed.
const GRAPH_SERIES: Record<string, {short: string; label: string; color: string; dashed?: boolean}> = {
  msmarco1m: {short: "HNSW", label: "HNSW", color: COLORS.graphHnsw},
  msmarco1m_nsg: {short: "NSG", label: "NSG", color: COLORS.graphNsg},
  msmarco1m_vamana: {short: "Vamana", label: "Vamana", color: COLORS.graphVamana},
  msmarco1m_vamana_ssd: {short: "Vamana · SSD", label: "Vamana · SSD, real reads (separate experiment)", color: COLORS.graphVamana, dashed: true},
};

function GraphCurves({curves, targets}: {curves: OverviewCurve[]; targets: number[]}) {
  const series: CurveSeries[] = useMemo(() => curves.map(c => ({
    id: c.id, ...(GRAPH_SERIES[c.id] ?? {short: c.label, label: c.label, color: COLORS.muted}),
    points: c.points.map(p => ({target: p.target, status: p.status, value: p.status === "recorded" ? p.time_speedup : null})),
  })), [curves]);
  const sentence = graphsSentence(series.filter(s => curves.find(c => c.id === s.id)?.in_headline), targets);
  return <Card className="pb-5" data-testid="overview-curves">
    <CardHeader title="MS MARCO 1M (bge-small): time speedup at each recall target, by graph"
      className="[&>div]:max-w-none"
      description="Budget Beam's search time against the fastest plain search at exactly equal mean recall, all test queries · quiet-machine records" />
    <div className="px-6 pt-3">
      <TargetCurve series={series} targets={targets} yLabel="time speedup over the fastest plain search (×)" testId="graph-curves" height={320} gapsAt="one"
        caption={sentence && <p className="mt-3 max-w-[85ch] text-sm text-muted" data-testid="graph-curves-sentence">{sentence}</p>} />
    </div>
  </Card>;
}

export function OverviewPage() {
  const { go } = useRoute();
  const {doc, error} = useOverview();
  const headline = doc?.experiments.filter(e => e.in_headline !== false) ?? [];
  const separate = doc?.separate ?? [];
  return (
    <div data-testid="page-overview">
      <TopBar title="Overview" />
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
            <HeadlineTable experiments={headline} />
            <p className="px-6 pb-3 pt-3 text-sm text-muted">How much faster Budget Beam is than the fastest other untuned stopping rule at the same recall, on the same queries (1.21× = 21% faster).</p>
            <p className="px-6 pb-3 text-sm text-muted">Against a one-shot rule tuned per target on calibration queries, Budget Beam is level in time (2–3% slower at 0.90–0.92) and still needs 5–9% fewer distances at 0.95 on MS MARCO HNSW and NSG; see Results.</p>
            <p className="px-6 pb-3 text-sm text-muted">Time is relative to the fastest plain search. Counted distances are relative to fixed ef.</p>
          </Card>
          {doc.curves?.length && doc.curve_targets?.length ? <GraphCurves curves={doc.curves} targets={doc.curve_targets} /> : null}
          {separate.map(e => <Card key={e.id} className="pb-2" data-testid={`overview-separate-${e.id}`}>
            <CardHeader title={e.label} description={doc.separate_note} className="[&>div]:max-w-none" />
            <StorageNote note={e.note} className="mx-6 mt-2" />
            <SeparateTable experiment={e} />
          </Card>)}
        </>}
      </PageBody>
    </div>
  );
}
