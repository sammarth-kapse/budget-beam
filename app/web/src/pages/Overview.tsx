// Overview (the recorded summary): what Budget Beam is, the headline numbers and the speedup at
// every recall target on the in-RAM MS MARCO graphs, all copied from the committed pareto
// records by the server (app/server/overview.py). The SSD experiment is on Results and Live.
import { useLayoutEffect, useMemo, useRef } from "react";
import { ArrowRight } from "lucide-react";
import type { OverviewCurve, OverviewExperiment, OverviewRow } from "@/lib/types";
import { COLORS, interval, targetLabel, times } from "@/lib/data";
import { graphsSentence, type CurveSeries } from "@/lib/curves";
import { useOverview } from "@/lib/overview";
import { useRoute } from "@/lib/router";
import { PageBody, TopBar } from "@/components/AppShell";
import { Button } from "@/components/ui/button";
import { Card, CardHeader } from "@/components/ui/card";
import { Loading } from "@/features/bits";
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

const MIN_GAP = 20;
const EDGE = 24;

/** The column a cell sits in: a body row without its own Graph cell starts at column 1. */
function columnOf(cell: HTMLTableCellElement) {
  const row = cell.parentElement as HTMLTableRowElement;
  const shifted = row.parentElement?.tagName === "TBODY" && row.cells[0]?.dataset.testid !== "headline-graph";
  return cell.cellIndex + (shifted ? 1 : 0);
}

/** Spreads the columns across the card: one gap between every pair of neighbouring columns'
 * content (at least MIN_GAP, past which the table scrolls sideways). Table layout alone would
 * share the slack in proportion to column widths. */
function useEqualGaps() {
  const box = useRef<HTMLDivElement>(null);
  const table = useRef<HTMLTableElement>(null);
  useLayoutEffect(() => {
    const el = box.current!, t = table.current!;
    const layout = () => {
      const widths: number[] = [];
      const range = document.createRange();
      for (const cell of t.querySelectorAll<HTMLTableCellElement>("th, td")) {
        range.selectNodeContents(cell);
        const col = columnOf(cell);
        widths[col] = Math.max(widths[col] ?? 0, range.getBoundingClientRect().width);
      }
      const content = widths.reduce((a, w) => a + w, 0);
      const gap = Math.max(MIN_GAP, Math.floor((el.clientWidth - 2 * EDGE - content - 1) / (widths.length - 1)));
      t.style.setProperty("--gap", `${gap}px`);
      t.dataset.gap = String(gap);
    };
    layout();
    const observer = new ResizeObserver(layout);
    observer.observe(el);
    document.fonts.addEventListener("loadingdone", layout);
    return () => { observer.disconnect(); document.fonts.removeEventListener("loadingdone", layout); };
  }, []);
  return {box, table};
}

function HeadlineTable({experiments}: {experiments: OverviewExperiment[]}) {
  const {box, table} = useEqualGaps();
  return <div ref={box} className="overflow-x-auto pt-3" data-box="table-scroll">
    <table ref={table} className="data-table headline-table" aria-label="Headline graph results">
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
            {i === 0 && <td rowSpan={e.rows.length} className="font-medium" data-testid="headline-graph">
              {e.label.split(" · ").map(part => <span key={part} className="block">{part}</span>)}</td>}
            <td className="num">{targetLabel(row.target)}</td>
            <Cells row={row} />
          </tr>))}
      </tbody>
    </table>
  </div>;
}

// Graph names and colours for the three in-RAM series.
const GRAPH_SERIES: Record<string, {short: string; label: string; color: string}> = {
  msmarco1m: {short: "HNSW", label: "HNSW", color: COLORS.graphHnsw},
  msmarco1m_nsg: {short: "NSG", label: "NSG", color: COLORS.graphNsg},
  msmarco1m_vamana: {short: "Vamana", label: "Vamana", color: COLORS.graphVamana},
};

function GraphCurves({curves, targets}: {curves: OverviewCurve[]; targets: number[]}) {
  const series: CurveSeries[] = useMemo(() => curves.filter(c => c.in_headline).map(c => ({
    id: c.id, ...(GRAPH_SERIES[c.id] ?? {short: c.label, label: c.label, color: COLORS.muted}),
    points: c.points.map(p => ({target: p.target, status: p.status, value: p.status === "recorded" ? p.time_speedup : null})),
  })), [curves]);
  const sentence = graphsSentence(series, targets);
  return <Card className="pb-5" data-testid="overview-curves">
    <CardHeader title="MS MARCO 1M (bge-small): time speedup at each recall target, by graph"
      className="[&>div]:max-w-none"
      description="Budget Beam's search time against the fastest plain search at exactly equal mean recall, all test queries" />
    <div className="px-6 pt-3">
      <TargetCurve series={series} targets={targets} yLabel="time speedup over the fastest plain search (×)" testId="graph-curves" height={320}
        caption={sentence && <p className="mt-3 max-w-[85ch] text-sm text-muted" data-testid="graph-curves-sentence">{sentence}</p>} />
    </div>
  </Card>;
}

export function OverviewPage() {
  const { go } = useRoute();
  const {doc, error} = useOverview();
  const headline = doc?.experiments.filter(e => e.in_headline !== false) ?? [];
  return (
    <div data-testid="page-overview">
      <TopBar title="Overview" />
      <PageBody>
        <Card className="px-6 py-5" data-testid="overview-intro">
          <h2 className="text-base font-semibold">Budget Beam</h2>
          <div className="mt-1 text-muted" data-testid="overview-description">
            <p>Graph search that pauses at checkpoints.</p>
            <p>A gradient-boosted tree (GBDT) predicts the recall more search would add.</p>
            <p>The search continues while that gain per unit of work beats a threshold.</p>
            <p>One threshold for every query: search stops wherever more work adds too little recall.</p>
          </div>
          <div className="mt-4 flex flex-wrap gap-2">
            <Button onClick={() => go("/results")} data-testid="go-results">Results <ArrowRight strokeWidth={1.75} /></Button>
            <Button variant="outline" onClick={() => go("/live")} data-testid="go-live">Live search <ArrowRight strokeWidth={1.75} /></Button>
          </div>
        </Card>
        {!doc ? <Loading text={error || "Reading the committed records…"} error={!!error} /> : <>
          <Card className="pb-2" data-testid="headline">
            <CardHeader title="Headline: time speedup at exactly equal mean recall"
              className="[&>div]:w-full [&>div]:max-w-none" description="Search time compared with plain search at the same mean recall." />
            <HeadlineTable experiments={headline} />
            <p className="px-6 pb-3 pt-3 text-sm text-muted" data-testid="headline-caption">Speedup over the fastest other untuned rule at equal recall (1.21× = 21% faster).</p>
          </Card>
          {doc.curves?.length && doc.curve_targets?.length ? <GraphCurves curves={doc.curves} targets={doc.curve_targets} /> : null}
        </>}
      </PageBody>
    </div>
  );
}
