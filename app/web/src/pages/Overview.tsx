// Overview (a placeholder for now): what Budget Beam is, and the headline numbers copied
// from the committed pareto records by the server (app/server/overview.py).
import { useEffect, useState } from "react";
import { ArrowRight } from "lucide-react";
import type { Overview, OverviewRow, Ratio } from "@/lib/types";
import { targetLabel, times } from "@/lib/data";
import { useRoute } from "@/lib/router";
import { PageBody, TopBar } from "@/components/AppShell";
import { Button } from "@/components/ui/button";
import { Card, CardHeader } from "@/components/ui/card";
import { Loading } from "@/features/bits";

const RIVAL: Record<string, string> = {
  one_shot: "one-shot", one_shot_staged: "one-shot, staged", recall_target: "recall target", patience: "patience", fixed: "fixed ef",
};
const ivl = (r: Ratio | undefined) => (!r ? "" : r[1] === null || r[2] === null ? "no interval" : `${r[1].toFixed(2)}–${r[2].toFixed(2)}`);

function Cells({ row }: { row: OverviewRow }) {
  if (row.status !== "recorded") return <td colSpan={7} className="text-muted">{row.status}</td>;
  const t = row.time_speedup, d = row.dist_speedup_vs_fixed, v = row.vs_rule;
  return <>
    <td className="num font-semibold">{t ? times(t[0]) : ""}</td>
    <td className="num text-muted">{ivl(t)}</td>
    <td className="num">{d ? times(d[0]) : ""}</td>
    <td className="num text-muted">{ivl(d)}</td>
    <td>{v ? RIVAL[v.rival] ?? v.rival : <span className="text-muted">no record</span>}</td>
    <td className="num">{v?.ratio ? times(v.ratio[0]) : ""}</td>
    <td className="num text-muted">{v ? ivl(v.ratio) : ""}</td>
  </>;
}

export function OverviewPage() {
  const { go } = useRoute();
  const [doc, setDoc] = useState<Overview | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    fetch("/api/overview").then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then(setDoc).catch((e) => setError(`The records could not be read: ${e}`));
  }, []);
  return (
    <div data-testid="page-overview">
      <TopBar title="Overview" />
      <PageBody>
        <Card className="px-6 py-5" data-testid="overview-intro">
          <h2 className="text-base font-semibold">Budget Beam</h2>
          <p className="mt-1 max-w-[75ch] text-muted">A graph search that pauses at checkpoints. A small tree model predicts the recall each query would gain by searching further, and the search continues only while that gain per unit of work is worth one shared price. One price for all queries spends work where it buys the most recall, for a target mean recall.</p>
          <div className="mt-4 flex flex-wrap gap-2">
            <Button onClick={() => go("/results")} data-testid="go-results">Results <ArrowRight strokeWidth={1.75} /></Button>
            <Button variant="outline" onClick={() => go("/live")} data-testid="go-live">Live search <ArrowRight strokeWidth={1.75} /></Button>
          </div>
        </Card>
        {!doc ? <Loading text={error || "Reading the committed records…"} error={!!error} /> : (
          <Card className="pb-2" data-testid="headline">
            <CardHeader title="Headline: time speedup at exactly equal mean recall"
              description={doc.note} />
            <div className="overflow-x-auto pt-3" data-box="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Graph</th><th className="num">Target</th>
                    <th className="num">Time speedup</th><th className="num">95% interval</th>
                    <th className="num">Distances</th><th className="num">95% interval</th>
                    <th>Best other rule</th><th className="num">Paired ratio</th><th className="num">95% interval</th>
                    <th>Record (made at · committed in)</th>
                  </tr>
                </thead>
                <tbody>
                  {doc.experiments.flatMap((e) => e.rows.map((row, i) => (
                    <tr key={`${e.id}-${row.target}`} data-testid={`headline-${e.id}-${row.target}`} data-value={row.time_speedup ? row.time_speedup[0].toFixed(4) : ""}>
                      <td className={i ? "text-muted" : "font-medium"}>{i ? "" : e.label}</td>
                      <td className="num">{targetLabel(row.target)}</td>
                      <Cells row={row} />
                      <td className="font-mono text-sm text-muted">{row.sources[0]?.found ? `${row.sources[0].git_sha ?? "?"} · ${row.sources[0].committed_in ?? "not committed"}` : "no record"}</td>
                    </tr>
                  )))}
                </tbody>
              </table>
            </div>
            <p className="px-6 pb-3 pt-3 text-sm text-muted">Time is over the fastest plain search (fixed ef or the library's own); distances over fixed ef, counted. The paired ratio is Budget Beam over the cheapest other rule at that target; an interval holding 1 is a tie. A one-shot tuned per target is level in time with Budget Beam. Across 22 cells, 12 are ties and Budget Beam has three small losses at 0.90–0.92.</p>
          </Card>
        )}
      </PageBody>
    </div>
  );
}
