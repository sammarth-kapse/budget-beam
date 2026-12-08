// Every method's stop on the shown query (or queries): one value per column, numbers
// right-aligned in tabular figures, aligned across rows; a row without a stop says why.
// The method cell toggles that method's stop marker in the path chart.
import type { GroupRecord, LiveTime, Method, Stop, Target } from "@/lib/types";
import { METHODS } from "@/lib/types";
import { int, lossVsMatched, methodName, STYLE, tunedDetail, type Mode } from "@/lib/data";
import { Swatch } from "@/components/Glyph";
import { Badge } from "@/components/ui/card";
import { cn } from "@/lib/utils";

import { MatchInfo, TuningInfo } from "./NoteInfo";

export interface Shown { stop: Stop | null; why: string }
export type TimeCell = LiveTime | "pending" | "queued" | "refused" | "off" | null;
export interface Group { name: string; label: string; stops: Record<Method, Shown>; time?: (m: Method) => TimeCell }

const pct = (a: number, b: number) => Math.round((100 * (a - b)) / b);

function delta(stop: Stop, matched: Stop | null, m: Method) {
  if (m === "fixed_matched" || !matched) return { dist: "", recall: "", loss: false };
  const d = pct(stop.dist, matched.dist);
  const r = stop.recall - matched.recall;
  return {
    dist: d === 0 ? "0%" : `${d > 0 ? "+" : "−"}${Math.abs(d)}%`,
    recall: Math.abs(r) < 1e-9 ? "0.0" : `${r > 0 ? "+" : "−"}${Math.abs(r).toFixed(1)}`,
    loss: m !== "oracle" && lossVsMatched(stop, matched),
  };
}

function TimeCells({ cell }: { cell: TimeCell }) {
  if (cell && typeof cell === "object") {
    return <>
      <td className="num" data-testid="time-median">{(cell.median_ms * 1000).toFixed(1)}</td>
      <td className="num text-muted">{(cell.p10_ms * 1000).toFixed(1)}</td>
      <td className="num text-muted">{(cell.p90_ms * 1000).toFixed(1)}</td>
    </>;
  }
  const text = cell === "pending" ? "timing…" : cell === "refused" ? "refused" : cell === "off" ? "live search off" : cell === "queued" ? "queued" : "–";
  return <td colSpan={3} className="text-right text-sm text-muted">{text}</td>;
}

export function MethodTable({ groups, target, targetKey, mode, methods, onToggle, times, matchedNote, live, pairs }: {
  groups: Group[]; target: Target; targetKey?: string; mode: Mode; methods: Set<Method>; onToggle: (m: Method) => void; times: boolean; matchedNote?: string; live?: boolean;
  /** Group all's at_target records at this target (the tuned one-shots' same-night pairs). */
  pairs?: Partial<Record<Method, GroupRecord>> | null;
}) {
  const single = groups.length === 1;
  const timeCols = times && mode === "time";
  const head = (m: Method) => {
    const style = STYLE[m];
    const on = methods.has(m);
    const detail = tunedDetail(target, m);
    return (
      <td className="min-w-[220px]">
        <button onClick={() => onToggle(m)} aria-pressed={on} data-testid={`legend-${m}`}
          title={on ? "Hide its stop marker" : "Show its stop marker"}
          className="group inline-flex items-center gap-2.5 rounded-md py-1 pr-1 text-left">
          <Swatch shape={style.shape} color={style.color} hollow={style.hollow} dim={!on} />
          <span className="flex flex-col leading-tight">
            <span className={cn(on ? "text-ink" : "text-muted", m === "budget_beam" && "font-semibold", "group-hover:underline decoration-muted/60")}>{methodName(m, target)}</span>
            {detail && <span className="text-sm font-normal text-muted">{detail}</span>}
          </span>
          {style.tuned && <Badge tone="tuned">tuned</Badge>}
        </button>{m === "fixed_matched" && <MatchInfo note={matchedNote ?? target.fixed_matched?.note} />}
        {live && style.tuned && <TuningInfo method={m} pair={pairs?.[m]} target={targetKey} mode={mode} recorded />}
      </td>
    );
  };
  if (single) {
    const g = groups[0];
    const matched = g.stops.fixed_matched.stop;
    const span = timeCols ? 10 : 9;
    return (
      <div className="overflow-x-auto" data-box="table-scroll">
        <table className="data-table" data-testid="method-table" data-mode={mode}>
          <thead>
            <tr>
              <th title="Click a method to show or hide its stop marker">Method</th>
              <th className="num">Stop L</th>
              {timeCols ? <>
                <th className="num">Median µs</th><th className="num">p10 µs</th><th className="num">p90 µs</th>
              </> : <>
                <th className="num">Distances</th><th className="num">Expansions</th>
              </>}
              <th className="num">Recall</th>
              <th className="num">Model calls</th>
              <th className="num">Δ distances</th>
              <th className="num">Δ recall</th>
              <th title="More distances or lower recall than the reference on this query">Comparison</th>
            </tr>
          </thead>
          <tbody>
            {METHODS.map((m) => {
              const { stop, why } = g.stops[m];
              if (!stop) {
                return <tr key={m} data-testid={`row-${m}`} data-out="1">{head(m)}<td colSpan={span - 1} className="text-sm text-muted">{why}</td></tr>;
              }
              const d = delta(stop, matched, m);
              return (
                <tr key={m} data-testid={`row-${m}`} data-loss={d.loss ? "1" : "0"} className={m === "budget_beam" ? "font-semibold" : ""}>
                  {head(m)}
                  <td className="num">{stop.stop}{why && <span className="block max-w-48 whitespace-normal text-sm text-muted">{why}</span>}</td>
                  {timeCols ? <TimeCells cell={g.time ? g.time(m) : null} /> : <>
                    <td className="num" data-testid={`cost-${m}`}>{int(stop.dist)}</td>
                    <td className="num text-muted">{int(stop.exp)}</td>
                  </>}
                  <td className="num">{stop.recall.toFixed(1)}</td>
                  <td className="num">{stop.calls}</td>
                  <td className="num">{d.dist}</td>
                  <td className="num">{d.recall}</td>
                  <td className="text-sm">
                    {m === "oracle" ? <span className="text-muted">bound</span>
                      : d.loss ? <Badge tone="loss" data-testid={`loss-${m}`}>{[matched && stop.dist > matched.dist && "more work", matched && stop.recall < matched.recall && "lower recall"].filter(Boolean).join(" · ")}</Badge> : null}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    );
  }
  return (
    <div className="overflow-x-auto" data-box="table-scroll">
      <table className="data-table" data-testid="method-table" data-mode={mode}>
        <thead>
          <tr>
            <th rowSpan={2} className="align-bottom">Method <span className="font-normal">· click to show its stops</span></th>
            {groups.map((g) => <th key={g.name} colSpan={3} className="border-b-0 pb-0 text-center text-ink">{g.label}</th>)}
          </tr>
          <tr>
            {groups.map((g) => [
              <th key={`${g.name}-d`} className="num">{timeCols ? "Time µs" : "Distances"}</th>,
              <th key={`${g.name}-r`} className="num">Recall</th>,
              <th key={`${g.name}-l`} className="w-14"><span className="sr-only">vs matched</span></th>,
            ])}
          </tr>
        </thead>
        <tbody>
          {METHODS.map((m) => (
            <tr key={m} data-testid={`row-${m}`} className={m === "budget_beam" ? "font-semibold" : ""}>
              {head(m)}
              {groups.map((g) => {
                const { stop } = g.stops[m];
                if (!stop) return [<td key={`${g.name}-d`} className="num text-muted">–</td>, <td key={`${g.name}-r`} />, <td key={`${g.name}-l`} />];
                const d = delta(stop, g.stops.fixed_matched.stop, m);
                const tm = timeCols && g.time ? g.time(m) : null;
                return [
                  <td key={`${g.name}-d`} className="num">{!timeCols ? int(stop.dist) : tm && typeof tm === "object" ? (tm.median_ms * 1000).toFixed(1) : "–"}</td>,
                  <td key={`${g.name}-r`} className="num">{stop.recall.toFixed(1)}</td>,
                  <td key={`${g.name}-l`}>{d.loss && <Badge tone="loss">loss</Badge>}</td>,
                ];
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
