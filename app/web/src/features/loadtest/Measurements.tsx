import { useId, useState, type ReactNode } from "react";
import * as Plot from "@observablehq/plot";
import { FONT, logTicks, usePlot } from "@/charts/usePlot";
import { Swatch, plotSymbol } from "@/components/Glyph";
import { CardHeader } from "@/components/ui/card";
import { COLORS, STYLE, int, times } from "@/lib/data";
import { screenText } from "@/lib/wording";
import type { Loop, Method, Metric, Percentile, Point, Recorded, Run } from "./data";

const control = "budget_beam+load_control";
const styles = {
  budget_beam: STYLE.budget_beam, [control]: {...STYLE.budget_beam, hollow: true},
  fixed: STYLE.fixed, one_shot: STYLE.one_shot, one_shot_chosen: STYLE.one_shot_chosen,
};
function style(id: string) { return styles[id as keyof typeof styles] ?? STYLE.patience; }
function methodName(m: Method) {
  const names: Record<string, string> = {budget_beam: "Budget Beam", [control]: "Budget Beam + load control", one_shot_chosen: "One-shot (tuned)"};
  return names[m.id] ?? m.label;
}
function MethodName({m}: {m: Method}) {
  return <span className="inline-flex items-center gap-2 font-medium" title={m.label}><Swatch {...style(m.id)} />{methodName(m)}</span>;
}
function NumberSelect({label, values, value, change}: {label: string; values: number[]; value: number; change: (v: number) => void}) {
  return <label className="load-field">{label}<select aria-label={label} value={value ?? ""} onChange={e => change(Number(e.target.value))}>
    {values.map(x => <option key={x}>{x}</option>)}</select></label>;
}
function Table({name, headers, children}: {name: string; headers: string[]; children: ReactNode}) {
  return <div className="overflow-x-auto"><table aria-label={name} className="data-table load-table"><thead><tr>
    {headers.map(h => <th key={h} scope="col">{h}</th>)}</tr></thead><tbody>{children}</tbody></table></div>;
}
function pointAt(loop: Loop, m: Method, x: "load" | "clients", value: number) {
  return loop.series[m.id]?.find(p => p[x] === value);
}
function measure(p: Point | undefined, field: Metric, digits: number) {
  return p?.[field]?.toFixed(digits) ?? p?.reasons[field] ?? "Unavailable";
}
function Capacity({run, load}: {run: Run; load: number}) {
  const methods = run.methods.filter(m => !(run.experiment === "gist1m" && m.id === "one_shot_chosen" && m.status === "skipped"));
  return <>
    <h3>Capacity</h3>
    <Table name="Capacity" headers={["Method", "Capacity (requests/s)", "Ratio over fixed ef", `Timetable recall@10 at load ${load ?? "—"}`]}>
      {methods.map(m => {
        const capacity = run.capacity[m.id], ratio = run.ratios.capacity_vs_fixed[m.id];
        const excluded = m.id === control || capacity?.comparable === false;
        return <tr key={m.id}><th scope="row"><MethodName m={m}/></th>
          {excluded ? <td colSpan={2} className="reason capacity-reason">{m.id === control
            ? "Shorter searches when the queue grows can lower recall. Equal-recall capacity unavailable."
            : capacity?.comparable_reason ?? m.reason ?? "Unavailable"}</td> : <>
            <td>{capacity?.median_per_s != null ? int(capacity.median_per_s) : capacity?.reason ?? m.reason ?? "Unavailable"}</td>
            <td>{ratio?.value != null ? times(ratio.value, 3) : ratio?.reason ?? (m.id === "fixed" ? "Reference" : "Unavailable")}</td></>}
          <td>{m.reason ?? measure(pointAt(run.open_loop, m, "load", load), "recall_mean", 5)}</td></tr>;
      })}
    </Table><p className="load-note">{run.ratios.note}</p>
  </>;
}
function LatencyPlot({loop, methods, x, metric, selected, values}: {
  loop: Loop; methods: Method[]; x: "load" | "clients"; metric: Metric; selected: number; values: number[];
}) {
  const latencies = methods.flatMap(m => (loop.series[m.id] ?? []).flatMap(p => {
    const latency = p[metric];
    return latency == null ? [] : [latency];
  }));
  const hasValues = latencies.length > 0;
  const ref = usePlot(width => !hasValues ? null : Plot.plot({
    width, height: 260, marginLeft: 64, marginRight: 30, marginBottom: 49, style: FONT,
    x: {label: x === "load" ? "Load (fraction of fixed ef capacity)" : "Concurrent users", ticks: values},
    y: {type: "symlog", constant: 1, ticks: latencyTicks(latencies), label: "Latency (ms, symlog scale)", grid: true},
    marks: [Plot.ruleX([selected], {stroke: COLORS.muted, strokeDasharray: "3 4"}), ...methods.flatMap(m => {
      const points = loop.series[m.id] ?? [];
      const {shape, color, hollow} = style(m.id);
      const valid = points.filter(p => p[metric] != null);
      return [Plot.line(points, {x, y: p => p[metric] ?? NaN, stroke: color, strokeDasharray: hollow ? "5 3" : undefined}),
        Plot.dot(valid.filter(p => !p.overloaded), {x, y: metric, symbol: shape === "hexagon" ? "circle" : plotSymbol(shape), r: 4.5, stroke: color, fill: hollow ? COLORS.surface : color}),
        Plot.dot(valid.filter(p => p.overloaded), {x, y: metric, symbol: "cross", r: 5, stroke: color, fill: hollow ? COLORS.surface : color})];
    })],
  }), [loop, methods, x, metric, selected, values]);
  return <><div className="plot" ref={ref}/>{!hasValues && <p className="load-note">No measured points for this percentile.</p>}</>;
}

function latencyTicks(latencies: number[]): number | number[] {
  const min = Math.min(...latencies), max = Math.max(...latencies);
  const span = Math.log1p(max) - Math.log1p(min);
  // On a narrow symlog domain, ordinary round ticks are already well spaced.
  if (span < Math.log(2)) return 4;
  // Space round millisecond labels in the transformed coordinates used by Plot.
  const ticks: number[] = [];
  for (const tick of logTicks([Math.max(min, Number.EPSILON), max])) {
    const previous = ticks.at(-1);
    if (previous === undefined || Math.log1p(tick) - Math.log1p(previous) >= span / 6) ticks.push(tick);
  }
  return ticks;
}
export function RunMeasures({run}: {run: Run}) {
  const [closed, setClosed] = useState(false);
  const [pct, setPct] = useState<Percentile>("p99");
  const [load, setLoad] = useState(run.open_loop.levels[0]);
  const [clients, setClients] = useState(run.closed_loop.clients[0]);
  const id = useId();
  const x = closed ? "clients" : "load", selected = closed ? clients : load;
  const values = closed ? run.closed_loop.clients : run.open_loop.levels;
  const loop = closed ? run.closed_loop : run.open_loop;
  const metric = `latency_ms_${pct}` as const;
  const title = closed ? "N users" : "Timetable";
  const light = !closed && pct === "p99" && load === 0.5 && run.experiment === "msmarco1m" && run.run_id === "20261121-104315";
  return <>
    <CardHeader title="Stored run" description={`this laptop, real load${run.quiet === false ? "; not a quiet machine" : ""}`}
      actions={run.open_loop.levels.length > 0 && <NumberSelect label="Load" value={load} values={run.open_loop.levels} change={setLoad}/>}/>
    <div className="load-measures px-6 pb-5 pt-3">
      {run.status_reason && <p role="status">{run.status_reason}</p>}
      <p className="font-medium">{run.graph} · Target {run.target} mean recall · {run.workers} workers</p>
      <details className="load-note"><summary className="cursor-pointer">Settings</summary>
        <p>{screenText(run.labels.queries)}. {run.labels.target}. {run.labels.workers}.</p></details>
      <Capacity run={run} load={load}/>
      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-line pt-5">
        <div role="tablist" aria-label="Load model" className="flex gap-1 rounded-lg border border-line bg-chrome p-1">
          {["Timetable", "N users"].map((name, i) => <button key={name} role="tab" id={id+i} aria-selected={closed === Boolean(i)}
            aria-controls={id+"panel"} tabIndex={closed === Boolean(i) ? 0 : -1} className="choice rounded-md px-4 py-1" data-state={closed === Boolean(i) ? "on" : "off"}
            onClick={() => setClosed(Boolean(i))} onKeyDown={e => {
              if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
              e.preventDefault();
              const next = e.key === "Home" ? 0 : e.key === "End" ? 1 : 1-i;
              setClosed(Boolean(next)); document.getElementById(id+next)?.focus();
            }}>{name}</button>)}</div>
        <div className="flex flex-wrap gap-4"><label className="load-field">Percentile<select aria-label="Percentile" value={pct} onChange={e => setPct(e.target.value as Percentile)}>
          {["p50","p95","p99"].map(p => <option key={p}>{p}</option>)}</select></label>
          {closed && <NumberSelect label="Users" value={clients} values={run.closed_loop.clients} change={setClients}/>}</div>
      </div>
      <div id={id+"panel"} role="tabpanel" aria-labelledby={id+Number(closed)} className="space-y-3">
        <p className="load-note">{closed ? `${loop.label}. ${run.labels.engine_only_closed}`
          : "Requests arrive on a fixed schedule. Latency includes time spent waiting in the queue."}</p>
        <figure aria-label={title+" latency"}>{closed && <figcaption>{run.closed_loop.note}</figcaption>}
          <LatencyPlot loop={loop} x={x} selected={selected} values={values} metric={metric} methods={run.methods}/>
          <div className="flex flex-wrap gap-x-5 gap-y-1 text-sm">{run.methods.filter(m => loop.series[m.id]?.some(p => p[metric] != null)).map(m => <MethodName key={m.id} m={m}/>)}
          {!closed && <span>Cross markers indicate overload</span>}</div>
        </figure>
        {light && <p>In this run at load {load}, tuned one-shot p99 is {measure(loop.series.one_shot_chosen?.find(p => p.load === load), metric, 2)} ms,
          Budget Beam {measure(loop.series.budget_beam?.find(p => p.load === load), metric, 2)} ms and fixed ef {measure(loop.series.fixed?.find(p => p.load === load), metric, 2)} ms.</p>}
        <Table name={title+" measurements"} headers={["Method", pct+" latency (ms)", "Recall@10", "Recall gap vs fixed ef", ...(closed ? [] : ["Overload (repeats)"])]}>
          {run.methods.map(m => {
            const p = pointAt(loop, m, x, selected);
            return <tr key={m.id}><th scope="row"><MethodName m={m}/></th>{m.reason ? <td colSpan={closed ? 3 : 4} className="reason">{m.reason}</td> :
              <><td>{measure(p, metric, 2)}</td><td>{measure(p, "recall_mean", 5)}</td><td>{measure(p, "recall_gap_vs_fixed", 5)}</td>
                {!closed && <td className={p?.overloaded ? "text-loss" : ""}>{p?.overloaded == null ? p?.reasons.overloaded ?? "Unavailable" :
                  `${p.overloaded ? "Overloaded" : "No overload"} · ${p.overloaded_repeats}/${p.repeats}`}</td>}</>}</tr>;
          })}
        </Table>
        {!closed && <p className="load-note">{run.overload_rule.rule}</p>}
      </div>
    </div>
  </>;
}

export function RecordedMeasures({block}: {block: Recorded}) {
  const [load, setLoad] = useState(block.open_loop.levels[0]);
  return <div className="load-measures"><div className="flex flex-wrap items-center justify-between gap-3">
    <p>{block.graph} · Target {block.target} mean recall · {block.workers} workers</p>
    <NumberSelect label="Recorded load" values={block.open_loop.levels} value={load} change={setLoad}/></div>
    <p>Recorded fixed ef capacity · {int(block.fixed_capacity_per_s)} requests/s</p>
    <div className="load-note">
      <p>Requests arrived on a random timetable for 15 seconds. The first 10% were excluded.</p>
      <p>Latency includes queueing. Recall comes from the saved search traces.</p>
      <p>Values are medians across three seeds. The p99 range shows the lowest and highest seed values.</p>
    </div>
    <Table name="Recorded measurements" headers={["Method","p50 (ms)","p99 (ms)","p99 range (ms)","Recall@10"]}>
      {block.methods.filter(m => block.open_loop.series[m.id]?.length).map(m => {
        const p = pointAt(block.open_loop, m, "load", load);
        return <tr key={m.id}><th scope="row"><MethodName m={m}/></th>
          <td>{measure(p,"latency_ms_p50",2)}</td><td>{measure(p,"latency_ms_p99",2)}</td>
          <td>{p?.spread?.latency_ms_p99?.join("–") ?? "Unavailable"}</td><td>{measure(p,"recall_mean",5)}</td></tr>;
      })}
    </Table>
    <p className="load-note">p95 and overload were not recorded. The recorded runs had no one-shot rows.</p>
  </div>;
}
