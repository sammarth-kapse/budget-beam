import type { Doc, Live, Method, Stop } from "./types";
import { METHODS } from "./types";
import { int, ms, stopOf, STYLE, tunedDetail, unitFor, unitLabel, type TimeUnit } from "./data";
import type { Shown } from "./PathChart";
import { Swatch } from "./Mark";

export type Mode = "time" | "dist";

/** Worse than matched fixed ef on this query: more distances or lower recall. */
function lossVsMatched(s: Stop, matched: Stop | null): boolean {
  return matched !== null && (s.dist > matched.dist || s.recall < matched.recall);
}

function timeCell(live: Live | undefined, m: Method, unit: TimeUnit, liveOn: boolean) {
  if (!live) return <span className="dim">{liveOn ? "queued" : "live search off"}</span>;
  if (live.kind === "pending") return <span className="dim">timing…</span>;
  if (live.kind === "error") return <span className="dim">refused</span>;
  const t = live.answer.methods[m]?.time;
  if (!t) return <span className="dim">–</span>;
  return <><span>{ms(t.median_ms, unit)}</span> <span className="dim">{ms(t.p10_ms, unit)}–{ms(t.p90_ms, unit)}</span></>;
}

export function MethodTable({ doc, target, shown, mode, live, liveOn, methods, onToggle }: {
  doc: Doc; target: string; shown: Shown[]; mode: Mode; live: Map<number, Live>; liveOn: boolean;
  methods: Set<Method>; onToggle: (m: Method) => void;
}) {
  const t = doc.targets[target];
  const single = shown.length === 1;
  const medians = [...live.values()].flatMap((v) => v.kind === "ok"
    ? Object.values(v.answer.methods).flatMap((x) => (x.time ? [x.time.p90_ms] : [])) : []);
  const unit = unitFor(medians);
  const cost = mode === "time" ? `live time, ${unitLabel(unit)} (median, p10–p90)` : "distances";
  return (
    <table className="methods" data-testid="method-table" data-mode={mode}>
      <thead>
        <tr>
          <th className="m">method <span className="dim">· click to show its stop</span></th>
          {single ? (
            <>
              <th className="n">stop L</th>
              <th className="n wide">{cost}</th>
              <th className="n">recall</th>
              <th className="n">model calls</th>
              <th className="v">vs matched fixed ef</th>
            </>
          ) : shown.map((s) => <th key={s.name} className="n">{s.label} <span className="dim">{mode === "time" ? unitLabel(unit) : "dist."} · recall</span></th>)}
        </tr>
      </thead>
      <tbody>
        {METHODS.map((m) => {
          const style = STYLE[m];
          const on = methods.has(m);
          const detail = tunedDetail(t, m);
          const head = (
            <td className="m">
              <button className={`toggle${on ? " on" : ""}`} onClick={() => onToggle(m)} aria-pressed={on}
                data-testid={`legend-${m}`} title={on ? "hide its stop markers" : "show its stop markers"}>
                <Swatch shape={style.shape} color={style.color} hollow={style.hollow} />
                <span className="name">{style.label}</span>
                {detail && <span className="dim"> · {detail}</span>}
                {style.tuned && <span className="tag">tuned</span>}
              </button>
            </td>
          );
          if (single) {
            const q = shown[0].query;
            const { stop, why } = stopOf(doc, q, target, m);
            const matched = stopOf(doc, q, target, "fixed_matched").stop;
            if (!stop) {
              return <tr key={m} data-testid={`row-${m}`} data-out="1">{head}<td colSpan={5} className="why">{why}</td></tr>;
            }
            const loss = m !== "fixed_matched" && m !== "oracle" && lossVsMatched(stop, matched);
            return (
              <tr key={m} data-testid={`row-${m}`} data-loss={loss ? "1" : "0"} className={m === "budget_beam" ? "ours" : ""}>
                {head}
                <td className="n">{stop.stop}</td>
                <td className="n wide" data-testid={`cost-${m}`}>{mode === "time" ? timeCell(live.get(q.test_index), m, unit, liveOn) : int(stop.dist)}</td>
                <td className="n">{stop.recall.toFixed(1)}</td>
                <td className="n">{stop.calls}</td>
                <td className="v">{m === "fixed_matched" ? <span className="dim">the plain search</span>
                  : !matched ? <span className="dim">–</span>
                  : loss ? <><span className="loss" data-testid={`loss-${m}`}>loss</span>
                    <span className="dim">{stop.recall < matched.recall ? ` recall −${(matched.recall - stop.recall).toFixed(1)}` : ""}
                      {stop.dist > matched.dist ? ` +${Math.round((100 * (stop.dist - matched.dist)) / matched.dist)}% dist.` : ""}</span></>
                  : stop.dist < matched.dist ? `−${Math.round((100 * (matched.dist - stop.dist)) / matched.dist)}% dist.`
                  : <span className="dim">same</span>}</td>
              </tr>
            );
          }
          return (
            <tr key={m} data-testid={`row-${m}`} className={m === "budget_beam" ? "ours" : ""}>
              {head}
              {shown.map((s) => {
                const { stop } = stopOf(doc, s.query, target, m);
                const matched = stopOf(doc, s.query, target, "fixed_matched").stop;
                if (!stop) return <td key={s.name} className="n dim">–</td>;
                const loss = m !== "fixed_matched" && m !== "oracle" && lossVsMatched(stop, matched);
                const answer = live.get(s.query.test_index);
                const tm = answer?.kind === "ok" ? answer.answer.methods[m]?.time : null;
                return (
                  <td key={s.name} className="n">
                    {mode === "time" ? (tm ? ms(tm.median_ms, unit) : <span className="dim">{answer?.kind === "pending" ? "timing…" : answer?.kind === "error" ? "refused" : liveOn ? "queued" : "off"}</span>) : int(stop.dist)}
                    <span className="dim"> · {stop.recall.toFixed(1)}</span>
                    {loss && <span className="loss-small"> loss</span>}
                  </td>
                );
              })}
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
