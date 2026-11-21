import { Tip } from "@/components/ui/tooltip";
import { memo } from "react";
import { Card, CardHeader } from "@/components/ui/card";
import { MatchInfo, NoteInfo } from "@/features/NoteInfo";
import { int, STYLE, targetLabel, times, type Mode } from "@/lib/data";
import type { GroupId, GroupMetric, GroupRecord, GroupTarget, Method, Ratio } from "@/lib/types";
import { MATCHED, MATCH_NOTE, ruleText, screenText } from "@/lib/wording";
import { Axis, Strip } from "./SpeedupChart";
import { useWidth } from "./usePlot";

interface NumericRow {
  method: Method;
  record: GroupRecord;
  metric: GroupMetric;
  value: NonNullable<Ratio>;
}

interface MissingRow {
  method: Method;
  reason: string;
  record?: GroupRecord;
}

const methodLabel = (method: Method) => method === "fixed" ? "fixed ef (plain search)" : STYLE[method].label;

function TunedStar() {
  return <Tip side="top" content="Tuned per target on calibration queries"><span tabIndex={0} aria-label="Tuned per target on calibration queries" className="ml-1 text-accent">★</span></Tip>;
}

function RecordDetails({record}: {record: GroupRecord}) {
  return <><p>{record.source?.record}</p><p className="mt-2">Reference · {record.denominator?.what ?? "Unavailable"}</p>
    <p>{record.denominator?.record}</p></>;
}

function costAndRecall({metric, value}: NumericRow, mode: Mode) {
  const ratio = value[0];
  const cost = mode === "time"
    ? ratio > 1 ? "faster" : ratio < 1 ? "slower" : "same time"
    : ratio > 1 ? "fewer distances" : ratio < 1 ? "more distances" : "same distances";
  const {recall_mean: recall, denominator_recall_mean: reference} = metric;
  if (recall == null || reference == null) return `${cost} · recall unavailable`;
  const difference = recall - reference;
  const change = Math.abs(difference) <= 0.001 + Number.EPSILON ? "same recall"
    : difference > 0 ? "higher recall" : "lower recall";
  return `${cost} · ${change}`;
}

function RatioPlot({rows, mode, all, matchNote}: {rows: NumericRow[]; mode: Mode; all: boolean; matchNote?: string}) {
  const [plotRef, width] = useWidth<HTMLSpanElement>();
  const extent = rows.flatMap(({value}) => value.filter((n): n is number => n != null && n > 0));
  const domain: [number, number] = [Math.min(1, ...extent) / 1.12, Math.max(1, ...extent) * 1.12];
  const reference = rows[0]?.record.denominator?.what;
  const sharedReference = rows.every(row => row.record.denominator?.what === reference) ? reference : undefined;
  const sections = all ? [{tuned: false, rows: [...rows].sort((a, b) => b.value[0] - a.value[0])}] : [false, true].map(tuned => {
    const members = rows.filter(({method}) => STYLE[method].tuned === tuned);
    // The input is in target method order, which the stable sort preserves for exact ties.
    return {tuned, rows: members};
  });
  return <>
    <div className="group-records" data-testid="group-plot">
      <div className="group-record bg-chrome text-sm text-muted">
        <span>Method</span><span ref={plotRef}>{width > 0 && <Axis width={width} domain={domain} />}</span>
        <span className="text-right">{mode === "time" ? "Time ratio" : "Distance ratio"}<br />95% interval</span>
        <span className="text-right">Mean recall<br />method / reference</span>
      </div>
      {sections.filter(section => section.rows.length > 0).map(section => <div key={String(section.tuned)}
        data-testid={all ? "group-plot-ranked" : section.tuned ? "group-plot-tuned" : "group-plot-untuned"}
        role={section.tuned ? "group" : undefined} aria-labelledby={section.tuned ? "group-tuned-heading" : undefined}>
        {section.tuned && <h3 id="group-tuned-heading" className="border-b border-line bg-chrome px-5 pb-2 pt-3 text-sm font-medium text-muted">
          Tuned per target (settings chosen on calibration queries)
        </h3>}
        {section.rows.map(row => {
          const {method, record, metric, value} = row;
          const style = STYLE[method];
          const label = methodLabel(method);
          return <div key={method} data-method={method} data-testid={`group-row-${method}`} data-status="available"
            className={`group-record ${method === "budget_beam" ? "bg-accent/5" : ""}`}>
            <div className="min-w-0 leading-tight">
              <span className={method === "budget_beam" ? "font-semibold text-accent" : ""}>{label}</span>{all && style.tuned && <TunedStar />}
              {method === "fixed_matched" && matchNote && <MatchInfo note={matchNote} />}
              {all && !sharedReference && record.denominator?.what && <small className="block text-muted">{record.denominator.what}</small>}
              {!all && record.source && <NoteInfo label={`Record for ${label}`}><RecordDetails record={record} /></NoteInfo>}
            </div>
            <div>{width > 0 && <Strip v={value} width={width} domain={domain} color={style.color}
              shape={style.shape === "tick" ? "circle" : style.shape} hollow={style.hollow || method === "oracle"} dashed={method === "oracle"} />}</div>
            <div className="num"><strong>{times(value[0], value[0] < 1 ? 3 : 2)}</strong>
              <div className="text-sm text-muted">{value[1] != null && value[2] != null ? `${value[1].toFixed(2)}–${value[2].toFixed(2)}` : "No interval"}</div>
            </div>
            <div className="num text-sm" aria-label="Method and reference mean recall">
              {metric.recall_mean?.toFixed(3) ?? "Unavailable"} / {metric.denominator_recall_mean?.toFixed(3) ?? "Unavailable"}
              <div className="font-sans text-muted">{all ? metric.verdict : costAndRecall(row, mode)}</div>
            </div>
            {metric.interval_note && <p className="col-span-full text-sm text-muted">{screenText(metric.interval_note)}</p>}
          </div>;
        })}
      </div>)}
    </div>
    <p className="px-6 pt-3 text-sm text-muted">Above 1× means {mode === "time" ? "faster search" : "fewer distances"}. {all && sharedReference ? `Reference · ${sharedReference}.` : "Reference recall is for the record’s own fixed ef."}</p>
  </>;
}

export const GroupChart = memo(function GroupChart({block, id, target, mode}: {
  block: GroupTarget; id: GroupId; target: string; mode: Mode;
}) {
  const group = block.groups[id];
  const matchNote = block.matched.status === "available" ? (block.matched.note ?? MATCH_NOTE) : undefined;
  const numeric: NumericRow[] = [];
  const missing = new Map<string, MissingRow[]>();
  let replayReference = false;
  for (const method of block.methods) {
    const record = group.at_target?.[method];
    const metric = record?.[mode];
    if (record?.status === "available" && metric?.status === "available" && typeof metric.ratio === "number" && Number.isFinite(metric.ratio)) {
      numeric.push({method, record, metric, value: [metric.ratio, metric.low ?? null, metric.high ?? null]});
      continue;
    }
    let status = (record?.status === "available" ? metric?.status : record?.status) ?? "unavailable";
    let reason = (record?.status === "available" ? metric?.reason ?? metric?.verdict : undefined) ?? record?.reason ?? group.reason;
    if (method === "fixed_matched" && status === "not_a_curve") {
      if (block.matched.status === "available") {
        replayReference = true;
        continue;
      }
      status = "unavailable";
      reason = block.matched.reason ?? group.reason ?? "No eligible match at this target.";
    }
    if (status === "available") status = "unavailable";
    if (!missing.has(status)) missing.set(status, []);
    missing.get(status)!.push({method, record, reason: reason ?? "This group record has no estimate for this measure."});
  }
  const statusGroups = [...missing].sort(([a], [b]) => Number(a === "out_of_range") - Number(b === "out_of_range"));

  return <Card data-testid="group-ratios" data-mode={mode} className="pb-4">
    <CardHeader title={`${group.label}${group.count == null ? "" : ` · ${int(group.count)} test queries`}`}
      description={`at exactly ${targetLabel(target)} mean recall on all test queries, quiet-machine records`} />
    <p className="px-6 py-3 text-sm text-muted">The target is set on all test queries. Each method is compared with the plain-search baseline in its own benchmark record.
      {id !== "all" && " For groups selected by outcome, the ratios describe those particular queries."}</p>
    {numeric.length > 0 && <RatioPlot rows={numeric} mode={mode} all={id === "all"} matchNote={matchNote} />}
    {statusGroups.length > 0 && <div data-testid="group-statuses" className="mx-6 mt-3 space-y-2 border-t border-line pt-2">
      {statusGroups.map(([status, rows]) => <div key={status}>
        {status === "out_of_range" && <h3 className="mb-1 text-sm font-medium text-muted">Out of range</h3>}
        <ul className="grid gap-x-5 sm:grid-cols-2">{rows.map(({method, record, reason}) => {
          const label = methodLabel(method);
          const detail = ruleText(reason.replace(/\s*\(vs_fixed_matched\)/g, ""), block.matched.note);
          return <li key={method} data-method={method} data-status={status} data-testid={`group-row-${method}`}
            className="flex items-center justify-between gap-2 text-sm">
            <span>{label}{STYLE[method].tuned && (id === "all" ? <TunedStar /> : <span className="text-muted"> · tuned</span>)}
              {status !== "out_of_range" && <span className="text-muted"> · {status.replace(/_/g, " ")}</span>}</span>
            <NoteInfo label={`Details for ${label}`}>
              <p>{detail}</p>
              {method === "fixed_matched" && matchNote && !detail.includes(matchNote) && <p>{matchNote}</p>}
              {record?.source && <RecordDetails record={record} />}
            </NoteInfo>
          </li>;
        })}</ul>
      </div>)}
    </div>}
    {id === "all" && <p className="px-6 pt-2 text-sm">★ Tuned per target on calibration queries</p>}
    {replayReference && <footer data-method="fixed_matched" data-testid="group-reference" className="mx-6 mt-3 flex items-center border-t border-line pt-2 text-sm text-muted">
      Replay reference · {MATCHED} <NoteInfo label="How fixed ef is matched">
        <p>{matchNote}</p><p className="mt-2">The replay uses one matched list size. The group chart uses the fixed-ef reference from each method’s record.</p>
      </NoteInfo>
    </footer>}
  </Card>;
});
