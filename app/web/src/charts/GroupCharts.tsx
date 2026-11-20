import { memo } from "react";
import { Card, CardHeader } from "@/components/ui/card";
import { NoteInfo, MatchInfo } from "@/features/NoteInfo";
import { int, STYLE, targetLabel, times, type Mode } from "@/lib/data";
import type { GroupId, GroupTarget, Ratio } from "@/lib/types";
import { MATCH_NOTE, ruleText, screenText } from "@/lib/wording";
import { Axis, Strip } from "./SpeedupChart";
import { useWidth } from "./usePlot";

export const GroupChart = memo(function GroupChart({block, id, target, mode}: {
  block: GroupTarget; id: GroupId; target: string; mode: Mode;
}) {
  const group = block.groups[id];
  const [plotRef, width] = useWidth<HTMLSpanElement>();
  const rows = block.methods.map(method => {
    const record = group.at_target?.[method];
    const metric = record?.[mode];
    const available = record?.status === "available" && metric?.status === "available" && metric.ratio != null;
    const value: Ratio = available ? [metric.ratio!, metric.low ?? null, metric.high ?? null] : null;
    const status = record?.status === "available" ? metric?.status : record?.status;
    const reason = metric?.reason ?? record?.reason ?? group.reason ?? "This group record has no estimate for this measure.";
    return {method, record, metric, value, status: status === "available" && !value ? "unavailable" : status ?? "unavailable", reason};
  });
  const extent = rows.flatMap(({value}) => value?.filter((n): n is number => n != null && n > 0) ?? []);
  const domain: [number, number] = [Math.min(1, ...extent) / 1.12, Math.max(1, ...extent) * 1.12];
  return <Card data-testid="group-ratios" data-mode={mode} className="pb-4">
    <CardHeader title={`${group.label}${group.count == null ? "" : ` · ${int(group.count)} test queries`}`}
      description={`at exactly ${targetLabel(target)} mean recall on all test queries, quiet-machine records`} />
    <p className="px-6 py-3 text-sm text-muted">The target is set on all test queries. Each ratio uses the plain-search ladder in that method’s record.
      {id !== "all" && " For groups selected by outcome, the ratios describe those particular queries."}</p>
    <div className="group-records">
      <div className="group-record bg-chrome text-sm text-muted">
        <span>Method</span><span ref={plotRef}> {width > 0 && <Axis width={width} domain={domain} />}</span>
        <span className="text-right">{mode === "time" ? "Time ratio" : "Distance ratio"}<br />95% interval</span>
        <span className="text-right">Mean recall<br />method / reference</span>
      </div>
      {rows.map(({method, record, metric, value, status, reason}) => {
        const style = STYLE[method];
        const label = method === "fixed" ? "fixed ef (plain search)" : style.label;
        const den = record?.denominator;
        return <div key={method} className={`group-record ${method === "budget_beam" ? "bg-accent/5" : ""}`}
          data-testid={`group-row-${method}`} data-status={status}>
          <div className="min-w-0 leading-tight">
            <span className={method === "budget_beam" ? "font-semibold text-accent" : ""}>{label}</span>
            {method === "fixed_matched" && <MatchInfo note={block.matched.note} />}
            {record?.source && <NoteInfo label={`Record for ${label}`}>
              <p>{record.source.record}</p><p className="mt-2">Reference · {den?.what ?? "Unavailable"}</p><p>{den?.record}</p>
            </NoteInfo>}
          </div>
          {value ? <>
            <div>{width > 0 && <Strip v={value} width={width} domain={domain} color={style.color}
              shape={style.shape === "tick" ? "circle" : style.shape} hollow={style.hollow || method === "oracle"} dashed={method === "oracle"} />}</div>
            <div className="num"><strong>{times(value[0], value[0] < 1 ? 3 : 2)}</strong>
              <div className="text-sm text-muted">{value[1] != null && value[2] != null ? `${value[1].toFixed(2)}–${value[2].toFixed(2)}` : "No interval"}</div>
            </div>
            <div className="num text-sm" aria-label="Method and reference mean recall">
              {metric?.recall_mean?.toFixed(3) ?? "Unavailable"} / {metric?.denominator_recall_mean?.toFixed(3) ?? "Unavailable"}
              <div className="font-sans text-muted">{metric?.verdict}</div>
            </div>
            {metric?.interval_note && <p className="col-span-full text-sm text-muted">{screenText(metric.interval_note)}</p>}
          </> : <p className="col-span-3 text-sm text-muted">
            <strong className="font-medium text-ink">{status.replace(/_/g, " ")}</strong> · {method === "fixed_matched"
              ? screenText(reason.replace(block.matched.note ?? MATCH_NOTE, "").trim())
              : ruleText(reason, block.matched.note)}
          </p>}
        </div>;
      })}
    </div>
    <p className="px-6 pt-3 text-sm text-muted">Above 1× means {mode === "time" ? "faster search" : "fewer distances"}. Reference recall is for the record’s own fixed ef.</p>
  </Card>;
});
