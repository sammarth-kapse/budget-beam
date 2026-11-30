// Small shared pieces: loading and empty states, and the hatched band's caption.
import { LoaderCircle, TriangleAlert } from "lucide-react";
import type { ReactNode } from "react";
import type { Stop } from "@/lib/types";
import { MatchInfo, NoteInfo } from "./NoteInfo";
import { STYLE } from "@/lib/data";
import { Card } from "@/components/ui/card";
import { cn } from "@/lib/utils";

export function StorageNote({note, className}: {note?: string; className?: string}) {
  return note ? <p data-testid="storage-note" className={cn("max-w-[85ch] text-sm text-muted", className)}>{note}</p> : null;
}

export function WholeQueryTiming({note, reason, table = false}: {note?: string; reason?: string; table?: boolean}) {
  return <div className="space-y-1 px-6 py-2 text-sm text-muted" data-testid="whole-query-timing">
    <p>{reason ?? "Checkpoint timing is unavailable."} The chart counts distances; whole-query times are {table ? "in the table" : "at each stop"}.{note ? ` ${note}` : ""}</p>
  </div>;
}

export function Loading({ text, error, children }: { text: string; error?: boolean; children?: ReactNode }) {
  return (
    <Card className="flex min-h-[220px] flex-col items-center justify-center gap-3 px-6 py-10 text-center" data-testid={error ? "error" : "loading"}>
      {error ? <TriangleAlert className="size-6 text-ink" strokeWidth={1.75} /> : <LoaderCircle className="size-6 animate-spin text-muted" strokeWidth={1.75} />}
      <p className="max-w-[65ch] text-ink">{text}</p>
      {children}
    </Card>
  );
}

const change = (a: number, b: number, less: string, more: string, same: string) =>
  b === a ? same : b < a ? `${Math.round((100 * (a - b)) / a)}% ${less}` : `${Math.round((100 * (b - a)) / a)}% ${more}`;

export const LIVE_TIME_NOTE = "These times are the timed pass of this query, made just now on this laptop: each method's " +
  "whole query, median of its runs, warm cache, the numbers in the table below. The path chart places each method on a " +
  "separate instrumented pass with a clock at every checkpoint, which can differ. Live timings vary with machine load. " +
  "The distance counts do not vary.";

/** Describe the band above a search path: time on this laptop (when both times exist),
 * counted distances, and both methods' recall. `live`: the time is Live Search's timed pass
 * (`runs` runs per method). */
export function BandNote({ fixed, bb, reference = "fixed_matched", note, extra, time, live, runs }: {
  extra?: boolean; reference?: "fixed_matched" | "fixed"; note?: string; fixed: Stop | null; bb: Stop | null;
  time?: { fixed: number | null | undefined; bb: number | null | undefined }; live?: boolean; runs?: number;
}) {
  if (!fixed || !bb) return <span className="text-muted">A stop comparison is unavailable at this target.</span>;
  const loss = extra ?? (bb.dist > fixed.dist || bb.recall < fixed.recall);
  const parts: string[] = [];
  const timed = time?.fixed != null && time.bb != null && time.fixed > 0;
  if (timed) parts.push(`${change(time.fixed!, time.bb!, "less time", "more time", "same time")} ${live ? `(timed, ${runs ? `${runs} runs, ` : ""}this laptop)` : "on this laptop"}`);
  parts.push(change(fixed.dist, bb.dist, "fewer distances", "more distances", "same distance count"));
  const diff = bb.recall - fixed.recall;
  parts.push(`recall ${bb.recall.toFixed(1)} vs ${fixed.recall.toFixed(1)}${diff === 0 ? " (equal)" : ` (${Math.abs(diff).toFixed(1)} ${diff > 0 ? "higher" : "lower"})`}`);
  return (
    <span className="inline-flex items-center gap-2" data-testid="band-note" data-style={loss ? "loss" : "saved"}>
      <span aria-hidden="true" className="inline-block h-3.5 w-6 rounded-sm border border-line"
        style={{ background: loss ? "repeating-linear-gradient(45deg,var(--hatch-loss) 0 1.5px,transparent 1.5px 6px),repeating-linear-gradient(-45deg,var(--hatch-loss) 0 1.5px,transparent 1.5px 6px)" : "repeating-linear-gradient(45deg,var(--hatch-saved) 0 2px,transparent 2px 7px)" }} />
      <span>Budget Beam vs {STYLE[reference].label} {reference === "fixed_matched" && <MatchInfo note={note} />} · {parts.join(" · ")}</span>
      {live && timed && <NoteInfo label="About the live time"><p data-testid="live-time-note">{LIVE_TIME_NOTE}</p></NoteInfo>}
    </span>
  );
}
