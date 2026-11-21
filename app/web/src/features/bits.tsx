// Small shared pieces: loading and empty states, and the hatched band's caption.
import { LoaderCircle, TriangleAlert } from "lucide-react";
import type { ReactNode } from "react";
import type { Stop } from "@/lib/types";
import { MatchInfo } from "./NoteInfo";
import { STYLE } from "@/lib/data";
import { Card } from "@/components/ui/card";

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

/** Describe the band above a search path: time on this laptop (when both times exist),
 * counted distances, and both methods' recall. */
export function BandNote({ fixed, bb, reference = "fixed_matched", note, extra, time }: {
  extra?: boolean; reference?: "fixed_matched" | "fixed"; note?: string; fixed: Stop | null; bb: Stop | null;
  time?: { fixed: number | null | undefined; bb: number | null | undefined };
}) {
  if (!fixed || !bb) return <span className="text-muted">A stop comparison is unavailable at this target.</span>;
  const loss = extra ?? (bb.dist > fixed.dist || bb.recall < fixed.recall);
  const parts: string[] = [];
  if (time?.fixed != null && time.bb != null && time.fixed > 0) parts.push(`${change(time.fixed, time.bb, "less time", "more time", "same time")} on this laptop`);
  parts.push(change(fixed.dist, bb.dist, "fewer distances", "more distances", "same distance count"));
  const diff = bb.recall - fixed.recall;
  parts.push(`recall ${bb.recall.toFixed(1)} vs ${fixed.recall.toFixed(1)}${diff === 0 ? " (equal)" : ` (${Math.abs(diff).toFixed(1)} ${diff > 0 ? "higher" : "lower"})`}`);
  return (
    <span className="inline-flex items-center gap-2" data-testid="band-note" data-style={loss ? "loss" : "saved"}>
      <span aria-hidden="true" className="inline-block h-3.5 w-6 rounded-sm border border-line"
        style={{ background: loss ? "repeating-linear-gradient(45deg,var(--hatch-loss) 0 1.5px,transparent 1.5px 6px),repeating-linear-gradient(-45deg,var(--hatch-loss) 0 1.5px,transparent 1.5px 6px)" : "repeating-linear-gradient(45deg,var(--hatch-saved) 0 2px,transparent 2px 7px)" }} />
      <span>Budget Beam vs {STYLE[reference].label} {reference === "fixed_matched" && <MatchInfo note={note} />} · {parts.join(" · ")}</span>
    </span>
  );
}
