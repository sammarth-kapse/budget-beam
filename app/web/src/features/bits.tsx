// Small shared pieces: loading and empty states, and the hatched band's caption.
import { LoaderCircle, TriangleAlert } from "lucide-react";
import type { ReactNode } from "react";
import type { Stop } from "@/lib/types";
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

/** The band between matched fixed ef and Budget Beam: what Budget Beam saved, or the loss. */
export function BandNote({ fixed, bb, unit, x }: { fixed: Stop | null; bb: Stop | null; unit: "distances" | "time"; x?: { fixed: number; bb: number } }) {
  if (!fixed || !bb) return <span className="text-muted">No band: Budget Beam or matched fixed ef has no stop at this target.</span>;
  const a = x ? x.fixed : fixed.dist;
  const b = x ? x.bb : bb.dist;
  const loss = bb.dist > fixed.dist || bb.recall < fixed.recall;
  const parts: string[] = [];
  const word = unit === "time" ? "time, live" : "distances";
  parts.push(b <= a ? `${Math.round((100 * (a - b)) / a)}% less ${word}` : `${Math.round((100 * (b - a)) / a)}% more ${word}`);
  if (bb.recall < fixed.recall) parts.push(`recall ${(fixed.recall - bb.recall).toFixed(1)} lower`);
  if (bb.recall > fixed.recall) parts.push(`recall ${(bb.recall - fixed.recall).toFixed(1)} higher`);
  return (
    <span className="inline-flex items-center gap-2" data-testid="band-note" data-style={loss ? "loss" : "saved"}>
      <span aria-hidden="true" className="inline-block h-3.5 w-6 rounded-sm border border-line"
        style={{ background: loss ? "repeating-linear-gradient(45deg,#1A1A1A55 0 1.5px,transparent 1.5px 6px),repeating-linear-gradient(-45deg,#1A1A1A55 0 1.5px,transparent 1.5px 6px)" : "repeating-linear-gradient(45deg,#D55E004D 0 2px,transparent 2px 7px)" }} />
      <span>{loss && <span className="font-semibold">Loss · </span>}Budget Beam against matched fixed ef: {parts.join(" · ")}</span>
    </span>
  );
}
