// Budget Beam's decision at each checkpoint: the C++ policy's best predicted gain per
// distance (bars) against its threshold (the price knob, dashed), and where it stopped, on the path chart's x axis.
import * as Plot from "@observablehq/plot";
import { COLORS, priceText } from "@/lib/data";
import { MARGIN } from "./PathChart";
import { FONT, usePlot } from "./usePlot";

export interface StripPoint { x: number; best: number | null }

export function DecisionStrip({ points, codes, price, out, domain }: {
  points: StripPoint[]; codes: string; price: number; out: boolean; domain: [number, number];
}) {
  const height = 92;
  const firstStop = codes.indexOf("0");
  const stopIndex = firstStop >= 0 ? firstStop : points.length - 1;
  const indexed = points.map((p, i) => ({ ...p, i }));
  const decided = (i: number) => codes[i] === "1" || codes[i] === "0";
  const shown = indexed.filter(p => p.best !== null && p.x <= domain[1]);
  const positive = shown.map((p) => p.best as number).filter((v) => v > 0);
  const hi = Math.max(price, ...positive) * 2;
  const lo = Math.min(price, ...positive) / 3;
  // Every positive score is at least 3 lo; a score of zero or below still gets a visible stub.
  const floor = lo * 1.8;
  const top = (p: { best: number | null }) => Math.max(p.best as number, floor);
  const ref = usePlot((width) => {
    const before = shown.filter((p) => p.i < stopIndex || out);
    const stop = out ? [] : shown.filter((p) => p.i === stopIndex);
    const later = out ? [] : shown.filter((p) => p.i > stopIndex);
    // The stop is labelled even where its checkpoint has no score (a stop at the last one).
    const stopLabel = out ? [] : indexed.filter((p) => p.i === stopIndex && p.x <= domain[1]);
    const x = (p: typeof shown[number]) => p.x;
    const scale = (width - MARGIN.left - MARGIN.right) / (Math.log(domain[1]) - Math.log(domain[0]));
    let gap = Infinity;
    for (let i = 1; i < shown.length; i++) gap = Math.min(gap, (Math.log(shown[i].x) - Math.log(shown[i - 1].x)) * scale);
    const barW = Math.max(3, Math.min(12, gap * 0.6));
    const bar = (data: typeof shown, stroke: string, opacity: number, label: string) =>
      Plot.ruleX(data, { x, y1: lo, y2: top, stroke, strokeOpacity: opacity, strokeWidth: barW, ariaLabel: () => label });
    return Plot.plot({
      width, height, marginLeft: MARGIN.left, marginRight: MARGIN.right, marginTop: 8, marginBottom: 22, style: FONT,
      x: { type: "log", domain, axis: null },
      y: { type: "log", domain: [lo, hi], axis: null },
      marks: [
        Plot.ruleX(shown.filter(p => !out && p.i <= stopIndex && decided(p.i)), {
          x, stroke: COLORS.muted, strokeOpacity: 0.22, strokeWidth: 1,
        }),
        Plot.ruleY([lo], { stroke: COLORS.grid }),
        bar(before, COLORS.ink, 0.7, "Evaluated checkpoint"),
        bar(later, COLORS.ink, 0.4, "Checkpoint after stop"),
        bar(stop, COLORS.bb, 1, "Evaluated checkpoint"),
        out ? null : Plot.ruleY([price], { stroke: COLORS.bb, strokeWidth: 2, strokeDasharray: "7 4" }),
        out ? null : Plot.text([price], { x: domain[1], y: price, text: () => `λ ${priceText(price)}`, dx: 10, textAnchor: "start", fill: COLORS.ink }),
        Plot.text(stopLabel, { x: (p: typeof indexed[number]) => p.x, y: lo, text: () => "stop", dy: 13, fill: COLORS.bb, fontWeight: 600 }),
      ],
    });
  }, [points, codes, price, out, domain, height]);
  return (
    <div className="mt-3 border-t border-line pt-4">
      <p className="pr-2 text-sm text-muted" style={{ paddingLeft: MARGIN.left }}>
        {out ? "Budget Beam is out of range at this target (its threshold chosen on calibration queries misses it): no threshold or stop drawn."
          : "Budget Beam at each checkpoint: predicted gain per distance (bars) against its threshold λ (dashed). It stops at the first bar below."}
      </p>
      <div ref={ref} className="plot w-full" style={{ height }} data-testid="decision-strip" data-stop={out ? "" : String(stopIndex)}
        role="img" aria-label="Budget Beam's predicted gain per distance at each checkpoint against its threshold" />
    </div>
  );
}
