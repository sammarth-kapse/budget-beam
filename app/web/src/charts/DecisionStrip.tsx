// Budget Beam's decision at each checkpoint: the C++ policy's best predicted gain per
// distance (bars) against its price (dashed), and where it stopped. Same x axis as the
// path chart above it.
import * as Plot from "@observablehq/plot";
import { COLORS, priceText } from "@/lib/data";
import { MARGIN } from "./PathChart";
import { FONT, usePlot } from "./usePlot";

export interface StripPoint { x: number; best: number | null }

export function DecisionStrip({ points, codes, price, out, domain, height = 92 }: {
  points: StripPoint[]; codes: string; price: number; out: boolean; domain: [number, number]; height?: number;
}) {
  const firstStop = codes.indexOf("0");
  const stopIndex = firstStop >= 0 ? firstStop : points.length - 1;
  const shown = points.map((p, i) => ({ ...p, i })).filter((p) => p.best !== null && p.x <= domain[1]);
  const positive = shown.map((p) => p.best as number).filter((v) => v > 0);
  const hi = Math.max(price, ...positive) * 2;
  const lo = Math.min(price, ...positive) / 3;
  const top = (p: { best: number | null }) => ((p.best as number) > 0 ? Math.max(p.best as number, lo * 1.2) : lo * 1.2);
  const ref = usePlot((width) => {
    const before = shown.filter((p) => p.i < stopIndex || out);
    const stop = out ? [] : shown.filter((p) => p.i === stopIndex);
    const after = out ? [] : shown.filter((p) => p.i > stopIndex);
    const xs = shown.map((p) => p.x).sort((a, b) => a - b);
    let gap = Infinity;
    const inner = width - MARGIN.left - MARGIN.right;
    const px = (v: number) => (Math.log(v / domain[0]) / Math.log(domain[1] / domain[0])) * inner;
    for (let j = 1; j < xs.length; j++) gap = Math.min(gap, px(xs[j]) - px(xs[j - 1]));
    const barW = Math.max(3, Math.min(12, gap * 0.6));
    const bar = (data: typeof shown, stroke: string, opacity: number) =>
      Plot.ruleX(data, { x: "x", y1: lo, y2: top, stroke, strokeOpacity: opacity, strokeWidth: barW });
    return Plot.plot({
      width, height, marginLeft: MARGIN.left, marginRight: MARGIN.right, marginTop: 8, marginBottom: 22, style: FONT,
      x: { type: "log", domain, axis: null },
      y: { type: "log", domain: [lo, hi], axis: null },
      marks: [
        Plot.ruleX(shown.filter(p => !out && p.i <= stopIndex && (codes[p.i] === "1" || codes[p.i] === "0")), {
          ariaLabel: "Evaluated checkpoints", x: "x", stroke: COLORS.muted, strokeOpacity: 0.22, strokeWidth: 1,
        }),
        Plot.ruleY([lo], { stroke: COLORS.grid }),
        bar(before, COLORS.ink, 0.7),
        bar(after, COLORS.ink, 0.4),
        bar(stop, COLORS.bb, 1),
        out ? null : Plot.ruleY([price], { stroke: COLORS.bb, strokeWidth: 2, strokeDasharray: "7 4" }),
        out ? null : Plot.text([price], { x: domain[1], y: price, text: () => `λ ${priceText(price)}`, dx: 10, textAnchor: "start", fill: COLORS.ink }),
        Plot.text(stop, { x: "x", y: lo, text: () => "stop", dy: 13, fill: COLORS.bb, fontWeight: 600 }),
      ],
    });
  }, [points, codes, price, out, domain, height]);
  return (
    <div className="mt-3 border-t border-line pt-4">
      <p className="px-0 text-sm text-muted" style={{ paddingLeft: MARGIN.left }}>
        {out ? "Budget Beam is out of range at this target (its price chosen on calibration queries misses it): no price or stop drawn."
          : "Budget Beam at each checkpoint: predicted gain per distance (bars) against its price λ (dashed). It stops at the first bar below."}
      </p>
      <div ref={ref} className="plot w-full" style={{ height }} data-testid="decision-strip" data-stop={out ? "" : String(stopIndex)}
        role="img" aria-label="Budget Beam's predicted gain per distance at each checkpoint against its price" />
    </div>
  );
}
