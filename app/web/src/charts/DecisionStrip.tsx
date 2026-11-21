// Budget Beam's decision at each checkpoint: the C++ policy's best predicted gain per
// distance (bars) against its price (dashed), and where it stopped.
import * as Plot from "@observablehq/plot";
import { COLORS, priceText } from "@/lib/data";
import { MARGIN } from "./PathChart";
import { FONT, usePlot } from "./usePlot";

const AFTER = 3;
const AFTER_LABEL = "After stop · not evaluated";

export interface StripPoint { x: number; best: number | null }

export function DecisionStrip({ points, codes, price, out, domain }: {
  points: StripPoint[]; codes: string; price: number; out: boolean; domain?: [number, number];
}) {
  const height = domain ? 92 : 120;
  const marginLeft = domain ? MARGIN.left : 8;
  const marginRight = domain ? MARGIN.right : 70;
  const firstStop = codes.indexOf("0");
  const stopIndex = firstStop >= 0 ? firstStop : points.length - 1;
  const indexed = points.map((p, i) => ({ ...p, i }));
  const decided = (i: number) => codes[i] === "1" || codes[i] === "0";
  const shown = indexed.filter(p => p.best !== null && (domain ? p.x <= domain[1] : p.i <= stopIndex && decided(p.i)));
  // Results: up to three full-grid scores right after the stop, which the search never asked.
  const after = domain || out || firstStop < 0 ? []
    : indexed.slice(stopIndex + 1, stopIndex + 1 + AFTER).filter(p => p.best !== null && decided(p.i));
  const positive = [...shown, ...after].map((p) => p.best as number).filter((v) => v > 0);
  const hi = Math.max(price, ...positive) * 2;
  const lo = Math.min(price, ...positive) / 3;
  // Every positive score is at least 3 lo; a score of zero or below still gets a visible stub.
  const floor = lo * 1.8;
  const top = (p: { best: number | null }) => Math.max(p.best as number, floor);
  const ref = usePlot((width) => {
    const before = shown.filter((p) => p.i < stopIndex || out);
    const stop = out ? [] : shown.filter((p) => p.i === stopIndex);
    const stopLabel = !domain && !out ? indexed.slice(stopIndex, stopIndex + 1) : stop;
    const later = out || !domain ? [] : shown.filter((p) => p.i > stopIndex);
    const checkpoint = (p: typeof shown[number]) => p.i + 1;
    const x = domain ? (p: typeof shown[number]) => p.x : checkpoint;
    const xDomain: [number, number] = domain ?? [0.5, points.length + 0.5];
    const inner = width - marginLeft - marginRight;
    const pixels = (value: number) => domain ? Math.log(value) : value;
    const scale = inner / (pixels(xDomain[1]) - pixels(xDomain[0]));
    let gap = domain ? Infinity : scale;
    for (let i = 1; i < shown.length; i++) {
      gap = Math.min(gap, (pixels(x(shown[i])) - pixels(x(shown[i - 1]))) * scale);
    }
    const barW = Math.max(3, Math.min(12, gap * 0.6));
    const half = barW / 2 / scale;
    const bar = (data: typeof shown, stroke: string, opacity: number, label: string) =>
      Plot.ruleX(data, { x, y1: lo, y2: top, stroke, strokeOpacity: opacity, strokeWidth: barW, ariaLabel: () => label });
    const lastAfter = after[after.length - 1];
    const flip = !!lastAfter && lastAfter.i + 1 > points.length - 4;
    return Plot.plot({
      width, height, marginLeft, marginRight, marginTop: domain ? 8 : 16, marginBottom: 22, style: FONT,
      x: { type: domain ? "log" : "linear", domain: xDomain, axis: null },
      y: { type: "log", domain: [lo, hi], axis: null },
      marks: [
        Plot.ruleX(shown.filter(p => !out && p.i <= stopIndex && decided(p.i)), {
          x, stroke: COLORS.muted, strokeOpacity: 0.22, strokeWidth: 1,
        }),
        Plot.ruleY([lo], { stroke: COLORS.grid }),
        Plot.rect(after, {
          x1: p => checkpoint(p) - half, x2: p => checkpoint(p) + half, y1: lo, y2: top,
          fill: "none", stroke: COLORS.muted, strokeOpacity: 0.8, strokeWidth: 1, strokeDasharray: "3 2",
          ariaLabel: () => AFTER_LABEL,
        }),
        bar(before, COLORS.ink, 0.7, "Evaluated checkpoint"),
        bar(later, COLORS.ink, 0.4, "Checkpoint after stop"),
        bar(stop, COLORS.bb, 1, "Evaluated checkpoint"),
        out ? null : Plot.ruleY([price], { stroke: COLORS.bb, strokeWidth: 2, strokeDasharray: "7 4" }),
        out ? null : Plot.text([price], { x: xDomain[1], y: price, text: () => `λ ${priceText(price)}`, dx: 10, textAnchor: "start", fill: COLORS.ink }),
        Plot.text(stopLabel, { x, y: domain ? lo : top, text: () => "stop", dy: domain ? 13 : -7, fill: COLORS.bb, fontWeight: 600 }),
        after.length ? Plot.text([flip ? lastAfter : after[0]], {
          x: p => checkpoint(p) + (flip ? half : -half), y: lo, dy: 13, text: () => AFTER_LABEL,
          textAnchor: flip ? "end" : "start", fill: COLORS.muted,
        }) : null,
      ],
    });
  }, [points, codes, price, out, domain, height]);
  return (
    <div className="mt-3 border-t border-line pt-4">
      <p className="pr-2 text-sm text-muted" style={{ paddingLeft: marginLeft }}>
        {out ? "Budget Beam is out of range at this target (its price chosen on calibration queries misses it): no price or stop drawn."
          : "Budget Beam at each checkpoint: predicted gain per distance (bars) against its price λ (dashed). It stops at the first bar below."}
      </p>
      <div ref={ref} className="plot w-full" style={{ height }} data-testid="decision-strip" data-stop={out ? "" : String(stopIndex)}
        data-after={after.map(p => p.i).join(",")}
        role="img" aria-label="Budget Beam's predicted gain per distance at each checkpoint against its price" />
    </div>
  );
}
