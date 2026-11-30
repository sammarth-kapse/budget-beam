// Budget Beam's logo and chart marker as plain geometry (no imports, so the browser test
// that draws the logo sheet reads the same shapes the app draws).

/** One part of a logo in a 24-unit box. */
export type LogoPart = { kind: "circle"; cx: number; cy: number; r: number } | { kind: "poly"; points: string }
  | { kind: "rect"; x: number; y: number; w: number; h: number } | { kind: "line"; x1: number; y1: number; x2: number; y2: number };

// A search beam that stops when it has enough: a query sends a beam that widens and ends at
// a stop bar. Three candidates were drawn (task UI-3); LOGO picks one, so a switch is one line.
export const LOGOS: Record<"beamStop" | "steppedBeam" | "nodeFan", LogoPart[]> = {
  // A query dot, a beam widening to the right, a stop bar.
  beamStop: [
    { kind: "circle", cx: 3.9, cy: 12, r: 3.1 },
    { kind: "poly", points: "8.1,10.9 17.4,7.2 17.4,16.8 8.1,13.1" },
    { kind: "rect", x: 19.4, y: 2.5, w: 3.4, h: 19 },
  ],
  // The beam in two steps (checkpoints) before the stop bar.
  steppedBeam: [
    { kind: "circle", cx: 3.6, cy: 12, r: 2.7 },
    { kind: "poly", points: "7.4,10.9 11.6,9.9 11.6,14.1 7.4,13.1" },
    { kind: "poly", points: "13.2,9.4 17.4,8 17.4,16 13.2,14.6" },
    { kind: "rect", x: 19.4, y: 2.5, w: 3.4, h: 19 },
  ],
  // The query fanning out to two frontier nodes, then the stop bar.
  nodeFan: [
    { kind: "line", x1: 4, y1: 12, x2: 16.4, y2: 6.2 },
    { kind: "line", x1: 4, y1: 12, x2: 16.4, y2: 17.8 },
    { kind: "circle", cx: 4, cy: 12, r: 3 },
    { kind: "circle", cx: 16.4, cy: 6.2, r: 2.4 },
    { kind: "circle", cx: 16.4, cy: 17.8, r: 2.4 },
    { kind: "rect", x: 19.6, y: 2.5, w: 3.2, h: 19 },
  ],
};
export const LOGO_NAME: keyof typeof LOGOS = "beamStop";

/** A logo part as SVG markup (the sheet) with the same attributes Glyph.tsx renders. */
export function partMarkup(p: LogoPart, color: string): string {
  switch (p.kind) {
    case "circle": return `<circle cx="${p.cx}" cy="${p.cy}" r="${p.r}" fill="${color}"/>`;
    case "poly": return `<polygon points="${p.points}" fill="${color}" stroke="${color}" stroke-width="0.6" stroke-linejoin="round"/>`;
    case "rect": return `<rect x="${p.x}" y="${p.y}" width="${p.w}" height="${p.h}" rx="1" fill="${color}"/>`;
    case "line": return `<line x1="${p.x1}" y1="${p.y1}" x2="${p.x2}" y2="${p.y2}" stroke="${color}" stroke-width="2.4" stroke-linecap="round"/>`;
  }
}

// The chart and table marker: the logo without its query dot (the full logo does not read
// at 12 to 14 px). In marker units (R = the marker's radius) the stop bar is centred on the
// value and the beam comes in from the left, so the bar marks the stop.
export const BEAM = { tip: -1.75, tipHalf: 0.2, end: -0.42, endHalf: 0.72, bar: 0.26, barHalf: 1.08 };

export interface PathSink { moveTo(x: number, y: number): void; lineTo(x: number, y: number): void; closePath(): void }

export function beamPath(ctx: PathSink, R: number, dx = 0) {
  const b = BEAM;
  ctx.moveTo(dx + b.tip * R, -b.tipHalf * R);
  ctx.lineTo(dx + b.end * R, -b.endHalf * R);
  ctx.lineTo(dx + b.end * R, b.endHalf * R);
  ctx.lineTo(dx + b.tip * R, b.tipHalf * R);
  ctx.closePath();
  ctx.moveTo(dx - b.bar * R, -b.barHalf * R);
  ctx.lineTo(dx + b.bar * R, -b.barHalf * R);
  ctx.lineTo(dx + b.bar * R, b.barHalf * R);
  ctx.lineTo(dx - b.bar * R, b.barHalf * R);
  ctx.closePath();
}

/** The marker's SVG path at radius R, its box centred on 0 (icons mark no value). */
export function beamD(R: number): string {
  const out: string[] = [];
  const dx = -((BEAM.tip + BEAM.bar) / 2) * R;
  beamPath({
    moveTo: (x, y) => out.push(`M${x.toFixed(2)},${y.toFixed(2)}`),
    lineTo: (x, y) => out.push(`L${x.toFixed(2)},${y.toFixed(2)}`),
    closePath: () => out.push("Z"),
  }, R, dx);
  return out.join("");
}
