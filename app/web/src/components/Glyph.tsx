// The method marker as a small inline icon for tables and legends (the charts draw the
// same shapes with Plot's symbols), and Budget Beam's logo.
import type { ReactNode } from "react";
import type { Shape } from "@/lib/data";
import { COLORS } from "@/lib/data";

import { LOGOS, LOGO_NAME, beamD, beamPath, type LogoPart } from "@/lib/logo";

export { LOGOS };
export const LOGO = LOGOS[LOGO_NAME];

function parts(list: LogoPart[], color: string): ReactNode {
  return list.map((p, i) => p.kind === "circle" ? <circle key={i} cx={p.cx} cy={p.cy} r={p.r} fill={color} />
    : p.kind === "poly" ? <polygon key={i} points={p.points} fill={color} stroke={color} strokeWidth={0.6} strokeLinejoin="round" />
    : p.kind === "rect" ? <rect key={i} x={p.x} y={p.y} width={p.w} height={p.h} rx={1} fill={color} />
    : <line key={i} x1={p.x1} y1={p.y1} x2={p.x2} y2={p.y2} stroke={color} strokeWidth={2.4} strokeLinecap="round" />);
}

/** A logo candidate as an SVG (the nav header draws LOGO). */
export function Logo({ logo = LOGO, size = 22, color = COLORS.bb }: { logo?: LogoPart[]; size?: number; color?: string }) {
  return <svg width={size} height={size} viewBox="0 0 24 24" aria-hidden="true" className="shrink-0">{parts(logo, color)}</svg>;
}

/** Budget Beam's mark in the navigation header. */
export function BrandMark({ size = 22 }: { size?: number }) {
  return <Logo size={size} />;
}

/** Plot (d3) symbol for the beam marker: `size` is the area of a circle of radius R. */
export const beamSymbol = {
  draw(context: CanvasPath, size: number) {
    beamPath(context, Math.sqrt(size / Math.PI));
  },
};

/** Plot's `symbol` for a method's shape. */
export function plotSymbol(shape: Shape) {
  return shape === "beam" ? beamSymbol : shape === "tick" ? "circle" : shape;
}

export function Swatch({ shape, color, hollow, size = 16, dim }: { shape: Shape; color: string; hollow: boolean; size?: number; dim?: boolean }) {
  const r = size * 0.34;
  const fill = hollow ? COLORS.surface : color;
  const common = { fill, stroke: color, strokeWidth: hollow ? 1.8 : 0 };
  let mark;
  switch (shape) {
    case "circle": mark = <circle r={r} {...common} />; break;
    case "diamond": mark = <rect x={-r * 0.85} y={-r * 0.85} width={r * 1.7} height={r * 1.7} transform="rotate(45)" {...common} />; break;
    case "beam": mark = <path d={beamD(r * 1.05)} strokeLinejoin="round" {...common} />; break;
    case "triangle": mark = <path d={`M0,${-r * 1.1} L${r * 1.05},${r * 0.75} L${-r * 1.05},${r * 0.75} Z`} strokeLinejoin="round" {...common} />; break;
    case "square": mark = <rect x={-r * 0.85} y={-r * 0.85} width={r * 1.7} height={r * 1.7} rx={1} {...common} />; break;
    case "hexagon": {
      const pts = Array.from({ length: 6 }, (_, i) => {
        const a = (Math.PI / 3) * i + Math.PI / 6;
        return `${(Math.cos(a) * r * 1.05).toFixed(2)},${(Math.sin(a) * r * 1.05).toFixed(2)}`;
      }).join(" ");
      mark = <polygon points={pts} strokeLinejoin="round" {...common} />;
      break;
    }
    case "tick": mark = <line y1={-r * 1.4} y2={r * 1.4} stroke={color} strokeWidth={1.8} strokeDasharray="3 2" />; break;
  }
  return (
    <svg width={size} height={size} viewBox={`${-size / 2} ${-size / 2} ${size} ${size}`} aria-hidden="true"
      className="shrink-0" style={{ opacity: dim ? 0.55 : 1 }}>{mark}</svg>
  );
}
