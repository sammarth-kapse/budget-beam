// The method marker as a small inline icon for tables and legends (the charts draw the
// same shapes with Plot's symbols).
import type { Shape } from "@/lib/data";
import { COLORS } from "@/lib/data";

export function Swatch({ shape, color, hollow, size = 16, dim }: { shape: Shape; color: string; hollow: boolean; size?: number; dim?: boolean }) {
  const r = size * 0.34;
  const fill = hollow ? COLORS.surface : color;
  const common = { fill, stroke: color, strokeWidth: hollow ? 1.8 : 0 };
  let mark;
  switch (shape) {
    case "circle": mark = <circle r={r} {...common} />; break;
    case "diamond": mark = <rect x={-r * 0.85} y={-r * 0.85} width={r * 1.7} height={r * 1.7} transform="rotate(45)" {...common} />; break;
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

/** Budget Beam's mark: a diamond in the accent colour. */
export function BrandMark({ size = 22 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 22 22" aria-hidden="true" className="shrink-0">
      <rect x={6} y={6} width={10} height={10} rx={1.5} transform="rotate(45 11 11)" fill={COLORS.bb} />
    </svg>
  );
}
