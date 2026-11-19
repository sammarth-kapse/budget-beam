import type { Shape } from "./data";
import { COLORS } from "./data";

/** One marker glyph, centred on (0, 0). Hollow glyphs are tuned rows. */
export function Glyph({ shape, color, hollow, r = 8, halo = true }: {
  shape: Shape; color: string; hollow: boolean; r?: number; halo?: boolean;
}) {
  const fill = hollow ? COLORS.bg : color;
  const stroke = hollow ? color : halo ? COLORS.bg : "none";
  const sw = hollow ? 2.5 : halo ? 2 : 0;
  const common = { fill, stroke, strokeWidth: sw };
  switch (shape) {
    case "circle":
      return <circle r={r} {...common} />;
    case "diamond":
      return <rect x={-r * 0.82} y={-r * 0.82} width={r * 1.64} height={r * 1.64} transform="rotate(45)" {...common} />;
    case "triangle":
      return <path d={`M0,${-r * 1.1} L${r},${r * 0.7} L${-r},${r * 0.7} Z`} strokeLinejoin="round" {...common} />;
    case "square":
      return <rect x={-r * 0.78} y={-r * 0.78} width={r * 1.56} height={r * 1.56} rx={1.5} {...common} />;
    case "hex": {
      const pts = Array.from({ length: 6 }, (_, i) => {
        const a = (Math.PI / 3) * i + Math.PI / 6;
        return `${(Math.cos(a) * r).toFixed(2)},${(Math.sin(a) * r).toFixed(2)}`;
      }).join(" ");
      return <polygon points={pts} strokeLinejoin="round" {...common} />;
    }
    case "tick":
      return <line y1={-r * 2.4} y2={r * 2.4} stroke={color} strokeWidth={2} strokeDasharray="4 3" />;
  }
}

/** A small inline swatch for legends and tables. */
export function Swatch({ shape, color, hollow, size = 18 }: { shape: Shape; color: string; hollow: boolean; size?: number }) {
  return (
    <svg width={size} height={size} viewBox={`${-size / 2} ${-size / 2} ${size} ${size}`} aria-hidden="true" className="swatch">
      <Glyph shape={shape === "tick" ? "tick" : shape} color={color} hollow={hollow} r={shape === "tick" ? 3.4 : 6} halo={false} />
    </svg>
  );
}
