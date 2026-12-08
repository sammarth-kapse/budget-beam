import { useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { targetLabel } from "@/lib/data";

export interface ChartLabel {
  target: number;
  text: string;
  detail?: string;
}

const GAP = 4;
type PositionedLabel = { labels: ChartLabel[]; text: string; left: number; width: number };

/** Target-aligned annotations with measured widths, a minimum gap, and room to wrap. */
export function ChartLabelLane({ labels, targets, margin, swatch }: {
  labels: ChartLabel[];
  targets: number[];
  margin: { left: number; right: number };
  swatch?: ReactNode;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const measures = useRef<HTMLDivElement>(null);
  const [rows, setRows] = useState<PositionedLabel[][]>([]);
  const leftPadding = swatch ? 24 : GAP;
  // Measure each possible adjacent run before paint, including the single labels.
  const candidates = useMemo(() => labels.flatMap((_, start) => labels.slice(start).map((_, offset) => {
    const group = labels.slice(start, start + offset + 1);
    const text = offset === 0 ? group[0].text
      : group.map(label => `${targetLabel(label.target)} ${label.text}`).join(" / ");
    return { start, end: start + offset, labels: group, text };
  })), [labels]);

  useLayoutEffect(() => {
    const lane = ref.current!;
    const measurements = measures.current!;
    const layout = () => {
      const width = Math.floor(lane.getBoundingClientRect().width);
      if (width === 0) return;
      const left = Math.min(leftPadding, width / 4);
      const right = width - Math.min(GAP, width / 4);
      const start = targets[0] - 0.006;
      const end = targets[targets.length - 1] + 0.006;
      const x = (target: number) => margin.left + (target - start) / (end - start) * Math.max(0, width - margin.left - margin.right);
      const positioned = candidates.map((candidate, i) => {
        const naturalWidth = Math.ceil(measurements.children[i].getBoundingClientRect().width);
        const labelWidth = Math.min(naturalWidth, right - left);
        const center = (x(labels[candidate.start].target) + x(labels[candidate.end].target)) / 2;
        return { ...candidate, fits: naturalWidth <= right - left, width: labelWidth,
          left: Math.max(left, Math.min(right - labelWidth, center - labelWidth / 2)) };
      });
      const runs = new Map(positioned.map(label => [`${label.start}-${label.end}`, label]));
      const merged: typeof positioned = [];
      for (let i = 0; i < labels.length; i++) {
        let label = runs.get(`${i}-${i}`)!;
        let previous = merged[merged.length - 1];
        while (previous && label.left - (previous.left + previous.width) < GAP) {
          const combined = runs.get(`${previous.start}-${i}`)!;
          if (!combined.fits) break;
          merged.pop();
          label = combined;
          previous = merged[merged.length - 1];
        }
        merged.push(label);
      }
      const next: PositionedLabel[][] = [];
      for (const label of merged.sort((a, b) => a.left - b.left)) {
        const row = next.find(row => {
          const previous = row[row.length - 1];
          return label.left - (previous.left + previous.width) >= GAP;
        });
        if (row) row.push(label);
        else next.push([label]);
      }
      setRows(next);
    };
    let lastWidth = lane.getBoundingClientRect().width;
    layout();
    const observer = new ResizeObserver(() => {
      const width = lane.getBoundingClientRect().width;
      if (width !== lastWidth) {
        lastWidth = width;
        layout();
      }
    });
    observer.observe(lane);
    document.fonts.addEventListener("loadingdone", layout);
    return () => {
      observer.disconnect();
      document.fonts.removeEventListener("loadingdone", layout);
    };
  }, [candidates, labels, targets, margin, leftPadding]);

  return <div ref={ref} className="relative min-w-0 overflow-hidden text-xs leading-4 text-muted">
    {swatch && <span className="absolute left-0 top-1">{swatch}</span>}
    <div ref={measures} className="invisible absolute inset-0 overflow-hidden" aria-hidden="true">
      {candidates.map(({start, end, text}) => <span key={`${start}-${end}`} className="absolute left-0 top-0 w-max whitespace-nowrap">{text}</span>)}
    </div>
    {rows.map((row, i) => <div key={i} className="grid py-0.5">
      {row.map(label => {
        const detail = label.labels.map(l => `${targetLabel(l.target)}:${l.detail ?? l.text}`).join(" / ");
        return <span key={detail} className="col-start-1 row-start-1 text-center [overflow-wrap:anywhere]"
          style={{ marginLeft: label.left, width: label.width }} title={detail} data-gap={detail}>{label.text}</span>;
      })}
    </div>)}
  </div>;
}
