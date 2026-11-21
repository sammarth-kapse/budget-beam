import { useLayoutEffect, useRef } from "react";
import { walkReason, type Point, type Walk, type WalkRun } from "@/lib/walk";
import { Swatch } from "@/components/Glyph";
import { int, STYLE } from "@/lib/data";

const WIDTH = 640, HEIGHT = 300, PADDING = 18;

// Both canvases use this same logical viewport and bitmap. The CSS width scales
// both axes together, including on a high-density presentation display.
export function prepareWalk(walk: Walk) {
  let left = walk.query.x, right = left, bottom = walk.query.y, top = bottom;
  for (const {x, y} of walk.nodes) {
    left = Math.min(left, x); right = Math.max(right, x);
    bottom = Math.min(bottom, y); top = Math.max(top, y);
  }
  const scale = Math.min((WIDTH - 2 * PADDING) / (right - left || 1e-12),
    (HEIGHT - 2 * PADDING) / (top - bottom || 1e-12));
  const project = ({x, y}: Point) => ({
    x: WIDTH / 2 + (x - (left + right) / 2) * scale,
    y: HEIGHT / 2 - (y - (bottom + top) / 2) * scale,
  });
  const points = new Map(walk.nodes.map(node => [node.id, project(node)]));
  const base = document.createElement("canvas");
  base.width = WIDTH * 2;
  base.height = HEIGHT * 2;
  const ctx = base.getContext("2d");
  if (ctx) {
    ctx.scale(2, 2);
    ctx.fillStyle = "#899299";
    ctx.beginPath();
    for (const {x, y} of points.values()) {
      ctx.moveTo(x + 2, y);
      ctx.arc(x, y, 2, 0, 2 * Math.PI);
    }
    ctx.fill();
  }
  return {points, query: project(walk.query), base};
}

type Scene = ReturnType<typeof prepareWalk>;

export function paintWalk(canvas: HTMLCanvasElement, scene: Scene, run: WalkRun, count: number, color: string) {
  const ctx = canvas.getContext("2d"), expansions = run.expansions;
  if (!ctx || !expansions) return;
  const current = expansions[count - 1], stopped = count === expansions.length;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(scene.base, 0, 0);
  ctx.scale(2, 2);
  ctx.strokeStyle = ctx.fillStyle = color;
  ctx.lineWidth = 1;
  ctx.globalAlpha = 0.42;
  ctx.beginPath();
  for (let i = 0; i < count; i++) {
    const e = expansions[i], p = scene.points.get(e.node);
    const parent = e.discovered_by === null ? null : scene.points.get(e.discovered_by);
    if (p && parent) {ctx.moveTo(parent.x, parent.y); ctx.lineTo(p.x, p.y);}
  }
  ctx.stroke();
  ctx.globalAlpha = 1;
  ctx.beginPath();
  for (let i = 0; i < count; i++) {
    const p = scene.points.get(expansions[i].node);
    if (p) {ctx.moveTo(p.x + 2.5, p.y); ctx.arc(p.x, p.y, 2.5, 0, Math.PI * 2);}
  }
  ctx.fill();
  // Offset colliding glyphs and lead back to their projected nodes.
  if (stopped) {
    const occupied = [scene.query];
    const stop = scene.points.get(current?.node ?? run.start.entry);
    if (stop) occupied.push(stop);
    for (const hit of run.topk.list) {
      const anchor = scene.points.get(hit.id);
      if (!anchor) continue;
      let p = anchor;
      for (let i = 1; occupied.some(other => Math.hypot(other.x - p.x, other.y - p.y) < 16); i++) {
        const angle = i * 2.4, radius = 6 * Math.sqrt(i);
        p = {x: Math.max(9, Math.min(WIDTH - 9, anchor.x + Math.cos(angle) * radius)),
          y: Math.max(9, Math.min(HEIGHT - 9, anchor.y + Math.sin(angle) * radius))};
      }
      occupied.push(p);
      if (p !== anchor) {
        ctx.beginPath(); ctx.moveTo(anchor.x, anchor.y); ctx.lineTo(p.x, p.y);
        ctx.strokeStyle = "#bbc2c9"; ctx.lineWidth = 1; ctx.stroke();
      }
      ctx.fillStyle = hit.within_kth ? "#a8edc0" : "#fff1cb";
      ctx.strokeStyle = "#101519";
      ctx.lineWidth = 2;
      ctx.beginPath();
      if (hit.within_kth) {ctx.moveTo(p.x, p.y - 7); ctx.lineTo(p.x + 6, p.y + 5); ctx.lineTo(p.x - 6, p.y + 5);}
      else ctx.arc(p.x, p.y, 5, 0, Math.PI * 2);
      ctx.closePath(); ctx.fill(); ctx.stroke();
    }
  }
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 2;
  const p = scene.points.get(current?.node ?? run.start.entry);
  if (p) {
    if (stopped) ctx.strokeRect(p.x - 9, p.y - 9, 18, 18);
    else if (current) {ctx.beginPath(); ctx.arc(p.x, p.y, 7, 0, Math.PI * 2); ctx.stroke();}
  }
  const {x, y} = scene.query;
  ctx.beginPath(); ctx.moveTo(x - 6, y); ctx.lineTo(x + 6, y);
  ctx.moveTo(x, y - 6); ctx.lineTo(x, y + 6); ctx.stroke();
}

export function WalkPlot({scene, run, step, k}: {
  scene: ReturnType<typeof prepareWalk>; run: WalkRun; step: number; k: number;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const expansions = run.expansions;
  const count = Math.min(step, expansions?.length ?? 0);
  const current = expansions?.[count - 1];
  const stopped = count === expansions?.length;
  const label = STYLE[run.method].label;
  useLayoutEffect(() => {
    if (ref.current) paintWalk(ref.current, scene, run, count, getComputedStyle(ref.current).color);
  }, [scene, run, count]);
  return <figure className="min-w-0" data-testid={`walk-${run.method}`}>
    <figcaption className="mb-2 flex items-center gap-2 font-medium"><Swatch {...STYLE[run.method]} />{label}{STYLE[run.method].tuned && " · tuned"}</figcaption>
    {expansions ? <>
      <canvas ref={ref} width={WIDTH * 2} height={HEIGHT * 2} aria-label={`${label} search walk`} role="img"
        style={{color: STYLE[run.method].color}} className="block h-auto w-full rounded-lg bg-chrome" />
      <p className="mt-2 tabular-nums">{expansions.length ? stopped ? "Stopped" : "Searching" : "No expansions"} · step {current?.step ?? 0}
        {" · "}{int(current?.dist_so_far ?? run.start.dist)} distances · {current?.hits_so_far ?? run.start.hits}/{k} hits</p>
      <p className="text-sm text-muted">{stopped ? `Final top ${k} · ${run.topk.hits} true neighbours of ${run.topk.list.length} returned` : "Checkpoint results unavailable · only hit counts were saved."}</p>
      {stopped && <span className="sr-only">Returned IDs: {run.topk.list.map(hit => `${hit.id} (${hit.within_kth ? "true neighbour" : "miss"})`).join(", ")}</span>}
    </> : <p>Unavailable. {walkReason(run.status)}</p>}
  </figure>;
}
