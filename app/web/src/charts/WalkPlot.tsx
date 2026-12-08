import { useLayoutEffect, useRef } from "react";
import { walkListAt, walkReason, walkResultAt, type Point, type Walk, type WalkRun } from "@/lib/walk";
import { Swatch } from "@/components/Glyph";
import { int, STYLE } from "@/lib/data";

const WIDTH = 640, HEIGHT = 300, PADDING = 18;
// The L label in canvas units (the canvas is drawn at 640 × 300 and scaled to its box: about
// 1.3× at 1920 px wide, so 21 px text and a 13 px inset show as about 27 px and 16 px).
const L_FONT = `600 21px "IBM Plex Sans", ui-sans-serif, sans-serif`, L_INSET = 13;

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
  ctx.scale(2, 2);
  // The current list size, faint in the bottom-right corner, under every node and edge: the
  // same inset from the right and bottom edges to the glyphs.
  const list = walkListAt(run, count);
  if (list !== null) {
    ctx.save();
    ctx.font = L_FONT;
    ctx.textAlign = "right";
    ctx.textBaseline = "alphabetic";
    ctx.fillStyle = "rgba(214, 221, 228, 0.2)";
    // Placed by the glyphs' own box, so the right and bottom insets match exactly.
    const text = `L ${list}`, m = ctx.measureText(text);
    const x = WIDTH - L_INSET - m.actualBoundingBoxRight, y = HEIGHT - L_INSET - m.actualBoundingBoxDescent;
    ctx.fillText(text, x, y);
    canvas.dataset.lBox = [x - m.actualBoundingBoxLeft, y - m.actualBoundingBoxAscent,
      x + m.actualBoundingBoxRight, y + m.actualBoundingBoxDescent].map(v => v.toFixed(1)).join(",");
    ctx.restore();
  } else {
    delete canvas.dataset.lBox;
  }
  ctx.drawImage(scene.base, 0, 0, WIDTH, HEIGHT);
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
  const result = walkResultAt(run, count);
  for (const hit of result?.ranked ?? []) {
    const p = scene.points.get(hit.id);
    if (!p) continue;
    if (result?.kind === "provisional") {
      ctx.fillStyle = "#101519";
      ctx.strokeStyle = "#bbc2c9";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    } else if (hit.within_kth) {
      ctx.fillStyle = "#a8edc0";
      ctx.strokeStyle = "#101519";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(p.x, p.y - 7);
      ctx.lineTo(p.x + 6, p.y + 5);
      ctx.lineTo(p.x - 6, p.y + 5);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }
  }
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 2;
  // Step 0 marks the entry point, the first node to expand.
  const p = scene.points.get(current?.node ?? run.start.entry);
  if (p) {
    if (stopped) ctx.strokeRect(p.x - 9, p.y - 9, 18, 18);
    else {ctx.beginPath(); ctx.arc(p.x, p.y, 7, 0, Math.PI * 2); ctx.stroke();}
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
  const result = walkResultAt(run, count);
  const list = walkListAt(run, count);
  const label = STYLE[run.method].label;
  useLayoutEffect(() => {
    if (ref.current) paintWalk(ref.current, scene, run, count, getComputedStyle(ref.current).color);
  }, [scene, run, count]);
  return <figure className="min-w-0" data-testid={`walk-${run.method}`}>
    <figcaption className="mb-2 flex items-center gap-2 font-medium"><Swatch {...STYLE[run.method]} />{label}{STYLE[run.method].tuned && " · tuned"}</figcaption>
    {expansions ? <>
      <canvas ref={ref} width={WIDTH * 2} height={HEIGHT * 2} aria-label={`${label} search walk${list === null ? "" : `, L ${list}`}`} role="img"
        data-list-size={list ?? ""} data-step={count}
        style={{color: STYLE[run.method].color}} className="block h-auto w-full rounded-lg bg-chrome" />
      <p className="mt-2 tabular-nums">{expansions.length ? stopped ? "Stopped" : count ? "Searching" : "Not started" : "No expansions"} · step {current?.step ?? 0}
        {" · "}{int(current?.dist_so_far ?? run.start.dist)} distances · {current?.hits_so_far ?? run.start.hits}/{k} hits</p>
      <p className="text-sm text-muted">{result
        ? `${result.kind === "final" ? "Final" : "Provisional"} top ${k}${result.list_size == null ? "" : ` · L ${result.list_size}`} · ${result.hits}/${result.ranked.length} true neighbours`
        : count ? "No checkpoint results at this step." : "No results yet."}</p>
      {result && <span className="sr-only" data-testid="walk-ranked-ids">Returned IDs: {result.ranked.map(hit => `${hit.id} (${hit.within_kth ? "true neighbour" : "miss"})`).join(", ")}</span>}
    </> : <p>Unavailable. {walkReason(run.status)}</p>}
  </figure>;
}
