import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import type { Doc, PickName } from "./types";
import { matchedShown, seeded, TARGET_KEYS, targetLabel } from "./data";
import { PathChart } from "./PathChart";
import { DecisionStrip } from "./DecisionStrip";
import { Scatter } from "./Scatter";
import { Cards } from "./Cards";
import { RecordedPanel } from "./Recorded";

const FOOTER = "Counts on screen are replays of held-out queries at half-A knobs, fixed ef matched in " +
  "recall. No time is measured live.";
const PICK_KEYS: Record<string, PickName> = { t: "typical_matched", h: "hard_median", l: "loss_matched", e: "easy", r: "random" };
const PICK_NAMES: Record<PickName, string> = {
  typical_matched: "typical", hard_median: "hard (median)", loss_matched: "loss", easy: "easy", random: "random",
};
const RANDOM_SEED = 0;

interface Shown { pick: PickName; position: number; at: string; rule: string; pool?: number }

/** Width of an element that may mount later (a callback ref, not a ref object). */
function useWidth(): [(el: HTMLElement | null) => void, number] {
  const [el, setEl] = useState<HTMLElement | null>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    if (!el) return;
    setWidth(Math.floor(el.getBoundingClientRect().width));
    const ro = new ResizeObserver(([e]) => setWidth(Math.floor(e.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, [el]);
  return [setEl, width];
}

const cache = new Map<string, Doc>();
async function load(name: string): Promise<Doc> {
  const hit = cache.get(name);
  if (hit) return hit;
  const res = await fetch(`data/${name}.json`);
  if (!res.ok) throw new Error(`data/${name}.json: ${res.status}`);
  const doc = (await res.json()) as Doc;
  cache.set(name, doc);
  return doc;
}

function choose(doc: Doc, pick: PickName, target: string, draw: () => number): Shown | string {
  if (pick === "random") {
    const position = Math.floor(draw() * doc.queries.length);
    return { pick, position, at: target, rule: `uniform draw over the ${doc.queries.length} exported queries (seed ${RANDOM_SEED})` };
  }
  const p = doc.targets[target].picks[pick];
  if (!p) return `no query qualifies for "${PICK_NAMES[pick]}" at ${targetLabel(target)}`;
  return { pick, position: p.position, at: target, rule: p.rule, pool: p.pool };
}

export function App() {
  const [exports, setExports] = useState<string[]>([]);
  const [exp, setExp] = useState<string>("msmarco1m");
  const [doc, setDoc] = useState<Doc | null>(null);
  const [target, setTarget] = useState<string>("0.95");
  const [shown, setShown] = useState<Shown | null>(null);
  const [notice, setNotice] = useState<string>("");
  const [oneShot, setOneShot] = useState(false);
  const [error, setError] = useState<string>("");
  const draws = useRef(seeded(RANDOM_SEED));
  const [leftRef, leftW] = useWidth();
  const [rightRef, rightW] = useWidth();

  useEffect(() => {
    fetch("data/index.json").then((r) => r.json()).then((j: { exports: string[] }) => {
      setExports(j.exports);
      if (!j.exports.includes("msmarco1m") && j.exports.length) setExp(j.exports[0]);
    }).catch((e) => setError(String(e)));
  }, []);

  useEffect(() => {
    if (!exports.includes(exp)) return;
    load(exp).then((d) => {
      setDoc(d);
      const first = choose(d, "typical_matched", target, draws.current);
      setShown(typeof first === "string" ? null : first);
    }).catch((e) => setError(String(e)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [exp, exports]);

  const onKey = useCallback((ev: KeyboardEvent) => {
    if (ev.metaKey || ev.ctrlKey || ev.altKey || !doc) return;
    const key = ev.key.toLowerCase();
    if (key >= "1" && key <= "6") { setTarget(TARGET_KEYS[Number(key) - 1]); setNotice(""); return; }
    if (key === "o") { setOneShot((v) => !v); return; }
    if (key === "g") {
      const next = exp === "gist1m" ? "msmarco1m" : "gist1m";
      if (exports.includes(next)) { setExp(next); setNotice(""); }
      else setNotice(`${next} is not exported`);
      return;
    }
    const pick = PICK_KEYS[key];
    if (!pick) return;
    const got = choose(doc, pick, target, draws.current);
    if (typeof got === "string") setNotice(got);
    else { setShown(got); setNotice(""); }
  }, [doc, exp, exports, target]);

  useEffect(() => {
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onKey]);

  if (error) return <div className="screen error">{error}</div>;
  if (!doc || !shown) return <div className="screen loading">loading export…</div>;
  const query = doc.queries[shown.position];
  const t = doc.targets[target];
  const fm = t.fixed_matched;
  const g = doc.meta.graph;

  return (
    <div className="screen" data-testid="screen" data-exp={doc.meta.experiment} data-target={target}
      data-pick={shown.pick} data-position={shown.position}>
      <header>
        <div className="title">
          <h1>Budget Beam</h1>
          <span className="meta">
            {doc.meta.dataset.name === "msmarco1m" ? "MS MARCO 1M" : doc.meta.dataset.name === "gist1m" ? "GIST1M" : doc.meta.dataset.name}
            {" · "}{doc.meta.n_base.toLocaleString("en-US")} × {doc.meta.dim}-d · {String(g.kind).toUpperCase()}
            {g.m ? ` M ${g.m}, efC ${g.ef_construction}` : ""} · k = {doc.meta.k}
          </span>
        </div>
        <div className="targets" role="group" aria-label="recall target">
          <span className="label">target mean recall</span>
          {TARGET_KEYS.map((key, i) => (
            <button key={key} className={key === target ? "on" : ""} data-testid={`target-${key}`}
              onClick={() => setTarget(key)}><kbd>{i + 1}</kbd>{targetLabel(key)}</button>
          ))}
        </div>
        <div className="keys">
          <kbd>T</kbd> typical <kbd>H</kbd> hard <kbd>L</kbd> loss <kbd>E</kbd> easy <kbd>R</kbd> random
          {" "}<kbd>O</kbd> one-shot{exports.includes("gist1m") ? <> <kbd>G</kbd> {exp === "gist1m" ? "MS MARCO" : "GIST1M"}</> : null}
        </div>
      </header>

      <div className="query-line" data-testid="query-line">
        <span className="pick">{PICK_NAMES[shown.pick]}</span>
        <span>half-B query #{query.test_index}, picked at {targetLabel(shown.at)}: {shown.rule}
          {shown.pool !== undefined ? ` (pool ${shown.pool})` : ""}</span>
        {notice && <span className="notice" data-testid="notice">{notice}</span>}
      </div>

      <main>
        <section className="left" ref={leftRef}>
          <h2>One query's search path: recall as the search computes more distances</h2>
          {leftW > 0 && <PathChart doc={doc} query={query} target={target} showOneShot={oneShot} width={leftW} height={372} />}
          <h2 className="sub">Budget Beam's decision at each checkpoint
            <span className="h2-note">bar: predicted recall gain per distance (best horizon, log) · dashed: the price · continue while bar ≥ price</span></h2>
          {leftW > 0 && <DecisionStrip doc={doc} query={query} target={target} width={leftW} height={176} />}
        </section>
        <section className="right" ref={rightRef}>
          <h2>All {doc.meta.n} exported queries at {targetLabel(target)}</h2>
          {rightW > 0 && <Scatter doc={doc} query={query} target={target} width={rightW} height={440} />}
          {matchedShown(t) && <div className="legend-line">
            <span><svg width={12} height={12}><circle cx={6} cy={6} r={4} fill="#1A1A1A" fillOpacity={0.35} /></svg> query</span>
            <span><svg width={12} height={12}><path d="M2,2L10,10M2,10L10,2" stroke="#1A1A1A" strokeWidth={1.6} /></svg> loss: more distances or lower recall{matchedShown(t) ? ` (${fm.losses} of ${doc.meta.n})` : ""}</span>
            <span><svg width={14} height={14}><circle cx={7} cy={7} r={5.5} fill="none" stroke="#D55E00" strokeWidth={2} /></svg> shown query</span>
          </div>}
          <div className="recalls" data-testid="recalls">
            <div><div className="label">mean recall, fixed ef (matched)</div>
              <div className="mid">{matchedShown(t) ? fm.recall_mean!.toFixed(4) : "–"}</div></div>
            <div><div className="label">mean recall, Budget Beam</div>
              <div className="mid">{t.aggregates.budget_beam.recall_mean.toFixed(4)}</div></div>
            <div><div className="label">fixed ef's distances / Budget Beam's (counted, these queries)</div>
              <div className="mid">{matchedShown(t) && fm.dist_ratio_over ? `${fm.dist_ratio_over.budget_beam![0]!.toFixed(2)}x` : "–"}</div></div>
          </div>
        </section>
      </main>

      <div className="bottom">
        <Cards doc={doc} query={query} target={target} showOneShot={oneShot} />
        <RecordedPanel t={t} target={target} />
      </div>
      <footer data-testid="footer">{FOOTER}</footer>
    </div>
  );
}
