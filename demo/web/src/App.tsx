import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { Doc, Live, LiveAnswer, Method, PickName, Query, Selection, ServerState } from "./types";
import { PICKS } from "./types";
import { defaultShown, EXPERIMENTS, TARGET_KEYS, targetLabel } from "./data";
import { PathChart, type Shown } from "./PathChart";
import { DecisionStrip } from "./DecisionStrip";
import { MethodTable, type Mode } from "./MethodTable";
import { SpeedupChart } from "./SpeedupChart";
import { Info } from "./Info";

const FOOTER = "Left: one query searched live on this laptop. Right: recorded results on a quiet machine. " +
  "Nothing on the right is measured live.";
const PICK_LABEL: Record<PickName | "random", string> = { typical: "Typical", hard: "Hard", loss: "Loss", easy: "Easy", random: "Random" };
const LINE_LABEL: Record<PickName, string> = { typical: "typical", hard: "hard", loss: "loss", easy: "easy" };
const DASH: Record<PickName, string> = { typical: "", hard: "9 5", loss: "2 4", easy: "10 4 2 4" };
const BUTTONS: { sel: Selection; key: string; label: string }[] = [
  { sel: "all", key: "A", label: "All" }, { sel: "typical", key: "T", label: "Typical" },
  { sel: "hard", key: "H", label: "Hard" }, { sel: "loss", key: "L", label: "Loss" },
  { sel: "easy", key: "E", label: "Easy" }, { sel: "random", key: "R", label: "Random" },
];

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

const docs = new Map<string, Doc>();
async function loadDoc(name: string): Promise<Doc> {
  const hit = docs.get(name);
  if (hit) return hit;
  const res = await fetch(`data/${name}.json`);
  if (!res.ok) throw new Error(`data/${name}.json: ${res.status}`);
  const doc = (await res.json()) as Doc;
  docs.set(name, doc);
  return doc;
}

/** The shown query (single pick) is kept by test index, so a target change moves only its markers. */
interface Single { sel: PickName | "random"; testIndex: number; at: string; rule: string; pool?: number }

export function App() {
  const [exports, setExports] = useState<string[]>([]);
  const [exp, setExp] = useState("msmarco1m");
  const [doc, setDoc] = useState<Doc | null>(null);
  const [docLoading, setDocLoading] = useState(true);
  const [target, setTarget] = useState("0.95");
  const [mode, setMode] = useState<Mode>("time");
  const [sel, setSel] = useState<Selection>("typical");
  const [single, setSingle] = useState<Single | null>(null);
  const [randomAt, setRandomAt] = useState(-1);
  const [flipped, setFlipped] = useState<Set<Method>>(new Set());
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [info, setInfo] = useState(false);
  const [server, setServer] = useState<ServerState | null>(null);
  const [serverOff, setServerOff] = useState(false);
  const [live, setLive] = useState<Map<string, Live>>(new Map());
  const asked = useRef(new Set<string>());
  const [leftRef, leftW] = useWidth();
  const [rightRef, rightW] = useWidth();

  useEffect(() => {
    fetch("data/index.json").then((r) => r.json()).then((j: { exports: string[] }) => {
      setExports(j.exports);
      if (!j.exports.includes("msmarco1m") && j.exports.length) setExp(j.exports[0]);
    }).catch((e) => setError(String(e)));
  }, []);

  // The live server: its state, polled while it loads.
  const poll = useCallback(async () => {
    try {
      const res = await fetch("api/experiments");
      if (!res.ok) throw new Error(String(res.status));
      setServer((await res.json()) as ServerState);
      setServerOff(false);
    } catch {
      setServerOff(true);
    }
  }, []);
  useEffect(() => { poll(); }, [poll]);
  useEffect(() => {
    if (!server?.loading) return;
    const id = window.setInterval(poll, 700);
    return () => window.clearInterval(id);
  }, [server?.loading, poll]);
  useEffect(() => {
    if (!server || serverOff || server.loaded === exp || server.loading === exp) return;
    fetch("api/load", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ experiment: exp }) })
      .then((r) => r.json()).then(() => poll()).catch(() => setServerOff(true));
  }, [exp, server, serverOff, poll]);

  useEffect(() => {
    if (!exports.includes(exp)) return;
    setDocLoading(true);
    loadDoc(exp).then((d) => { setDoc(d); setDocLoading(false); }).catch((e) => setError(String(e)));
  }, [exp, exports]);

  const byIndex = useMemo(() => new Map<number, Query>((doc?.queries ?? []).map((q) => [q.test_index, q])), [doc]);

  const pickSingle = useCallback((d: Doc, which: PickName | "random", at: string, step = 1): Single | string => {
    if (which === "random") {
      const list = d.meta.random.test_indices;
      const i = (randomAt + step + list.length) % list.length;
      setRandomAt(i);
      return { sel: "random", testIndex: list[i], at, rule: `draw ${i + 1} of ${list.length}: ${d.meta.random.rule}, seed ${d.meta.random.seed}` };
    }
    const p = d.targets[at].picks[which];
    if (!p) return `no query qualifies for “${PICK_LABEL[which]}” at ${targetLabel(at)}`;
    return { sel: which, testIndex: p.test_index, at, rule: p.rule, pool: p.pool };
  }, [randomAt]);

  const choose = useCallback((next: Selection) => {
    if (!doc) return;
    if (next === "all") { setSel("all"); setNotice(""); return; }
    const got = pickSingle(doc, next, target);
    if (typeof got === "string") { setNotice(got); return; }
    setSel(next); setSingle(got); setNotice("");
  }, [doc, target, pickSingle]);

  // A new experiment opens on its typical query at the current target.
  useEffect(() => {
    if (!doc) return;
    setRandomAt(-1);
    const got = pickSingle(doc, "typical", target);
    if (typeof got !== "string") { setSingle(got); setSel((s) => (s === "all" ? "all" : "typical")); }
    else { setSingle(null); setSel("all"); setNotice(got); }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [doc]);

  const shown: Shown[] = useMemo(() => {
    if (!doc) return [];
    if (sel !== "all") {
      const q = single && byIndex.get(single.testIndex);
      return q ? [{ name: single!.sel, label: PICK_LABEL[single!.sel], key: single!.sel[0].toUpperCase(), query: q, dash: "" }] : [];
    }
    return PICKS.flatMap((p) => {
      const pk = doc.targets[target].picks[p];
      const q = pk && byIndex.get(pk.test_index);
      return q ? [{ name: p, label: LINE_LABEL[p], key: p[0].toUpperCase(), query: q, dash: DASH[p] }] : [];
    });
  }, [doc, sel, single, target, byIndex]);

  // Ask the live server for every shown query, one request at a time (a queue, so an
  // answer is always stored under the key it was asked for, whatever is shown by then).
  const liveKey = (q: number) => `${exp}|${target}|${q}`;
  const liveReady = !serverOff && server?.loaded === exp;
  const queue = useRef<Promise<void>>(Promise.resolve());
  useEffect(() => {
    if (!liveReady) return;
    for (const s of shown) {
      const q = s.query.test_index;
      const key = liveKey(q);
      if (asked.current.has(key)) continue;
      asked.current.add(key);
      const url = `api/query?exp=${exp}&target=${target}&query=${q}`;
      queue.current = queue.current.then(async () => {
        setLive((m) => new Map(m).set(key, { kind: "pending" }));
        let value: Live;
        try {
          const res = await fetch(url);
          const body = await res.json();
          value = res.ok ? { kind: "ok", answer: body as LiveAnswer } : { kind: "error", error: body.error ?? String(res.status) };
          if (res.status === 409) asked.current.delete(key);  // not loaded yet: ask again later
        } catch (e) {
          asked.current.delete(key);
          value = { kind: "error", error: String(e) };
        }
        setLive((m) => new Map(m).set(key, value));
      });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [liveReady, shown, exp, target]);

  const liveFor = useMemo(() => {
    const m = new Map<number, Live>();
    for (const s of shown) {
      const v = live.get(liveKey(s.query.test_index));
      if (v) m.set(s.query.test_index, v);
    }
    return m;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [live, shown, exp, target]);

  const methods = useMemo(() => {
    if (!doc) return new Set<Method>();
    const base = defaultShown(doc.targets[target]);
    for (const m of flipped) base.has(m) ? base.delete(m) : base.add(m);
    return base;
  }, [doc, target, flipped]);
  const toggle = useCallback((m: Method) => setFlipped((f) => {
    const n = new Set(f);
    n.has(m) ? n.delete(m) : n.add(m);
    return n;
  }), []);

  const switchExp = useCallback((id: string) => {
    if (!exports.includes(id)) { setNotice(`${id} is not exported`); return; }
    setExp(id); setNotice("");
  }, [exports]);

  const onKey = useCallback((ev: KeyboardEvent) => {
    if (ev.metaKey || ev.ctrlKey || ev.altKey || !doc) return;
    const key = ev.key.toLowerCase();
    if (document.activeElement instanceof HTMLElement) document.activeElement.blur();  // no stray focus ring
    if (key === "escape") { setInfo(false); return; }
    if (key >= "1" && key <= "6") { setTarget(TARGET_KEYS[Number(key) - 1]); setNotice(""); return; }
    if (key === "m") { setMode((v) => (v === "time" ? "dist" : "time")); return; }
    if (key === "i") { setInfo((v) => !v); return; }
    if (key === "g") {
      const ids = EXPERIMENTS.map((e) => e.id);
      switchExp(ids[(ids.indexOf(exp) + 1) % ids.length]);
      return;
    }
    const b = BUTTONS.find((x) => x.key.toLowerCase() === key);
    if (b) choose(b.sel);
  }, [doc, exp, choose, switchExp]);
  useEffect(() => {
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onKey]);

  if (error) return <div className="screen message">{error}</div>;
  if (!doc) return <div className="screen message" data-testid="loading">Loading the export…</div>;

  const liveState = serverOff ? "off" : server?.error && !server.loading ? "error"
    : server?.loading === exp || server?.loaded !== exp ? "loading" : "ready";
  const firstLive = shown.length ? liveFor.get(shown[0].query.test_index) : undefined;
  const runs = firstLive?.kind === "ok" ? firstLive.answer.runs : 100;
  const liveError = [...liveFor.values()].find((v) => v.kind === "error");
  const isSingle = sel !== "all" && shown.length === 1;

  return (
    <div className="screen" data-testid="screen" data-exp={doc.meta.experiment} data-target={target}
      data-sel={sel} data-query={isSingle ? shown[0].query.test_index : ""} data-mode={mode}
      data-live={shown.map((s) => `${s.query.test_index}:${liveFor.get(s.query.test_index)?.kind ?? "none"}`).join(",")}
      data-live-all={[...live.entries()].map(([k, v]) => `${k}:${v.kind}`).join(",")}>
      <header>
        <h1>Budget Beam</h1>
        <div className="seg graphs" role="group" aria-label="graph">
          {EXPERIMENTS.map((e) => (
            <button key={e.id} className={e.id === exp ? "on" : ""} disabled={!exports.includes(e.id)}
              data-testid={`graph-${e.id}`} onClick={() => switchExp(e.id)}>{e.label}</button>
          ))}
        </div>
        <div className="seg targets" role="group" aria-label="recall target">
          {TARGET_KEYS.map((key, i) => (
            <button key={key} className={key === target ? "on" : ""} data-testid={`target-${key}`}
              onClick={() => { setTarget(key); setNotice(""); }} title={`key ${i + 1}`}>{targetLabel(key)}</button>
          ))}
        </div>
        <div className="seg mode" role="group" aria-label="time or distances">
          <button className={mode === "time" ? "on" : ""} data-testid="mode-time" onClick={() => setMode("time")}>Time</button>
          <button className={mode === "dist" ? "on" : ""} data-testid="mode-dist" onClick={() => setMode("dist")}>Distances</button>
        </div>
        <button className="info-button" data-testid="info-button" aria-expanded={info} onClick={() => setInfo((v) => !v)}
          aria-label="What is recorded and what is live">
          <svg width={22} height={22} viewBox="0 0 22 22" aria-hidden="true">
            <circle cx={11} cy={11} r={9.5} fill="none" stroke="currentColor" strokeWidth={1.6} />
            <line x1={11} y1={10} x2={11} y2={16} stroke="currentColor" strokeWidth={2} strokeLinecap="round" />
            <circle cx={11} cy={6.5} r={1.3} fill="currentColor" />
          </svg>
        </button>
        {info && <Info doc={doc} target={target} server={server} onClose={() => setInfo(false)} />}
      </header>

      <main>
        <section className="left" ref={leftRef}>
          <div className="picks" role="group" aria-label="query">
            {BUTTONS.map((b) => (
              <button key={b.sel} className={sel === b.sel ? "on" : ""} data-testid={`pick-${b.sel}`} onClick={() => choose(b.sel)}>
                <kbd>{b.key}</kbd>{b.label}
              </button>
            ))}
            <span className={`live-state s-${liveState}`} data-testid="live-state" data-state={liveState}>
              <span className="dot" aria-hidden="true" />
              {liveState === "ready" ? <>live search ready · {runs} runs per method</>
                : liveState === "loading" ? <>loading the live search{server?.progress ? `: ${server.progress}` : "…"}</>
                : liveState === "error" ? <>live search failed: {server?.error}</>
                : <>live search off: distances from the export only</>}
            </span>
          </div>
          <p className="query-line" data-testid="query-line">
            {isSingle && single ? <>
              <strong>{PICK_LABEL[single.sel]}</strong> · held-out query #{single.testIndex} · picked at {targetLabel(single.at)}: {single.rule}
              {single.pool !== undefined ? ` (pool ${single.pool.toLocaleString("en-US")})` : ""}
            </> : <><strong>All</strong> · the {shown.length} picks at {targetLabel(target)}, one line style each; the letter over each Budget Beam stop names its pick. Pick one to see its decisions.</>}
            {notice && <span className="notice" data-testid="notice"> {notice}</span>}
          </p>
          {leftW > 0 && shown.length > 0 && (
            <PathChart doc={doc} target={target} shown={shown} methods={methods} width={leftW} height={isSingle ? 336 : 430} />
          )}
          {isSingle && leftW > 0 && <DecisionStrip doc={doc} query={shown[0].query} target={target} width={leftW} height={100} />}
          <div className="table-head">
            <span className="live-label" data-testid="live-label">{mode === "time" ? `live on this laptop · ${runs} runs per method, warm caches` : "counted, the same in every run"}</span>
            {liveError && <span className="notice" data-testid="live-error">{liveError.kind === "error" ? liveError.error : ""}</span>}
          </div>
          <MethodTable doc={doc} target={target} shown={shown} mode={mode} live={liveFor} liveOn={liveState !== "off" && liveState !== "error"} methods={methods} onToggle={toggle} />
        </section>
        <section className="right" ref={rightRef}>
          {rightW > 0 && <SpeedupChart doc={doc} target={target} mode={mode} width={rightW} />}
        </section>
        {docLoading && <div className="veil" data-testid="doc-loading">Loading {EXPERIMENTS.find((e) => e.id === exp)?.label}…</div>}
      </main>
      <footer data-testid="footer">{FOOTER}</footer>
    </div>
  );
}
