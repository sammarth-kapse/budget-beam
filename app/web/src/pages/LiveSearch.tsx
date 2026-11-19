// Live search: one half-B query searched now, on this laptop, by every method at its
// half-A knob. Every number here comes from the server's live answer, which refuses
// (an error, never a number) when the live search and the replay disagree. Time is
// "live, this laptop": the timed loop for the table, the instrumented pass's clocks at
// each checkpoint for the path chart's x axis.
import { useCallback, useEffect, useMemo, useState, type FormEvent } from "react";
import { Play } from "lucide-react";
import type { LiveAnswer, Method } from "@/lib/types";
import { METHODS, type PickName } from "@/lib/types";
import { defaultShown, int, labelOf, liveStopOf, pathOf, targetLabel, us } from "@/lib/data";
import { useKeys, useStore } from "@/lib/store";
import { PageBody, TopBar } from "@/components/AppShell";
import { Button } from "@/components/ui/button";
import { Card, CardHeader } from "@/components/ui/card";
import { GraphSelect, ModeToggle, TargetButtons, useSharedKeys } from "@/features/controls";
import { MethodTable, type Group, type TimeCell } from "@/features/MethodTable";
import { PickBar, PICK_BUTTONS, type Selection } from "@/features/PickBar";
import { BandNote, Loading } from "@/features/bits";
import { PathChart, type Band, type Marker } from "@/charts/PathChart";
import { DecisionStrip } from "@/charts/DecisionStrip";
import { cn } from "@/lib/utils";

const LABEL: Record<string, string> = { typical: "Typical", hard: "Hard", loss: "Loss", easy: "Easy", random: "Random", index: "By index" };

const sentence = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

interface Chosen { sel: Selection | "index"; testIndex: number; rule: string }

function EngineChip() {
  const { engine, server, exp } = useStore();
  const tone = engine === "ready" ? "bg-oneshot" : engine === "loading" || engine === "idle" ? "bg-accent animate-pulse" : "bg-ink";
  const text = engine === "ready" ? `Live engine ready · ${labelOf(exp)}`
    : engine === "off" ? "Live search off"
    : engine === "error" ? `Live search failed: ${server?.error ?? ""}`
    : `Loading ${labelOf(server?.loading ?? exp)}${server?.progress ? `: ${server.progress}` : "…"}`;
  return (
    <span className="inline-flex h-9 max-w-[420px] items-center gap-2 rounded-lg border border-line bg-surface px-3 text-sm text-muted" data-testid="live-state" data-state={engine}>
      <span className={cn("size-2 shrink-0 rounded-full", tone)} aria-hidden="true" />
      <span className="truncate">{text}</span>
    </span>
  );
}

export function LiveSearchPage() {
  const { doc, exp, target, mode, engine, server, ensureLoaded, live, ask, liveKey } = useStore();
  const [chosen, setChosen] = useState<Chosen | null>(null);
  const [randomAt, setRandomAt] = useState(-1);
  const [flipped, setFlipped] = useState<Set<Method>>(new Set());
  const [notice, setNotice] = useState("");
  const [typed, setTyped] = useState("");
  const shared = useSharedKeys();
  const info = server?.info?.experiment === exp ? server.info : null;

  useEffect(() => { ensureLoaded(); }, [ensureLoaded]);

  // A new experiment opens on its typical query at the current target.
  const [seen, setSeen] = useState("");
  if (doc && seen !== doc.meta.experiment) {
    setSeen(doc.meta.experiment);
    setRandomAt(-1);
    const p = doc.targets[target].picks.typical ?? doc.targets[target].picks.easy;
    setChosen(p ? { sel: "typical", testIndex: p.test_index, rule: p.rule } : { sel: "random", testIndex: doc.meta.random.test_indices[0], rule: doc.meta.random.rule });
  }

  const choose = useCallback((s: Selection) => {
    if (!doc) return;
    if (s === "random") {
      const list = doc.meta.random.test_indices;
      const i = (randomAt + 1) % list.length;
      setRandomAt(i);
      setChosen({ sel: "random", testIndex: list[i], rule: `draw ${i + 1} of ${list.length}: ${doc.meta.random.rule}, seed ${doc.meta.random.seed}` });
      setNotice("");
      return;
    }
    const p = doc.targets[target].picks[s as PickName];
    if (!p) { setNotice(`No query qualifies for “${LABEL[s]}” at ${targetLabel(target)}.`); return; }
    setChosen({ sel: s, testIndex: p.test_index, rule: p.rule });
    setNotice("");
  }, [doc, target, randomAt]);

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const n = Number(typed);
    if (!Number.isInteger(n)) { setNotice("Type a test query index."); return; }
    if (info && !info.half_b_indices.includes(n)) { setNotice(`Query #${n} is not a half-B (held-out) query.`); return; }
    setChosen({ sel: "index", testIndex: n, rule: "chosen by index" });
    setNotice("");
  };

  useKeys(useCallback((key: string) => {
    if (shared(key)) return;
    const b = PICK_BUTTONS.find((x) => x.key.toLowerCase() === key && x.sel !== "all");
    if (b) choose(b.sel);
  }, [shared, choose]));

  useEffect(() => {
    if (engine === "ready" && chosen) ask(target, chosen.testIndex);
  }, [engine, chosen, target, ask]);

  const state = chosen ? live.get(liveKey(target, chosen.testIndex)) : undefined;
  const answer: LiveAnswer | null = state?.kind === "ok" ? state.answer : null;
  const k = info?.k ?? doc?.meta.k ?? 10;

  const methods = useMemo(() => {
    const base = doc ? defaultShown(doc.targets[target]) : new Set<Method>(["fixed_matched", "budget_beam", "oracle"]);
    for (const m of flipped) base.has(m) ? base.delete(m) : base.add(m);
    return base;
  }, [doc, target, flipped]);
  const toggle = useCallback((m: Method) => setFlipped((f) => {
    const n = new Set(f);
    n.has(m) ? n.delete(m) : n.add(m);
    return n;
  }), []);

  const view = useMemo(() => {
    if (!answer) return null;
    const stops = Object.fromEntries(METHODS.map((m) => [m, liveStopOf(answer, m)])) as Group["stops"];
    const time = mode === "time";
    const probe = answer.probe;
    const xOf = (m: Method) => {
      const s = stops[m].stop;
      if (!s) return null;
      if (!time) return s.dist;
      return probe.methods[m]?.total_us ?? null;
    };
    const path = time
      ? probe.path.stage_us.map((x, i) => ({ x, recall: probe.path.hits[i] / k }))
      : pathOf(answer.path, k).map((p) => ({ x: p.dist, recall: p.recall }));
    const checkpoints = time ? path : answer.checkpoints.dist.map((d, i) => ({ x: d, recall: answer.checkpoints.hits[i] / k }));
    const xs = METHODS.map(xOf).filter((v): v is number => v !== null);
    const lo = path[0].x, end = path[path.length - 1].x;
    const hi = Math.max(...xs, lo);
    const domain: [number, number] = time ? [lo * 0.85, Math.max(hi * 1.15, lo * 3)] : [lo * 0.9, Math.min(end, Math.max(hi * 1.15, lo * 3))];
    const markers: Marker[] = [...methods].flatMap((m) => {
      const s = stops[m].stop, x = xOf(m);
      return s && x !== null ? [{ method: m, series: "q", x, recall: s.recall }] : [];
    });
    const fixed = stops.fixed_matched.stop, bb = stops.budget_beam.stop;
    const fx = xOf("fixed_matched"), bx = xOf("budget_beam");
    const band: Band | null = fixed && bb && fx !== null && bx !== null ? { x1: Math.min(fx, bx), x2: Math.max(fx, bx), loss: bb.dist > fixed.dist || bb.recall < fixed.recall } : null;
    const strip = (time ? probe.path.stage_us : answer.checkpoints.dist).map((x, i) => ({ x, best: answer.checkpoints.best[i] }));
    const timeCell = (m: Method): TimeCell => answer.methods[m]?.time ?? null;
    return { stops, domain, path, checkpoints, markers, band, fixed, bb, fx, bx, strip, timeCell };
  }, [answer, mode, k, methods]);

  const bbKnob = answer?.methods.budget_beam;
  const offline = engine === "off";

  return (
    <div data-testid="page-live" data-exp={exp} data-target={target} data-mode={mode}
      data-query={chosen?.testIndex ?? ""} data-live={engine === "ready" ? state?.kind ?? "none" : `engine-${engine}`}>
      <TopBar title="Live search">
        <GraphSelect />
        <TargetButtons />
        <ModeToggle />
      </TopBar>
      <PageBody>
        <Card data-testid="query-picker">
          <CardHeader title="Query"
            description="Any held-out (half-B) query, searched now by every method at its half-A knob. Picks and random draws are the export's stored ones."
            actions={<>
              <PickBar value={chosen?.sel === "index" ? null : (chosen?.sel ?? null)} onChoose={choose} without={["all"]} />
              <form onSubmit={submit} className="flex items-center gap-2">
                <label htmlFor="query-index" className="sr-only">Test query index</label>
                <input id="query-index" data-testid="query-index" inputMode="numeric" value={typed} onChange={(e) => setTyped(e.target.value.replace(/\D/g, ""))}
                  placeholder="Query #" className="h-9 w-[112px] rounded-lg border border-line bg-surface px-3 font-mono tabular-nums placeholder:font-sans placeholder:text-muted" />
                <Button type="submit" variant="outline" data-testid="query-go"><Play strokeWidth={1.75} />Search</Button>
              </form>
            </>} />
          <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3 px-6 pb-5 pt-3">
          <p className="min-w-0 max-w-[110ch] text-muted" data-testid="query-line">
            {chosen ? <>
              <span className="font-medium text-ink">{LABEL[chosen.sel]}</span> · held-out query <span className="font-mono text-ink">#{chosen.testIndex}</span> at {targetLabel(target)} · {chosen.rule}
            </> : "Waiting for the export…"}
            {notice && <span className="ml-2 font-medium text-ink" data-testid="notice">{notice}</span>}
          </p>
          <EngineChip />
          </div>
        </Card>

        {offline ? <Loading error text="The live search is off: the server was started with --no-live. Start it without that flag to search queries live." />
          : engine === "error" ? <Loading error text={`The live engine failed to load: ${server?.error ?? "unknown error"}.`} />
          : engine !== "ready" ? <Loading text={`Loading ${labelOf(server?.loading ?? exp)} read-only${server?.progress ? `: ${server.progress}` : "…"} (about 15 to 25 s; one experiment is held at a time).`} />
          : state?.kind === "error" ? <Loading error text={state.error}><p className="text-sm text-muted" data-testid="live-error">No number is shown when the live search and the replay disagree.</p></Loading>
          : !answer || !view ? <Loading text={`Searching query #${chosen?.testIndex ?? ""} live and timing every method…`} />
          : <>
            <Card data-testid="path-card">
              <CardHeader title={mode === "time" ? "Search path · time, live on this laptop" : "Search path · distances, counted live"}
                description={mode === "time" ? sentence(answer.probe.note) : "The live search's own counts, checked against the cached replay; the same in every run."} />
              <div className="flex min-h-7 flex-wrap items-center gap-x-5 px-6 pt-3 text-sm">
                <BandNote fixed={view.fixed} bb={view.bb} unit={mode === "time" ? "time" : "distances"}
                  x={view.fx !== null && view.bx !== null ? { fixed: view.fx, bb: view.bx } : undefined} />
              </div>
              <div className="px-4 pb-4 pt-1">
                <PathChart series={[{ name: "q", dash: "", points: view.path }]} markers={view.markers} checkpoints={view.checkpoints} band={view.band}
                  domain={view.domain} k={k} height={340} axis={mode}
                  xLabel={mode === "time" ? "cumulative time, µs (log scale) · live, this laptop" : "distances computed (log scale)"}
                  xFormat={mode === "time" ? (v) => us(v) : (v) => int(v)} />
                <DecisionStrip domain={view.domain} price={answer.price} codes={answer.decisions}
                  out={!bbKnob?.in_range || !bbKnob?.stop} points={view.strip} />
              </div>
            </Card>
            <Card data-testid="table-card" className="pb-2">
              <CardHeader title="Every method on this query"
                description={mode === "time" ? `${sentence(answer.timing_note)}. Shown in µs.` : "Counted by the live search; equal to the replay, or the server refuses."} />
              <div className="pt-3">
                <MethodTable groups={[{ name: "q", label: "", stops: view.stops, time: view.timeCell }]} target={doc?.targets[target] ?? ({ knobs: {} } as never)}
                  mode={mode} methods={methods} onToggle={toggle} live />
              </div>
            </Card>
          </>}
        <p className="text-sm text-muted" data-testid="footer">Live on this laptop: warm caches, not a quiet machine. These numbers never appear on the Results page, and no recorded result comes from them.</p>
      </PageBody>
    </div>
  );
}
