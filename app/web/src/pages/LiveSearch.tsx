// Live search: one half-B query searched now, on this laptop, by every method at its
// half-A knob. Every number here comes from the server's live answer, which refuses
// (an error, never a number) when the live search and the replay disagree. Time is
// "live, this laptop": the timed loop's medians for the table, the band note and the method
// stops; the instrumented pass's clocks only place the path and its markers on the x axis.
import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { Play } from "lucide-react";
import type { CacheProbe, CuratedDoc, GroupTarget, LiveAnswer, Method } from "@/lib/types";
import { METHODS } from "@/lib/types";
import { LIVE_FIRST_SAMPLE, int, labelOf, liveStopOf, methodName, pathOf, targetLabel, us } from "@/lib/data";
import { useExperimentData, useKeys, useStore } from "@/lib/store";
import { PageBody, TopBar } from "@/components/AppShell";
import { Button } from "@/components/ui/button";
import { Card, CardHeader } from "@/components/ui/card";
import { GraphSelect, ModeToggle, TargetButtons, useSharedKeys } from "@/features/controls";
import { MethodTable, type Group, type TimeCell } from "@/features/MethodTable";
import { RESULTS_GROUPS, groupId, type ResultsGroup } from "@/features/QueryGroups";
import { SearchWalk } from "@/features/SearchWalk";
import { MethodStops } from "@/features/MethodStops";
import { RankedResults } from "@/features/RankedResults";
import { BandNote, Loading, StorageNote, WholeQueryTiming } from "@/features/bits";
import { PathChart, type Band, type Marker } from "@/charts/PathChart";
import { DecisionStrip } from "@/charts/DecisionStrip";
import { cn } from "@/lib/utils";

import { screenText } from "@/lib/wording";
import { agrees, pathClock } from "@/lib/guard";

const NO_MEMBERS: number[] = [];
const sameText = (a: string | undefined, b: string) => !!a && a.trim().toLowerCase() === b;
const sameQuery = (a: number | string | null, b: number | string | null) => a !== null && a === b;

/** The Difficulty a searched test query belongs to at this target: the current category if
 * it is a member, else the first category in display order that holds it, else No filter. */
function membership(current: ResultsGroup, id: number, block: GroupTarget | undefined): ResultsGroup {
  const holds = (g: ResultsGroup) => {
    const stats = g === "all" ? undefined : block?.groups[groupId[g]];
    return stats?.status === "available" && !!stats.members?.includes(id);
  };
  return holds(current) ? current : RESULTS_GROUPS.map(g => g.id as ResultsGroup).find(holds) ?? "all";
}

/** Shown in place on each result card while a refreshed target's answer is on its way. */
export function UpdatingChip({shown}: {shown: string}) {
  return <span data-testid="updating" className="inline-flex items-center gap-1.5 text-sm text-muted">
    <span aria-hidden="true" className="size-1.5 rounded-full bg-accent motion-safe:animate-pulse" />
    Updating · showing {targetLabel(shown)}
  </span>;
}
function EngineChip() {
  const { engine, engineError, server, exp } = useStore();
  const tone = engine === "ready" ? "bg-oneshot" : engine === "loading" || engine === "idle" ? "bg-accent motion-safe:animate-pulse" : "bg-ink";
  const other = server?.loading && server.loading !== exp ? ` · loading ${labelOf(server.loading)} in the background` : "";
  const text = engine === "ready" ? `Live engine ready · ${labelOf(exp)}${other}`
    : engine === "off" ? "Live search off"
    : engine === "error" ? `Live search failed: ${engineError ?? ""}`
    : `Loading ${labelOf(server?.loading ?? exp)}${server?.progress ? `: ${server.progress}` : "…"}`;
  return (
    <span className="inline-flex h-9 max-w-[420px] items-center gap-2 rounded-lg border border-line bg-surface px-3 text-sm text-muted" data-testid="live-state" data-state={engine}>
      <span className={cn("size-2 shrink-0 rounded-full", tone)} aria-hidden="true" />
      <span className="truncate">{text}</span>
    </span>
  );
}

function CacheCheck({probe}: {probe: CacheProbe}) {
  const ms = (value: number) => `${value.toFixed(4)} ms`;
  return <p data-testid="ssd-cache-check" className="text-sm text-muted">
    This load’s cache check · {probe.cache_bypassed ? "cache bypassed" : "cache bypass unconfirmed"} · {int(probe.n_reads)} reads ·{" "}
    median read {ms(probe.read_ms_p50)}, mean read {ms(probe.read_ms_mean)}, median re-read {ms(probe.repeat_ms_p50)}
  </p>;
}

export function LiveSearchPage() {
  const { exp } = useStore();
  return <LiveExperiment key={exp} />;
}

function LiveExperiment() {
  const { exp, target, mode, engine, engineError, server, ensureLoaded, engineOf, info: engineInfo, live, ask, liveKey } = useStore();
  const {doc, groups, groupsError} = useExperimentData(exp);
  const [difficulty, setDifficulty] = useState<ResultsGroup>("all");
  const [curated, setCurated] = useState<CuratedDoc | "missing" | "error">();
  const [selection, setSelection] = useState<number | string | null>(null);
  const [flipped, setFlipped] = useState<Set<Method>>(new Set());
  const [draft, setDraft] = useState<string | null>(null);
  const available = server?.experiments?.map(item => item.id);
  const shared = useSharedKeys(available);
  useKeys(shared);
  const info = engine === "ready" ? engineInfo : null;
  const cacheProbe = info?.storage?.cache_probe ?? info?.capabilities?.storage?.cache_probe;
  const storageNote = info?.note ?? info?.storage?.note ?? info?.capabilities?.storage?.note
    ?? (typeof curated === "object" ? curated.meta?.storage_note : undefined) ?? doc?.meta.note;
  const custom = info?.capabilities?.custom_text;
  const group = groupId[difficulty];
  const targetGroups = groups?.targets[target]?.groups;
  const stats = targetGroups?.[group];
  const randomMembers = stats?.status === "available" ? stats.members ?? NO_MEMBERS : NO_MEMBERS;
  const randomReason = randomMembers.length ? null : screenText(stats?.reason || (
    stats?.status === "empty" || stats?.members?.length === 0 ? "This category has no test queries."
      : groups === undefined && !groupsError ? "Loading test query groups…" : "Test query membership is unavailable for this category."
  ));
  const legacyMembers = groups === null || groupsError ? info?.half_b_indices : null;
  const allMembers = targetGroups?.all.members ?? legacyMembers ?? NO_MEMBERS;
  const curatedTarget = typeof curated === "object" ? curated.targets[target] : undefined;
  const list = group === "all" ? curatedTarget?.all : curatedTarget?.groups[group];
  // The query of the last explicit search. It survives a target change, which reruns it; any
  // new selection or edit clears it, so only Search starts a new query.
  const [submitted, setSubmitted] = useState<number | string | null>(null);
  const [shown, setShown] = useState<{target: string; query: number | string; answer: LiveAnswer} | null>(null);
  const chosen = selection;
  useEffect(() => {
    const abort = new AbortController();
    async function load() {
      try {
        const response = await fetch(`/data/curated/${exp}.json`, {signal: abort.signal});
        if (response.status === 404) {
          if (!abort.signal.aborted) setCurated("missing");
          return;
        }
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data: CuratedDoc = await response.json();
        if (data.schema !== "bb.curated/1" || data.experiment !== exp) throw new Error("Unexpected curated export");
        if (!abort.signal.aborted) setCurated(data);
      } catch {
        if (!abort.signal.aborted) setCurated("error");
      }
    }
    void load();
    return () => abort.abort();
  }, [exp]);
  const descriptor = exp === "gist1m";
  const curatedText = useMemo(() => new Map(Object.values(curatedTarget?.groups ?? {}).flatMap(group =>
    (group.items ?? []).map(item => [item.test_index, item.text] as const))), [curatedTarget]);
  const queryText = (id: number) => groups?.query_text?.[id] ?? curatedText.get(id);
  // The sample list of a Difficulty, with its LIVE_FIRST_SAMPLE (when a group member here) pinned at the top.
  const samplesOf = (d: ResultsGroup) => {
    const g = groupId[d];
    const st = targetGroups?.[g];
    const curatedList = g === "all" ? curatedTarget?.all : curatedTarget?.groups[g];
    const listed = curatedList?.status === "available" ? curatedList.ids
      : curated === "missing" ? st?.members ?? (g === "all" ? allMembers : NO_MEMBERS) : NO_MEMBERS;
    // Pinned from the group, not the curated samples: only when the groups file counts it as a
    // member here, and only on top of a list that is shown (none while it loads or is empty).
    const text = LIVE_FIRST_SAMPLE[d];
    const members = st?.status === "available" ? st.members ?? NO_MEMBERS : NO_MEMBERS;
    const first = text === undefined || descriptor || !listed.length ? undefined
      : members.find(id => sameText(queryText(id), text));
    return {ids: first === undefined ? listed : [first, ...listed.filter(id => id !== first)], first};
  };
  const ids = samplesOf(difficulty).ids;
  const optionText = (id: number) => descriptor ? `Image descriptor #${id}` : queryText(id) ?? `Test query #${id} · text unavailable`;
  const temporary = typeof chosen === "number" && !ids.includes(chosen) ? chosen : null;
  const queryLabel = typeof chosen === "number" ? `${descriptor ? "Image descriptor" : "Test query"} #${chosen}` : "";
  const sampleText = descriptor ? queryLabel : typeof chosen === "number" ? queryText(chosen) : undefined;
  const typed = draft ?? (typeof chosen === "number" ? sampleText ?? String(chosen) : chosen ?? "");
  function selectSample(id: number | null) {
    setSubmitted(null);
    setDraft(null);
    setSelection(id);
  }

  useEffect(() => { ensureLoaded(); }, [ensureLoaded]);
  const text = typed.trim().replace(/\s+/gu, " ");
  const index = /^#?\d+$/.test(text) ? Number(text.replace("#", "")) : null;
  const candidate = draft === null && chosen !== null ? chosen
    : index !== null ? (info?.half_b_indices.includes(index) ? index : null)
    : text && custom?.status === "available" ? text : null;

  const key = submitted !== null ? liveKey(target, submitted) : null;
  const wanted = useRef(key);
  wanted.current = key;
  const request = useCallback((t: string, q: number | string) => {
    const asked = liveKey(t, q);
    ask(t, q, () => wanted.current === asked);
  }, [ask, liveKey]);

  function submit(e: FormEvent) {
    e.preventDefault();
    if (engine !== "ready" || candidate === null) return;
    setSelection(candidate);
    setDraft(null);
    setSubmitted(candidate);
    request(target, candidate);
  }

  // A target change after a search reruns the same submitted query.
  useEffect(() => {
    if (submitted === null || engine !== "ready" || live.has(liveKey(target, submitted))) return;
    request(target, submitted);
  }, [target, submitted, engine, live, liveKey, request]);

  const active = submitted !== null;
  const state = key ? live.get(key) : undefined;
  const fresh: LiveAnswer | null = state?.kind === "ok" ? state.answer : null;
  const block = groups?.targets[target];
  const applied = useRef<LiveAnswer | null>(null);
  useEffect(() => {
    if (!fresh || submitted === null || applied.current === fresh) return;
    applied.current = fresh;
    setShown({target, query: submitted, answer: fresh});
    setDifficulty(current => typeof submitted === "string" ? "all" : membership(current, submitted, block));
  }, [fresh, submitted, target, block]);
  // Until the refreshed answer arrives, the last answer for the same query stays on screen,
  // dimmed and labelled with its own target. Answers for any other target are never shown.
  const waiting = active && (!state || state.kind === "pending");
  const stale = !fresh && waiting && shown && sameQuery(shown.query, submitted) ? shown : null;
  const answer: LiveAnswer | null = fresh ?? stale?.answer ?? null;
  const answerTarget = fresh ? target : stale?.target ?? target;
  const updating = stale ? <UpdatingChip shown={stale.target} /> : undefined;
  const dim = stale ? "opacity-60 motion-safe:transition-opacity" : undefined;
  const k = info?.k ?? doc?.meta.k ?? 10;

  const reference = answer?.methods.fixed_matched?.stop ? "fixed_matched" : "fixed";
  const methods = useMemo(() => {
    const base = new Set<Method>([reference, "budget_beam"]);
    for (const m of flipped) base.has(m) ? base.delete(m) : base.add(m);
    return base;
  }, [reference, flipped]);
  const toggle = useCallback((m: Method) => setFlipped((f) => {
    const n = new Set(f);
    n.has(m) ? n.delete(m) : n.add(m);
    return n;
  }), []);

  const view = useMemo(() => {
    if (!answer) return null;
    const stops = Object.fromEntries(METHODS.map((m) => [m, liveStopOf(answer, m)])) as Group["stops"];
    const probe = answer.probe;
    const timePath = mode === "time" && probe.path?.stage_us.length ? probe.path : null;
    const xOf = (m: Method) => {
      const s = stops[m].stop;
      if (!s) return null;
      if (!timePath) return s.dist;
      return probe.methods[m]?.total_us ?? null;
    };
    const path = timePath
      ? timePath.stage_us.map((x, i) => ({ x, recall: timePath.hits[i] / k }))
      : pathOf(answer.path, k).map((p) => ({ x: p.dist, recall: p.recall }));
    const checkpoints = timePath ? path : answer.checkpoints.dist.map((d, i) => ({ x: d, recall: answer.checkpoints.hits[i] / k }));
    // The probe's total places a marker on the path only where it agrees with the path's own
    // clock at that stop (`lib/guard.ts`). Otherwise the marker is not drawn (no number is
    // adjusted) and one line says the two runs disagree.
    const disagree = new Set<Method>();
    if (timePath) for (const m of METHODS) {
      const x = xOf(m), s = stops[m].stop;
      if (x === null || !s) continue;
      if (!agrees(x, pathClock(timePath, s.stop))) disagree.add(m);
    }
    const shownX = (m: Method) => (disagree.has(m) ? null : xOf(m));
    const xs = METHODS.map(shownX).filter((v): v is number => v !== null);
    const lo = path[0].x, end = path[path.length - 1].x;
    const hi = Math.max(...xs, lo);
    const domain: [number, number] = timePath ? [Math.min(lo, ...xs) * 0.85, Math.max(hi * 1.15, lo * 3)] : [lo * 0.9, Math.min(end, Math.max(hi * 1.15, lo * 3))];
    const markers: Marker[] = [...methods].flatMap((m) => {
      const s = stops[m].stop, x = shownX(m);
      return s && x !== null ? [{ method: m, series: "q", x, recall: s.recall }] : [];
    });
    const fixed = stops[reference].stop, bb = stops.budget_beam.stop;
    const fx = shownX(reference), bx = shownX("budget_beam");
    const band: Band | null = fixed && bb && fx !== null && bx !== null ? { x1: Math.min(fx, bx), x2: Math.max(fx, bx), loss: bb.dist > fixed.dist || bb.recall < fixed.recall } : null;
    const strip = (timePath?.stage_us ?? answer.checkpoints.dist).map((x, i) => ({ x, best: answer.checkpoints.best[i] }));
    const timeCell = (m: Method): TimeCell => answer.methods[m]?.time ?? null;
    return { stops, domain, path, checkpoints, markers, band, fixed, bb, strip, timeCell, time: !!timePath,
      disagree: [...disagree].filter(m => methods.has(m)) };
  }, [answer, mode, k, methods, reference]);
  // Whole-query times quoted in words: the timed pass's medians (the table's numbers), in µs.
  const timedUs = (m: Method) => {
    const t = answer?.methods[m]?.time;
    return t ? t.median_ms * 1000 : null;
  };
  const timedRuns = answer?.methods.budget_beam?.time?.runs ?? answer?.runs;

  const bbKnob = answer?.methods.budget_beam;
  const offline = engine === "off";
  const wholeQuery = answer?.probe.path === null;

  return (
    <div data-testid="page-live" data-exp={exp} data-target={target} data-mode={mode}
      data-query={chosen ?? ""} data-live={engine === "ready" ? (active ? state?.kind ?? "pending" : "none") : `engine-${engine}`}
      data-shown-target={answer ? answerTarget : ""} data-updating={stale ? "true" : "false"} aria-busy={stale ? true : undefined}>
      <TopBar title="Live search">
        <GraphSelect available={available} status={engine === "off" ? undefined : engineOf} />
        <TargetButtons />
        <ModeToggle />
      </TopBar>
      <PageBody>
        <Card data-testid="query-picker">
          <CardHeader title="Search queries" actions={<EngineChip />} />
          <StorageNote note={storageNote} className="mx-6 mt-2" />
          <div className="grid gap-3 px-6 py-4">
            {cacheProbe && <CacheCheck probe={cacheProbe} />}
            <form onSubmit={submit} className="flex flex-wrap items-center gap-2">
              <label htmlFor="query-index" className="sr-only">Query text or test query ID</label>
              <input id="query-index" data-testid="query-index" className="query-control min-w-0 grow"
                maxLength={1000} value={typed} onChange={e => {setSubmitted(null); setSelection(null); setDraft(e.target.value);}}
                placeholder={custom?.status === "available" ? "Enter query text or a test query ID" : "Enter a test query ID"} />
              <Button type="submit" data-testid="query-go" disabled={engine !== "ready" || candidate === null}><Play />Search</Button>
            </form>
            <p aria-live="polite" className="text-sm text-muted" data-testid="query-line">
              {draft === null && chosen != null && (typeof chosen === "number" ? queryLabel : "Custom query · outside the benchmark")}
              {index !== null && info && candidate === null && <span data-testid="notice">Query #{index} is not a test query.</span>}
              {groupsError && <span> Group data unavailable. {groupsError}</span>}
            </p>
            {info?.capabilities?.text?.status === "unavailable" && <p className="text-sm text-muted">{screenText(info.capabilities.text.reason ?? "Query text unavailable.")}</p>}
            {custom?.status === "unavailable" && <p className="text-sm text-muted">{screenText(custom.reason ?? "")}</p>}
            <div className="flex flex-wrap items-center gap-3 text-sm">
              <label>Difficulty <select className="query-control" value={difficulty} disabled={!groups && !curatedTarget}
                onChange={e => {
                  const next = e.target.value as ResultsGroup;
                  setDifficulty(next);
                  const first = samplesOf(next).first;
                  if (first !== undefined) selectSample(first);
                  else if (typeof chosen === "number") selectSample(null);
                }}>
                {RESULTS_GROUPS.map(g => <option key={g.id} value={g.id}>{g.id === "all" ? "No filter" : g.label}</option>)}
              </select></label>
              <div className="flex min-w-0 max-w-full items-center gap-1">
                <label htmlFor="live-sample">Sample</label>
                <select id="live-sample" className="query-control min-w-0 sm:max-w-[26rem]" value={typeof chosen === "number" ? chosen : ""} disabled={!ids.length && temporary === null}
                  onChange={e => {selectSample(Number(e.target.value));}}>
                  <option value="" disabled>Select a test query</option>
                  {ids.map(id => <option key={id} value={id}>{optionText(id)}</option>)}
                  {temporary !== null && <option value={temporary}>{optionText(temporary)}</option>}
                </select>
              </div>
              <Button variant="ghost" size="sm" disabled={!randomMembers.length} onClick={() => {
                selectSample(randomMembers[Math.floor(Math.random() * randomMembers.length)]);
              }}>Random sample</Button>
              {randomReason && <span className="text-muted" role="status">Random unavailable · {randomReason}</span>}
              {(curated === "missing" || curated === "error") && <span className="text-muted">Curated samples unavailable</span>}
              {curated && !ids.length && !randomReason && <span className="text-muted">
                {screenText(list?.reason ?? stats?.reason ?? "No sample queries available in this category.")}
              </span>}
            </div>

          </div>
        </Card>

        {offline ? <Loading error text="The live search is off: the server was started with --no-live. Start it without that flag to search queries live." />
          : engine === "error" ? <Loading error text={`The live engine failed to load: ${engineError ?? "unknown error"}`} />
          : engine !== "ready" ? <Loading text={`Loading ${labelOf(server?.loading ?? exp)}${server?.progress ? `: ${server.progress}` : "…"} (about 15 to 25 s; MS MARCO HNSW and NSG stay loaded, any other graph takes the one extra slot).`} />
          : !active ? <p className="px-6 text-sm text-muted">Submit your query to see its results.</p>
          : state?.kind === "error" ? <Loading error text={screenText(state.error)}><p className="text-sm text-muted" data-testid="live-error">No verified result for this request.</p>
              {submitted != null && <Button variant="outline" onClick={() => request(target, submitted)}>Retry query</Button>}</Loading>
          : chosen == null ? <p className="px-6">{screenText(stats?.reason ?? "No sample queries in this group.")}</p>
          : !answer || !view ? <Loading text={server?.loading
              ? `Waiting for ${labelOf(server.loading)} to finish loading: live timings are never taken during a load.`
              : `Searching ${typeof chosen === "number" ? `query #${chosen}` : "custom text"} live and timing every method…`} />
          : <>
            {stale && <p role="status" data-testid="live-updating" className="sr-only">
              Updating for target {targetLabel(target)}. The results below are for target {targetLabel(stale.target)} until the new search finishes.</p>}
            <RankedResults key={`ranked-${JSON.stringify(submitted)}`} answer={answer} updating={updating} className={dim} />
            <SearchWalk key={`walk-${JSON.stringify(submitted)}`} answer={answer} supported={!!info?.capabilities?.walk} submitted={submitted!}
              updating={updating} className={dim} />
            <Card data-testid="path-card" className={cn("pb-4", dim)}>
              <CardHeader title={view.time ? "Search path · time, live on this laptop" : "Search path · distances, counted live"}
                description={view.time ? "Checkpoint times measured on this laptop" : "Distance counts from the checked live search."} actions={updating} />
              {mode === "time" && wholeQuery && <WholeQueryTiming note={answer.probe.note} reason={answer.probe.path_reason} />}
              <div className="flex min-h-7 flex-wrap items-center gap-x-5 px-6 pt-3 text-sm">
                <BandNote reference={reference} note={answer.methods.fixed_matched?.note} fixed={view.fixed} bb={view.bb} live runs={timedRuns}
                  time={{fixed: timedUs(reference), bb: timedUs("budget_beam")}} />
              </div>
              {view.time && answer.probe.path_note && <p className="px-6 pt-1 text-sm text-muted" data-testid="path-note">
                {screenText(answer.probe.path_note)}.</p>}
              {view.disagree.length > 0 && <p className="px-6 pt-1 text-sm text-muted" data-testid="path-disagree" data-methods={view.disagree.join(",")}>
                This query's path and totals were timed separately and disagree; this laptop is not a quiet machine.</p>}
              <div className="mx-4 mb-4 mt-1 rounded-lg bg-chrome pt-1">
                <PathChart series={[{ name: "q", dash: "", points: view.path }]} markers={view.markers} checkpoints={view.checkpoints} band={view.band}
                  domain={view.domain} k={k} height={340} axis={view.time ? "time" : "dist"}
                  xLabel={view.time ? "cumulative time, µs (log scale) · live, this laptop · warm cache" : "distances computed (log scale)"}
                  xFormat={view.time ? us : int} />
                <DecisionStrip domain={view.domain} price={answer.price} codes={answer.decisions}
                  out={!bbKnob?.in_range || !bbKnob?.stop} points={view.strip} />
              </div>
              {reference === "fixed" && <p className="px-6 text-sm text-muted">{screenText(answer.methods.fixed_matched?.status ?? "Recall match unavailable.")}</p>}
              <MethodStops methods={methods} reference={reference} time={mode === "time"} toggle={toggle}
                note={answer.methods.fixed_matched?.note} name={m => methodName(m, doc?.targets[answerTarget])} entry={m => {
                  const {stop, why} = view.stops[m];
                  const x = mode === "time" ? timedUs(m) : stop?.dist;
                  return {stop, x, runs: answer.methods[m]?.time?.runs, eligibility: why, reason: !stop ? why || "No stop." : x == null ? "No timing." : ""};
                }} />
            </Card>
            <Card data-testid="table-card" className={cn("pb-2", dim)}>
              <CardHeader title="Every method on this query" actions={updating}
                description={answer.storage_note ? answer.timing_note :
                  <>Search work and recall for each method on this query.<br />Timing measured on this laptop · {answer.runs} runs.</>} />
              <div className="pt-3">
                <MethodTable groups={[{ name: "q", label: "", stops: view.stops, time: view.timeCell }]} target={doc?.targets[answerTarget] ?? ({ knobs: {} } as never)} targetKey={answerTarget}
                  matchedNote={answer.methods.fixed_matched?.note} mode={mode} methods={methods} onToggle={toggle} times live
                  pairs={groups?.targets[answerTarget]?.groups.all?.at_target} />
              </div>
            </Card>
          </>}
      </PageBody>
    </div>
  );
}
