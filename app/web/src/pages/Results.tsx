import { useCallback, useEffect, useMemo, useState } from "react";
import type { Doc, GroupsDoc, GroupId, LiveTime, Method, ProbeRun, Query } from "@/lib/types";
import { METHODS, PICKS, type PickName, type Target } from "@/lib/types";
import { COLORS, STYLE, defaultShown, int, benchmarkPopulation, pathOf, stopOf, targetLabel, TARGET_KEYS, us, type Mode } from "@/lib/data";
import { useKeys, useStore } from "@/lib/store";
import { PageBody, TopBar } from "@/components/AppShell";
import { Card, CardHeader } from "@/components/ui/card";
import { GraphSelect, ModeToggle, TargetButtons, useSharedKeys } from "@/features/controls";
import { InfoPopover } from "@/features/Info";
import { MethodTable, type Group } from "@/features/MethodTable";
import { GroupChart } from "@/charts/GroupCharts";
import { groupId, RESULTS_GROUPS, QueryGroups, groupCount, hasMatch, type ResultsGroup, type QueryGroup } from "@/features/QueryGroups";
import { Button } from "@/components/ui/button";
import { ChevronDown } from "lucide-react";
import { PathChart, type Band, type Marker, type Series } from "@/charts/PathChart";
import { DecisionStrip } from "@/charts/DecisionStrip";
import { SpeedupChart } from "@/charts/SpeedupChart";
import { BandNote, Loading } from "@/features/bits";

import { readReplay, type Replay } from "@/lib/replay";
import { MATCH_NOTE, ruleText, screenText } from "@/lib/wording";
import { MatchInfo, NoteInfo } from "@/features/NoteInfo";
import { MemberPicker } from "@/features/MemberPicker";
import { Swatch } from "@/components/Glyph";

const LABEL: Record<PickName, string> = { typical: "Typical", hard: "Hard", loss: "More work or lower recall", easy: "Easy" };
const DASH: Record<PickName, string> = { typical: "", hard: "9 5", loss: "2 4", easy: "10 4 2 4" };

/** One x domain for the shown queries over every target and method, so a target change
 * moves only the markers. */
export function xDomainOf(doc: Doc, queries: Query[]): [number, number] {
  let lo = Infinity, hi = 0, end = 0;
  for (const q of queries) {
    const path = pathOf(q.path, doc.meta.k);
    lo = Math.min(lo, path[0].dist);
    end = Math.max(end, path[path.length - 1].dist);
    for (const key of TARGET_KEYS) for (const m of METHODS) {
      const s = q.rules[key]?.[m];
      if (s) { lo = Math.min(lo, s.dist); hi = Math.max(hi, s.dist); }
    }
  }
  return [lo * 0.9, Math.max(hi * 1.05, Math.min(end, Math.max(hi * 1.15, lo * 3)))];
}

/** The same for the stored instrumented times (µs): the plain path's checkpoints and every
 * method's total at every target. */
export function timeDomainOf(queries: Query[]): [number, number] {
  let lo = Infinity, hi = 0, end = 0;
  for (const q of queries) {
    if (!q.probe) continue;
    const p = q.probe.path.stage_us;
    lo = Math.min(lo, p[0]);
    end = Math.max(end, p[p.length - 1]);
    for (const runs of Object.values(q.probe.targets)) {
      for (const run of Object.values(runs)) {
        if (run) {
          lo = Math.min(lo, run.total_us);
          hi = Math.max(hi, run.total_us);
        }
      }
    }
  }
  return [lo * 0.85, Math.max(Math.min(end, Math.max(hi * 1.15, lo * 3)), hi * 1.05)];
}

/** A stored instrumented run as the table's time cell (median and p10 / p90). */
const asTime = (r: ProbeRun | undefined): LiveTime | null =>
  r ? { median_ms: r.total_us / 1000, p10_ms: r.p10_us / 1000, p90_ms: r.p90_us / 1000, runs: r.runs } : null;

export function ResultsPage() {
  const { doc, docError, groups, groupsError, target, mode, exp } = useStore();
  const [selection, setGroup] = useState<ResultsGroup>("all");
  const group = !groups && selection === "later_stop" ? "all" : selection;
  const [info, setInfo] = useState(false);
  const shared = useSharedKeys();

  useKeys(useCallback((key: string) => {
    if (key === "escape") setInfo(false);
    else if (key === "i") setInfo(v => !v);
    else if (!shared(key)) {
      const next = RESULTS_GROUPS.find(item => item.key === key && (groups || item.id !== "later_stop"));
      if (next) setGroup(next.id);
    }
  }, [groups, shared]));

  return <div data-testid="page-results" data-exp={doc?.meta.experiment ?? ""} data-target={target} data-group={group} data-mode={mode}>
    <TopBar title="Results">
      <GraphSelect /><TargetButtons /><ModeToggle />
      {doc && <InfoPopover groups={groups} doc={doc} target={target} open={info} onOpenChange={setInfo} />}
    </TopBar>
    <PageBody className="results-body gap-4 pt-4">
      {!doc ? <Loading text={docError || `Loading the export of ${exp}…`} error={!!docError} /> : <>
        {groups === undefined
          ? <Loading error={!!groupsError} text={groupsError || "Loading group measurements…"} />
          : <QueryGroups file={groups} doc={doc} target={target} group={group} onChange={setGroup} />}
        {groups && groups.targets[target]?.groups[groupId[group]] && <div className="query-group-panels grid items-start gap-4">
          <QueryReplay key={`${exp}/${target}/${group}`} doc={doc} file={groups} target={target} id={groupId[group]} mode={mode} />
          <GroupChart block={groups.targets[target]} id={groupId[group]} target={target} mode={mode} />
        </div>}
        {groups && !groups.targets[target]?.groups[groupId[group]] && <p className="px-6">Unavailable. The groups file has no record for this selection.</p>}
        <div className={groups === null ? "results-panels grid items-start gap-4" : undefined}>
          {groups === null && <SavedExamples key={`${doc.meta.experiment}/${target}/${group}`}
            doc={doc} target={target} group={group === "later_stop" ? "all" : group} mode={mode} />}
          <PublishedBenchmark doc={doc} target={target} mode={mode} />
        </div>
      </>}
    </PageBody>
  </div>;
}

function QueryReplay({doc, file, target, id, mode}: {doc: Doc; file: GroupsDoc; target: string; id: GroupId; mode: Mode}) {
  const block = file.targets[target];
  const group = block.groups[id];
  const members = group.status === "available" ? group.members ?? [] : [];
  const pick = id === "all" && !("representative" in group) ? doc.targets[target].picks.typical : group.representative;
  const representative = group.representative?.in_group === false ? undefined : pick?.test_index;
  const [selected, select] = useState(representative != null && members.includes(representative) ? representative : undefined);
  const refMethod = block.matched.status === "available" ? "fixed_matched" : "fixed";
  const note = block.matched.note ?? file.meta.method_notes?.fixed_matched ?? doc.targets[target].fixed_matched?.note ?? doc.meta.method_notes?.fixed_matched;
  const [methods, setMethods] = useState(() => new Set<Method>(["budget_beam", refMethod]));
  const label = (n: number) => doc.meta.experiment === "gist1m" ? `image descriptor #${n}` : `${file.query_text?.[String(n)] ?? "Query text unavailable"} · #${n}`;
  return <Card data-testid="query-card" data-query={selected ?? ""} className="pb-4">
    <CardHeader title={selected == null ? "Query replay" : `Query replay · #${selected}`} />
    <div className="px-6 py-3"><MemberPicker members={members} value={selected} label={label} onChange={select} /></div>
    {refMethod === "fixed" && <p className="px-6 pb-2 text-sm text-muted">Using fixed ef at its calibrated setting.
      {" "}{screenText(block.matched.reason ?? "The recall match is unavailable.")}</p>}
    {selected == null ? <p role="status" className="px-6 text-sm text-muted">{group.status === "available"
      ? "Select a member to see its path and stopping decisions."
      : `${group.status === "empty" ? "Empty group" : "Unavailable"}. ${screenText(group.reason ?? "No members are available.")}`}</p>
      : <MemberPath key={selected} doc={doc} target={target} selected={selected} mode={mode}
          methods={methods} reference={refMethod} note={note} toggle={method => setMethods(current => {
            const next = new Set(current);
            if (next.has(method)) next.delete(method); else next.add(method);
            return next;
          })} />}
    {selected != null && selected === representative && pick?.rule && <details className="mx-6 mt-3 text-sm text-muted">
      <summary className="cursor-pointer">How the representative was chosen</summary><p>{ruleText(pick.rule, note)}</p>
    </details>}
  </Card>;
}

function MemberPath({doc, target, selected, mode, methods, reference, toggle, note}: {
  doc: Doc; target: string; selected: number; mode: Mode; methods: Set<Method>; reference: "fixed" | "fixed_matched";
  toggle: (m: Method) => void; note?: string;
}) {
  const [result, setResult] = useState<Replay | string>();
  useEffect(() => {
    const abort = new AbortController();
    readReplay(doc, selected, target, abort.signal).then(query => {
      if (!abort.signal.aborted) setResult(query);
    }).catch(error => {if (!abort.signal.aborted) setResult(String(error.message ?? error));});
    return () => abort.abort();
  }, [doc, target, selected]);
  if (!result || typeof result === "string") return <p role="status" className="px-6 text-sm text-muted">
    {result ? `Replay unavailable. ${screenText(result)}` : "Loading replay…"}</p>;
  const time = mode === "time";
  const probe = result.probe;
  if (time && (!probe?.path?.stage_us?.length || !probe.targets?.[target])) {
    return <p role="status" className="px-6 text-sm text-muted">Time unavailable. This replay has no saved checkpoint or method timings for this target.</p>;
  }
  const view = buildReplay(doc, target, [{name: "query", label: "", key: "", dash: "", query: result}], methods, time, true, reference, true);
  const cost = time ? us : int;
  return <>
    <div className="space-y-1 px-6 pb-2 text-sm">
      {time && <p className="text-muted">this laptop, warm cache <NoteInfo label="Saved replay timing">{result.meta?.label ?? doc.meta.probe?.note ?? "Saved instrumented pass"}</NoteInfo></p>}
      <BandNote fixed={view.fixed} bb={view.bb} reference={reference} note={note} extra={view.band?.loss} />
    </div>
    <div className="mx-4 rounded-lg bg-chrome pt-1">
      <PathChart series={view.series} markers={view.markers} checkpoints={view.checkpoints} band={view.band} domain={view.domain}
        k={doc.meta.k} height={258} axis={mode} xLabel={time ? "cumulative time, µs (log scale)" : "distances computed (log scale)"} xFormat={cost} />
      <DecisionStrip points={view.strip} codes={result.decisions[target]} domain={view.domain} price={doc.targets[target].price}
        out={!result.rules[target].budget_beam} />
    </div>
    <fieldset className="mx-6 mt-3"><legend className="mb-1 text-sm font-medium">Method stops</legend>
      <div className="flex flex-wrap gap-1">{METHODS.filter(m => reference === "fixed_matched" || m !== "fixed_matched").map(m => {
        const style = STYLE[m], stop = result.rules[target][m];
        const x = time ? probe?.targets[target]?.[m]?.total_us : stop?.dist;
        const eligibility = stopOf(doc, result, target, m).why;
        const reason = !stop ? eligibility || "No saved stop." : x == null ? "No saved timing for this method." : "";
        return <span key={m} className="inline-flex max-w-full items-center">
          <button className="choice inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-left text-sm motion-reduce:transition-none" data-testid={`legend-${m}`}
            aria-pressed={methods.has(m)} disabled={!!reason} onClick={() => toggle(m)}>
            <Swatch shape={style.shape} color={style.color} hollow={style.hollow} dim={!methods.has(m)} />
            <span>{style.label}{methods.has(m) && stop && x != null && <span className="block font-mono text-muted">
              L {stop.stop} · {cost(x)} {time ? "µs" : "distances"} · recall {stop.recall.toFixed(1)}
            </span>}{stop && eligibility && ` · ${eligibility}`}{reason && ` · unavailable: ${reason}`}</span>
          </button>{m === "fixed_matched" && <MatchInfo note={note} />}
        </span>;
      })}</div>
    </fieldset>
  </>;
}

function PublishedBenchmark({ doc, target, mode }: { doc: Doc; target: string; mode: Mode }) {
  const population = benchmarkPopulation(doc.targets[target]);
  return <Card data-testid="recorded-card" id="published-benchmark" className="scroll-mt-24 rounded-2xl pb-5">
    <CardHeader className="[&_h2]:text-lg [&_h2]:tracking-tight" title="Published whole-benchmark comparison"
      description={`Speedup at exactly ${targetLabel(target)} mean recall${population != null ? ` across ${int(population)} test queries` : " across the whole benchmark"}. ${mode === "time" ? "Time relative to the fastest plain search" : "Distances relative to fixed ef"}. From quiet-machine records.`} />
    <div className="overflow-x-auto pt-4" data-box="table-scroll"><SpeedupChart doc={doc} target={target} mode={mode} /></div>
  </Card>;
}

function groupPick(doc: Doc, record: Target, group: PickName) {
  if (group !== "easy" && (!hasMatch(record) || !("picks" in doc.meta))) return null;
  return groupCount(doc, record, group) === 0 ? null : record.picks[group];
}

function SavedExamples({ doc, target, group, mode }: { doc: Doc; target: string; group: QueryGroup; mode: Mode }) {
  const record = doc.targets[target];
  const byIndex = useMemo(() => new Map(doc.queries.map(q => [q.test_index, q])), [doc]);
  const picks = PICKS.flatMap(name => {
    const pick = groupPick(doc, record, name);
    if (!pick) return [];
    const query = byIndex.get(pick.test_index);
    return query ? [{ name, rule: pick.rule, query }] : [];
  });
  const [choice, setChoice] = useState<number | "overlay" | undefined>(
    group === "all" ? picks[0]?.query.test_index ?? doc.queries[0]?.test_index : groupPick(doc, record, group)?.test_index
  );
  const [open, setOpen] = useState(true);
  const [draw, setDraw] = useState(-1);
  const draws = (doc.meta.random?.test_indices ?? []).filter(id => byIndex.has(id));
  const nextDraw = () => {
    if (group !== "all" || !draws.length) return;
    const next = (draw + 1) % draws.length;
    setChoice(draws[next]); setDraw(next); setOpen(true);
  };
  useKeys(key => { if (key === "r") nextDraw(); });

  const current = typeof choice === "number" ? byIndex.get(choice) : undefined;
  const overlay = choice === "overlay";
  const examplePick = picks.find(p => p.query === current && (group === "all" || group === p.name));
  const rule = draw >= 0 ? `${doc.meta.random.rule}, seed ${doc.meta.random.seed}` : examplePick?.rule;
  const shown = !open ? [] : overlay ? picks.map(p => ({
    name: p.name, label: `${LABEL[p.name]} #${p.query.test_index}`, key: p.name[0].toUpperCase(), query: p.query, dash: DASH[p.name],
  })) : current ? [{ name: "example", label: "Example query", key: "", query: current, dash: "" }] : [];
  const [flipped, setFlipped] = useState<Set<Method>>(new Set());
  const methods = useMemo(() => {
    const base = defaultShown(doc.targets[target]);
    for (const m of flipped) base.has(m) ? base.delete(m) : base.add(m);
    return base;
  }, [doc, target, flipped]);
  const toggle = useCallback((m: Method) => setFlipped((f) => {
    const n = new Set(f);
    n.has(m) ? n.delete(m) : n.add(m);
    return n;
  }), []);

  const isSingle = !overlay && shown.length === 1;
  const stored = !!doc.meta.probe && shown.length > 0 && shown.every((s) => s.query.probe);
  const time = mode === "time" && stored;
  const view = shown.length ? buildReplay(doc, target, shown, methods, time, isSingle) : null;
  const measured = `measured once when the export was made (${doc.meta.date}${doc.meta.chip ? `, ${doc.meta.chip}` : ""})`;

  const title = overlay ? "Compare saved examples" : current ? `Example query #${current.test_index}` : "Example query";
  return <Card className="rounded-2xl" data-testid="query-card" data-query={current?.test_index ?? ""}>
    <div className="flex flex-wrap items-center justify-between gap-3 px-6 py-4">
      <div><h2 className="text-lg font-semibold tracking-tight">{title}</h2>
        <p className="text-sm text-muted">{current || overlay
          ? "Saved search path and stopping decisions for this target."
          : "No saved replay for this selection."}</p>
      </div>
      {(current || overlay) && <Button variant="outline" data-testid="toggle-replay" aria-expanded={open} aria-controls="saved-replay"
        onClick={() => setOpen(v => !v)}>{open ? "Close replay" : "Open replay"}
        <ChevronDown aria-hidden="true" className={`motion-safe:transition-transform ${open ? "rotate-180" : ""}`} /></Button>}
    </div>
    <div id="saved-replay" hidden={!open}>
      {open && group === "all" && doc.queries.length > 0 && <div className="flex flex-wrap items-center gap-3 px-6 pb-2">
        <label htmlFor="saved-replay-choice" className="text-sm text-muted">Saved replay</label>
        <select id="saved-replay-choice" className="rounded-lg border border-control bg-chrome px-2 py-1 text-ink" value={choice}
            onKeyDown={event => event.stopPropagation()}
            onChange={e => { setDraw(-1); setChoice(e.target.value === "overlay" ? "overlay" : Number(e.target.value)); }}>
            {doc.queries.map(q => {
              const labels = picks.filter(p => p.query === q).map(p => LABEL[p.name]);
              return <option key={q.test_index} value={q.test_index}>#{q.test_index}{labels.length ? ` · ${labels.join(", ")}` : ""}</option>;
            })}
            {picks.length > 0 && <option value="overlay">Compare saved examples</option>}
        </select>
        {draws.length > 0 && <Button variant="ghost" size="sm" data-testid="next-draw" onClick={nextDraw}>Next saved random draw</Button>}
      </div>}
      {view && <>
        <div className="flex min-h-7 flex-wrap items-center gap-x-5 gap-y-1 px-6 pt-3 text-sm">
          {mode === "time" && !stored && <span className="font-medium" data-testid="no-times">Stored replay times are unavailable. Showing counted distances.</span>}
          {isSingle ? <BandNote fixed={view.fixed} bb={view.bb} extra={view.band?.loss} note={record.fixed_matched?.note} />
            : shown.map((s) => <LineKey key={s.name} label={s.label} dash={s.dash} testId={`label-${s.name}`} />)}
        </div>
        <div className="mx-4 mt-1 rounded-lg bg-chrome pt-1">
          <PathChart series={view.series} markers={view.markers} checkpoints={view.checkpoints} band={view.band}
            domain={view.domain} k={doc.meta.k} height={isSingle ? 268 : 360} axis={time ? "time" : "dist"}
            xLabel={time ? "cumulative time, µs (log scale) · this laptop, warm cache" : "distances computed (log scale)"}
            xFormat={time ? (v) => us(v) : (v) => int(v)} />
          {isSingle && <DecisionStrip domain={view.domain} price={doc.targets[target].price}
            out={!doc.targets[target].knobs.budget_beam || !(doc.targets[target].knobs.budget_beam.in_range && doc.targets[target].knobs.budget_beam.reached)}
            codes={shown[0].query.decisions[target]}
            points={view.strip} />}
        </div>
        {rule && <details className="mt-3 px-6 text-sm text-muted">
          <summary className="w-fit cursor-pointer">How this example was chosen</summary>
          <p className="mt-1">{ruleText(rule, record.fixed_matched?.note)}</p>
        </details>}
        <div className="mt-4 border-t border-line pt-3">
          <p className="px-6 pb-1 text-sm text-muted" data-testid="table-label">{time
            ? `Time: instrumented pass, median and p10 / p90 of ${doc.meta.probe?.runs ?? ""} runs, ${measured}. Distances, recall and Δ: counted.`
            : "Counted distances from the saved replay."} Δ is against fixed ef (matched). {record.fixed_matched?.note ?? MATCH_NOTE}</p>
          <MethodTable groups={view.groups} target={doc.targets[target]} mode={time ? "time" : "dist"} methods={methods} onToggle={toggle} times={stored} />
        </div>
      </>}
    </div>
  </Card>;
}

interface ReplaySeries {
  name: string; label: string; key: string; query: Query; dash: string;
}

function buildReplay(doc: Doc, target: string, shown: ReplaySeries[], methods: Set<Method>, time: boolean, isSingle: boolean, reference: "fixed" | "fixed_matched" = "fixed_matched", useReplayStops = false) {
  const k = doc.meta.k;
  const queries = shown.map((s) => s.query);
  const domain = time ? timeDomainOf(queries) : xDomainOf(doc, queries);
  const stop = (q: Query, m: Method) => useReplayStops ? q.rules[target][m] : stopOf(doc, q, target, m).stop;
  const probeOf = (q: Query, m: Method) => q.probe?.targets[target]?.[m];
  const xOf = (q: Query, m: Method) => {
    const st = stop(q, m);
    if (!st) return null;
    return time ? probeOf(q, m)?.total_us ?? null : st.dist;
  };
  const pathPoints = (q: Query) => time
    ? q.probe!.path.stage_us.map((x, i) => ({ x, recall: q.checkpoints.hits[i] / k }))
    : pathOf(q.path, k).map((p) => ({ x: p.dist, recall: p.recall }));
  const series: Series[] = shown.map((s) => ({ name: s.name, dash: s.dash, points: pathPoints(s.query) }));
  const markers: Marker[] = shown.flatMap((s) => [...methods].flatMap((m) => {
    const st = stop(s.query, m);
    const x = xOf(s.query, m);
    return st && x !== null ? [{ method: m, series: s.name, x, recall: st.recall, key: s.key }] : [];
  }));
  const q0 = shown[0].query;
  const fixed = stop(q0, reference);
  const bb = stop(q0, "budget_beam");
  const fx = xOf(q0, reference), bx = xOf(q0, "budget_beam");
  const band: Band | null = isSingle && fixed && bb && fx !== null && bx !== null
    ? { x1: Math.min(fx, bx), x2: Math.max(fx, bx), loss: bx > fx } : null;
  const checkpoints = isSingle
    ? (time ? q0.probe!.path.stage_us : q0.checkpoints.dist).map((x, i) => ({ x, recall: q0.checkpoints.hits[i] / k })) : undefined;
  const strip = (time ? q0.probe?.path.stage_us ?? [] : q0.checkpoints.dist).map((x, i) => ({ x, best: q0.checkpoints.best[i] }));
  const groups: Group[] = shown.map((s) => ({
    name: s.name, label: s.label,
    stops: Object.fromEntries(METHODS.map((m) => [m, stopOf(doc, s.query, target, m)])) as Group["stops"],
    time: (m: Method) => asTime(probeOf(s.query, m)),
  }));
  return { domain, series, markers, band, checkpoints, strip, groups, fixed, bb, fx, bx };
}

function LineKey({ label, dash, testId }: { label: string; dash: string; testId: string }) {
  return (
    <span className="inline-flex items-center gap-2" data-testid={testId}>
      <svg width="28" height="8" aria-hidden="true"><line x1="0" x2="28" y1="4" y2="4" stroke={COLORS.trace} strokeWidth="2" strokeDasharray={dash || undefined} /></svg>
      {label}
    </span>
  );
}
