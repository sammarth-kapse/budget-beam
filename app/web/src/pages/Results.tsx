import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Doc, EmbeddingNotes, GroupsDoc, GroupId, LiveTime, Method, ProbeRun, Query } from "@/lib/types";
import { METHODS, PICKS, type PickName, type Target } from "@/lib/types";
import { COLORS, SSD_EXPERIMENT, STYLE, capText, defaultShown, int, interval, benchmarkPopulation, pathOf, stopOf, targetLabel, TARGET_KEYS, times, us, type Mode } from "@/lib/data";
import { useExperimentData, useKeys, useStore } from "@/lib/store";
import { PageBody, TopBar } from "@/components/AppShell";
import { Card, CardHeader } from "@/components/ui/card";
import { EmbeddingSelect, GraphSelect, ModeToggle, TargetButtons, useSharedKeys } from "@/features/controls";
import { InfoPopover } from "@/features/Info";
import { MethodTable, type Group } from "@/features/MethodTable";
import { GroupChart } from "@/charts/GroupCharts";
import { groupId, RESULTS_GROUPS, QueryGroups, groupCount, hasMatch, type ResultsGroup, type QueryGroup } from "@/features/QueryGroups";
import { Button } from "@/components/ui/button";
import { ChevronDown } from "lucide-react";
import { PathChart, type Band, type Marker, type Series } from "@/charts/PathChart";
import { DecisionStrip } from "@/charts/DecisionStrip";
import { SpeedupChart } from "@/charts/SpeedupChart";
import { BandNote, Loading, StorageNote, WholeQueryTiming } from "@/features/bits";

import { readReplay, type Replay } from "@/lib/replay";
import { MATCH_NOTE, ruleText, screenText } from "@/lib/wording";
import { MemberPicker } from "@/features/MemberPicker";
import { MethodStops } from "@/features/MethodStops";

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
    if (!q.probe?.path) continue;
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

function embeddingNoteOf(meta?: EmbeddingNotes) {
  return meta?.embedding?.note ?? meta?.embedding_note;
}

function EmbeddingNote({note, className}: {note?: string; className: string}) {
  return note ? <p className={`text-sm text-muted ${className}`} data-testid="embedding-note">{note}</p> : null;
}

export function ResultsPage() {
  const {target, mode, exp, exports, resultsOnly} = useStore();
  const [embedding, setEmbedding] = useState("small");
  const eligible = ["msmarco1m", "msmarco1m_nsg", "msmarco1m_vamana"].includes(exp);
  const base = eligible && embedding === "base";
  const catalogEntry = base ? Object.entries(resultsOnly).find(([, entry]) => entry.sibling === exp) : undefined;
  const dataId = base ? catalogEntry?.[0] : exp;
  const {doc, docError, groups, groupsError, groupsMissingReason} = useExperimentData(dataId);
  const error = docError || (exports && !dataId ? "Unavailable. The catalog lists no bge-base export for this graph." : "");
  const graphRef = useRef<HTMLButtonElement>(null);
  const [group, setGroup] = useState<ResultsGroup>("all");
  const [infoFor, setInfoFor] = useState<string>();
  const info = !!dataId && infoFor === dataId;
  useEffect(() => setInfoFor(undefined), [dataId]);
  const shared = useSharedKeys();
  const record = doc?.targets[target];
  const ssd = exp === SSD_EXPERIMENT;
  const exportEmbeddingNote = embeddingNoteOf(doc?.meta) ?? record?.recorded.embedding_note;
  const storageNote = ssd ? groups?.meta.note ?? doc?.meta.note : undefined;
  const groupUnavailable = group === "later_stop" ? "Later stop unavailable." : "Group measurements unavailable.";
  const groupBlock = groups?.targets[target];
  const groupComparison = groupBlock?.groups[groupId[group]] && <GroupChart
    block={groupBlock} id={groupId[group]} target={target} mode={mode}
    embeddingNote={embeddingNoteOf(groups?.meta) ?? exportEmbeddingNote}
    generalNote={base ? groups?.meta.note : undefined} />;

  useKeys(useCallback((key: string) => {
    if (key === "escape") setInfoFor(undefined);
    else if (key === "i") setInfoFor(info ? undefined : dataId);
    else if (!shared(key)) {
      const next = RESULTS_GROUPS.find(item => item.key === key && (groups || item.id !== "later_stop"));
      if (next) setGroup(next.id);
    }
  }, [groups, shared, info, dataId]));

  return <div data-testid="page-results" data-exp={doc?.meta.experiment ?? ""} data-target={target} data-group={group} data-mode={mode}>
    <TopBar title="Results">
      <GraphSelect triggerRef={graphRef} />
      <EmbeddingSelect visible={eligible} value={embedding} onChange={setEmbedding} graphRef={graphRef} />
      <TargetButtons /><ModeToggle />
      <div className="w-9">{doc && record && <InfoPopover groups={groups} doc={doc} target={target} open={info} onOpenChange={open => setInfoFor(open ? dataId : undefined)} />}</div>
    </TopBar>
    <PageBody key={dataId ?? "unavailable"} className="results-body gap-4 pt-4">
      {!doc ? <Loading text={error || (exports ? `Loading the export of ${dataId}…` : "Loading export catalog…")} error={!!error}>
        <EmbeddingNote note={catalogEntry?.[1].note} className="px-6" />
      </Loading> : <>
        {!record ? <>
          {!base && <StorageNote note={doc.meta.note} className="px-6" />}
          <Loading text="Unavailable. This export has no record for the selected target." error>
            <EmbeddingNote note={exportEmbeddingNote} className="px-6" />
          </Loading>
        </> : <>
          {groups === undefined && !base && <StorageNote note={doc.meta.note} className="px-6" />}
          {groups === undefined
            ? <Loading error={!!groupsError} text={groupsError ? `${groupUnavailable} ${screenText(groupsError)}` : "Loading group measurements…"} />
            : <QueryGroups file={groups} doc={doc} target={target} group={group} onChange={setGroup} storageNote={storageNote} />}
          {groupsMissingReason && <p role="status" className="px-6 text-sm text-muted">
            {groupUnavailable} {screenText(groupsMissingReason)}
          </p>}
          {groupComparison && groups && <div className="query-group-panels grid items-start gap-4">
            <QueryReplay key={`${dataId}/${target}/${group}`} doc={doc} file={groups} target={target} id={groupId[group]} mode={mode} />
            {groupComparison}
          </div>}
          {groups && !groupComparison && <p className="px-6">Unavailable. The groups file has no record for this selection.</p>}
          <div className={groups === null ? "results-panels grid items-start gap-4" : undefined}>
            {groups === null && group !== "later_stop" && <SavedExamples key={`${doc.meta.experiment}/${target}/${group}`}
              doc={doc} target={target} group={group} mode={mode} />}
            <PublishedBenchmark doc={doc} file={groups} target={target} mode={mode} />
          </div>
        </>}
        {doc.disk_check && <Card data-testid="disk-check" className="pb-5">
          <CardHeader title="Measured vs modelled" />
          <p className="mx-6 mt-2 max-w-[85ch] text-sm text-muted">{doc.disk_check.what}</p>
          <p className="mx-6 mt-2 max-w-[85ch] text-sm">{doc.disk_check.summary.text}</p>
        </Card>}
      </>}
      {!record && groupComparison}
    </PageBody>
  </div>;
}

function QueryReplay({doc, file, target, id, mode}: {doc: Doc; file: GroupsDoc; target: string; id: GroupId; mode: Mode}) {
  const block = file.targets[target];
  const group = block.groups[id];
  const members = group.status === "available" ? group.members ?? [] : [];
  const pick = id === "all" && !("representative" in group) ? doc.targets[target].picks.typical : group.representative;
  // A representative is always a member of its group (bb.groups/1); one that is not is no representative.
  const representative = pick?.test_index != null && members.includes(pick.test_index) ? pick.test_index : undefined;
  // Every available group opens on a query: its representative, else (only without one) its first member.
  const fallback = representative == null ? [...members].sort((a, b) => a - b)[0] : undefined;
  const [selected, select] = useState(representative ?? fallback);
  const refMethod = block.matched.status === "available" ? "fixed_matched" : "fixed";
  const note = block.matched.note ?? file.meta.method_notes?.fixed_matched ?? doc.targets[target].fixed_matched?.note ?? doc.meta.method_notes?.fixed_matched;
  const [methods, setMethods] = useState(() => new Set<Method>(["budget_beam", refMethod]));
  const embeddingNote = embeddingNoteOf(file.meta) ?? embeddingNoteOf(doc.meta) ?? doc.targets[target].recorded.embedding_note;
  const textReason = selected != null && !file.query_text?.[String(selected)] ? file.meta.query_text?.reason : undefined;
  const label = (n: number) => doc.meta.experiment === "gist1m" ? `image descriptor #${n}` : `${file.query_text?.[String(n)] ?? "Query text unavailable"} · #${n}`;
  return <Card data-testid="query-card" data-query={selected ?? ""} className="pb-4">
    <CardHeader title={selected == null ? "Query replay" : `Query replay · #${selected}`} />
    <div className="px-6 py-3"><MemberPicker members={members} value={selected} label={label} onChange={select} /></div>
    {textReason && doc.meta.experiment !== "gist1m" && <p className="px-6 pb-2 text-sm text-muted">{screenText(textReason)}</p>}
    {refMethod === "fixed" && <p className="px-6 pb-2 text-sm text-muted">Using fixed ef at its calibrated setting.
      {" "}{screenText(block.matched.reason ?? "The recall match is unavailable.")}</p>}
    {selected == null ? <>
      <EmbeddingNote note={embeddingNote} className="px-6 pb-2" />
      <p role="status" className="px-6 text-sm text-muted">{group.status === "available"
      ? "Select a member to see its path and stopping decisions."
      : `${group.status === "empty" ? "Empty group" : "Unavailable"}. ${screenText(group.reason ?? "No members are available.")}`}</p></>
      : <MemberPath key={selected} doc={doc} target={target} selected={selected} mode={mode}
          methods={methods} reference={refMethod} note={note} embeddingNote={embeddingNote} toggle={method => setMethods(current => {
            const next = new Set(current);
            if (next.has(method)) next.delete(method); else next.add(method);
            return next;
          })} />}
    {selected != null && selected === fallback && <p className="mx-6 mt-3 text-sm text-muted" data-testid="default-member">
      This group has no representative query at this target{group.representative_reason ? ` (${screenText(group.representative_reason)})` : ""}, so it opens on its first member by test index.</p>}
    {selected != null && selected === representative && pick?.rule && <details className="mx-6 mt-3 text-sm text-muted">
      <summary className="cursor-pointer">How the representative was chosen</summary><p>{ruleText(pick.rule, note)}</p>
    </details>}
  </Card>;
}

function MemberPath({doc, target, selected, mode, methods, reference, toggle, note, embeddingNote}: {
  doc: Doc; target: string; selected: number; mode: Mode; methods: Set<Method>; reference: "fixed" | "fixed_matched";
  toggle: (m: Method) => void; note?: string; embeddingNote?: string;
}) {
  const [result, setResult] = useState<Replay | string>();
  useEffect(() => {
    const abort = new AbortController();
    readReplay(doc, selected, target, abort.signal).then(query => {
      if (!abort.signal.aborted) setResult(query);
    }).catch(error => {if (!abort.signal.aborted) setResult(String(error.message ?? error));});
    return () => abort.abort();
  }, [doc, target, selected]);
  if (!result || typeof result === "string") return <>
    <EmbeddingNote note={embeddingNote} className="px-6 pb-2" />
    <p role="status" className="px-6 text-sm text-muted">
      {result ? `Replay unavailable. ${screenText(result)}` : "Loading replay…"}</p>
  </>;
  const replayNote = <EmbeddingNote note={embeddingNoteOf(result.meta) ?? embeddingNote} className="px-6 pb-2" />;
  const showTime = mode === "time";
  const probe = result.probe;
  const wholeQuery = probe?.path === null;
  const time = showTime && !wholeQuery;
  if (time && (!probe?.path?.stage_us.length || !probe.targets?.[target])) {
    return <>
      {replayNote}
      <p role="status" className="px-6 text-sm text-muted">Time unavailable. This replay has no saved checkpoint or method timings for this target.</p></>;
  }
  const view = buildReplay(doc, target, [{name: "query", label: "", key: "", dash: "", query: result}], methods, time, true, reference, true);
  const cost = time ? us : int;
  return <>
    {showTime && wholeQuery && <WholeQueryTiming reason={probe.path_reason}
      note={result.meta?.label ?? doc.meta.storage?.time_label ?? doc.meta.probe?.note} />}
    <div className="space-y-1 px-6 pb-2 text-sm">
      {time && <p className="text-muted">{embeddingNoteOf(result.meta) ? result.meta?.label : "Saved timing for this query · this laptop, warm cache."}</p>}
      <BandNote fixed={view.fixed} bb={view.bb} reference={reference} note={note} extra={view.band?.loss}
        time={wholeQuery ? undefined : {fixed: probe?.targets[target]?.[reference]?.total_us, bb: probe?.targets[target]?.budget_beam?.total_us}} />
    </div>
    {replayNote}
    <div className="mx-4 rounded-lg bg-chrome pt-1">
      <PathChart series={view.series} markers={view.markers} checkpoints={view.checkpoints} band={view.band} domain={view.domain}
        k={doc.meta.k} height={258} axis={time ? "time" : "dist"} xLabel={time ? "cumulative time, µs (log scale)" : "distances computed (log scale)"} xFormat={cost} />
      <DecisionStrip points={view.strip} codes={result.decisions[target]} price={doc.targets[target].price}
        out={!result.rules[target].budget_beam} />
    </div>
    <MethodStops methods={methods} reference={reference} time={showTime} wholeQuery={wholeQuery} note={note} toggle={toggle} entry={m => {
      const stop = result.rules[target][m];
      const x = showTime ? probe?.targets[target]?.[m]?.total_us : stop?.dist;
      const eligibility = stopOf(doc, result, target, m).why;
      return {stop, x, eligibility, reason: !stop ? eligibility || "No saved stop." : x == null ? "No saved timing for this method." : ""};
    }} />
  </>;
}

function PublishedBenchmark({ doc, file, target, mode }: { doc: Doc; file?: GroupsDoc | null; target: string; mode: Mode }) {
  const record = doc.targets[target];
  const population = benchmarkPopulation(record);
  return <Card data-testid="recorded-card" id="published-benchmark" className="scroll-mt-24 rounded-2xl pb-5">
    <CardHeader className="[&_h2]:text-lg [&_h2]:tracking-tight [&>div]:max-w-none" title="Published whole-benchmark comparison"
      description={`Speedup vs. ${mode === "time" ? "fastest plain search" : "fixed ef"} at exactly ${targetLabel(target)} mean recall${population != null ? ` across ${int(population)} test queries` : ""} · quiet-machine records`} />
    {doc.meta.embedding?.reference_note && <p className="px-6 pt-2 text-sm text-muted" data-testid="embedding-reference-note">{doc.meta.embedding.reference_note}</p>}
    <EmbeddingNote note={record.recorded.embedding_note ?? embeddingNoteOf(doc.meta)} className="px-6 pt-2" />
    {doc.meta.experiment === SSD_EXPERIMENT && mode === "time" && <SsdPairs file={file} target={target} record={record} />}
    <div className="overflow-x-auto pt-4" data-box="table-scroll"><SpeedupChart doc={doc} target={target} mode={mode} /></div>
  </Card>;
}

function SsdPairs({file, target, record}: {file?: GroupsDoc | null; target: string; record: Target}) {
  const best = record.recorded.vs_rule;
  const chosen = file?.targets[target]?.groups.all.at_target?.one_shot_chosen;
  const pair = chosen?.pair_vs_budget_beam;
  const timed = pair?.time;
  const cap = record.recorded.rows.find(r => r.method === "one_shot_chosen");
  const bestLabel = best?.status === "recorded" ? STYLE[best.rival]?.label ?? best.rival : undefined;
  return <div className="mx-6 mt-4 border-t border-line pt-3" data-testid="ssd-pairs">
    <h3 className="font-semibold">Budget Beam vs other rules</h3>
    <p className="text-sm text-muted">Paired time ratios from each comparison’s own quiet-machine run.</p>
    <dl className="mt-2 grid gap-3 text-sm sm:grid-cols-2">
      <div data-testid="ssd-best-rule">
        <dt className="font-medium">Best other rule{bestLabel && ` · ${bestLabel}`}</dt>
        <dd>{best?.status === "recorded" ? <>{times(best.ratio[0])} <span className="text-muted">[{interval(best.ratio)}] · {best.verdict}</span></>
          : <span className="text-muted">{best ? `${best.status} · ${screenText(best.reason)}`
            : "Unavailable. No paired best-other-rule record for this target."}</span>}</dd>
      </div>
      <div data-testid="ssd-tuned-cap">
        <dt className="font-medium">Tuned one-shot{cap?.chosen_cap != null && ` · ${capText(cap.chosen_cap)}`}</dt>
        <dd>{timed?.ratio != null ? <>{times(timed.ratio, 3)} <span className="text-muted">[{interval([timed.ratio, timed.low, timed.high])}] · {timed.verdict}</span></>
          : <span className="text-muted">{screenText(chosen?.pair_vs_budget_beam_reason ?? chosen?.reason
            ?? (cap && cap.status !== "recorded" ? cap.status : "Unavailable. No paired tuned-cap record for this target."))}</span>}</dd>
      </div>
    </dl>
  </div>;
}

function groupPick(doc: Doc, record: Target, group: PickName) {
  if (group !== "easy" && (!hasMatch(record) || !("picks" in doc.meta))) return null;
  return groupCount(doc, record, group) === 0 ? null : record.picks[group];
}

function SavedExamples({ doc, target, group, mode }: { doc: Doc; target: string; group: QueryGroup; mode: Mode }) {
  const record = doc.targets[target];
  const byIndex = useMemo(() => new Map(doc.queries?.map(q => [q.test_index, q])), [doc]);
  const picks = PICKS.flatMap(name => {
    const pick = groupPick(doc, record, name);
    if (!pick) return [];
    const query = byIndex.get(pick.test_index);
    return query ? [{ name, rule: pick.rule, query }] : [];
  });
  const [choice, setChoice] = useState<number | "overlay" | undefined>(
    group === "all" ? picks[0]?.query.test_index ?? doc.queries?.[0]?.test_index : groupPick(doc, record, group)?.test_index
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
  const wholeQuery = shown.some(s => s.query.probe?.path === null);
  const stored = !!doc.meta.probe && shown.length > 0 && shown.every(s => s.query.probe?.targets[target]);
  const showTime = mode === "time" && stored;
  const time = showTime && !wholeQuery && shown.every(s => s.query.probe?.path?.stage_us.length);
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
    <StorageNote note={embeddingNoteOf(doc.meta) || record.recorded.embedding_note ? undefined : doc.meta.note} className="mx-6 mb-2" />
    <EmbeddingNote note={embeddingNoteOf(doc.meta) ?? record.recorded.embedding_note} className="mx-6 mb-2" />
    <div id="saved-replay" hidden={!open}>
      {open && group === "all" && !!doc.queries?.length && <div className="flex flex-wrap items-center gap-3 px-6 pb-2">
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
        {showTime && wholeQuery && <WholeQueryTiming reason={shown.find(s => s.query.probe?.path === null)?.query.probe?.path_reason}
          note={doc.meta.storage?.time_label ?? doc.meta.probe?.note} table />}
        <div className="flex min-h-7 flex-wrap items-center gap-x-5 gap-y-1 px-6 pt-3 text-sm">
          {mode === "time" && !time && !wholeQuery && <span className="font-medium" data-testid="no-times">Stored replay times are unavailable. Showing counted distances.</span>}
          {isSingle ? <BandNote fixed={view.fixed} bb={view.bb} extra={view.band?.loss} note={record.fixed_matched?.note}
              time={wholeQuery ? undefined : {fixed: shown[0].query.probe?.targets[target]?.fixed_matched?.total_us, bb: shown[0].query.probe?.targets[target]?.budget_beam?.total_us}} />
            : shown.map((s) => <LineKey key={s.name} label={s.label} dash={s.dash} testId={`label-${s.name}`} />)}
        </div>
        <div className="mx-4 mt-1 rounded-lg bg-chrome pt-1">
          <PathChart series={view.series} markers={view.markers} checkpoints={view.checkpoints} band={view.band}
            domain={view.domain} k={doc.meta.k} height={isSingle ? 268 : 360} axis={time ? "time" : "dist"}
            xLabel={time ? "cumulative time, µs (log scale) · this laptop, warm cache" : "distances computed (log scale)"}
            xFormat={time ? (v) => us(v) : (v) => int(v)} />
          {isSingle && <DecisionStrip price={doc.targets[target].price}
            out={!doc.targets[target].knobs.budget_beam || !(doc.targets[target].knobs.budget_beam.in_range && doc.targets[target].knobs.budget_beam.reached)}
            codes={shown[0].query.decisions[target]}
            points={view.strip} />}
        </div>
        {rule && <details className="mt-3 px-6 text-sm text-muted">
          <summary className="w-fit cursor-pointer">How this example was chosen</summary>
          <p className="mt-1">{ruleText(rule, record.fixed_matched?.note)}</p>
        </details>}
        <div className="mt-4 border-t border-line pt-3">
          <p className="px-6 pb-1 text-sm text-muted" data-testid="table-label">{showTime
            ? `Time: instrumented pass, median and p10 / p90 of ${doc.meta.probe?.runs ?? ""} runs, ${measured}. Distances, recall and Δ: counted.`
            : "Counted distances from the saved replay."} Δ is against fixed ef (matched). {record.fixed_matched?.note ?? MATCH_NOTE}</p>
          <MethodTable groups={view.groups} target={doc.targets[target]} mode={showTime ? "time" : "dist"} methods={methods} onToggle={toggle} times={stored} />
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
    ? q.probe!.path!.stage_us.map((x, i) => ({ x, recall: q.checkpoints.hits[i] / k }))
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
    ? (time ? q0.probe!.path!.stage_us : q0.checkpoints.dist).map((x, i) => ({ x, recall: q0.checkpoints.hits[i] / k })) : undefined;
  const strip = q0.checkpoints.dist.map((x, i) => ({ x, best: q0.checkpoints.best[i] }));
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
