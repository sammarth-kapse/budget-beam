// Results: one method comparison at exactly the target for the selected query group (All:
// the published whole-benchmark records; any other group: its records from the groups
// file), then how Budget Beam's saving changes with the recall target, then every method
// across the recall targets. Every number is copied from a record or an export.
import { useCallback, useEffect, useMemo, useState } from "react";
import type { Doc, EmbeddingNotes, GroupsDoc, Target } from "@/lib/types";
import { COLORS, SSD_EXPERIMENT, STYLE, TARGET_KEYS, benchmarkPopulation, capText, int, interval, labelOf, targetLabel, times, type Mode } from "@/lib/data";
import { exportCurve, savingSentence, type CurveSeries } from "@/lib/curves";
import { useExperimentData, useKeys, useStore } from "@/lib/store";
import { PageBody, TopBar } from "@/components/AppShell";
import { Card, CardHeader } from "@/components/ui/card";
import { EMBEDDINGS, EmbeddingSelect, GraphSelect, ModeToggle, TargetButtons, useSharedKeys, type Embedding } from "@/features/controls";
import { InfoPopover } from "@/features/Info";
import { groupId, RESULTS_GROUPS, QueryGroups, type ResultsGroup } from "@/features/QueryGroups";
import { SpeedupChart } from "@/charts/SpeedupChart";
import { GroupComparison } from "@/charts/GroupCharts";
import { TargetCurve } from "@/charts/TargetCurve";
import { MethodCurves } from "@/charts/MethodCurves";
import { Loading, StorageNote } from "@/features/bits";
import { screenText } from "@/lib/wording";

const BGE_BASE_GRAPHS = ["msmarco1m", "msmarco1m_nsg", "msmarco1m_vamana"];

function embeddingNoteOf(meta?: EmbeddingNotes) {
  return meta?.embedding?.note ?? meta?.embedding_note;
}

function EmbeddingNote({note, className}: {note?: string; className: string}) {
  return note ? <p className={`text-sm text-muted ${className}`} data-testid="embedding-note">{note}</p> : null;
}

export function ResultsPage() {
  const {target, mode, exp, exports, resultsOnly} = useStore();
  const [embedding, setEmbedding] = useState<Embedding>("small");
  const eligible = BGE_BASE_GRAPHS.includes(exp);
  const base = eligible && embedding === "base";
  const catalogEntry = base ? Object.entries(resultsOnly).find(([, entry]) => entry.sibling === exp) : undefined;
  // The experiment drawn: the graph's own export, or its bge-base sibling. Every label on the
  // page is derived from this id and the doc it loads (doc.meta.experiment is checked).
  const dataId = base ? catalogEntry?.[0] : exp;
  const {doc, docError, groups, groupsError, groupsMissingReason} = useExperimentData(dataId);
  const error = docError || (exports && !dataId ? "Unavailable. The catalog lists no bge-base export for this graph." : "");
  const [group, setGroup] = useState<ResultsGroup>("all");
  const [infoFor, setInfoFor] = useState<string>();
  const info = !!dataId && infoFor === dataId;
  useEffect(() => setInfoFor(undefined), [dataId]);
  const shared = useSharedKeys();
  const record = doc?.targets[target];
  const ssd = exp === SSD_EXPERIMENT;
  const embeddingShort = EMBEDDINGS.find(e => e.value === (base ? "base" : "small"))!.short;
  const shown = `${labelOf(exp)}${eligible ? ` · ${embeddingShort}` : ""}`;

  useKeys(useCallback((key: string) => {
    if (key === "escape") setInfoFor(undefined);
    else if (key === "i") setInfoFor(info ? undefined : dataId);
    else if (!shared(key)) {
      const next = RESULTS_GROUPS.find(item => item.key === key && (groups || item.id !== "later_stop"));
      if (next) setGroup(next.id);
    }
  }, [groups, shared, info, dataId]));

  return <div data-testid="page-results" data-exp={doc?.meta.experiment ?? ""} data-data-id={dataId ?? ""} data-shown={shown}
    data-target={target} data-group={group} data-mode={mode}>
    <TopBar title="Results">
      <GraphSelect />
      <EmbeddingSelect enabled={eligible} value={embedding} onChange={setEmbedding} />
      <TargetButtons /><ModeToggle />
      <div className="size-9">{doc && record && <InfoPopover groups={groups} doc={doc} target={target} open={info} onOpenChange={open => setInfoFor(open ? dataId : undefined)} />}</div>
    </TopBar>
    <PageBody key={dataId ?? "unavailable"} className="results-body gap-4 pt-4">
      {ssd && <StorageNote note={doc?.meta.note ?? groups?.meta.note} className="px-6" />}
      {!doc ? <Loading text={error || (exports ? `Loading the export of ${dataId}…` : "Loading export catalog…")} error={!!error}>
        <EmbeddingNote note={catalogEntry?.[1].note} className="px-6" />
      </Loading> : !record ? <Loading text="Unavailable. This export has no record for the selected target." error>
        <EmbeddingNote note={embeddingNoteOf(doc.meta)} className="px-6" />
      </Loading> : <>
        {groups === undefined
          ? <Loading error={!!groupsError} text={groupsError ? `Group measurements unavailable. ${screenText(groupsError)}` : "Loading group measurements…"} />
          : <QueryGroups file={groups} doc={doc} target={target} group={group} onChange={setGroup} />}
        <MethodComparison doc={doc} groups={groups} groupsMissingReason={groupsMissingReason} target={target} mode={mode} group={group} shown={shown} base={base} />
        {doc.disk_check && <Card data-testid="disk-check" className="pb-5">
          <CardHeader title="Measured vs modelled" />
          <p className="mx-6 mt-2 max-w-[85ch] text-sm text-muted">{doc.disk_check.what}</p>
          <p className="mx-6 mt-2 max-w-[85ch] text-sm">{doc.disk_check.summary.text}</p>
        </Card>}
        <div className="border-t border-line" role="separator" />
        <SavingCurve doc={doc} target={target} shown={shown} mode={mode} />
        <div className="border-t border-line" role="separator" />
        <Card data-testid="methods-across-targets" data-exp={doc.meta.experiment} className="pb-5">
          <CardHeader title="Methods across recall targets" className="[&>div]:max-w-none"
            description={`${shown} · each method's ${mode === "time" ? "time speedup over the fastest plain search" : "distance saving against fixed ef"} at each target, all test queries · quiet-machine records`} />
          <div className="px-6 pt-3"><MethodCurves key={dataId} doc={doc} mode={mode} target={target} /></div>
        </Card>
      </>}
    </PageBody>
  </div>;
}

/** The one method comparison: All reads the published records, any other group its own. */
function MethodComparison({doc, groups, groupsMissingReason, target, mode, group, shown, base}: {
  doc: Doc; groups?: GroupsDoc | null; groupsMissingReason?: string; target: string; mode: Mode; group: ResultsGroup; shown: string; base: boolean;
}) {
  const record = doc.targets[target];
  const all = group === "all";
  const block = groups?.targets[target];
  const stats = block?.groups[groupId[group]];
  const population = benchmarkPopulation(record);
  const embeddingNote = record.recorded.embedding_note ?? embeddingNoteOf(doc.meta);
  const title = all ? "Published whole-benchmark comparison"
    : `${stats?.label ?? RESULTS_GROUPS.find(g => g.id === group)!.label}${stats?.count == null ? "" : ` · ${int(stats.count)} test queries`}`;
  const description = all
    ? `at exactly ${targetLabel(target)} mean recall · all ${population != null ? `${int(population)} ` : ""}test queries · quiet-machine records`
    : `at exactly ${targetLabel(target)} mean recall on all test queries · this group's queries · quiet-machine records`;
  return <Card data-testid="recorded-card" id="published-benchmark" data-group={group} data-shown={shown} className="scroll-mt-24 rounded-2xl pb-5">
    <CardHeader className="[&_h2]:text-lg [&_h2]:tracking-tight [&>div]:max-w-none" title={title} description={description} />
    <p className="px-6 pt-1 text-sm text-muted" data-testid="comparison-graph">{shown}</p>
    {doc.meta.embedding?.reference_note && <p className="px-6 pt-2 text-sm text-muted" data-testid="embedding-reference-note">{doc.meta.embedding.reference_note}</p>}
    <EmbeddingNote note={embeddingNote} className="px-6 pt-2" />
    {all ? <>
      {doc.meta.experiment === SSD_EXPERIMENT && mode === "time" && <SsdPairs file={groups} target={target} record={record} />}
      <div className="overflow-x-auto pt-4" data-box="table-scroll"><SpeedupChart doc={doc} target={target} mode={mode} /></div>
    </> : !groups ? <p role="status" className="px-6 pt-4 text-sm text-muted">
      {groups === null ? `Group measurements unavailable. ${screenText(groupsMissingReason ?? "No groups file for this experiment.")}` : "Loading group measurements…"}
    </p> : !block || !stats ? <p className="px-6 pt-4">Unavailable. The groups file has no record for this selection.</p> : <>
      <p className="px-6 pt-2 text-sm text-muted" data-testid="group-note">
        Ratios are against each record's own plain-search baseline. For groups selected by outcome, the ratios describe those particular queries, so the mean recalls differ.
      </p>
      {base && groups.meta.note && <p className="px-6 pt-2 text-sm text-muted">{screenText(groups.meta.note)}</p>}
      {stats.status !== "available" && <p role="status" className="px-6 pt-2 text-sm text-muted">
        {stats.status === "empty" ? "Empty group" : "Unavailable"}. {screenText(stats.reason ?? "No members are available.")}</p>}
      <div className="pt-4"><GroupComparison block={block} id={groupId[group]} target={target} mode={mode} record={record} /></div>
      <p className="mx-6 mt-4 border-t border-line pt-3 text-sm text-muted" data-testid="whole-benchmark-only">
        The authors' code{doc.meta.experiment === SSD_EXPERIMENT ? ", the SSD pairs" : ""} and the additional benchmark records are whole-benchmark records: select All queries to see them.
      </p>
    </>}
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

/** Budget Beam's recorded saving at every target for the graph and embedding drawn, in the
 * measure the Time / Distances switch selects. It does not follow the target buttons; a thin
 * line marks the selected target. */
function SavingCurve({doc, target, shown, mode}: {doc: Doc; target: string; shown: string; mode: Mode}) {
  const time = mode === "time";
  const series: CurveSeries[] = useMemo(() => [time
    ? {id: "time", label: "time speedup over the fastest plain search, quiet machine", short: "time", color: COLORS.bb, points: exportCurve(doc, "time")}
    : {id: "dist", label: "distance saving: fixed ef's counted distances over Budget Beam's", short: "distances", color: COLORS.bb, points: exportCurve(doc, "dist")},
  ], [doc, time]);
  const sentence = savingSentence(series[0].points, time ? "time" : "distances");
  const targets = useMemo(() => TARGET_KEYS.map(Number), []);
  return <Card data-testid="saving-curve" data-exp={doc.meta.experiment} data-mode={mode} className="pb-5">
    <CardHeader title={`How the saving in ${time ? "time" : "distances"} changes with the recall target`} className="[&>div]:max-w-none"
      description={`${shown} · Budget Beam's recorded ${time ? "time speedup" : "distance saving"} at each target, all test queries · quiet-machine records`} />
    <div className="px-6 pt-3">
      <TargetCurve series={series} targets={targets} selected={Number(target)} testId="saving-chart"
        yLabel={time ? "Time speedup vs fastest plain search (×)" : "Distance saving vs fixed ef (×)"}
        shape={() => STYLE.budget_beam.shape}
        caption={sentence && <p className="mt-3 max-w-[85ch] text-sm text-muted" data-testid="saving-sentences">{sentence}</p>} />
    </div>
  </Card>;
}
