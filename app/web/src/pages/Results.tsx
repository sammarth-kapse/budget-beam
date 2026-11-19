// Results: the fixed screen. Left, one held-out query replayed from the export (counted,
// the same in every run); right, recorded speedups at exactly the target, copied from
// committed records of quiet runs. Nothing on this page is measured live.
import { useCallback, useMemo, useState } from "react";
import type { Doc, Method, Query } from "@/lib/types";
import { METHODS, PICKS, type PickName } from "@/lib/types";
import { defaultShown, int, pathOf, stopOf, targetLabel, TARGET_KEYS } from "@/lib/data";
import { useKeys, useStore } from "@/lib/store";
import { PageBody, TopBar } from "@/components/AppShell";
import { Card, CardHeader } from "@/components/ui/card";
import { GraphSelect, ModeToggle, TargetButtons, useSharedKeys } from "@/features/controls";
import { InfoPopover } from "@/features/Info";
import { MethodTable, type Group } from "@/features/MethodTable";
import { PickBar, PICK_BUTTONS, type Selection } from "@/features/PickBar";
import { PathChart, type Band, type Marker, type Series } from "@/charts/PathChart";
import { DecisionStrip } from "@/charts/DecisionStrip";
import { SpeedupChart } from "@/charts/SpeedupChart";
import { BandNote, Loading } from "@/features/bits";

const LABEL: Record<PickName | "random", string> = { typical: "Typical", hard: "Hard", loss: "Loss", easy: "Easy", random: "Random" };
const DASH: Record<PickName, string> = { typical: "", hard: "9 5", loss: "2 4", easy: "10 4 2 4" };

interface Single { sel: PickName | "random"; testIndex: number; at: string; rule: string; pool?: number }

/** One x domain for the shown queries over every target and method, so a target change
 * moves only the markers. */
export function xDomainOf(doc: Doc, queries: Query[]): [number, number] {
  let lo = Infinity, hi = 0, end = 0;
  for (const q of queries) {
    const path = pathOf(q.path, doc.meta.k);
    lo = Math.min(lo, path[0].dist);
    end = Math.max(end, path[path.length - 1].dist);
    for (const key of TARGET_KEYS) for (const m of METHODS) {
      const s = stopOf(doc, q, key, m).stop;
      if (s) hi = Math.max(hi, s.dist);
    }
  }
  return [lo * 0.9, Math.min(end, Math.max(hi * 1.15, lo * 3))];
}

export function ResultsPage() {
  const { doc, docError, target, mode, exp } = useStore();
  const [sel, setSel] = useState<Selection>("typical");
  const [single, setSingle] = useState<Single | null>(null);
  const [randomAt, setRandomAt] = useState(-1);
  const [flipped, setFlipped] = useState<Set<Method>>(new Set());
  const [notice, setNotice] = useState("");
  const [info, setInfo] = useState(false);
  const shared = useSharedKeys();

  const pickSingle = useCallback((d: Doc, which: PickName | "random", at: string): Single | string => {
    if (which === "random") {
      const list = d.meta.random.test_indices;
      const i = (randomAt + 1 + list.length) % list.length;
      setRandomAt(i);
      return { sel: "random", testIndex: list[i], at, rule: `draw ${i + 1} of ${list.length}: ${d.meta.random.rule}, seed ${d.meta.random.seed}` };
    }
    const p = d.targets[at].picks[which];
    if (!p) return `No query qualifies for “${LABEL[which]}” at ${targetLabel(at)}.`;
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
  const [seen, setSeen] = useState<string>("");
  if (doc && seen !== doc.meta.experiment) {
    setSeen(doc.meta.experiment);
    setRandomAt(-1);
    const p = doc.targets[target].picks.typical;
    if (p) { setSingle({ sel: "typical", testIndex: p.test_index, at: target, rule: p.rule, pool: p.pool }); setSel((s) => (s === "all" ? "all" : "typical")); }
    else { setSingle(null); setSel("all"); }
  }

  useKeys(useCallback((key: string) => {
    if (key === "escape") { setInfo(false); return; }
    if (key === "i") { setInfo((v) => !v); return; }
    if (shared(key)) { setNotice(""); return; }
    const b = PICK_BUTTONS.find((x) => x.key.toLowerCase() === key);
    if (b) choose(b.sel);
  }, [shared, choose]));

  const byIndex = useMemo(() => new Map<number, Query>((doc?.queries ?? []).map((q) => [q.test_index, q])), [doc]);
  const shown = useMemo(() => {
    if (!doc) return [] as { name: string; label: string; key: string; query: Query; dash: string }[];
    if (sel !== "all") {
      const q = single && byIndex.get(single.testIndex);
      return q ? [{ name: single!.sel, label: LABEL[single!.sel], key: single!.sel[0].toUpperCase(), query: q, dash: "" }] : [];
    }
    return PICKS.flatMap((p) => {
      const pk = doc.targets[target].picks[p];
      const q = pk && byIndex.get(pk.test_index);
      return q ? [{ name: p, label: LABEL[p], key: p[0].toUpperCase(), query: q, dash: DASH[p] }] : [];
    });
  }, [doc, sel, single, target, byIndex]);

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

  const isSingle = sel !== "all" && shown.length === 1;
  const view = useMemo(() => {
    if (!doc || !shown.length) return null;
    const k = doc.meta.k;
    const domain = xDomainOf(doc, shown.map((s) => s.query));
    const series: Series[] = shown.map((s) => ({ name: s.name, dash: s.dash, points: pathOf(s.query.path, k).map((p) => ({ x: p.dist, recall: p.recall })) }));
    const markers: Marker[] = shown.flatMap((s) => [...methods].flatMap((m) => {
      const st = stopOf(doc, s.query, target, m).stop;
      return st ? [{ method: m, series: s.name, x: st.dist, recall: st.recall, key: s.key }] : [];
    }));
    const q0 = shown[0].query;
    const fixed = stopOf(doc, q0, target, "fixed_matched").stop;
    const bb = stopOf(doc, q0, target, "budget_beam").stop;
    const band: Band | null = isSingle && fixed && bb ? { x1: Math.min(fixed.dist, bb.dist), x2: Math.max(fixed.dist, bb.dist), loss: bb.dist > fixed.dist || bb.recall < fixed.recall } : null;
    const checkpoints = isSingle ? q0.checkpoints.dist.map((d, i) => ({ x: d, recall: q0.checkpoints.hits[i] / k })) : undefined;
    const groups: Group[] = shown.map((s) => ({
      name: s.name, label: s.label,
      stops: Object.fromEntries(METHODS.map((m) => [m, stopOf(doc, s.query, target, m)])) as Group["stops"],
    }));
    return { domain, series, markers, band, checkpoints, groups, fixed, bb };
  }, [doc, shown, methods, target, isSingle]);

  return (
    <div data-testid="page-results" data-exp={doc?.meta.experiment ?? ""} data-target={target} data-sel={sel}
      data-query={isSingle ? shown[0].query.test_index : ""} data-mode={mode}>
      <TopBar title="Results">
        <GraphSelect />
        <TargetButtons />
        <ModeToggle />
        {doc && <InfoPopover doc={doc} target={target} open={info} onOpenChange={setInfo} />}
      </TopBar>
      <PageBody>
        {!doc ? <Loading text={docError || `Loading the export of ${exp}…`} error={!!docError} /> : (
          <div className="grid grid-cols-1 gap-6 wide:grid-cols-2">
            <Card data-testid="query-card">
              <CardHeader title="One held-out query, replayed"
                description="Counted and fixed: every method at its half-A knob, stops from the C++ policies stored in the export. The same in every run."
                actions={<PickBar value={sel} onChoose={choose} />} />
              <p className="max-w-[110ch] px-6 pt-3 text-muted" data-testid="query-line">
                {isSingle && single ? <>
                  <span className="font-medium text-ink">{LABEL[single.sel]}</span> · held-out query <span className="font-mono text-ink">#{single.testIndex}</span> · picked at {targetLabel(single.at)}: {single.rule}
                  {single.pool !== undefined ? ` (pool ${int(single.pool)})` : ""}
                </> : <>
                  <span className="font-medium text-ink">All</span> · the {shown.length} picks at {targetLabel(target)}, one line style each; the letter over each Budget Beam stop names its pick.
                </>}
                {notice && <span className="ml-2 font-medium text-ink" data-testid="notice">{notice}</span>}
              </p>
              {view && <>
                <div className="flex min-h-7 flex-wrap items-center gap-x-5 gap-y-1 px-6 pt-3 text-sm">
                  {isSingle ? <BandNote fixed={view.fixed} bb={view.bb} unit="distances" />
                    : shown.map((s) => <LineKey key={s.name} label={s.label} dash={s.dash} testId={`label-${s.name}`} />)}
                </div>
                <div className="px-4 pt-1">
                  <PathChart series={view.series} markers={view.markers} checkpoints={view.checkpoints} band={view.band}
                    domain={view.domain} xLabel="distances computed (log scale)" xFormat={(v) => int(v)} k={doc.meta.k}
                    height={isSingle ? 340 : 420} axis="dist" />
                  {isSingle && <DecisionStrip domain={view.domain} price={doc.targets[target].price}
                    out={!doc.targets[target].knobs.budget_beam || !(doc.targets[target].knobs.budget_beam.in_range && doc.targets[target].knobs.budget_beam.reached)}
                    codes={shown[0].query.decisions[target]}
                    points={shown[0].query.checkpoints.dist.map((d, i) => ({ x: d, best: shown[0].query.checkpoints.best[i] }))} />}
                </div>
                <div className="mt-4 border-t border-line pt-3">
                  <p className="px-6 pb-1 text-sm text-muted" data-testid="table-label">Counted, the same in every run. Δ against fixed ef matched to Budget Beam's recall on all half-B queries.</p>
                  <MethodTable groups={view.groups} target={doc.targets[target]} mode="dist" methods={methods} onToggle={toggle} live={false} />
                </div>
              </>}
            </Card>
            <Card data-testid="recorded-card" className="pb-5">
              <CardHeader title={`Speedup at exactly ${targetLabel(target)} recall`}
                description={`Over the fastest plain search, all ${doc.meta.n.toLocaleString("en-US")} held-out queries. Copied from committed records of quiet runs.`} />
              <div className="overflow-x-auto pt-4" data-box="table-scroll">
                <SpeedupChart doc={doc} target={target} mode={mode} />
              </div>
            </Card>
          </div>
        )}
        <p className="text-sm text-muted" data-testid="footer">Everything on this page is fixed: counted replays from the export and values copied from committed records. Nothing here is measured live.</p>
      </PageBody>
    </div>
  );
}

function LineKey({ label, dash, testId }: { label: string; dash: string; testId: string }) {
  return (
    <span className="inline-flex items-center gap-2" data-testid={testId}>
      <svg width="28" height="8" aria-hidden="true"><line x1="0" x2="28" y1="4" y2="4" stroke="currentColor" strokeWidth="2" strokeDasharray={dash || undefined} /></svg>
      {label}
    </span>
  );
}
