import type { Aggregate, Doc, Query, Stop } from "./types";
import { COLORS, int, matchedShown, outOfRange, priceText } from "./data";

function Swatch({ kind }: { kind: "fixed" | "bb" | "oneShot" | "oracle" }) {
  return (
    <svg width={22} height={22} viewBox="-11 -11 22 22" aria-hidden="true">
      {kind === "fixed" && <circle r={8} fill={COLORS.fixed} />}
      {kind === "bb" && <rect x={-6.5} y={-6.5} width={13} height={13} fill={COLORS.bb} transform="rotate(45)" />}
      {kind === "oneShot" && <path d="M0,-9 L8,6 L-8,6 Z" fill={COLORS.oneShot} />}
      {kind === "oracle" && <line y1={-10} y2={10} stroke={COLORS.ink} strokeWidth={1.5} strokeDasharray="4 3" />}
    </svg>
  );
}

interface CardProps {
  id: string;
  kind: "fixed" | "bb" | "oneShot" | "oracle";
  title: string;
  note: React.ReactNode;
  stop: Stop | null;
  outText?: string;
  outNote?: string;
  calls: boolean;
  dim?: boolean;
  mean?: string;
}

function Card({ id, kind, title, note, stop, outText, outNote, calls, dim, mean }: CardProps) {
  return (
    <div className={`card${dim ? " dim" : ""}`} data-testid={`card-${id}`} data-out={stop ? "0" : "1"}>
      <div className="card-head"><Swatch kind={kind} /><span className="card-title">{title}</span></div>
      <div className="card-note">{note}</div>
      {stop ? (
        <>
          <div className="card-numbers">
            <div><div className="big">{int(stop.dist)}</div><div className="label">distances</div></div>
            <div><div className="big">{stop.recall.toFixed(1)}</div><div className="label">recall@10</div></div>
          </div>
          <div className="card-foot">
            stops at L = {stop.stop}
            {calls ? ` · ${stop.calls ?? 0} model call${stop.calls === 1 ? "" : "s"}` : " · no model"}
          </div>
        </>
      ) : (
        <div className="card-out">
          <div className="out">{outText}</div>
          {outNote && <div className="card-foot">{outNote}</div>}
        </div>
      )}
      {mean && <div className="card-mean">{mean}</div>}
    </div>
  );
}

function meanText(n: number, a?: Aggregate): string | undefined {
  if (!a) return undefined;
  return `all ${n} queries: mean ${int(a.dist_mean)} distances, recall ${a.recall_mean.toFixed(4)}`;
}

export function Cards({ doc, query, target, showOneShot }: {
  doc: Doc; query: Query; target: string; showOneShot: boolean;
}) {
  const t = doc.targets[target];
  const rules = query.rules[target];
  const fm = t.fixed_matched;
  const bbRange = outOfRange(t, "budget_beam");
  const osRange = outOfRange(t, "one_shot");
  const fixedRange = outOfRange(t, "fixed");
  const fixedOut = !fm.budget_beam_in_range
    ? { text: `out of range (max ${fixedRange.max.toFixed(4)})`, note: "Budget Beam is out of range: nothing to match" }
    : { text: `out of range (max ${fm.max_recall_mean.toFixed(4)})`, note: "no list size reaches Budget Beam's recall here" };
  return (
    <div className="cards">
      <Card id="fixed" kind="fixed" title="Fixed ef, matched"
        note={matchedShown(t)
          ? `L = ${fm.list_size}: recall matched on these ${doc.meta.n} queries (half-A knob L = ${t.knobs.fixed.knob})`
          : `half-A knob L = ${t.knobs.fixed.knob}`}
        stop={matchedShown(t) ? rules.fixed_matched : null} outText={fixedOut.text} outNote={fixedOut.note}
        calls={false} mean={matchedShown(t) ? meanText(doc.meta.n, fm.aggregates) : undefined} />
      <Card id="bb" kind="bb" title="Budget Beam" note={<>one price for every query: <span className="nowrap">λ = {priceText(t.price)}</span>, set on half A</>}
        stop={bbRange.out ? null : rules.budget_beam} outText={`out of range (max ${bbRange.max.toFixed(4)})`}
        outNote="no half-A price reaches this target" calls
        mean={bbRange.out ? undefined : meanText(doc.meta.n, t.aggregates.budget_beam)} />
      <Card id="oracle" kind="oracle" title="Oracle" note="sees the true recall: a bound, not a rule"
        stop={query.oracle[target]} calls={false} mean={meanText(doc.meta.n, t.aggregates.oracle)} />
      <Card id="oneshot" kind="oneShot" title="One-shot (LAET-style)"
        note={showOneShot ? "one prediction after the first stage (half A) · O hides" : "marker off · press O to show"}
        stop={osRange.out ? null : rules.one_shot} outText={`out of range (max ${osRange.max.toFixed(4)})`}
        calls dim={!showOneShot} mean={osRange.out ? undefined : meanText(doc.meta.n, t.aggregates.one_shot)} />
    </div>
  );
}
