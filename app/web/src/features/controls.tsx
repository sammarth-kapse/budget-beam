// The top bars' shared controls: dataset / graph, embedding, recall target, Time | Distances.
import type { RefObject } from "react";
import { useStore } from "@/lib/store";
import { EXPERIMENTS, TARGET_KEYS, labelOf, targetLabel, type Mode } from "@/lib/data";
import { Select, type Option } from "@/components/ui/select";
import { Segmented } from "@/components/ui/toggle-group";
import { Tip } from "@/components/ui/tooltip";

/** The graph choice, in EXPERIMENTS order. `status`: a live-engine dot per entry (Live). */
export function GraphSelect({ available, triggerRef, status }: {
  available?: string[]; triggerRef?: RefObject<HTMLButtonElement>; status?: (id: string) => Option["status"];
} = {}) {
  const { exp, setExp, exports } = useStore();
  const ids = available ?? exports;
  // The trigger names the store's experiment itself, never whatever Radix last rendered.
  return (
    <Select triggerRef={triggerRef} label="Dataset and graph" value={exp} onChange={setExp} testId="graph" className="w-[21rem]"
      valueText={labelOf(exp)}
      options={EXPERIMENTS.map((e) => ({ value: e.id, label: e.label, disabled: ids !== null && !ids.includes(e.id), status: status?.(e.id) }))} />
  );
}

export const EMBEDDINGS = [
  { value: "small", short: "bge-small", label: "bge-small (384-d)" },
  { value: "base", short: "bge-base", label: "bge-base (768-d)" },
] as const;
export type Embedding = (typeof EMBEDDINGS)[number]["value"];
export const EMBEDDING_ONLY = "bge-base was run on MS MARCO HNSW, NSG and Vamana only.";

/** Always in the bar, so nothing shifts when the graph changes; disabled (reading
 * bge-small, what is drawn) on graphs with no bge-base run. */
export function EmbeddingSelect({enabled, value, onChange}: {
  enabled: boolean; value: Embedding; onChange: (value: Embedding) => void;
}) {
  const shown = enabled ? value : "small";
  const short = EMBEDDINGS.find(e => e.value === shown)!.short;
  const select = <Select label="Embedding" testId="embedding" value={shown} onChange={v => onChange(v as Embedding)}
    disabled={!enabled} className="w-[13.5rem]" valueText={<span><span className="text-muted">Embedding · </span>{short}</span>}
    options={EMBEDDINGS.map(e => ({value: e.value, label: e.label}))} />;
  return <div className="embedding-slot" data-enabled={enabled} data-testid="embedding-slot">
    {enabled ? select : <Tip content={EMBEDDING_ONLY} side="bottom"><span tabIndex={0} className="inline-flex rounded-lg"
      aria-label={`Embedding · bge-small. ${EMBEDDING_ONLY}`} data-testid="embedding-disabled">{select}</span></Tip>}
  </div>;
}

export function TargetButtons() {
  const { target, setTarget } = useStore();
  return (
    <Segmented label="Recall target" value={target} onChange={setTarget} mono
      items={TARGET_KEYS.map((k, i) => ({ value: k, label: targetLabel(k), testId: `target-${k}`, title: `Recall target ${targetLabel(k)} · key ${i + 1}` }))} />
  );
}

export function ModeToggle() {
  const { mode, setMode } = useStore();
  return (
    <Segmented label="Time or distances" value={mode} onChange={(v) => setMode(v as Mode)}
      items={[{ value: "time", label: "Time", testId: "mode-time", title: "key M" }, { value: "dist", label: "Distances", testId: "mode-dist", title: "key M" }]} />
  );
}

/** Keys shared by the Results and Live search pages: 1 to 6 targets, M the switch, G the graph. */
export function useSharedKeys(available?: string[]) {
  const { setTarget, setMode, exp, setExp, exports } = useStore();
  return (key: string): boolean => {
    if (key >= "1" && key <= "6") { setTarget(TARGET_KEYS[Number(key) - 1]); return true; }
    if (key === "m") { setMode((v) => (v === "time" ? "dist" : "time")); return true; }
    if (key === "g") {
      const enabled = available ?? exports;
      const ids = EXPERIMENTS.map((e) => e.id).filter((id) => !enabled || enabled.includes(id));
      if (ids.length) setExp(ids[(ids.indexOf(exp) + 1) % ids.length]);
      return true;
    }
    return false;
  };
}
