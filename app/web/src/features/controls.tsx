// The top bars' shared controls: dataset / graph, recall target, Time | Distances.
import { useLayoutEffect, useRef, useState, type RefObject } from "react";
import { useStore } from "@/lib/store";
import { EXPERIMENTS, TARGET_KEYS, targetLabel, type Mode } from "@/lib/data";
import { Select } from "@/components/ui/select";
import { Segmented } from "@/components/ui/toggle-group";

export function GraphSelect({ available, triggerRef }: { available?: string[]; triggerRef?: RefObject<HTMLButtonElement> } = {}) {
  const { exp, setExp, exports } = useStore();
  const ids = available ?? exports;
  return (
    <Select triggerRef={triggerRef} label="Dataset and graph" value={exp} onChange={setExp} testId="graph" className="min-w-[220px]"
      options={EXPERIMENTS.map((e) => ({ value: e.id, label: e.label, disabled: ids !== null && !ids.includes(e.id) }))} />
  );
}

export function EmbeddingSelect({visible, value, onChange, graphRef}: {
  visible: boolean; value: string; onChange: (value: string) => void; graphRef: RefObject<HTMLButtonElement>;
}) {
  const slot = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  useLayoutEffect(() => {
    if (!slot.current) return;
    if (!visible && (open || slot.current.contains(document.activeElement))) graphRef.current?.focus();
    slot.current.inert = !visible;
    if (!visible) setOpen(false);
  }, [visible, open, graphRef]);

  return <div ref={slot} className="embedding-slot" data-visible={visible} aria-hidden={!visible}>
    <span className="text-sm text-muted">Embedding</span>
    <Select label="Embedding" testId="embedding" value={value} onChange={onChange} className="w-full"
      open={visible && open} onOpenChange={setOpen}
      options={[{value: "small", label: "bge-small (384-d)"}, {value: "base", label: "bge-base (768-d)"}]} />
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
