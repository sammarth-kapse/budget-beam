// The top bars' shared controls: dataset / graph, recall target, Time | Distances.
import { useStore } from "@/lib/store";
import { EXPERIMENTS, TARGET_KEYS, targetLabel, type Mode } from "@/lib/data";
import { Select } from "@/components/ui/select";
import { Segmented } from "@/components/ui/toggle-group";

export function GraphSelect({ available }: { available?: string[] } = {}) {
  const { exp, setExp, exports } = useStore();
  const ids = available ?? exports;
  return (
    <Select label="Dataset and graph" value={exp} onChange={setExp} testId="graph" className="min-w-[220px]"
      options={EXPERIMENTS.map((e) => ({ value: e.id, label: e.label, disabled: ids !== null && !ids.includes(e.id) }))} />
  );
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
