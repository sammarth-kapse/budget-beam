// Which held-out query to show: the export's stored picks (by their stated rules) and
// its seeded random draws.
import { cn } from "@/lib/utils";

export type Selection = "all" | "typical" | "hard" | "loss" | "easy" | "random";

export const PICK_BUTTONS: { sel: Selection; key: string; label: string }[] = [
  { sel: "all", key: "A", label: "All" }, { sel: "typical", key: "T", label: "Typical" },
  { sel: "hard", key: "H", label: "Hard" }, { sel: "loss", key: "L", label: "Loss" },
  { sel: "easy", key: "E", label: "Easy" }, { sel: "random", key: "R", label: "Random" },
];

export function PickBar({ value, onChoose, without = [] }: { value: Selection | null; onChoose: (s: Selection) => void; without?: Selection[] }) {
  return (
    <div className="inline-flex h-9 items-center gap-0.5 rounded-lg border border-line bg-surface p-0.5" role="group" aria-label="Query">
      {PICK_BUTTONS.filter((b) => !without.includes(b.sel)).map((b) => {
        const on = value === b.sel;
        return (
          <button key={b.sel} data-testid={`pick-${b.sel}`} aria-pressed={on} onClick={() => onChoose(b.sel)}
            className={cn("inline-flex h-full items-center gap-2 whitespace-nowrap rounded-md pl-1.5 pr-3 font-medium transition-colors",
              on ? "bg-ink text-bg" : "text-ink hover:bg-hover")}>
            <kbd className={cn("kbd", on && "border-bg/30 bg-bg/10 text-bg")}>{b.key}</kbd>{b.label}
          </button>
        );
      })}
    </div>
  );
}
