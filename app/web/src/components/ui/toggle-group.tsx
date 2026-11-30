// A segmented control (Radix ToggleGroup, single choice, never empty).
import * as ToggleGroupPrimitive from "@radix-ui/react-toggle-group";
import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

export interface Segment { value: string; label: ReactNode; testId?: string; disabled?: boolean; title?: string }

export function Segmented({ value, onChange, items, label, className, mono }: {
  value: string; onChange: (v: string) => void; items: Segment[]; label: string; className?: string; mono?: boolean;
}) {
  return (
    <ToggleGroupPrimitive.Root type="single" value={value} aria-label={label}
      onValueChange={(v) => v && onChange(v)}
      className={cn("inline-flex h-9 shrink-0 flex-nowrap items-center gap-0.5 rounded-lg border border-control bg-chrome p-0.5", className)}>
      {items.map((it) => (
        <ToggleGroupPrimitive.Item key={it.value} value={it.value} disabled={it.disabled} data-testid={it.testId} title={it.title}
          className={cn(
            "choice inline-flex h-full items-center gap-1.5 whitespace-nowrap rounded-md px-3 text-base font-medium leading-none disabled:opacity-40",
            mono && "font-mono tabular-nums px-2.5",
          )}>
          {it.label}
        </ToggleGroupPrimitive.Item>
      ))}
    </ToggleGroupPrimitive.Root>
  );
}
