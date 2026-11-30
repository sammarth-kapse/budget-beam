// A compact select (Radix Select) for the top bars' choices.
import type { ReactNode, Ref } from "react";
import * as SelectPrimitive from "@radix-ui/react-select";
import { Check, ChevronDown } from "lucide-react";
import { cn } from "@/lib/utils";

/** `status`: a small dot after the label (the live engine's state for that entry). */
export interface Option { value: string; label: string; disabled?: boolean; status?: "ready" | "loading" | "idle" }

const DOT = { ready: "bg-oneshot", loading: "bg-accent motion-safe:animate-pulse", idle: "border border-control" };
const DOT_TITLE = { ready: "live engine ready", loading: "live engine loading", idle: "not loaded" };

export function Select({ value, onChange, options, label, testId, className, triggerRef, open, onOpenChange, valueText, disabled }: {
  triggerRef?: Ref<HTMLButtonElement>; open?: boolean; onOpenChange?: (open: boolean) => void;
  value: string; onChange: (v: string) => void; options: Option[]; label: string; testId?: string; className?: string;
  /** What the closed trigger reads; the selected option's label when omitted. */
  valueText?: ReactNode; disabled?: boolean;
}) {
  return (
    <SelectPrimitive.Root value={value} onValueChange={onChange} open={open} onOpenChange={onOpenChange} disabled={disabled}>
      {/* No typeahead on the closed trigger: a page shortcut (M, G, 1 to 6) typed while it has
          focus must never pick another option silently (task UI-3, 2d). */}
      <SelectPrimitive.Trigger ref={triggerRef} aria-label={label} data-testid={testId}
        onKeyDown={e => { if (e.key.length === 1 && e.key !== " " && !e.metaKey && !e.ctrlKey && !e.altKey) e.preventDefault(); }}
        className={cn("inline-flex h-9 items-center justify-between gap-2 whitespace-nowrap rounded-lg border border-control bg-raised pl-3 pr-2.5 text-base font-medium leading-none text-ink hover:bg-hover",
          "disabled:cursor-not-allowed disabled:bg-chrome disabled:text-muted disabled:hover:bg-chrome", className)}>
        <SelectPrimitive.Value>{valueText}</SelectPrimitive.Value>
        <SelectPrimitive.Icon><ChevronDown className="size-4 text-muted" /></SelectPrimitive.Icon>
      </SelectPrimitive.Trigger>
      <SelectPrimitive.Portal>
        <SelectPrimitive.Content position="popper" sideOffset={6}
          className="z-50 min-w-[var(--radix-select-trigger-width)] overflow-hidden rounded-xl border border-line bg-raised p-1 shadow-pop">
          <SelectPrimitive.Viewport>
            {options.map((o) => (
              <SelectPrimitive.Item key={o.value} value={o.value} disabled={o.disabled} data-testid={testId ? `${testId}-${o.value}` : undefined}
                data-engine={o.status}
                className="relative flex h-9 cursor-default select-none items-center gap-2.5 rounded-lg pl-8 pr-3 outline-none data-[disabled]:opacity-40 data-[highlighted]:bg-selected">
                <SelectPrimitive.ItemIndicator className="absolute left-2.5"><Check className="size-4" /></SelectPrimitive.ItemIndicator>
                <SelectPrimitive.ItemText>{o.label}</SelectPrimitive.ItemText>
                {o.status && <span aria-hidden="true" title={DOT_TITLE[o.status]}
                  className={cn("ml-auto size-2 shrink-0 rounded-full", DOT[o.status])} />}
              </SelectPrimitive.Item>
            ))}
          </SelectPrimitive.Viewport>
        </SelectPrimitive.Content>
      </SelectPrimitive.Portal>
    </SelectPrimitive.Root>
  );
}
