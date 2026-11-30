// A compact select (Radix Select) for the dataset / graph choice.
import type { Ref } from "react";
import * as SelectPrimitive from "@radix-ui/react-select";
import { Check, ChevronDown } from "lucide-react";
import { cn } from "@/lib/utils";

export interface Option { value: string; label: string; disabled?: boolean }

export function Select({ value, onChange, options, label, testId, className, triggerRef, open, onOpenChange }: {
  triggerRef?: Ref<HTMLButtonElement>; open?: boolean; onOpenChange?: (open: boolean) => void;
  value: string; onChange: (v: string) => void; options: Option[]; label: string; testId?: string; className?: string;
}) {
  return (
    <SelectPrimitive.Root value={value} onValueChange={onChange} open={open} onOpenChange={onOpenChange}>
      <SelectPrimitive.Trigger ref={triggerRef} aria-label={label} data-testid={testId}
        className={cn("inline-flex h-9 items-center justify-between gap-2 whitespace-nowrap rounded-lg border border-control bg-raised pl-3 pr-2.5 font-medium text-ink hover:bg-hover", className)}>
        <SelectPrimitive.Value />
        <SelectPrimitive.Icon><ChevronDown className="size-4 text-muted" /></SelectPrimitive.Icon>
      </SelectPrimitive.Trigger>
      <SelectPrimitive.Portal>
        <SelectPrimitive.Content position="popper" sideOffset={6}
          className="z-50 min-w-[var(--radix-select-trigger-width)] overflow-hidden rounded-xl border border-line bg-raised p-1 shadow-pop">
          <SelectPrimitive.Viewport>
            {options.map((o) => (
              <SelectPrimitive.Item key={o.value} value={o.value} disabled={o.disabled} data-testid={testId ? `${testId}-${o.value}` : undefined}
                className="relative flex h-9 cursor-default select-none items-center rounded-lg pl-8 pr-3 outline-none data-[disabled]:opacity-40 data-[highlighted]:bg-selected">
                <SelectPrimitive.ItemIndicator className="absolute left-2.5"><Check className="size-4" /></SelectPrimitive.ItemIndicator>
                <SelectPrimitive.ItemText>{o.label}</SelectPrimitive.ItemText>
              </SelectPrimitive.Item>
            ))}
          </SelectPrimitive.Viewport>
        </SelectPrimitive.Content>
      </SelectPrimitive.Portal>
    </SelectPrimitive.Root>
  );
}
