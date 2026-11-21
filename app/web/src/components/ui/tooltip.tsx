import * as TooltipPrimitive from "@radix-ui/react-tooltip";
import type { ReactNode } from "react";

export const TooltipProvider = TooltipPrimitive.Provider;

export function Tip({ content, children, side = "right", delay = 250, disabled }: {
  content: ReactNode; children: ReactNode; side?: "right" | "bottom" | "top" | "left"; disabled?: boolean; delay?: number;
}) {
  if (disabled) return <>{children}</>;
  return (
    <TooltipPrimitive.Root delayDuration={delay} disableHoverableContent={delay === 2000}>
      <TooltipPrimitive.Trigger asChild>{children}</TooltipPrimitive.Trigger>
      <TooltipPrimitive.Portal>
        <TooltipPrimitive.Content side={side} sideOffset={8}
          className="z-50 max-w-80 rounded-md bg-raised px-2.5 py-1.5 text-sm text-ink shadow-pop ring-1 ring-inset ring-line">
          {content}
        </TooltipPrimitive.Content>
      </TooltipPrimitive.Portal>
    </TooltipPrimitive.Root>
  );
}
