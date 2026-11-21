import * as TooltipPrimitive from "@radix-ui/react-tooltip";
import { useRef, useState, type ReactNode } from "react";

export const TooltipProvider = TooltipPrimitive.Provider;

// Radix closes a tooltip when an ancestor of its trigger scrolls. Keyboard focus scrolls an
// off-screen trigger into view, so a close right after focus is ignored unless it is Escape.
const FOCUS_SCROLL_MS = 400;

export function Tip({ content, children, side = "right", delay = 250, disabled }: {
  content: ReactNode; children: ReactNode; side?: "right" | "bottom" | "top" | "left"; disabled?: boolean; delay?: number;
}) {
  const [open, setOpen] = useState(false);
  const focused = useRef<{at: number; el: Element | null}>({at: -Infinity, el: null});
  const escaping = useRef(false);
  if (disabled) return <>{children}</>;
  return (
    <TooltipPrimitive.Root delayDuration={delay} disableHoverableContent={delay === 2000} open={open}
      onOpenChange={next => {
        const {at, el} = focused.current;
        if (!next && !escaping.current && performance.now() - at < FOCUS_SCROLL_MS && document.activeElement === el) return;
        escaping.current = false;
        setOpen(next);
      }}>
      <TooltipPrimitive.Trigger asChild onFocus={event => { focused.current = {at: performance.now(), el: event.currentTarget}; }}
        onKeyDown={event => { if (event.key === "Escape") escaping.current = true; }}>{children}</TooltipPrimitive.Trigger>
      <TooltipPrimitive.Portal>
        <TooltipPrimitive.Content side={side} sideOffset={8} onEscapeKeyDown={() => { escaping.current = true; }}
          className="z-50 max-w-80 rounded-md bg-raised px-2.5 py-1.5 text-sm text-ink shadow-pop ring-1 ring-inset ring-line">
          {content}
        </TooltipPrimitive.Content>
      </TooltipPrimitive.Portal>
    </TooltipPrimitive.Root>
  );
}
