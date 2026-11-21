import { useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { Info, type LucideIcon } from "lucide-react";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Tip } from "@/components/ui/tooltip";
import { STYLE, targetLabel } from "@/lib/data";
import type { Method, Target } from "@/lib/types";
import { pairNote } from "@/lib/tuning";
import { MATCH_NOTE } from "@/lib/wording";

export function NoteInfo({label, children, icon: Icon = Info}: {label: string; children: ReactNode; icon?: LucideIcon}) {
  const [open, setOpen] = useState(false);
  const content = useRef<HTMLDivElement>(null);
  function dismissOnEscape(event: KeyboardEvent) {
    if (open && event.key === "Escape") {
      event.stopPropagation();
      setOpen(false);
    }
  }
  return <Popover open={open} onOpenChange={setOpen}>
    <PopoverTrigger asChild><button type="button" aria-label={label} onKeyDown={dismissOnEscape}
      className="inline-flex size-7 shrink-0 items-center justify-center rounded text-muted hover:bg-hover hover:text-ink">
      <Icon size={15} aria-hidden="true" />
    </button></PopoverTrigger>
    <PopoverContent ref={content} tabIndex={-1} aria-label={label}
      onOpenAutoFocus={event => {
        event.preventDefault();
        content.current?.focus({preventScroll: true});
      }}
      onKeyDown={dismissOnEscape}
      className="max-h-[65vh] w-[min(24rem,90vw)] overflow-auto break-words p-4 text-sm">
      {children}
    </PopoverContent>
  </Popover>;
}

export function MatchInfo({note}: {note?: string}) {
  return <NoteInfo label="How fixed ef is matched">{note ?? MATCH_NOTE}</NoteInfo>;
}

export function TuningInfo({method, record, target}: {method: Method; record?: Target; target?: string}) {
  const pair = method === "one_shot_best" ? pairNote(record) : null;
  const count = pair?.source?.n_queries;
  const scope = pair?.quoted && target
    ? ` ${count ? `All ${count.toLocaleString("en-US")}` : "All"} test queries at exactly ${targetLabel(target)} mean recall, quiet-machine records.` : "";
  const note = <>Settings chosen per target on calibration queries.{pair && <> {pair.text}{scope}</>}</>;
  return <Tip side="top" content={note}>
    <button type="button" aria-label={`Tuning note for ${STYLE[method].label}`}
      className="ml-1 inline-flex size-6 align-middle items-center justify-center rounded text-muted hover:text-ink">
      <Info size={14} aria-hidden />
    </button>
  </Tip>;
}
