import { useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { Info } from "lucide-react";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Tip } from "@/components/ui/tooltip";
import { STYLE } from "@/lib/data";
import type { Method } from "@/lib/types";
import { MATCH_NOTE } from "@/lib/wording";

export function NoteInfo({label, children}: {label: string; children: ReactNode}) {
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
      <Info size={15} aria-hidden="true" />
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

export function TuningInfo({method}: {method: Method}) {
  // results/msmarco1m/tuned/caps_timed/v1_vs_one_shot_best_0.95_seconds.json
  const note = <>Settings chosen on calibration queries.
    {method === "one_shot_best" && <> On MS MARCO HNSW at exactly 0.95 mean recall across all 2,500 test queries,
      the same-night timed comparison with Budget Beam is a tie, 1.00× (0.97–1.03), from quiet-machine records.</>}
  </>;
  return <Tip side="top" content={note}>
    <button type="button" aria-label={`Tuning note for ${STYLE[method].label}`}
      className="ml-1 inline-flex size-6 align-middle items-center justify-center rounded text-muted hover:text-ink">
      <Info size={14} aria-hidden />
    </button>
  </Tip>;
}
