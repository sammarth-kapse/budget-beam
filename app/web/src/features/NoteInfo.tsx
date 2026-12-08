import { useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { Info, type LucideIcon } from "lucide-react";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Tip } from "@/components/ui/tooltip";
import { STYLE, targetLabel, type Mode } from "@/lib/data";
import type { GroupRecord, Method } from "@/lib/types";
import { PAIRED, pairSentence } from "@/lib/tuning";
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

/** A tuned method's note. For the paired tuned one-shots it adds the committed same-night
 * pair with Budget Beam (`pair`: group all's at_target record at this target), in `mode`.
 * `recorded`: say the pair is a quiet-machine record (Live search, beside live timings). */
export function TuningInfo({method, pair, target, mode, recorded = false}: {method: Method; pair?: GroupRecord; target?: string; mode: Mode; recorded?: boolean}) {
  const paired = (PAIRED as readonly string[]).includes(method);
  const count = pair?.pair_vs_budget_beam?.n_queries;
  const scope = paired && pair?.pair_vs_budget_beam && target
    ? ` ${count ? `All ${count.toLocaleString("en-US")}` : "All"} test queries at exactly ${targetLabel(target)} mean recall${recorded ? ", quiet-machine records" : ""}.` : "";
  const note = <>Settings chosen per target on calibration queries.{paired && <> {pairSentence(pair, mode)}{scope}</>}</>;
  return <Tip side="top" content={note}>
    <button type="button" aria-label={`Tuning note for ${STYLE[method].label}`}
      className="ml-1 inline-flex size-6 align-middle items-center justify-center rounded text-muted hover:text-ink">
      <Info size={14} aria-hidden />
    </button>
  </Tip>;
}
