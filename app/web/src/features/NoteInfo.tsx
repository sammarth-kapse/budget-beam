import type { ReactNode } from "react";
import { Info } from "lucide-react";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { MATCH_NOTE } from "@/lib/wording";

export function NoteInfo({label, children}: {label: string; children: ReactNode}) {
  return <Popover>
    <PopoverTrigger asChild><button type="button" aria-label={label}
      className="inline-flex size-7 shrink-0 items-center justify-center rounded text-muted hover:bg-hover hover:text-ink">
      <Info size={15} aria-hidden="true" />
    </button></PopoverTrigger>
    <PopoverContent aria-label={label} className="max-h-[65vh] w-[min(24rem,90vw)] overflow-auto break-words p-4 text-sm">
      {children}
    </PopoverContent>
  </Popover>;
}

export function MatchInfo({note}: {note?: string}) {
  return <NoteInfo label="How fixed ef is matched">{note ?? MATCH_NOTE}</NoteInfo>;
}
