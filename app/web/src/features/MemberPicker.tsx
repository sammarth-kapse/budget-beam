import { useRef, useState } from "react";
import { ChevronDown } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";

export function MemberPicker({members, value, label, onChange}: {
  members: number[]; value?: number; label: (id: number) => string; onChange: (id: number) => void;
}) {
  const [open, setOpen] = useState(false);
  const [filter, setFilter] = useState("");
  const list = useRef<HTMLSelectElement>(null);
  const search = useRef<HTMLInputElement>(null);
  const needle = filter.trim().toLowerCase();
  const matches = open ? members.filter(id => label(id).toLowerCase().includes(needle) || (needle.startsWith("#") && id === Number(needle.slice(1)))) : [];
  const choose = (id: number) => { onChange(id); setOpen(false); };
  return <div className="flex min-w-0 items-center gap-2">
    <Popover open={open} onOpenChange={next => {setFilter(""); setOpen(next);}}>
      <PopoverTrigger asChild><Button variant="outline" disabled={!members.length} data-testid="member-picker"
        aria-label={`Select test query${value == null ? "" : `, ${label(value)}`}`} className="min-w-0 flex-1 justify-between">
        <span className="truncate">{value == null ? "Select a test query" : label(value)}</span><ChevronDown />
      </Button></PopoverTrigger>
      <PopoverContent align="start" aria-label="Select test query" className="grid w-[min(34rem,90vw)] gap-2 p-3"
        onOpenAutoFocus={event => {event.preventDefault(); search.current?.focus();}}>
        <input ref={search} className="query-control" type="search" aria-label="Search group members" placeholder="Search by text or query number"
          value={filter} onChange={e => setFilter(e.target.value)} onKeyDown={e => {
            if (e.key === "ArrowDown" && matches.length) { e.preventDefault(); list.current?.focus(); }
            if (e.key === "Enter" && matches.length) { e.preventDefault(); choose(matches[0]); }
          }} />
        {matches.length ? <select ref={list} key={filter} size={Math.min(9, Math.max(2, matches.length))}
          className="query-control w-full" aria-label="Matching test queries" defaultValue={value != null && matches.includes(value) ? value : matches[0]}
          onKeyDown={e => {if (e.key === "Enter" || e.key === " ") {e.preventDefault(); choose(Number(e.currentTarget.value));}}}
          onClick={e => {if (e.currentTarget.selectedIndex >= 0) choose(Number(e.currentTarget.value));}}>
          {matches.map(id => <option key={id} value={id}>{label(id)}</option>)}
        </select> : <p className="text-sm text-muted" role="status">No matching queries.</p>}
      </PopoverContent>
    </Popover>
    <Button variant="outline" disabled={!members.length} onClick={() => onChange(members[Math.floor(Math.random() * members.length)])}>Random</Button>
  </div>;
}
