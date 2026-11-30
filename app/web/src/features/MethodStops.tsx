import { METHODS, type Method, type Stop } from "@/lib/types";
import { STYLE, int, us } from "@/lib/data";
import { MatchInfo } from "./NoteInfo";
import { Swatch } from "@/components/Glyph";

export function MethodStops({methods, reference, time, wholeQuery, note, toggle, entry, name = m => STYLE[m].label}: {
  methods: Set<Method>; reference: Method; time: boolean; wholeQuery?: boolean; note?: string; toggle: (method: Method) => void;
  name?: (method: Method) => string;
  entry: (method: Method) => {stop: Stop | null; x?: number | null; eligibility: string; reason: string; saved?: number | null};
}) {
  const cost = !time ? int : wholeQuery ? (value: number) => value.toLocaleString("en-US", {maximumFractionDigits: 3}) : us;
  return <fieldset className="mx-6 mt-3"><legend className="mb-1 text-sm font-medium">Method stops</legend>
      <div className="flex flex-wrap gap-1">{METHODS.filter(m => reference === "fixed_matched" || m !== "fixed_matched").map(m => {
        const style = STYLE[m];
        const {stop, x, eligibility, reason, saved} = entry(m);
        const unit = time ? "µs" : "distances";
        return <span key={m} className="inline-flex max-w-full items-center">
          <button className="choice inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-left text-sm motion-reduce:transition-none" data-testid={`legend-${m}`}
            aria-pressed={methods.has(m)} disabled={!!reason} onClick={() => toggle(m)}>
            <Swatch shape={style.shape} color={style.color} hollow={style.hollow} dim={!methods.has(m)} />
            <span>{name(m)}{methods.has(m) && stop && x != null && <span className="block font-mono text-muted">
              L {stop.stop} · {saved != null ? `live ${cost(x)} ${unit} · saved ${cost(saved)} ${unit}` : `${cost(x)} ${unit}`} · recall {stop.recall.toFixed(1)}
            </span>}{stop && eligibility && ` · ${eligibility}`}{reason && ` · unavailable: ${reason}`}</span>
          </button>{m === "fixed_matched" && <MatchInfo note={note} />}
        </span>;
      })}</div>
    </fieldset>;
}
