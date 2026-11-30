import { METHODS, type Method, type Stop } from "@/lib/types";
import { STYLE, int } from "@/lib/data";
import { MatchInfo } from "./NoteInfo";
import { Swatch } from "@/components/Glyph";

/** Each method's stop. In Time, `x` is the timed pass's median whole-query time in µs (the
 * table's number, same rounding) over `runs` runs; in Distances, the counted distances. */
export function MethodStops({methods, reference, time, note, toggle, entry, name = m => STYLE[m].label}: {
  methods: Set<Method>; reference: Method; time: boolean; note?: string; toggle: (method: Method) => void;
  name?: (method: Method) => string;
  entry: (method: Method) => {stop: Stop | null; x?: number | null; runs?: number; eligibility: string; reason: string};
}) {
  const cost = (x: number, runs?: number) => time ? `${x.toFixed(1)} µs (timed${runs ? `, ${runs} runs` : ""})` : `${int(x)} distances`;
  return <fieldset className="mx-6 mt-3"><legend className="mb-1 text-sm font-medium">Method stops</legend>
      <div className="flex flex-wrap gap-1">{METHODS.filter(m => reference === "fixed_matched" || m !== "fixed_matched").map(m => {
        const style = STYLE[m];
        const {stop, x, runs, eligibility, reason} = entry(m);
        return <span key={m} className="inline-flex max-w-full items-center">
          <button className="choice inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-left text-sm motion-reduce:transition-none" data-testid={`legend-${m}`}
            aria-pressed={methods.has(m)} disabled={!!reason} onClick={() => toggle(m)}>
            <Swatch shape={style.shape} color={style.color} hollow={style.hollow} dim={!methods.has(m)} />
            <span>{name(m)}{methods.has(m) && stop && x != null && <span className="block font-mono text-muted">
              L {stop.stop} · {cost(x, runs)} · recall {stop.recall.toFixed(1)}
            </span>}{stop && eligibility && ` · ${eligibility}`}{reason && ` · unavailable: ${reason}`}</span>
          </button>{m === "fixed_matched" && <MatchInfo note={note} />}
        </span>;
      })}</div>
    </fieldset>;
}
