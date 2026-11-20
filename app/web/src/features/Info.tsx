// What the Results page shows and where each number comes from: every record's path,
// the commit it was made at and the commit it was committed in.
import { Info as InfoIcon, X } from "lucide-react";
import type { Doc, Source } from "@/lib/types";
import { benchmarkPopulation, int, targetLabel } from "@/lib/data";
import { Button } from "@/components/ui/button";
import { Popover, PopoverClose, PopoverContent, PopoverTrigger } from "@/components/ui/popover";

function sourcesOf(doc: Doc, target: string): Source[] {
  const rec = doc.targets[target].recorded;
  const all = [...rec.rows.flatMap((r) => r.sources), ...(rec.authors?.rows ?? []).flatMap((r) => r.sources)];
  const seen = new Set<string>();
  return all.filter((s) => s.found && !seen.has(s.path) && seen.add(s.path));
}

export function InfoPopover({ doc, target, open, onOpenChange }: { doc: Doc; target: string; open: boolean; onOpenChange: (v: boolean) => void }) {
  const sources = sourcesOf(doc, target);
  const population = benchmarkPopulation(doc.targets[target]);
  return (
    <Popover open={open} onOpenChange={onOpenChange}>
      <PopoverTrigger asChild>
        <Button variant="outline" size="icon" aria-label="Where the numbers come from" data-testid="info-button" title="key I">
          <InfoIcon strokeWidth={1.75} />
        </Button>
      </PopoverTrigger>
      <PopoverContent className="grid w-[min(920px,calc(100vw-32px))] grid-cols-1 gap-8 md:grid-cols-2" data-testid="info">
        <div className="space-y-4">
          <section>
            <h3 className="font-semibold">Fixed results, nothing live</h3>
            <p className="mt-1 text-muted">The group charts read counted replays at knobs calibrated on half A. Both methods in each ratio cover the same half-B queries. Fixed ef is matched across the whole population. Older exports display individual saved paths and instrumented timings when available. The published benchmark uses separate quiet-run records.</p>
          </section>
          <section>
            <h3 className="font-semibold">Recorded on a quiet machine</h3>
            <p className="mt-1 text-muted">Speedups are copied field by field from committed records under <code>results/{doc.meta.experiment}/</code>: exactly {targetLabel(target)} mean recall over {population == null ? "the full benchmark" : `all ${int(population)} held-out queries`}, with the 95% interval. Tuned rows were chosen on half A; untimed ones keep their status and a counted ratio.</p>
          </section>
          <section>
            <h3 className="font-semibold">Rules</h3>
            <ul className="mt-1 list-disc space-y-1 pl-5 text-muted">
              <li>One decision code path: no stop is re-implemented in Python or TypeScript.</li>
              <li>Knobs from half A, queries from half B; picks by the stored rule, ties by query index.</li>
              <li>Losses are drawn as losses; out-of-range and untimed rows stay, labelled.</li>
              <li>Never run the app's live search during a quiet (timed) run.</li>
            </ul>
          </section>
        </div>
        <section className="min-w-0">
          <h3 className="font-semibold">Records at {targetLabel(target)} <span className="font-normal text-muted">· path · made at · committed in</span></h3>
          <ul className="mt-2 max-h-[52vh] space-y-1 overflow-auto pr-2 text-sm" data-testid="info-sources">
            {sources.map((s) => (
              <li key={s.path} className="break-all"><code className="text-ink">{s.path.replace(/^results\/[^/]+\//, "")}</code>
                <span className="text-muted"> · {s.git_sha ?? "?"} · {s.committed_in ?? "not committed"}{s.uncommitted || s.git_dirty ? " · DIRTY" : ""}</span></li>
            ))}
          </ul>
          <p className="mt-3 text-sm text-muted">Export made at {doc.meta.git_sha}{doc.meta.git_dirty ? " (dirty tree)" : ""} on {doc.meta.date}.</p>
        </section>
        <PopoverClose asChild>
          <Button variant="ghost" size="icon" className="absolute right-3 top-3" aria-label="Close"><X strokeWidth={1.75} /></Button>
        </PopoverClose>
      </PopoverContent>
    </Popover>
  );
}
