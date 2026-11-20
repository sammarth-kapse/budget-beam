// What the Results page shows and where each number comes from: every record's path,
// the commit it was made at and the commit it was committed in.
import { Info as InfoIcon, X } from "lucide-react";
import type { Doc, GroupsDoc, Source } from "@/lib/types";
import { benchmarkPopulation, int, targetLabel } from "@/lib/data";
import { Button } from "@/components/ui/button";
import { Popover, PopoverClose, PopoverContent, PopoverTrigger } from "@/components/ui/popover";

import { POPULATION, ruleText } from "@/lib/wording";

function sourcesOf(doc: Doc, target: string): Source[] {
  const rec = doc.targets[target].recorded;
  const all = [...rec.rows.flatMap((r) => r.sources), ...(rec.authors?.rows ?? []).flatMap((r) => r.sources)];
  const seen = new Set<string>();
  return all.filter((s) => s.found && !seen.has(s.path) && seen.add(s.path));
}

export function InfoPopover({ doc, groups, target, open, onOpenChange }: { doc: Doc; groups?: GroupsDoc | null; target: string; open: boolean; onOpenChange: (v: boolean) => void }) {
  const sources = sourcesOf(doc, target);
  const population = benchmarkPopulation(doc.targets[target]);
  return (
    <Popover open={open} onOpenChange={onOpenChange}>
      <PopoverTrigger asChild>
        <Button variant="outline" size="icon" aria-label="Where the numbers come from" data-testid="info-button" title="key I">
          <InfoIcon strokeWidth={1.75} />
        </Button>
      </PopoverTrigger>
      <PopoverContent className="grid max-h-[80vh] overflow-y-auto w-[min(920px,calc(100vw-32px))] grid-cols-1 gap-8 md:grid-cols-2" data-testid="info">
        <div className="space-y-4">
          <section>
            <h3 className="font-semibold">Query replay and group records</h3>
            <p className="mt-1 text-muted">The query path uses saved stops and counted distances. Its times were measured on this laptop, warm cache.
              Group ratios use quiet-machine records for the selected members.</p>
            {groups?.meta.note && <details className="mt-2 text-sm text-muted"><summary>Group definitions and measurements</summary>
              <p>{ruleText(groups.meta.note, groups.targets[target]?.matched.note ?? groups.meta.method_notes?.fixed_matched)}</p></details>}
          </section>
          <section>
            <h3 className="font-semibold">Published comparison</h3>
            <p className="mt-1 text-muted">Committed records at exactly {targetLabel(target)} mean recall on {population == null ? "" : `${int(population)} `}{POPULATION}.
              Tuned settings were chosen on calibration queries.</p>
          </section>
          <details className="text-sm text-muted">
            <summary className="cursor-pointer">Saved example rules and historical draws</summary>
            <ul className="mt-2 space-y-2">
              {Object.entries(doc.targets[target].picks ?? {}).map(([name, pick]) => pick?.rule && <li key={name}>
                <strong>{name.replace(/_/g, " ")}</strong> · {ruleText(pick.rule, doc.targets[target].fixed_matched?.note ?? doc.meta.method_notes?.fixed_matched)}</li>)}
              {doc.meta.random && <li><strong>Historical draws · seed {doc.meta.random.seed}</strong> · {ruleText(doc.meta.random.rule)}</li>}
            </ul>
          </details>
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
