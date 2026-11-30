import { Info as InfoIcon, X } from "lucide-react";
import type { Doc, GroupsDoc } from "@/lib/types";
import { benchmarkPopulation, int, targetLabel } from "@/lib/data";
import { Button } from "@/components/ui/button";
import { Popover, PopoverClose, PopoverContent, PopoverTrigger } from "@/components/ui/popover";

import { POPULATION } from "@/lib/wording";

import { RESULTS_GROUPS, LEGACY_GROUPS } from "./QueryGroups";
import { StorageNote } from "./bits";

export function InfoPopover({ doc, groups, target, open, onOpenChange }: { doc: Doc; groups?: GroupsDoc | null; target: string; open: boolean; onOpenChange: (v: boolean) => void }) {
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
            <StorageNote note={doc.meta.embedding || doc.meta.embedding_note || doc.targets[target].recorded.embedding_note ? undefined : doc.meta.note} className="mt-1" />
            <p className="mt-1 text-muted">The query path uses saved stops and counted distances. {doc.meta.storage?.time_label
              ? `Whole-query probe timings use ${doc.meta.storage.time_label}.`
              : "Its times were measured on this laptop, warm cache."}
              Group ratios use quiet-machine records for the selected members.</p>
          </section>
          <section>
            <h3 className="font-semibold">Published comparison</h3>
            <p className="mt-1 text-muted">Committed records at exactly {targetLabel(target)} mean recall on {population == null ? "" : `${int(population)} `}{POPULATION}.
              Tuned settings were chosen on calibration queries.</p>
          </section>
          <section>
            <h3 className="font-semibold">Examples and draws</h3>
            <ul className="mt-2 space-y-1 text-sm text-muted">
              <li><strong>Typical example</strong> · median distances saved across test queries.</li>
              <li><strong>Hard, Later stop and More work or lower recall examples</strong> · median extra distances within the group.</li>
              <li>Median picks use the lower median, with ties ordered by test index.</li>
              <li><strong>Easy example</strong> · fewest Budget Beam distances, then lowest test index.</li>
              <li><strong>Random</strong> · one member of the selected group. Historical draws sampled all test queries without replacement.</li>
            </ul>
          </section>
        </div>
        <section>
          <h3 className="font-semibold">Query groups</h3>
          <dl className="mt-2 space-y-2 text-sm">{(groups ? RESULTS_GROUPS : LEGACY_GROUPS).map(item =>
            <div key={item.id}><dt className="font-semibold">{item.label}</dt><dd>{item.definition}</dd></div>)}</dl>
        </section>
        <PopoverClose asChild>
          <Button variant="ghost" size="icon" className="absolute right-3 top-3" aria-label="Close"><X strokeWidth={1.75} /></Button>
        </PopoverClose>
      </PopoverContent>
    </Popover>
  );
}
