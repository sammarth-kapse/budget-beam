import { Info as InfoIcon, X } from "lucide-react";
import type { Doc, GroupsDoc } from "@/lib/types";
import { benchmarkPopulation, int, targetLabel } from "@/lib/data";
import { Button } from "@/components/ui/button";
import { Popover, PopoverClose, PopoverContent, PopoverTrigger } from "@/components/ui/popover";

import { POPULATION } from "@/lib/wording";

import { RESULTS_GROUPS, GROUPS } from "./QueryGroups";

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
            <h3 className="font-semibold">Published comparison</h3>
            <p className="mt-1 text-muted">Committed records at exactly {targetLabel(target)} mean recall on {population == null ? "" : `${int(population)} `}{POPULATION}.
              Tuned settings were chosen on calibration queries.</p>
          </section>
          <section>
            <h3 className="font-semibold">Group records</h3>
            <p className="mt-1 text-muted">A group's comparison reads each method's quiet-machine record at exactly {targetLabel(target)} mean recall over all test queries, measured on the group's members. Groups picked by outcome have their own mean recalls, shown beside each ratio.</p>
          </section>
          <section>
            <h3 className="font-semibold">Saving by recall target</h3>
            <p className="mt-1 text-muted">Budget Beam's published row at every target, from the same records. It does not change with the target or the Time / Distances switch.</p>
          </section>
        </div>
        <section>
          <h3 className="font-semibold">Query groups</h3>
          <dl className="mt-2 space-y-2 text-sm">{(groups ? RESULTS_GROUPS : GROUPS).map(item =>
            <div key={item.id}><dt className="font-semibold">{item.label}</dt><dd>{item.definition}</dd></div>)}</dl>
        </section>
        <PopoverClose asChild>
          <Button variant="ghost" size="icon" className="absolute right-3 top-3" aria-label="Close"><X strokeWidth={1.75} /></Button>
        </PopoverClose>
      </PopoverContent>
    </Popover>
  );
}
