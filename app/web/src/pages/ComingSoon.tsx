import type { LucideIcon } from "lucide-react";
import { PageBody, TopBar } from "@/components/AppShell";
import { Card } from "@/components/ui/card";

export function ComingSoon({ title, icon: Icon, text, testId }: { title: string; icon: LucideIcon; text: string; testId: string }) {
  return (
    <div data-testid={testId}>
      <TopBar title={title} />
      <PageBody>
        <Card className="flex min-h-[320px] flex-col items-center justify-center gap-4 px-8 py-14 text-center">
          <span className="grid size-12 place-items-center rounded-2xl border border-line bg-bg"><Icon className="size-6 text-muted" strokeWidth={1.75} /></span>
          <h2 className="text-lg font-semibold">Coming soon</h2>
          <p className="max-w-[60ch] text-muted">{text}</p>
        </Card>
      </PageBody>
    </div>
  );
}
