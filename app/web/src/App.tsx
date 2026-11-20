import { FlaskConical, Gauge } from "lucide-react";
import { Router, useRoute } from "@/lib/router";
import { StoreProvider } from "@/lib/store";
import { AppShell } from "@/components/AppShell";
import { TooltipProvider } from "@/components/ui/tooltip";
import { OverviewPage } from "@/pages/Overview";
import { ResultsPage } from "@/pages/Results";
import { LiveSearchPage } from "@/pages/LiveSearch";
import { ComingSoon } from "@/pages/ComingSoon";

function Page() {
  const { path } = useRoute();
  switch (path) {
    case "/results": return <ResultsPage />;
    case "/live": return <LiveSearchPage />;
    case "/load-test": return <ComingSoon testId="page-load-test" title="Load test" icon={Gauge}
      text="Open-loop load against the live engine: latency including queue wait against offered load, fixed ef beside Budget Beam at the same recall." />;
    case "/lab": return <ComingSoon testId="page-lab" title="Lab" icon={FlaskConical}
      text="Try one change to the method at a time on calibration queries, counted, beside the committed default." />;
    default: return <OverviewPage />;
  }
}

export function App() {
  return (
    <Router>
      <StoreProvider>
        <TooltipProvider>
          <AppShell><Page /></AppShell>
        </TooltipProvider>
      </StoreProvider>
    </Router>
  );
}
