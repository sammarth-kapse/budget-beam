import { Router, useRoute } from "@/lib/router";
import { StoreProvider } from "@/lib/store";
import { AppShell } from "@/components/AppShell";
import { TooltipProvider } from "@/components/ui/tooltip";
import { OverviewPage } from "@/pages/Overview";
import { ResultsPage } from "@/pages/Results";
import { LiveSearchPage } from "@/pages/LiveSearch";
import { LoadTestPage } from "@/pages/LoadTest";

function Page() {
  const { path } = useRoute();
  switch (path) {
    case "/results": return <ResultsPage />;
    case "/live": return <LiveSearchPage />;
    case "/load-test": return <LoadTestPage />;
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
