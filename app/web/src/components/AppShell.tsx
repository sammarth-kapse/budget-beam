// The app shell: a left navigation drawer (an icon rail when closed, labels when open;
// over the page on narrow windows) and the page beside it. The page scrolls.
import { useEffect, useState, type ReactNode } from "react";
import { ChartColumnBig, FlaskConical, Gauge, LayoutGrid, PanelLeftClose, PanelLeftOpen, Radar, type LucideIcon } from "lucide-react";
import { useRoute, type PagePath } from "@/lib/router";
import { useStore } from "@/lib/store";
import { labelOf } from "@/lib/data";
import { cn } from "@/lib/utils";
import { BrandMark } from "./Glyph";
import { Tip } from "./ui/tooltip";

export const NAV: { path: PagePath; label: string; icon: LucideIcon; soon?: boolean; testId: string }[] = [
  { path: "/", label: "Overview", icon: LayoutGrid, testId: "nav-overview" },
  { path: "/results", label: "Results", icon: ChartColumnBig, testId: "nav-results" },
  { path: "/live", label: "Live search", icon: Radar, testId: "nav-live" },
  { path: "/load-test", label: "Load test", icon: Gauge, soon: true, testId: "nav-load-test" },
  { path: "/lab", label: "Lab", icon: FlaskConical, soon: true, testId: "nav-lab" },
];

const RAIL = 64;
const DRAWER = 232;
const NARROW = "(max-width: 1099px)";
const KEY = "bb.nav.open";

function useNarrow(): boolean {
  const [narrow, setNarrow] = useState(() => window.matchMedia(NARROW).matches);
  useEffect(() => {
    const mq = window.matchMedia(NARROW);
    const on = () => setNarrow(mq.matches);
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, []);
  return narrow;
}

function readOpen(): boolean {
  try { return window.localStorage.getItem(KEY) !== "0"; } catch { return true; }
}

function useEngineStatus() {
  const { engine, server } = useStore();
  const tone = engine === "ready" ? "bg-oneshot" : engine === "loading" ? "bg-accent animate-pulse" : engine === "error" ? "bg-ink" : "bg-grid";
  const text = engine === "off" ? "Live search off"
    : server?.loading ? `Loading ${labelOf(server.loading)}`
    : server?.loaded ? `Live: ${labelOf(server.loaded)}`
    : engine === "error" ? "Live search failed" : "Live search idle";
  return { dot: <span className={cn("size-2 shrink-0 rounded-full", tone)} aria-hidden="true" />, text };
}

export function AppShell({ children }: { children: ReactNode }) {
  const { path, go } = useRoute();
  const narrow = useNarrow();
  const [open, setOpen] = useState(readOpen);
  const overlay = narrow && open;
  const engine = useEngineStatus();
  const toggle = () => setOpen((v) => {
    try { window.localStorage.setItem(KEY, v ? "0" : "1"); } catch { /* per-viewer convenience only */ }
    return !v;
  });
  useEffect(() => {
    if (!overlay) return;
    const on = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, [overlay]);

  return (
    <div className="min-h-screen bg-bg">
      <aside data-testid="nav" data-box="nav" data-open={open ? "1" : "0"} data-overlay={overlay ? "1" : "0"}
        className={cn("fixed inset-y-0 left-0 z-40 flex flex-col border-r border-line bg-surface transition-[width,box-shadow] duration-200 ease-out",
          overlay && "shadow-pop")}
        style={{ width: open ? DRAWER : RAIL }} aria-label="Pages">
        <div className="flex h-16 shrink-0 items-center gap-3 overflow-hidden px-[21px]">
          <BrandMark />
          {open && <span className="whitespace-nowrap text-base font-semibold tracking-tight">Budget Beam</span>}
        </div>
        <nav className="flex flex-col gap-1 px-3 pt-2">
          {NAV.map(({ path: p, label, icon: Icon, soon, testId }) => {
            const on = p === path;
            return (
              <Tip key={p} content={soon ? `${label} · coming soon` : label} disabled={open}>
                <a href={p} data-testid={testId} aria-current={on ? "page" : undefined}
                  onClick={(e) => { e.preventDefault(); go(p); if (narrow) setOpen(false); }}
                  className={cn("flex h-10 items-center gap-3 overflow-hidden rounded-lg px-[11px] font-medium no-underline transition-colors",
                    on ? "bg-ink text-bg" : "text-ink hover:bg-hover")}>
                  <Icon className={cn("size-[18px] shrink-0", on ? "text-bg" : "text-muted")} strokeWidth={1.75} />
                  {open && <span className="flex-1 whitespace-nowrap">{label}</span>}
                  {open && soon && <span className={cn("text-sm font-normal", on ? "text-bg/70" : "text-muted")}>soon</span>}
                </a>
              </Tip>
            );
          })}
        </nav>
        <div className="mt-auto flex flex-col gap-1 px-3 pb-4">
          <Tip content={engine.text} disabled={open}>
            <div className="flex h-10 items-center gap-3 overflow-hidden px-[16px] text-sm text-muted" data-testid="nav-engine">
              {engine.dot}
              {open && <span className="truncate">{engine.text}</span>}
            </div>
          </Tip>
          <Tip content="Open the menu" disabled={open}>
            <button onClick={toggle} data-testid="nav-toggle" aria-expanded={open} aria-label={open ? "Close the menu" : "Open the menu"}
              className="flex h-10 items-center gap-3 overflow-hidden rounded-lg px-[11px] text-muted transition-colors hover:bg-hover hover:text-ink">
              {open ? <PanelLeftClose className="size-[18px] shrink-0" strokeWidth={1.75} /> : <PanelLeftOpen className="size-[18px] shrink-0" strokeWidth={1.75} />}
              {open && <span className="whitespace-nowrap font-medium">Collapse</span>}
            </button>
          </Tip>
        </div>
      </aside>
      {overlay && <div className="fixed inset-0 z-30 bg-ink/20" onClick={() => setOpen(false)} data-testid="nav-scrim" aria-hidden="true" />}
      <div className="transition-[padding] duration-200 ease-out" style={{ paddingLeft: open && !narrow ? DRAWER : RAIL }}>
        {children}
      </div>
    </div>
  );
}

/** Each page's top bar: its title on the left, its own controls on the right. */
export function TopBar({ title, children, testId }: { title: string; children?: ReactNode; testId?: string }) {
  return (
    <header data-box="topbar" data-testid={testId ?? "topbar"}
      className="sticky top-0 z-20 border-b border-line bg-bg">
      <div className="mx-auto flex min-h-16 max-w-[1800px] flex-wrap items-center gap-x-6 gap-y-3 px-8 py-3.5">
        <h1 className="mr-auto whitespace-nowrap text-lg font-semibold tracking-tight">{title}</h1>
        {children && <div className="flex flex-wrap items-center gap-3">{children}</div>}
      </div>
    </header>
  );
}

export function PageBody({ children, className }: { children: ReactNode; className?: string }) {
  return <main className={cn("mx-auto flex max-w-[1800px] flex-col gap-6 px-8 pb-12 pt-6", className)}>{children}</main>;
}
