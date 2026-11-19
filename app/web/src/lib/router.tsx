// A small client-side router: five pages, history API, no dependency.
import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";

export const PAGES = ["/", "/results", "/live", "/load-test", "/lab"] as const;
export type PagePath = (typeof PAGES)[number];

const Ctx = createContext<{ path: PagePath; go: (p: PagePath) => void }>({ path: "/", go: () => {} });

const parse = (p: string): PagePath => ((PAGES as readonly string[]).includes(p.replace(/\/$/, "") || "/") ? (p.replace(/\/$/, "") || "/") as PagePath : "/");

export function Router({ children }: { children: ReactNode }) {
  const [path, setPath] = useState<PagePath>(() => parse(window.location.pathname));
  useEffect(() => {
    const on = () => setPath(parse(window.location.pathname));
    window.addEventListener("popstate", on);
    return () => window.removeEventListener("popstate", on);
  }, []);
  const go = useCallback((p: PagePath) => {
    if (p !== window.location.pathname) window.history.pushState(null, "", p);
    setPath(p);
    window.scrollTo(0, 0);
  }, []);
  return <Ctx.Provider value={{ path, go }}>{children}</Ctx.Provider>;
}

export const useRoute = () => useContext(Ctx);
