// App-wide state: the chosen experiment and target (one pair per page, Results and Live search,
// each opening on PAGE_DEFAULTS), the Time | Distances switch (shared), the exports, the
// server's engine state and the live answers.
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type Dispatch, type ReactNode, type SetStateAction } from "react";
import type { Doc, GroupsDoc, Live, LiveAnswer, ServerState } from "./types";
import { EXPERIMENTS, PAGE_DEFAULTS, responseReason, type Mode, type PageScope } from "./data";
import { useRoute } from "./router";

const docs = new Map<string, Doc>();
async function fetchDoc(name: string): Promise<Doc> {
  const hit = docs.get(name);
  if (hit) return hit;
  const res = await fetch(`/data/${name}.json`);
  if (!res.ok) throw new Error(await responseReason(res, `HTTP ${res.status} for ${name}`));
  const doc = (await res.json()) as Doc;
  if (doc.meta.experiment !== name) throw new Error("The export belongs to a different experiment.");
  docs.set(name, doc);
  return doc;
}

export type EngineState = "off" | "idle" | "loading" | "ready" | "error";

interface Store {
  exports: string[] | null;
  exp: string;
  setExp: (id: string) => void;
  target: string;
  setTarget: (t: string) => void;
  mode: Mode;
  setMode: Dispatch<SetStateAction<Mode>>;
  resultsOnly: Record<string, {sibling: string; note?: string}>;
  catalogError: string;
  server: ServerState | null;
  engine: EngineState;
  engineError: string | null;
  ensureLoaded: () => void;
  /** The engine state of any experiment (the graph menu's dots). */
  engineOf: (id: string) => "ready" | "loading" | "idle";
  /** This experiment's engine info (half-B indices, capabilities), once it is ready. */
  info: ServerState["info"];
  live: Map<string, Live>;
  ask: (target: string, query: number | string, stillWanted?: () => boolean) => void;
  liveKey: (target: string, query: number | string) => string;
}

const Ctx = createContext<Store | null>(null);

export function StoreProvider({ children }: { children: ReactNode }) {
  const [exports, setExports] = useState<string[] | null>(null);
  // Results reads its own pair; every other page (Live search, and the engine dot in the rail)
  // reads Live search's.
  const { path } = useRoute();
  const scope: PageScope = path === "/results" ? "results" : "live";
  const [selections, setSelections] = useState<Record<PageScope, {exp: string; target: string}>>(() => ({
    results: {...PAGE_DEFAULTS.results}, live: {...PAGE_DEFAULTS.live},
  }));
  const {exp, target} = selections[scope];
  const setTarget = useCallback((t: string) => setSelections(s => ({...s, [scope]: {...s[scope], target: t}})), [scope]);
  const [mode, setMode] = useState<Mode>("time");
  const [resultsOnly, setResultsOnly] = useState<Store["resultsOnly"]>({});
  const [catalogError, setCatalogError] = useState("");
  const [server, setServer] = useState<ServerState | null>(null);
  const [serverOff, setServerOff] = useState(false);
  const [loadAttempt, setLoadAttempt] = useState<{exp: string; httpError?: string} | null>(null);
  const [loadRequestPending, setLoadRequestPending] = useState(false);
  const posting = useRef(false);
  const polled = useRef(0);
  const [live, setLive] = useState<Map<string, Live>>(new Map());
  const asked = useRef(new Set<string>());
  const queue = useRef<Promise<void>>(Promise.resolve());

  useEffect(() => {
    const abort = new AbortController();
    async function loadCatalog() {
      try {
        const response = await fetch("/data/index.json", {signal: abort.signal});
        if (!response.ok) throw new Error(await responseReason(response, `HTTP ${response.status}`));
        const catalog = await response.json();
        if (!Array.isArray(catalog.exports)) throw new Error("Missing export list.");
        if (abort.signal.aborted) return;
        setResultsOnly(catalog.results_only ?? {});
        setExports(catalog.exports);
        const first = EXPERIMENTS.find(graph => catalog.exports.includes(graph.id));
        if (first) setSelections(s => Object.fromEntries(Object.entries(s).map(([page, pick]) =>
          [page, catalog.exports.includes(pick.exp) ? pick : {...pick, exp: first.id}])) as typeof s);
      } catch (error) {
        if (!abort.signal.aborted) setCatalogError(`Export catalog unavailable. ${error instanceof Error ? error.message : error}`);
      }
    }
    void loadCatalog();
    return () => abort.abort();
  }, []);

  const poll = useCallback(async () => {
    const seq = ++polled.current;
    try {
      const res = await fetch("/api/experiments");
      if (!res.ok) throw new Error(String(res.status));
      const state: ServerState = await res.json();
      if (seq !== polled.current) return;
      setServer(state);
      setServerOff(false);
    } catch {
      if (seq === polled.current) setServerOff(true);
    }
  }, []);
  useEffect(() => { poll(); }, [poll]);
  const busy = !!server?.loading || !!server?.queued?.length;
  useEffect(() => {
    if (!busy) return;
    const id = window.setInterval(poll, 600);
    return () => window.clearInterval(id);
  }, [busy, poll]);

  // Several experiments can be ready at once (HNSW and NSG stay loaded); older servers only
  // report the one loaded.
  const isReady = useCallback((id: string) => !!server && (server.ready ? server.ready.includes(id) : server.loaded === id), [server]);
  const isLoading = useCallback((id: string) => !!server && (server.loading === id || !!server.queued?.includes(id)), [server]);
  const engineError = (loadAttempt?.exp === exp ? loadAttempt.httpError : undefined)
    ?? server?.errors?.[exp] ?? (loadAttempt?.exp === exp && !server?.errors ? server?.error ?? null : null);
  const engine: EngineState = serverOff ? "off" : !server ? "idle"
    : isReady(exp) ? "ready"
    : engineError ? "error"
    : isLoading(exp) || loadAttempt?.exp === exp ? "loading" : "idle";
  const engineOf = useCallback((id: string) => isReady(id) ? "ready" as const : isLoading(id) ? "loading" as const : "idle" as const, [isReady, isLoading]);
  const info = server?.infos?.[exp] ?? (server?.info?.experiment === exp ? server.info : null);

  const ensureLoaded = useCallback(() => {
    if (serverOff || !server || isReady(exp) || isLoading(exp) || loadRequestPending || posting.current || loadAttempt?.exp === exp) return;
    if (!server.ready && server.loading) return;  // an older one-slot server loads one at a time
    const attempt = {exp};
    posting.current = true;
    setLoadRequestPending(true);
    ++polled.current;
    setLoadAttempt(attempt);
    async function load() {
      try {
        const res = await fetch("/api/load", {method: "POST", headers: {"Content-Type": "application/json"},
          body: JSON.stringify({experiment: exp})});
        const body = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(body.error ?? `HTTP ${res.status}`);
        // A one-slot server only says what it is loading; a resident-slot server lists the queue too.
        const accepted = body.ready ? body.ready.includes(exp) || body.loading === exp || body.queued?.includes(exp)
          : !(body.loading && body.loading !== exp);
        if (!accepted) setLoadAttempt(current => current === attempt ? null : current);
      } catch (e) {
        setLoadAttempt(current => current === attempt ? {...attempt, httpError: String((e as Error).message ?? e)} : current);
      } finally {
        await poll();
        posting.current = false;
        setLoadRequestPending(false);
      }
    }
    void load();
  }, [exp, server, serverOff, loadAttempt, loadRequestPending, poll, isReady, isLoading]);

  const liveKey = useCallback((t: string, q: number | string) => JSON.stringify([exp, t, q]), [exp]);

  // One request at a time (the server times one query at a time); each answer is stored
  // under the key it was asked for, whatever is shown by then. A queued request whose
  // `stillWanted` says no by its turn is dropped unsent, so it can be asked again later.
  const ask = useCallback((t: string, q: number | string, stillWanted?: () => boolean) => {
    const key = JSON.stringify([exp, t, q]);
    if (asked.current.has(key)) return;
    asked.current.add(key);
    const custom = typeof q === "string";
    const url = custom ? "/api/search" : `/api/query?exp=${exp}&target=${t}&query=${q}`;
    setLive((m) => new Map(m).set(key, { kind: "pending" }));
    queue.current = queue.current.then(async () => {
      if (stillWanted && !stillWanted()) {
        asked.current.delete(key);
        setLive((m) => { const n = new Map(m); n.delete(key); return n; });
        return;
      }
      let value: Live;
      try {
        const res = await fetch(url, custom ? {
          method: "POST", headers: {"Content-Type": "application/json"},
          body: JSON.stringify({experiment: exp, target: t, text: q}),
        } : undefined);
        const body = await res.json();
        if (res.ok) {
          const id = (body as LiveAnswer).identity;
          let matches = id?.experiment === exp && id.target === Number(t);
          if (custom) {
            const bytes = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(q));
            const digest = Array.from(new Uint8Array(bytes), b => b.toString(16).padStart(2, "0")).join("");
            matches &&= id.kind === "custom" && id.text_sha256 === digest;
          } else {
            matches &&= id.kind === "held_out" && id.test_index === q;
          }
          if (!matches) throw new Error("The server answered a different query or target.");
        }
        value = res.ok ? { kind: "ok", answer: body as LiveAnswer } : { kind: "error", error: body.error ?? String(res.status) };
        if (res.status === 409) await poll();
      } catch (e) {
        value = { kind: "error", error: String(e) };
      }
      asked.current.delete(key);
      setLive((m) => new Map(m).set(key, value));
    });
  }, [exp, poll]);

  const setExp = useCallback((id: string) => {
    setLoadAttempt(null);
    setSelections(s => ({...s, [scope]: {...s[scope], exp: id}}));
  }, [scope]);

  const value = useMemo<Store>(() => ({
    exports, resultsOnly, catalogError, exp, setExp, target, setTarget, mode, setMode,
    server, engine, engineError, ensureLoaded, engineOf, info, live, ask, liveKey,
  }), [exports, resultsOnly, catalogError, exp, setExp, target, setTarget, mode, server, engine, engineError, ensureLoaded, engineOf, info, live, ask, liveKey]);
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useStore(): Store {
  const s = useContext(Ctx);
  if (!s) throw new Error("useStore outside StoreProvider");
  return s;
}

/** Load the recorded resources for the experiment actually displayed by this page. */
export function useExperimentData(exp: string | undefined) {
  const {exports, catalogError} = useStore();
  const [exportFile, setExportFile] = useState<{exp: string; doc?: Doc; error?: string}>();
  useEffect(() => {
    if (!exp || !exports?.includes(exp)) return;
    let active = true;
    fetchDoc(exp).then(doc => {
      if (active) setExportFile({exp, doc});
    }).catch(error => {
      if (active) setExportFile({exp, error: `Export unavailable. ${error instanceof Error ? error.message : error}`});
    });
    return () => { active = false; };
  }, [exp, exports]);

  const [groupFile, setGroupFile] = useState<{exp: string; data?: GroupsDoc | null; error?: string; missingReason?: string}>();
  useEffect(() => {
    if (!exp) return;
    const abort = new AbortController();
    async function load(exp: string) {
      try {
        const res = await fetch(`/data/groups/${exp}.json`, {signal: abort.signal});
        if (abort.signal.aborted) return;
        if (!res.ok) {
          const reason = await responseReason(res, `Group export returned HTTP ${res.status}`);
          if (!abort.signal.aborted) setGroupFile(res.status === 404
            ? {exp, data: null, missingReason: reason}
            : {exp, error: reason});
          return;
        }
        const data: GroupsDoc = await res.json();
        if (data.schema !== "bb.groups/1" || data.meta.experiment !== exp) throw new Error("Unexpected group export");
        if (!abort.signal.aborted) setGroupFile({exp, data});
      } catch (e) {
        if (!abort.signal.aborted) setGroupFile({exp, error: String(e)});
      }
    }
    void load(exp);
    return () => abort.abort();
  }, [exp]);

  const currentExport = exportFile?.exp === exp ? exportFile : undefined;
  const currentGroups = groupFile?.exp === exp ? groupFile : undefined;
  return {
    doc: currentExport?.doc ?? null,
    docError: catalogError || (exp && exports && !exports.includes(exp) ? `Unavailable. ${exp} has no export.` : currentExport?.error ?? ""),
    groups: currentGroups?.data,
    groupsError: currentGroups?.error ?? "",
    groupsMissingReason: currentGroups?.missingReason,
  };
}

/** Page keys (ignored while typing in a field or with a modifier). */
export function useKeys(onKey: (key: string) => void) {
  useEffect(() => {
    const on = (ev: KeyboardEvent) => {
      if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
      const el = document.activeElement as HTMLElement | null;
      if (el instanceof HTMLSelectElement || el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement) return;
      // An open select's list keeps its own keys; a closed select trigger passes shortcuts on.
      if (el?.closest?.('[role="listbox"]') || (el?.getAttribute?.("role") === "combobox" && el.getAttribute("aria-expanded") === "true")) return;
      onKey(ev.key.toLowerCase());
    };
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, [onKey]);
}
