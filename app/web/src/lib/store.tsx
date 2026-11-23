// App-wide state: the chosen experiment, target and Time | Distances switch (shared by
// every page), the exports, the server's engine state and the live answers.
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type Dispatch, type ReactNode, type SetStateAction } from "react";
import type { Doc, GroupsDoc, Live, LiveAnswer, ServerState } from "./types";
import type { Mode } from "./data";

const docs = new Map<string, Doc>();
async function fetchDoc(name: string): Promise<Doc> {
  const hit = docs.get(name);
  if (hit) return hit;
  const res = await fetch(`/data/${name}.json`);
  if (!res.ok) throw new Error(`/data/${name}.json: ${res.status}`);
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
  doc: Doc | null;
  groups: GroupsDoc | null | undefined;
  groupsError: string;
  docError: string;
  server: ServerState | null;
  engine: EngineState;
  engineError: string | null;
  ensureLoaded: () => void;
  live: Map<string, Live>;
  ask: (target: string, query: number | string, stillWanted?: () => boolean) => void;
  liveKey: (target: string, query: number | string) => string;
}

const Ctx = createContext<Store | null>(null);

export function StoreProvider({ children }: { children: ReactNode }) {
  const [exports, setExports] = useState<string[] | null>(null);
  const [exp, setExpState] = useState("msmarco1m");
  const [target, setTarget] = useState("0.95");
  const [mode, setMode] = useState<Mode>("time");
  const [doc, setDoc] = useState<Doc | null>(null);
  const [docError, setDocError] = useState("");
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
    fetch("/data/index.json").then((r) => r.json()).then((j: { exports: string[] }) => {
      setExports(j.exports);
      if (!j.exports.includes("msmarco1m") && j.exports.length) setExpState(j.exports[0]);
    }).catch((e) => setDocError(String(e)));
  }, []);

  useEffect(() => {
    if (!exports) return;
    if (!exports.includes(exp)) { setDoc(null); setDocError(`${exp} has no export`); return; }
    let on = true;
    setDocError("");
    fetchDoc(exp).then((d) => on && setDoc(d)).catch((e) => on && setDocError(String(e)));
    return () => { on = false; };
  }, [exp, exports]);

  const [groupFile, setGroupFile] = useState<{exp: string; data?: GroupsDoc | null; error?: string}>();
  useEffect(() => {
    const abort = new AbortController();
    async function load() {
      try {
        const res = await fetch(`/data/groups/${exp}.json`, {signal: abort.signal});
        if (abort.signal.aborted) return;
        if (res.status === 404) { setGroupFile({exp, data: null}); return; }
        if (!res.ok) throw new Error(`Group export returned HTTP ${res.status}`);
        const data: GroupsDoc = await res.json();
        if (data.schema !== "bb.groups/1" || data.meta.experiment !== exp) throw new Error("Unexpected group export");
        if (!abort.signal.aborted) setGroupFile({exp, data});
      } catch (e) {
        if (!abort.signal.aborted) setGroupFile({exp, error: String(e)});
      }
    }
    load();
    return () => abort.abort();
  }, [exp]);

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
  useEffect(() => {
    if (!server?.loading) return;
    const id = window.setInterval(poll, 600);
    return () => window.clearInterval(id);
  }, [server?.loading, poll]);

  const engineError = loadAttempt?.exp === exp
    ? loadAttempt.httpError ?? server?.error ?? null : null;
  const engine: EngineState = serverOff ? "off" : !server ? "idle"
    : engineError ? "error"
    : server.loaded === exp ? "ready"
    : server.loading ? "loading"
    : loadAttempt?.exp === exp ? "loading" : "idle";

  const ensureLoaded = useCallback(() => {
    if (serverOff || !server || server.loaded === exp || server.loading || loadRequestPending || posting.current || loadAttempt?.exp === exp) return;
    const attempt = {exp};
    posting.current = true;
    setLoadRequestPending(true);
    ++polled.current;
    // A previous load's error and cache probe may still be in the last snapshot.
    setServer(state => state && {...state, loaded: null, info: null, error: null, progress: ""});
    setLoadAttempt(attempt);
    async function load() {
      try {
        const res = await fetch("/api/load", {method: "POST", headers: {"Content-Type": "application/json"},
          body: JSON.stringify({experiment: exp})});
        const body = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(body.error ?? `HTTP ${res.status}`);
        if (body.loading && body.loading !== exp) {
          setLoadAttempt(current => current === attempt ? null : current);
        }
      } catch (e) {
        setLoadAttempt(current => current === attempt ? {...attempt, httpError: String((e as Error).message ?? e)} : current);
      } finally {
        await poll();
        posting.current = false;
        setLoadRequestPending(false);
      }
    }
    void load();
  }, [exp, server, serverOff, loadAttempt, loadRequestPending, poll]);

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
    setDocError("");
    setExpState(id);
  }, []);

  const value = useMemo<Store>(() => ({
    exports, exp, setExp, target, setTarget, mode, setMode, doc: doc?.meta.experiment === exp ? doc : null,
    groups: groupFile?.exp === exp ? groupFile.data : undefined, groupsError: groupFile?.exp === exp ? groupFile.error ?? "" : "",
    docError, server, engine, engineError, ensureLoaded, live, ask, liveKey,
  }), [exports, exp, setExp, target, mode, doc, groupFile, docError, server, engine, engineError, ensureLoaded, live, ask, liveKey]);
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useStore(): Store {
  const s = useContext(Ctx);
  if (!s) throw new Error("useStore outside StoreProvider");
  return s;
}

/** Page keys (ignored while typing in a field or with a modifier). */
export function useKeys(onKey: (key: string) => void) {
  useEffect(() => {
    const on = (ev: KeyboardEvent) => {
      if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
      const el = document.activeElement;
      if (el instanceof HTMLSelectElement || el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement || (el as HTMLElement | null)?.getAttribute?.("role") === "combobox") return;
      onKey(ev.key.toLowerCase());
    };
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, [onKey]);
}
