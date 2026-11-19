// App-wide state: the chosen experiment, target and Time | Distances switch (shared by
// every page), the exports, the server's engine state and the live answers.
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type Dispatch, type ReactNode, type SetStateAction } from "react";
import type { Doc, Live, LiveAnswer, ServerState } from "./types";
import type { Mode } from "./data";

const docs = new Map<string, Doc>();
async function fetchDoc(name: string): Promise<Doc> {
  const hit = docs.get(name);
  if (hit) return hit;
  const res = await fetch(`/data/${name}.json`);
  if (!res.ok) throw new Error(`/data/${name}.json: ${res.status}`);
  const doc = (await res.json()) as Doc;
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
  docError: string;
  server: ServerState | null;
  engine: EngineState;
  ensureLoaded: () => void;
  live: Map<string, Live>;
  ask: (target: string, query: number) => void;
  liveKey: (target: string, query: number) => string;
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

  const poll = useCallback(async () => {
    try {
      const res = await fetch("/api/experiments");
      if (!res.ok) throw new Error(String(res.status));
      setServer((await res.json()) as ServerState);
      setServerOff(false);
    } catch {
      setServerOff(true);
    }
  }, []);
  useEffect(() => { poll(); }, [poll]);
  useEffect(() => {
    if (!server?.loading) return;
    const id = window.setInterval(poll, 600);
    return () => window.clearInterval(id);
  }, [server?.loading, poll]);

  const engine: EngineState = serverOff ? "off" : !server ? "idle"
    : server.loaded === exp ? "ready"
    : server.loading ? "loading"
    : server.error ? "error" : "idle";

  const ensureLoaded = useCallback(() => {
    if (serverOff || !server || server.loaded === exp || server.loading) return;
    fetch("/api/load", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ experiment: exp }) })
      .then(() => poll()).catch(() => setServerOff(true));
  }, [exp, server, serverOff, poll]);

  const liveKey = useCallback((t: string, q: number) => `${exp}|${t}|${q}`, [exp]);

  // One request at a time (the server times one query at a time); each answer is stored
  // under the key it was asked for, whatever is shown by then.
  const ask = useCallback((t: string, q: number) => {
    const key = `${exp}|${t}|${q}`;
    if (asked.current.has(key)) return;
    asked.current.add(key);
    const url = `/api/query?exp=${exp}&target=${t}&query=${q}`;
    queue.current = queue.current.then(async () => {
      setLive((m) => new Map(m).set(key, { kind: "pending" }));
      let value: Live;
      try {
        const res = await fetch(url);
        const body = await res.json();
        value = res.ok ? { kind: "ok", answer: body as LiveAnswer } : { kind: "error", error: body.error ?? String(res.status) };
        if (res.status === 409) asked.current.delete(key);
      } catch (e) {
        asked.current.delete(key);
        value = { kind: "error", error: String(e) };
      }
      setLive((m) => new Map(m).set(key, value));
    });
  }, [exp]);

  const setExp = useCallback((id: string) => setExpState(id), []);

  const value = useMemo<Store>(() => ({
    exports, exp, setExp, target, setTarget, mode, setMode, doc: doc?.meta.experiment === exp ? doc : null,
    docError, server, engine, ensureLoaded, live, ask, liveKey,
  }), [exports, exp, setExp, target, mode, doc, docError, server, engine, ensureLoaded, live, ask, liveKey]);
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
      if (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement || (el as HTMLElement | null)?.getAttribute?.("role") === "combobox") return;
      onKey(ev.key.toLowerCase());
    };
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, [onKey]);
}
