import { useEffect, useState } from "react";
import type { Overview } from "./types";

export function useOverview() {
  const [doc, setDoc] = useState<Overview>();
  const [error, setError] = useState("");
  useEffect(() => {
    const abort = new AbortController();
    async function read() {
      try {
        const response = await fetch("/api/overview", {signal: abort.signal});
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const overview: Overview = await response.json();
        if (!abort.signal.aborted) setDoc(overview);
      } catch (e) {
        if (!abort.signal.aborted) setError(`The records could not be read: ${e}`);
      }
    }
    void read();
    return () => abort.abort();
  }, []);
  return {doc, error};
}
