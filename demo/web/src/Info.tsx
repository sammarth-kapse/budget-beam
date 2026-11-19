import { useEffect, useRef } from "react";
import type { Doc, ServerState, Source } from "./types";
import { targetLabel } from "./data";

function sourcesOf(doc: Doc, target: string): Source[] {
  const rec = doc.targets[target].recorded;
  const all = [...rec.rows.flatMap((r) => r.sources), ...(rec.authors?.rows ?? []).flatMap((r) => r.sources)];
  const seen = new Set<string>();
  return all.filter((s) => s.found && !seen.has(s.path) && seen.add(s.path));
}

export function Info({ doc, target, server, onClose }: {
  doc: Doc; target: string; server: ServerState | null; onClose: () => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const away = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) onClose(); };
    window.addEventListener("mousedown", away);
    return () => window.removeEventListener("mousedown", away);
  }, [onClose]);
  const sources = sourcesOf(doc, target);
  return (
    <div className="info" ref={ref} role="dialog" aria-label="What is recorded and what is live" data-testid="info">
      <section>
        <h3>Left: live on this laptop</h3>
        <p>One held-out (half-B) query, searched by every method at its knob calibrated on half A.
          Stops, distances, recall and model calls come from the C++ policies; the live search must
          equal the replay stored in the export, or the server answers with an error, never a number.
          Live time is the median (p10–p90) of at least 100 runs of that one query per method, warm
          caches, on a machine that is not quiet. It is never placed on the right.</p>
        <h3>Right: recorded on a quiet machine</h3>
        <p>Copied field by field from committed records under <code>results/{doc.meta.experiment}/</code>:
          speedup at exactly {targetLabel(target)} mean recall over all {doc.meta.n.toLocaleString("en-US")} half-B
          queries, with its 95% interval. Tuned rows (hollow) were chosen on half A and timed in a separate
          quiet run (tuned/caps_timed), each over fixed ef in its own run; untimed ones keep their status
          and a counted ratio. The authors' code is
          compared only with its own plain HNSW: milliseconds are never compared across codebases.</p>
        <h3>Rules</h3>
        <ul>
          <li>One decision code path: no stop is re-implemented in Python or TypeScript.</li>
          <li>Knobs from half A, queries from half B; picks by the stored rule, ties by query index.</li>
          <li>Losses are drawn as losses; out-of-range and untimed rows stay, labelled.</li>
          <li>Never run during a quiet (timed) run.</li>
        </ul>
      </section>
      <section className="sources">
        <h3>Records at {targetLabel(target)} <span className="dim">(path · made at · committed in)</span></h3>
        <ul data-testid="info-sources">
          {sources.map((s) => (
            <li key={s.path}><code>{s.path.replace(/^results\/[^/]+\//, "")}</code>
              <span className="dim"> · {s.git_sha ?? "?"} · {s.committed_in ?? "not committed"}{s.uncommitted || s.git_dirty ? " · DIRTY" : ""}</span></li>
          ))}
        </ul>
        <p className="dim">Export made at {doc.meta.git_sha}{doc.meta.git_dirty ? " (dirty tree)" : ""} on {doc.meta.date}
          {server?.load_seconds ? ` · live engine loaded in ${server.load_seconds} s` : ""}.</p>
      </section>
      <button className="close" onClick={onClose} aria-label="Close">Close <kbd>Esc</kbd></button>
    </div>
  );
}
