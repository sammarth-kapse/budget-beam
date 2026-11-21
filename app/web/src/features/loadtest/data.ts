import { useEffect, useState } from "react";

export interface Method {
  id: string;
  label: string;
  reason: string | null;
  tuned: boolean;
}
export type Percentile = "p50" | "p95" | "p99";
export type Metric = `latency_ms_${Percentile}` | "recall_mean" | "recall_gap_vs_fixed";
export type Point = Record<Metric, number | null> & {
  load?: number;
  clients?: number;
  overloaded: boolean | null;
  overloaded_repeats: number | null;
  repeats: number;
  reasons: Record<string, string>;
};
export interface Loop {
  label: string;
  series: Record<string, Point[]>;
}
export interface Measurement {
  graph: string;
  experiment: string;
  target: number;
  workers: number;
  methods: Method[];
  open_loop: Loop & {levels: number[]};
}
export interface Run extends Measurement {
  run_id: string;
  labels: Record<string, string>;
  status: string;
  status_reason: string | null;
  ratios: {note: string; capacity_vs_fixed: Record<string, {value: number | null; reason: string | null}>};
  capacity: Record<string, {median_per_s: number | null; comparable: boolean; comparable_reason: string | null; reason: string | null}>;
  closed_loop: Loop & {clients: number[]; note: string; reason?: string};
  overload_rule: {rule: string};
  live?: {machine_looked_busy: boolean; busy_because: string[]};
}
export interface Recorded extends Measurement {
  fixed_capacity_per_s: number;
  closed_loop_reason: string;
}
export interface Job {
  job: string;
  experiment: string;
  label: string;
  status: "queued" | "running" | "complete" | "failed" | "stopped";
  reason: string | null;
  phase: string;
  progress: number;
  stop_requested: boolean;
  result: Run | null;
}
export interface Listing {
  exp: string;
  run_id: string;
  status: string;
  status_reason: string | null;
  default: boolean;
}
export const root = "/api/loadtest";
export class HttpError extends Error {
  constructor(readonly status: number, message: string) { super(`HTTP ${status} · ${message}`); }
}
export async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new HttpError(response.status, body.error ?? response.statusText);
  }
  return response.json();
}
export function useResource<T>(url: string | undefined) {
  const [state, setState] = useState<{url: string; data?: T; error?: string}>();
  useEffect(() => {
    if (!url) return;
    const controller = new AbortController();
    request<T>(url, {signal: controller.signal}).then(data => {
      if (!controller.signal.aborted) setState({url, data});
    }).catch(error => {
      if (!controller.signal.aborted) setState({url, error: String(error)});
    });
    return () => controller.abort();
  }, [url]);
  return state?.url === url ? state : undefined;
}
