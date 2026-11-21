import { useEffect, useState } from "react";

export interface Method {
  id: string;
  label: string;
  status: string;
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
  spread?: {latency_ms_p99: [number, number] | null};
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
  quiet: boolean;
  status_reason: string | null;
  ratios: {note: string; capacity_vs_fixed: Record<string, {value: number | null; reason: string | null}>};
  capacity: Record<string, {median_per_s: number | null; comparable: boolean; comparable_reason: string | null; reason: string | null}>;
  closed_loop: Loop & {clients: number[]; note: string};
  overload_rule: {rule: string};
}
export interface Recorded extends Measurement {
  fixed_capacity_per_s: number;
}
export interface Listing {
  exp: string;
  run_id: string;
  default: boolean;
}
export const root = "/api/loadtest";
async function request<T>(url: string, options: RequestInit): Promise<T> {
  const response = await fetch(url, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(`HTTP ${response.status} · ${body.error ?? response.statusText}`);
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
