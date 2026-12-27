/**
 * Small shared UI pieces used by every screen. Pure presentation — every
 * value rendered here comes from props sourced by the API client.
 */

import { useCallback, useEffect, useRef, useState } from "react";

import type { RiskCategory, ReviewStatus } from "../api";

export function Card({
  title,
  subtitle,
  children,
  className = "",
}: {
  title?: string;
  subtitle?: string;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <section
      className={`rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-lg shadow-black/20 ${className}`}
    >
      {title ? (
        <header className="mb-4">
          <h2 className="text-sm font-semibold tracking-wide text-slate-100 uppercase">
            {title}
          </h2>
          {subtitle ? <p className="mt-1 text-xs text-slate-400">{subtitle}</p> : null}
        </header>
      ) : null}
      {children}
    </section>
  );
}

const RISK_STYLES: Record<RiskCategory, string> = {
  HIGH: "bg-red-500/15 text-red-400 ring-red-500/30",
  MEDIUM: "bg-amber-500/15 text-amber-400 ring-amber-500/30",
  LOW: "bg-emerald-500/15 text-emerald-400 ring-emerald-500/30",
};

export function RiskBadge({ risk }: { risk: RiskCategory | string | null }) {
  if (!risk) return <span className="text-slate-500">—</span>;
  const key = risk as RiskCategory;
  const style = RISK_STYLES[key] ?? "bg-slate-500/15 text-slate-400 ring-slate-500/30";
  return (
    <span className={`inline-block rounded-full px-2.5 py-0.5 text-xs font-semibold ring-1 ${style}`}>
      {risk}
    </span>
  );
}

const STATUS_STYLES: Record<ReviewStatus, string> = {
  NEW: "bg-slate-500/15 text-slate-300 ring-slate-500/30",
  IN_REVIEW: "bg-sky-500/15 text-sky-400 ring-sky-500/30",
  CLEARED: "bg-emerald-500/15 text-emerald-400 ring-emerald-500/30",
  CONFIRMED_FRAUD: "bg-red-500/15 text-red-400 ring-red-500/30",
};

export function StatusBadge({ status }: { status: ReviewStatus | string }) {
  const style =
    STATUS_STYLES[status as ReviewStatus] ?? "bg-slate-500/15 text-slate-400 ring-slate-500/30";
  return (
    <span className={`inline-block rounded-full px-2.5 py-0.5 text-xs font-semibold ring-1 ${style}`}>
      {status.replace("_", " ").toLowerCase()}
    </span>
  );
}

export function Spinner({ label = "Loading…" }: { label?: string }) {
  return (
    <div className="flex items-center gap-3 py-8 text-sm text-slate-400">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-slate-600 border-t-sky-400" />
      {label}
    </div>
  );
}

export function ErrorNote({ message }: { message: string }) {
  return (
    <div className="rounded-lg border border-red-500/30 bg-red-500/10 px-4 py-3 text-sm text-red-300">
      {message}
    </div>
  );
}

export function Kpi({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
      <p className="text-xs font-medium tracking-wide text-slate-400 uppercase">{label}</p>
      <p className="mt-1 text-2xl font-semibold text-slate-100">{value}</p>
      {hint ? <p className="mt-1 text-xs text-slate-500">{hint}</p> : null}
    </div>
  );
}

/**
 * Fetch-on-mount hook with loading/error state and manual reload.
 * `key` identifies the data: changing it re-runs the fetch. The fetcher
 * itself is held in a ref so a new closure every render does not refetch.
 */
export function useApi<T>(key: string, fetcher: () => Promise<T>) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const fetcherRef = useRef(fetcher);
  fetcherRef.current = fetcher;

  const reload = useCallback(() => {
    setLoading(true);
    setError(null);
    fetcherRef.current()
      .then((result) => setData(result))
      .catch((err: unknown) => setError(err instanceof Error ? err.message : String(err)))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    reload();
  }, [key, reload]);

  return { data, error, loading, reload };
}

export function formatNumber(value: number): string {
  return value.toLocaleString("en-US");
}

export function formatPercent(value: number, digits = 1): string {
  return `${(value * 100).toFixed(digits)}%`;
}