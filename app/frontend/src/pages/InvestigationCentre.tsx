import { useState } from "react";
import { Link } from "react-router-dom";

import {
  ApiError,
  getAlerts,
  updateReview,
  type Alert,
  type ReviewStatus,
} from "../api";
import {
  Card,
  ErrorNote,
  RiskBadge,
  Spinner,
  StatusBadge,
  formatNumber,
  useApi,
} from "../components/ui";

const PAGE_SIZE = 25;

/** Review-status actions allowed from each state (mirrors the backend workflow). */
const NEXT_ACTIONS: Record<ReviewStatus, { to: ReviewStatus; label: string }[]> = {
  NEW: [{ to: "IN_REVIEW", label: "Start review" }],
  IN_REVIEW: [
    { to: "CLEARED", label: "Clear" },
    { to: "CONFIRMED_FRAUD", label: "Confirm fraud" },
  ],
  CLEARED: [],
  CONFIRMED_FRAUD: [],
};

/**
 * Investigation centre (brief §437): the alert queue with filters and the
 * review workflow. Every transition is validated server-side (409 on
 * illegal moves) — the UI only offers legal next steps.
 */
export default function InvestigationCentre() {
  const [riskFilter, setRiskFilter] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [offset, setOffset] = useState(0);
  const [selected, setSelected] = useState<Alert | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const alerts = useApi(
    `alerts:${riskFilter}:${statusFilter}:${offset}`,
    () =>
      getAlerts({
        risk_category: riskFilter,
        review_status: statusFilter,
        limit: PAGE_SIZE,
        offset,
      }),
  );

  async function applyReview(alert: Alert, to: ReviewStatus) {
    setActionError(null);
    try {
      const updated = await updateReview(alert.alert_id, to);
      setSelected(updated);
      alerts.reload();
    } catch (err) {
      setActionError(err instanceof ApiError ? err.message : "Review update failed.");
    }
  }

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-slate-100">Investigation centre</h1>
        <p className="mt-1 text-sm text-slate-400">
          High-risk predictions awaiting review. Transitions follow the workflow{" "}
          <span className="font-mono text-slate-300">
            NEW → IN_REVIEW → CLEARED | CONFIRMED_FRAUD
          </span>
          .
        </p>
      </header>

      <Card>
        <div className="flex flex-wrap items-end gap-4">
          <label className="text-sm">
            <span className="mb-1 block text-xs text-slate-500 uppercase">Risk</span>
            <select
              value={riskFilter}
              onChange={(event) => {
                setRiskFilter(event.target.value);
                setOffset(0);
              }}
              className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-200"
            >
              <option value="">All</option>
              <option value="HIGH">HIGH</option>
              <option value="MEDIUM">MEDIUM</option>
              <option value="LOW">LOW</option>
            </select>
          </label>
          <label className="text-sm">
            <span className="mb-1 block text-xs text-slate-500 uppercase">Review status</span>
            <select
              value={statusFilter}
              onChange={(event) => {
                setStatusFilter(event.target.value);
                setOffset(0);
              }}
              className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-200"
            >
              <option value="">All</option>
              <option value="NEW">NEW</option>
              <option value="IN_REVIEW">IN_REVIEW</option>
              <option value="CLEARED">CLEARED</option>
              <option value="CONFIRMED_FRAUD">CONFIRMED_FRAUD</option>
            </select>
          </label>
          <p className="ml-auto text-sm text-slate-500">
            {alerts.data ? `${formatNumber(alerts.data.total)} alerts` : ""}
          </p>
        </div>
      </Card>

      {actionError ? <ErrorNote message={actionError} /> : null}

      <div className="grid gap-6 xl:grid-cols-3">
        <Card title="Alert queue" className="xl:col-span-2">
          {alerts.loading ? (
            <Spinner label="Loading alerts…" />
          ) : alerts.error ? (
            <ErrorNote message={alerts.error} />
          ) : !alerts.data || alerts.data.alerts.length === 0 ? (
            <p className="text-sm text-slate-500">No alerts match the current filters.</p>
          ) : (
            <>
              <table className="w-full text-sm">
                <thead>
                  <tr className="text-left text-xs text-slate-500 uppercase">
                    <th className="pb-2 font-medium">Transaction</th>
                    <th className="pb-2 text-right font-medium">Score</th>
                    <th className="pb-2 font-medium">Risk</th>
                    <th className="pb-2 font-medium">Status</th>
                    <th className="pb-2 font-medium">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {alerts.data.alerts.map((alert) => (
                    <tr
                      key={alert.alert_id}
                      className={`cursor-pointer border-t border-slate-800/60 ${
                        selected?.alert_id === alert.alert_id ? "bg-sky-500/5" : ""
                      }`}
                      onClick={() => setSelected(alert)}
                    >
                      <td className="py-2.5 font-mono text-slate-300">{alert.transaction_id}</td>
                      <td className="py-2.5 text-right text-slate-300">
                        {(alert.fraud_score * 100).toFixed(1)}%
                      </td>
                      <td className="py-2.5">
                        <RiskBadge risk={alert.risk_category} />
                      </td>
                      <td className="py-2.5">
                        <StatusBadge status={alert.review_status} />
                      </td>
                      <td className="py-2.5">
                        <div className="flex gap-2" onClick={(event) => event.stopPropagation()}>
                          {NEXT_ACTIONS[alert.review_status].map((action) => (
                            <button
                              key={action.to}
                              onClick={() => void applyReview(alert, action.to)}
                              className="rounded border border-slate-700 px-2 py-1 text-xs text-slate-300 transition-colors hover:border-sky-500 hover:text-sky-300"
                            >
                              {action.label}
                            </button>
                          ))}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <div className="mt-4 flex items-center justify-between text-sm">
                <button
                  disabled={offset === 0}
                  onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
                  className="rounded border border-slate-700 px-3 py-1 text-slate-300 disabled:opacity-40"
                >
                  ← Prev
                </button>
                <span className="text-slate-500">
                  {offset + 1}–{Math.min(offset + PAGE_SIZE, alerts.data.total)} of{" "}
                  {formatNumber(alerts.data.total)}
                </span>
                <button
                  disabled={offset + PAGE_SIZE >= alerts.data.total}
                  onClick={() => setOffset(offset + PAGE_SIZE)}
                  className="rounded border border-slate-700 px-3 py-1 text-slate-300 disabled:opacity-40"
                >
                  Next →
                </button>
              </div>
            </>
          )}
        </Card>

        <Card title="Alert detail" subtitle={selected ? selected.alert_id : "Select an alert"}>
          {!selected ? (
            <p className="text-sm text-slate-500">
              Pick an alert from the queue to see its evidence and neighbours.
            </p>
          ) : (
            <div className="space-y-4 text-sm">
              <div className="flex items-center justify-between">
                <span className="font-mono text-slate-300">{selected.transaction_id}</span>
                <RiskBadge risk={selected.risk_category} />
              </div>
              <p className="text-slate-400">
                score {(selected.fraud_score * 100).toFixed(2)}% · threshold{" "}
                {selected.threshold.toFixed(4)} · <StatusBadge status={selected.review_status} />
              </p>
              <div className="flex gap-4">
                <Link
                  to={`/graph?tx=${selected.transaction_id}`}
                  className="text-sky-400 hover:text-sky-300"
                >
                  Graph →
                </Link>
                <Link
                  to={`/score?tx=${selected.transaction_id}`}
                  className="text-slate-400 hover:text-slate-300"
                >
                  Score details →
                </Link>
              </div>
              <div>
                <p className="mb-2 text-xs text-slate-500 uppercase">
                  Evidence ({selected.evidence.length})
                </p>
                {selected.evidence.length === 0 ? (
                  <p className="text-slate-500">No evidence stored with this alert.</p>
                ) : (
                  <ul className="space-y-2">
                    {selected.evidence.map((item) => (
                      <li key={item.evidence_id} className="rounded border border-slate-800 p-2">
                        <p className="font-mono text-xs text-sky-300">{item.evidence_type}</p>
                        <p className="mt-1 text-xs text-slate-300">{item.description}</p>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}