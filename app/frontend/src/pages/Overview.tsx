import { Link } from "react-router-dom";

import { getAlerts, getHealth, getMetrics } from "../api";
import { Card, ErrorNote, Kpi, Spinner, formatNumber, useApi } from "../components/ui";

/**
 * Overview screen (brief §436): live KPIs from /metrics and /health plus a
 * preview of the newest alerts. No static numbers — everything is API data.
 */
export default function Overview() {
  const metrics = useApi("metrics", getMetrics);
  const health = useApi("health", getHealth);

  if (metrics.loading) return <Spinner label="Loading overview…" />;
  if (metrics.error) return <ErrorNote message={metrics.error} />;
  if (!metrics.data) return null;

  const { scores, alerts, model } = metrics.data;

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-slate-100">Overview</h1>
        <p className="mt-1 text-sm text-slate-400">
          Serving state at a glance — all values come from the API.
          {health.data ? ` API up for ${Math.round(health.data.uptime_seconds)}s.` : ""}
        </p>
      </header>

      <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
        <Kpi
          label="Transactions scored"
          value={formatNumber(scores.total_transactions)}
          hint={`model ${model.model_name} v${model.model_version}`}
        />
        <Kpi label="Alerts in queue" value={formatNumber(alerts.total)} hint="high-risk predictions" />
        <Kpi
          label="High risk"
          value={formatNumber(alerts.by_risk.HIGH ?? 0)}
          hint={`threshold ${model.threshold.toFixed(3)}`}
        />
        <Kpi
          label="Features"
          value={formatNumber(model.feature_count)}
          hint={`device ${model.device}`}
        />
      </div>

      <div className="grid gap-6 xl:grid-cols-2">
        <Card title="Score distribution" subtitle="Per-split band counts from the served model">
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left text-xs text-slate-500 uppercase">
                <th className="pb-2 font-medium">Split</th>
                <th className="pb-2 text-right font-medium">Transactions</th>
                <th className="pb-2 text-right font-medium">High</th>
                <th className="pb-2 text-right font-medium">Medium</th>
                <th className="pb-2 text-right font-medium">Low</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(scores.splits).map(([split, summary]) => (
                <tr key={split} className="border-t border-slate-800/60">
                  <td className="py-2 text-slate-200 capitalize">{split}</td>
                  <td className="py-2 text-right text-slate-300">
                    {formatNumber(summary.transactions)}
                  </td>
                  <td className="py-2 text-right text-red-400">{formatNumber(summary.high)}</td>
                  <td className="py-2 text-right text-amber-400">{formatNumber(summary.medium)}</td>
                  <td className="py-2 text-right text-emerald-400">{formatNumber(summary.low)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>

        <Card title="Alert queue" subtitle="Newest high-risk predictions">
          <AlertPreview />
        </Card>
      </div>
    </div>
  );
}

function AlertPreview() {
  const alerts = useApi("preview-alerts", () => getAlerts({ limit: 5 }));
  if (alerts.loading) return <Spinner label="Loading alerts…" />;
  if (alerts.error) return <ErrorNote message={alerts.error} />;
  if (!alerts.data || alerts.data.alerts.length === 0) {
    return <p className="text-sm text-slate-500">No alerts in the queue.</p>;
  }
  return (
    <ul className="space-y-2">
      {alerts.data.alerts.map((alert) => (
        <li
          key={alert.alert_id}
          className="flex items-center justify-between rounded-lg border border-slate-800/60 px-3 py-2 text-sm"
        >
          <span className="font-mono text-slate-300">{alert.transaction_id}</span>
          <span className="text-slate-400">{(alert.fraud_score * 100).toFixed(1)}%</span>
        </li>
      ))}
      <li className="pt-1 text-right">
        <Link to="/investigation" className="text-sm text-sky-400 hover:text-sky-300">
          Open investigation centre →
        </Link>
      </li>
    </ul>
  );
}