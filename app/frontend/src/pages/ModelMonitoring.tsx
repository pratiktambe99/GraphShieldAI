import { getMetrics } from "../api";
import {
  Card,
  ErrorNote,
  Kpi,
  Spinner,
  formatNumber,
  formatPercent,
  useApi,
} from "../components/ui";

/**
 * Model monitoring screen (brief §437): served model identity, the frozen
 * threshold with its provenance, per-split score distribution and alert-queue
 * state — all from /models and /metrics.
 */
export default function ModelMonitoring() {
  const metrics = useApi("metrics", getMetrics);

  if (metrics.loading) return <Spinner label="Loading model monitoring…" />;
  if (metrics.error) return <ErrorNote message={metrics.error} />;
  if (!metrics.data) return null;

  const { model, scores, alerts } = metrics.data;

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-slate-100">Model monitoring</h1>
        <p className="mt-1 text-sm text-slate-400">
          What is served right now — identity, threshold provenance and live distributions.
        </p>
      </header>

      <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
        <Kpi label="Model" value={model.model_name} hint={`version ${model.model_version}`} />
        <Kpi
          label="Frozen threshold"
          value={model.threshold.toFixed(4)}
          hint="selected on the validation split at training time"
        />
        <Kpi label="Features" value={formatNumber(model.feature_count)} hint={`device ${model.device}`} />
        <Kpi
          label="Scored transactions"
          value={formatNumber(scores.total_transactions)}
          hint={`as of ${metrics.data.generated_at.slice(0, 19).replace("T", " ")}`}
        />
      </div>

      <div className="grid gap-6 xl:grid-cols-2">
        <Card
          title="Split provenance"
          subtitle="Point-in-time snapshots — no future data leaks into any split"
        >
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left text-xs text-slate-500 uppercase">
                <th className="pb-2 font-medium">Split</th>
                <th className="pb-2 font-medium">Cutoff</th>
                <th className="pb-2 text-right font-medium">Transactions</th>
                <th className="pb-2 text-right font-medium">High</th>
                <th className="pb-2 text-right font-medium">Medium</th>
                <th className="pb-2 text-right font-medium">Low</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(model.splits).map(([split, info]) => {
                const summary = scores.splits[split];
                return (
                  <tr key={split} className="border-t border-slate-800/60">
                    <td className="py-2 text-slate-200 capitalize">{split}</td>
                    <td className="py-2 font-mono text-xs text-slate-400">{info.cutoff}</td>
                    <td className="py-2 text-right text-slate-300">
                      {formatNumber(info.transactions)}
                    </td>
                    {summary ? (
                      <>
                        <td className="py-2 text-right text-red-400">{formatNumber(summary.high)}</td>
                        <td className="py-2 text-right text-amber-400">
                          {formatNumber(summary.medium)}
                        </td>
                        <td className="py-2 text-right text-emerald-400">
                          {formatNumber(summary.low)}
                        </td>
                      </>
                    ) : (
                      <td colSpan={3} className="py-2 text-right text-slate-600">
                        —
                      </td>
                    )}
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="mt-3 text-xs text-slate-500">
            Serving uses the same versioned preprocessing as training; the threshold above is the
            frozen value from <span className="font-mono">gnn_metrics.json</span>.
          </p>
        </Card>

        <Card title="Alert queue state" subtitle="Counts by risk band and review status">
          <div className="space-y-6">
            <div>
              <p className="mb-2 text-xs text-slate-500 uppercase">By risk</p>
              <div className="grid grid-cols-3 gap-3">
                {Object.entries(alerts.by_risk).map(([risk, count]) => (
                  <div key={risk} className="rounded-lg border border-slate-800 p-3 text-center">
                    <p className="text-xl font-semibold text-slate-100">{formatNumber(count)}</p>
                    <p className="text-xs text-slate-500">{risk}</p>
                  </div>
                ))}
              </div>
            </div>
            <div>
              <p className="mb-2 text-xs text-slate-500 uppercase">By review status</p>
              <div className="grid grid-cols-2 gap-3">
                {Object.entries(alerts.by_review_status).map(([status, count]) => (
                  <div key={status} className="rounded-lg border border-slate-800 p-3 text-center">
                    <p className="text-xl font-semibold text-slate-100">{formatNumber(count)}</p>
                    <p className="text-xs text-slate-500">{status.replace("_", " ").toLowerCase()}</p>
                  </div>
                ))}
              </div>
            </div>
            <p className="text-xs text-slate-500">
              Medium-band fraction target: {formatPercent(model.medium_fraction, 0)} of scored
              transactions (risk-band config).
            </p>
          </div>
        </Card>
      </div>
    </div>
  );
}