import { useState } from "react";
import { Link } from "react-router-dom";

import { scoreTransaction, type ScoreResponse } from "../api";
import { ApiError } from "../api";
import { Card, ErrorNote, RiskBadge, formatNumber } from "../components/ui";

/**
 * Transaction scoring screen (brief §436): POST /transactions/score for an
 * existing dataset transaction, showing the score, provenance and grounded
 * evidence. Caller-supplied labels are not part of the contract — the API
 * rejects them (see tests/api).
 */
export default function ScoreTransaction() {
  const [transactionId, setTransactionId] = useState("");
  const [result, setResult] = useState<ScoreResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  async function onSubmit(event: React.FormEvent) {
    event.preventDefault();
    const id = transactionId.trim();
    if (!id) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      setResult(await scoreTransaction(id));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Scoring failed unexpectedly.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-slate-100">Score transaction</h1>
        <p className="mt-1 text-sm text-slate-400">
          Score an existing dataset transaction. The PoC scores transactions that exist in the
          dataset — the graph model needs the transaction&apos;s real graph context, which
          arbitrary payloads cannot carry.
        </p>
      </header>

      <Card>
        <form className="flex gap-3" onSubmit={onSubmit}>
          <input
            value={transactionId}
            onChange={(event) => setTransactionId(event.target.value)}
            placeholder="Transaction id, e.g. TXN_000000001"
            className="w-80 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-200 placeholder-slate-600 focus:border-sky-500 focus:outline-none"
          />
          <button
            type="submit"
            disabled={loading || transactionId.trim() === ""}
            className="rounded-lg bg-sky-600 px-4 py-2 text-sm font-semibold text-white transition-colors hover:bg-sky-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? "Scoring…" : "Score"}
          </button>
        </form>
        {error ? (
          <div className="mt-4">
            <ErrorNote message={error} />
          </div>
        ) : null}
      </Card>

      {result ? <ScoreResult result={result} /> : null}
    </div>
  );
}

function ScoreResult({ result }: { result: ScoreResponse }) {
  return (
    <div className="grid gap-6 xl:grid-cols-3">
      <Card title="Result" className="xl:col-span-1">
        <div className="space-y-4">
          <div>
            <p className="text-4xl font-bold text-slate-100">
              {(result.fraud_score * 100).toFixed(2)}%
            </p>
            <p className="mt-1 text-xs text-slate-500">fraud score</p>
          </div>
          <div className="flex items-center gap-2">
            <RiskBadge risk={result.risk_category} />
            {result.requires_investigation ? (
              <span className="text-xs text-amber-400">requires investigation</span>
            ) : (
              <span className="text-xs text-slate-500">no investigation required</span>
            )}
          </div>
          <dl className="space-y-2 border-t border-slate-800 pt-4 text-sm">
            <div className="flex justify-between">
              <dt className="text-slate-500">Model</dt>
              <dd className="font-mono text-slate-300">
                {result.model_name} v{result.model_version}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-500">Threshold</dt>
              <dd className="font-mono text-slate-300">{result.threshold.toFixed(4)}</dd>
            </div>
            <div className="flex justify-between">
              <dt className="text-slate-500">Split</dt>
              <dd className="text-slate-300 capitalize">{result.split}</dd>
            </div>
          </dl>
          <div className="flex gap-4 border-t border-slate-800 pt-4 text-sm">
            <Link to={`/graph?tx=${result.transaction_id}`} className="text-sky-400 hover:text-sky-300">
              View graph →
            </Link>
            <Link
              to={`/score?tx=${result.transaction_id}`}
              className="text-slate-400 hover:text-slate-300"
            >
              Re-score
            </Link>
          </div>
        </div>
      </Card>

      <Card
        title={`Evidence (${formatNumber(result.evidence.length)})`}
        subtitle="Grounded in real graph facts — each item cites its provenance"
        className="xl:col-span-2"
      >
        {result.evidence.length === 0 ? (
          <p className="text-sm text-slate-500">
            No rule fired for this transaction — nothing to fabricate.
          </p>
        ) : (
          <ul className="space-y-4">
            {result.evidence.map((item) => (
              <li key={item.evidence_id} className="rounded-lg border border-slate-800 p-4">
                <div className="flex items-center justify-between gap-3">
                  <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-xs text-sky-300">
                    {item.evidence_type}
                  </span>
                  <span className="text-xs text-slate-500">severity {item.severity.toFixed(2)}</span>
                </div>
                <p className="mt-2 text-sm text-slate-300">{item.description}</p>
                <p className="mt-2 text-xs text-slate-500">
                  observed at {item.observed_at} · provenance:{" "}
                  {item.provenance.map((p) => `${p.node_type}:${p.node_id}`).join(", ")}
                </p>
              </li>
            ))}
          </ul>
        )}
      </Card>
    </div>
  );
}