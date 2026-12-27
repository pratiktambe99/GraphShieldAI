import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";

import {
  ApiError,
  getGraph,
  type TransactionGraphResponse,
} from "../api";
import { Card, ErrorNote, Spinner, formatNumber } from "../components/ui";

const NODE_COLORS: Record<string, string> = {
  transaction: "#38bdf8",
  account: "#a78bfa",
  device: "#34d399",
  merchant: "#fbbf24",
  customer: "#fb7185",
};

const WIDTH = 760;
const HEIGHT = 540;
const CENTER_X = WIDTH / 2;
const CENTER_Y = HEIGHT / 2;
const RADIUS = 200;

/**
 * Graph explorer screen (brief §436): the point-in-time neighbourhood of a
 * transaction from GET /transactions/{id}/graph, drawn as a radial SVG.
 * Nodes and edges come straight from the API; nothing is invented.
 */
export default function GraphExplorer() {
  const [params, setParams] = useSearchParams();
  const [transactionId, setTransactionId] = useState(params.get("tx") ?? "");
  const [graph, setGraph] = useState<TransactionGraphResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    const id = params.get("tx");
    if (!id) return;
    setLoading(true);
    setError(null);
    getGraph(id)
      .then(setGraph)
      .catch((err: unknown) =>
        setError(err instanceof ApiError ? err.message : "Failed to load the graph."),
      )
      .finally(() => setLoading(false));
  }, [params]);

  function onSubmit(event: React.FormEvent) {
    event.preventDefault();
    const id = transactionId.trim();
    if (id) setParams({ tx: id });
  }

  const layout = useMemo(() => (graph ? buildLayout(graph) : null), [graph]);
  const presentTypes = useMemo(() => {
    if (!graph) return [] as string[];
    return [...new Set(graph.nodes.map((node) => node.node_type))].sort();
  }, [graph]);

  return (
    <div className="space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-slate-100">Graph explorer</h1>
        <p className="mt-1 text-sm text-slate-400">
          Point-in-time neighbourhood of a transaction — the same bounded BFS the model sees.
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
            {loading ? "Loading…" : "Explore"}
          </button>
        </form>
        {error ? (
          <div className="mt-4">
            <ErrorNote message={error} />
          </div>
        ) : null}
      </Card>

      {graph && layout ? (
        <Card
          title={`Neighbourhood of ${graph.transaction_id}`}
          subtitle={`split: ${graph.split} · ${formatNumber(graph.nodes.length)} nodes · ${formatNumber(graph.edges.length)} edges · max ${graph.bounds.max_hops} hops`}
        >
          <div className="flex flex-wrap items-start gap-6">
            <svg
              width={WIDTH}
              height={HEIGHT}
              viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
              className="max-w-full rounded-lg border border-slate-800 bg-slate-950"
              role="img"
              aria-label={`Neighbourhood graph of ${graph.transaction_id}`}
            >
              {graph.edges.map((edge, index) => {
                const from = layout.positions.get(key(edge.source_type, edge.source_id));
                const to = layout.positions.get(key(edge.target_type, edge.target_id));
                if (!from || !to) return null;
                return (
                  <line
                    key={`${edge.source_id}-${edge.target_id}-${index}`}
                    x1={from.x}
                    y1={from.y}
                    x2={to.x}
                    y2={to.y}
                    stroke="#334155"
                    strokeWidth={1.2}
                  />
                );
              })}
              {graph.nodes.map((node) => {
                const position = layout.positions.get(key(node.node_type, node.node_id));
                if (!position) return null;
                const isCenter =
                  node.node_type === graph.center.node_type && node.node_id === graph.center.node_id;
                const color = NODE_COLORS[node.node_type] ?? "#94a3b8";
                return (
                  <g key={key(node.node_type, node.node_id)}>
                    <circle
                      cx={position.x}
                      cy={position.y}
                      r={isCenter ? 11 : 7}
                      fill={color}
                      stroke={isCenter ? "#f8fafc" : "transparent"}
                      strokeWidth={2}
                    />
                    <text
                      x={position.x}
                      y={position.y - (isCenter ? 17 : 13)}
                      textAnchor="middle"
                      className="fill-slate-400"
                      fontSize={10}
                    >
                      {truncate(node.node_id, 14)}
                    </text>
                  </g>
                );
              })}
            </svg>

            <div className="space-y-4">
              <div>
                <p className="mb-2 text-xs font-medium tracking-wide text-slate-500 uppercase">
                  Node types
                </p>
                <ul className="space-y-1.5 text-sm">
                  {presentTypes.map((type) => (
                    <li key={type} className="flex items-center gap-2 text-slate-300">
                      <span
                        className="inline-block h-2.5 w-2.5 rounded-full"
                        style={{ backgroundColor: NODE_COLORS[type] ?? "#94a3b8" }}
                      />
                      <span className="capitalize">{type}</span>
                      <span className="text-slate-500">
                        ({graph.nodes.filter((node) => node.node_type === type).length})
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
              <div>
                <p className="mb-2 text-xs font-medium tracking-wide text-slate-500 uppercase">
                  Relations
                </p>
                <ul className="space-y-1 text-xs text-slate-400">
                  {[...new Set(graph.edges.map((edge) => edge.relation))].map((relation) => (
                    <li key={relation} className="font-mono">
                      {relation}
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        </Card>
      ) : null}

      {!graph && !loading && !error ? (
        <Spinner label="Enter a transaction id to explore its neighbourhood." />
      ) : null}
    </div>
  );
}

function key(nodeType: string, nodeId: string): string {
  return `${nodeType}:${nodeId}`;
}

function truncate(value: string, max: number): string {
  return value.length <= max ? value : `${value.slice(0, max - 1)}…`;
}

interface Layout {
  positions: Map<string, { x: number; y: number }>;
}

/** Radial layout: center node in the middle, neighbours on a circle. */
function buildLayout(graph: TransactionGraphResponse): Layout {
  const positions = new Map<string, { x: number; y: number }>();
  positions.set(key(graph.center.node_type, graph.center.node_id), { x: CENTER_X, y: CENTER_Y });
  const neighbours = graph.nodes.filter(
    (node) => !(node.node_type === graph.center.node_type && node.node_id === graph.center.node_id),
  );
  neighbours.forEach((node, index) => {
    const angle = (2 * Math.PI * index) / Math.max(neighbours.length, 1) - Math.PI / 2;
    positions.set(key(node.node_type, node.node_id), {
      x: CENTER_X + RADIUS * Math.cos(angle),
      y: CENTER_Y + RADIUS * Math.sin(angle),
    });
  });
  return { positions };
}