/**
 * Typed API client for the GraphShield backend (brief §11.1 endpoints).
 *
 * In dev, Vite proxies these paths to the API server (see vite.config.ts);
 * for cross-origin deployments set VITE_API_URL at build time.
 */

export const API_BASE: string = import.meta.env.VITE_API_URL ?? "";

export type RiskCategory = "HIGH" | "MEDIUM" | "LOW";

export type ReviewStatus = "NEW" | "IN_REVIEW" | "CLEARED" | "CONFIRMED_FRAUD";

export interface Evidence {
  evidence_id: string;
  evidence_type: string;
  description: string;
  observed_at: string;
  severity: number;
  facts: Record<string, unknown>;
  provenance: { node_type: string; node_id: string }[];
}

export interface ScoreResponse {
  transaction_id: string;
  fraud_score: number;
  risk_category: RiskCategory;
  split: string;
  threshold: number;
  model_name: string;
  model_version: string;
  evidence: Evidence[];
  requires_investigation: boolean;
}

export interface TransactionRecord {
  transaction_id: string;
  timestamp: string;
  step_hour: number;
  type: string;
  amount: number;
  source_account_id: string | null;
  destination_account_id: string | null;
  merchant_id: string | null;
  device_id: string | null;
  channel: string;
  currency: string;
  origin_country: string;
  destination_country: string;
}

export interface TransactionInfoResponse {
  transaction: TransactionRecord;
  split: string | null;
  fraud_score: number | null;
  risk_category: string | null;
  requires_investigation: boolean | null;
}

export interface GraphNode {
  node_type: string;
  node_id: string;
}

export interface GraphEdge {
  source_type: string;
  source_id: string;
  target_type: string;
  target_id: string;
  relation: string;
  observed_at: string | null;
}

export interface TransactionGraphResponse {
  transaction_id: string;
  split: string;
  center: GraphNode;
  nodes: GraphNode[];
  edges: GraphEdge[];
  bounds: Record<string, number>;
}

export interface Neighbour {
  node_type: string;
  node_id: string;
  hop: number;
  relation: string;
  observed_at: string | null;
  parent_type?: string | null;
  parent_id?: string | null;
}

export interface Alert {
  alert_id: string;
  transaction_id: string;
  fraud_score: number;
  risk_category: RiskCategory;
  threshold: number;
  model_name: string;
  model_version: string;
  requires_investigation: boolean;
  review_status: ReviewStatus;
  created_at: string;
  evidence: Evidence[];
  neighbours: Neighbour[];
}

export interface AlertListResponse {
  alerts: Alert[];
  total: number;
  model_name: string | null;
  threshold: number | null;
}

export interface SplitInfo {
  cutoff: string;
  transactions: number;
}

export interface ModelInfo {
  model_name: string;
  model_version: string;
  threshold: number;
  medium_fraction: number;
  device: string;
  feature_count: number;
  splits: Record<string, SplitInfo>;
}

export interface SplitScoreSummary {
  transactions: number;
  high: number;
  medium: number;
  low: number;
  alerts: number;
}

export interface ScoreSummary {
  model_name: string;
  threshold: number;
  total_transactions: number;
  splits: Record<string, SplitScoreSummary>;
}

export interface AlertSummary {
  total: number;
  by_risk: Record<string, number>;
  by_review_status: Record<string, number>;
}

export interface MetricsResponse {
  generated_at: string;
  scores: ScoreSummary;
  alerts: AlertSummary;
  model: ModelInfo;
}

export interface HealthResponse {
  status: string;
  version: string;
  model_name: string;
  model_loaded: boolean;
  dataset_dir: string;
  uptime_seconds: number;
}

/** Error carrying the API's clean envelope (`{"error", "detail"}`). */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  const payload: unknown = await response.json().catch(() => null);
  if (!response.ok) {
    const body = payload as { error?: string; detail?: unknown } | null;
    const detail = typeof body?.detail === "string" ? body.detail : "Request failed.";
    throw new ApiError(response.status, body?.error ?? "error", detail);
  }
  return payload as T;
}

export function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>("/health");
}

export function scoreTransaction(transactionId: string): Promise<ScoreResponse> {
  return request<ScoreResponse>("/transactions/score", {
    method: "POST",
    body: JSON.stringify({ transaction_id: transactionId }),
  });
}

export function getTransaction(transactionId: string): Promise<TransactionInfoResponse> {
  return request<TransactionInfoResponse>(`/transactions/${encodeURIComponent(transactionId)}`);
}

export function getGraph(transactionId: string): Promise<TransactionGraphResponse> {
  return request<TransactionGraphResponse>(
    `/transactions/${encodeURIComponent(transactionId)}/graph`,
  );
}

export interface AlertFilters {
  risk_category?: string;
  review_status?: string;
  limit?: number;
  offset?: number;
}

export function getAlerts(filters: AlertFilters = {}): Promise<AlertListResponse> {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(filters)) {
    if (value !== undefined && value !== "") params.set(key, String(value));
  }
  const query = params.toString();
  return request<AlertListResponse>(`/alerts${query ? `?${query}` : ""}`);
}

export function updateReview(alertId: string, status: ReviewStatus): Promise<Alert> {
  return request<Alert>(`/alerts/${encodeURIComponent(alertId)}/review`, {
    method: "PUT",
    body: JSON.stringify({ status }),
  });
}

export function getModelInfo(): Promise<ModelInfo> {
  return request<ModelInfo>("/models");
}

export function getMetrics(): Promise<MetricsResponse> {
  return request<MetricsResponse>("/metrics");
}