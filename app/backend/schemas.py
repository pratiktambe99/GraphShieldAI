"""Pydantic request/response schemas for the API (brief §404).

Rules enforced here:

* request bodies are strict (``extra="forbid"``) — caller-supplied fraud
  labels or unknown fields are rejected with a clean 422, never trusted;
* responses carry provenance (model name/version, threshold, split) so no
  score can be displayed without its context.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ScoreRequest(BaseModel):
    """Body of ``POST /transactions/score``.

    Only dataset transaction ids can be scored: the model needs the full
    graph context of the transaction, which arbitrary caller payloads do
    not carry. Extra fields (including any caller-supplied ``label``) are
    rejected by ``extra="forbid"``.
    """

    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Field(
        min_length=1,
        description="Id of an existing dataset transaction, e.g. ``TXN_000000123``.",
    )


class EvidenceModel(BaseModel):
    """One grounded evidence item from the Phase 7 investigation layer."""

    evidence_id: str
    evidence_type: str
    description: str
    observed_at: str
    severity: float
    facts: dict[str, Any]
    provenance: list[dict[str, str]]


class NeighbourModel(BaseModel):
    """One node of the bounded neighbourhood around a transaction."""

    node_type: str
    node_id: str
    hop: int
    relation: str
    observed_at: str | None
    # Alert files persisted before the BFS-parent fields existed lack these;
    # the graph explorer rebuilds edges live from the scoring service, so
    # they stay optional here (the API must not depend on on-disk schema age).
    parent_type: str | None = None
    parent_id: str | None = None


class ScoreResponse(BaseModel):
    """Result of scoring one transaction (brief §406-424 shape)."""

    transaction_id: str
    fraud_score: float
    risk_category: str
    split: str
    threshold: float
    model_name: str
    model_version: str
    evidence: list[EvidenceModel]
    requires_investigation: bool


class TransactionRecord(BaseModel):
    """One raw row of the dataset transactions table."""

    transaction_id: str
    timestamp: str
    step_hour: int
    type: str
    amount: float
    source_account_id: str | None = None
    destination_account_id: str | None = None
    merchant_id: str | None = None
    device_id: str | None = None
    channel: str
    currency: str
    origin_country: str
    destination_country: str


class TransactionResponse(BaseModel):
    """Transaction attributes plus its scoring context (when scored)."""

    transaction: TransactionRecord
    split: str | None = None
    fraud_score: float | None = None
    risk_category: str | None = None
    requires_investigation: bool | None = None


class GraphNode(BaseModel):
    """A node in a point-in-time neighbourhood."""

    node_type: str
    node_id: str


class GraphEdge(BaseModel):
    """A directed relation between two neighbourhood nodes."""

    source_type: str
    source_id: str
    target_type: str
    target_id: str
    relation: str
    observed_at: str | None


class TransactionGraphResponse(BaseModel):
    """Point-in-time neighbourhood of a transaction (brief §399)."""

    transaction_id: str
    split: str
    center: GraphNode
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    bounds: dict[str, int]


class AlertModel(BaseModel):
    """One high-risk prediction with its review status and evidence."""

    alert_id: str
    transaction_id: str
    fraud_score: float
    risk_category: str
    threshold: float
    model_name: str
    model_version: str
    requires_investigation: bool
    review_status: str
    created_at: str
    evidence: list[EvidenceModel]
    neighbours: list[NeighbourModel]


class AlertListResponse(BaseModel):
    """Page of alerts plus the unfiltered total (for pagination)."""

    alerts: list[AlertModel]
    total: int
    model_name: str | None = None
    threshold: float | None = None


class ReviewUpdateRequest(BaseModel):
    """Body of ``PUT /alerts/{alert_id}/review``.

    Status values follow the Phase 7 workflow: ``NEW -> IN_REVIEW ->
    CLEARED | CONFIRMED_FRAUD``. Illegal transitions are rejected with 409.
    """

    model_config = ConfigDict(extra="forbid")

    status: Literal["NEW", "IN_REVIEW", "CLEARED", "CONFIRMED_FRAUD"]


class SplitProvenance(BaseModel):
    """Snapshot cutoff and size of one scored split."""

    cutoff: str
    transactions: int


class ModelInfoResponse(BaseModel):
    """Model identity and serving provenance (brief §401)."""

    model_name: str
    model_version: str
    threshold: float
    medium_fraction: float
    device: str
    feature_count: int
    splits: dict[str, SplitProvenance]


class SplitScoreSummary(BaseModel):
    """Band and alert counts for one split."""

    transactions: int
    high: int
    medium: int
    low: int
    alerts: int


class ScoreSummaryModel(BaseModel):
    """Serving-time score distribution across all splits."""

    model_name: str
    threshold: float
    total_transactions: int
    splits: dict[str, SplitScoreSummary]


class AlertSummaryModel(BaseModel):
    """Alert-queue counts by risk band and review status."""

    total: int
    by_risk: dict[str, int]
    by_review_status: dict[str, int]


class MetricsResponse(BaseModel):
    """Evaluation/operational summary (brief §402, model monitoring screen)."""

    generated_at: str
    scores: ScoreSummaryModel
    alerts: AlertSummaryModel
    model: ModelInfoResponse


class HealthResponse(BaseModel):
    """Liveness payload (brief §396)."""

    status: str
    version: str
    model_name: str
    model_loaded: bool
    dataset_dir: str
    uptime_seconds: float


class ErrorResponse(BaseModel):
    """Clean error envelope — no stack traces, no secrets (brief §404)."""

    error: str
    detail: str | list[dict[str, str]] | None = None
