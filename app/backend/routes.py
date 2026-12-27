"""API routes (brief §394-402).

All routes are synchronous so FastAPI runs them in its threadpool — the
scoring service is CPU-bound and must not block the event loop. Services
live on ``app.state`` and are built once during application lifespan.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from app.backend.alerts import AlertFeed
from app.backend.schemas import (
    AlertListResponse,
    AlertModel,
    AlertSummaryModel,
    ErrorResponse,
    EvidenceModel,
    GraphEdge,
    GraphNode,
    HealthResponse,
    MetricsResponse,
    ModelInfoResponse,
    ReviewUpdateRequest,
    ScoreRequest,
    ScoreResponse,
    ScoreSummaryModel,
    TransactionGraphResponse,
    TransactionRecord,
    TransactionResponse,
)
from graphshield import __version__
from graphshield.inference import ScoringService
from graphshield.investigation import (
    REVIEW_STATUSES,
    RISK_CATEGORIES,
    EvidenceItem,
)

router = APIRouter()


def _service(request: Request) -> ScoringService:
    """Typed access to the scoring service on app state."""
    service = getattr(request.app.state, "scoring_service", None)
    if not isinstance(service, ScoringService):
        msg = "scoring service is not initialised"
        raise RuntimeError(msg)
    return service


def _feed(request: Request) -> AlertFeed:
    """Typed access to the alert feed on app state."""
    feed = getattr(request.app.state, "alert_feed", None)
    if not isinstance(feed, AlertFeed):
        msg = "alert feed is not initialised"
        raise RuntimeError(msg)
    return feed


def _evidence_models(items: Iterable[EvidenceItem]) -> list[EvidenceModel]:
    """Validate Phase 7 evidence items into the response schema."""
    return [EvidenceModel.model_validate(item.to_json()) for item in items]


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={500: {"model": ErrorResponse}},
    summary="Liveness and serving state",
)
def health(request: Request) -> HealthResponse:
    """Report that the API is up and which model it is serving."""
    service = _service(request)
    return HealthResponse(
        status="ok",
        version=__version__,
        model_name=service.model_name,
        model_loaded=True,
        dataset_dir=str(service.dataset_dir),
        uptime_seconds=round(time.monotonic() - float(request.app.state.started_at), 3),
    )


@router.post(
    "/transactions/score",
    response_model=ScoreResponse,
    responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
    summary="Score an existing dataset transaction",
)
def score_transaction(body: ScoreRequest, request: Request) -> ScoreResponse:
    """Score one dataset transaction and attach its grounded evidence.

    The PoC scores transactions that exist in the dataset: the graph model
    needs the transaction's real graph context, which arbitrary caller
    payloads cannot carry. Caller-supplied labels are never accepted (the
    request schema forbids extra fields).
    """
    service = _service(request)
    scored = service.score_transaction(body.transaction_id)
    if scored is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"transaction {body.transaction_id!r} was not found; this PoC scores "
                "transactions that exist in the dataset"
            ),
        )
    payload: dict[str, Any] = scored.to_json()
    payload["evidence"] = [
        item.model_dump() for item in _evidence_models(service.evidence_for(body.transaction_id))
    ]
    return ScoreResponse.model_validate(payload)


@router.get(
    "/transactions/{transaction_id}",
    response_model=TransactionResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Transaction attributes and score",
)
def transaction_info(transaction_id: str, request: Request) -> TransactionResponse:
    """Return the raw dataset row for a transaction plus its score context."""
    service = _service(request)
    info = service.transaction_info(transaction_id)
    if info is None:
        raise HTTPException(status_code=404, detail=f"unknown transaction: {transaction_id}")
    scored = service.score_transaction(transaction_id)
    return TransactionResponse(
        transaction=TransactionRecord.model_validate(info),
        split=scored.split if scored else None,
        fraud_score=scored.fraud_score if scored else None,
        risk_category=scored.risk_category if scored else None,
        requires_investigation=scored.requires_investigation if scored else None,
    )


@router.get(
    "/transactions/{transaction_id}/graph",
    response_model=TransactionGraphResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Point-in-time neighbourhood of a transaction",
)
def transaction_graph(transaction_id: str, request: Request) -> TransactionGraphResponse:
    """Bounded BFS neighbourhood with nodes and edges for the graph explorer."""
    service = _service(request)
    split = service.split_of(transaction_id)
    if split is None:
        raise HTTPException(status_code=404, detail=f"unknown transaction: {transaction_id}")
    records = service.neighbourhood_for(transaction_id)
    nodes: dict[tuple[str, str], None] = {("transaction", transaction_id): None}
    edges: list[GraphEdge] = []
    for record in records:
        nodes[(record.node_type, record.node_id)] = None
        nodes.setdefault((record.parent_type, record.parent_id), None)
        edges.append(
            GraphEdge(
                source_type=record.parent_type,
                source_id=record.parent_id,
                target_type=record.node_type,
                target_id=record.node_id,
                relation=record.relation,
                observed_at=record.observed_at,
            )
        )
    bounds = {
        "max_hops": int(service.neighbourhood_cfg["max_hops"]),
        "max_nodes": int(service.neighbourhood_cfg["max_nodes"]),
        "max_per_type": int(service.neighbourhood_cfg["max_per_type"]),
    }
    return TransactionGraphResponse(
        transaction_id=transaction_id,
        split=split,
        center=GraphNode(node_type="transaction", node_id=transaction_id),
        nodes=[GraphNode(node_type=node_type, node_id=node_id) for node_type, node_id in nodes],
        edges=edges,
        bounds=bounds,
    )


@router.get(
    "/alerts",
    response_model=AlertListResponse,
    summary="High-risk prediction queue",
)
def list_alerts(
    request: Request,
    risk_category: str | None = Query(None, description="HIGH / MEDIUM / LOW filter"),
    review_status: str | None = Query(None, description="Review-status filter"),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
) -> AlertListResponse:
    """Return the alert queue with live review statuses, newest first."""
    if risk_category is not None and risk_category not in RISK_CATEGORIES:
        raise HTTPException(status_code=422, detail=f"unknown risk_category: {risk_category}")
    if review_status is not None and review_status not in REVIEW_STATUSES:
        raise HTTPException(status_code=422, detail=f"unknown review_status: {review_status}")
    feed = _feed(request)
    alerts, total = feed.list_alerts(
        risk_category=risk_category, review_status=review_status, limit=limit, offset=offset
    )
    alerts.sort(key=lambda alert: str(alert.get("created_at", "")), reverse=True)
    return AlertListResponse(
        alerts=[AlertModel.model_validate(alert) for alert in alerts],
        total=total,
        model_name=feed.model_name,
        threshold=feed.threshold,
    )


@router.put(
    "/alerts/{alert_id}/review",
    response_model=AlertModel,
    responses={404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}},
    summary="Move an alert through the review workflow",
)
def update_review(alert_id: str, body: ReviewUpdateRequest, request: Request) -> AlertModel:
    """Apply a workflow-validated review-status transition (409 when illegal)."""
    feed = _feed(request)
    try:
        alert = feed.set_review(alert_id, body.status)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"unknown alert: {alert_id}") from None
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    return AlertModel.model_validate(alert)


@router.get(
    "/models",
    response_model=ModelInfoResponse,
    summary="Model metadata and version",
)
def model_info(request: Request) -> ModelInfoResponse:
    """Report the served model, frozen threshold and snapshot provenance."""
    return ModelInfoResponse.model_validate(_service(request).model_metadata())


@router.get(
    "/metrics",
    response_model=MetricsResponse,
    summary="Evaluation and operational summary",
)
def metrics(request: Request) -> MetricsResponse:
    """Combine serving score distribution, alert-queue state and model info."""
    service = _service(request)
    feed = _feed(request)
    return MetricsResponse(
        generated_at=datetime.now(UTC).isoformat(),
        scores=ScoreSummaryModel.model_validate(service.score_summary()),
        alerts=AlertSummaryModel.model_validate(feed.summarize()),
        model=ModelInfoResponse.model_validate(service.model_metadata()),
    )
