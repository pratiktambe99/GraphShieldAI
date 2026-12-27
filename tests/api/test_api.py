"""Phase 8 API contract tests (brief §394-404, §832-840).

Covers every route against a live app (lifespan-built scoring service):
response shapes, clean 4xx envelopes, the never-trust-caller-labels rule,
and the investigation review workflow. Tests are order-independent: the
review-workflow test only asserts transitions on its own alert and the
metrics test only asserts order-stable aggregates.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from graphshield import __version__
from graphshield.inference import ScoringService
from graphshield.investigation import RISK_CATEGORIES

_BRIEF_SCORE_KEYS = {
    "transaction_id",
    "fraud_score",
    "risk_category",
    "model_name",
    "model_version",
    "evidence",
    "requires_investigation",
}


def test_health(client: TestClient) -> None:
    """GET /health reports liveness and the served model."""
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["version"] == __version__
    assert payload["model_loaded"] is True
    assert payload["model_name"] == "gnn_sage"
    assert payload["uptime_seconds"] >= 0.0


def test_score_known_transaction(client: TestClient, sample_ids: list[str]) -> None:
    """POST /transactions/score returns the brief's response shape."""
    response = client.post("/transactions/score", json={"transaction_id": sample_ids[0]})
    assert response.status_code == 200
    payload = response.json()
    assert set(payload) >= _BRIEF_SCORE_KEYS
    assert payload["transaction_id"] == sample_ids[0]
    assert 0.0 <= payload["fraud_score"] <= 1.0
    assert payload["risk_category"] in RISK_CATEGORIES
    assert payload["model_name"] == "gnn_sage"
    assert payload["model_version"] == __version__
    assert isinstance(payload["evidence"], list)
    for item in payload["evidence"]:
        assert {"evidence_type", "description", "observed_at"} <= set(item)
    assert isinstance(payload["requires_investigation"], bool)


def test_score_unknown_transaction_clean_404(client: TestClient) -> None:
    """Unknown ids produce a clean 404 envelope, not a stack trace."""
    response = client.post("/transactions/score", json={"transaction_id": "TXN_NOPE"})
    assert response.status_code == 404
    payload = response.json()
    assert payload["error"] == "not_found"
    assert "TXN_NOPE" in payload["detail"]
    assert "Traceback" not in response.text


def test_score_rejects_caller_supplied_labels(client: TestClient, sample_ids: list[str]) -> None:
    """Extra fields (including caller labels) are rejected with a clean 422."""
    response = client.post(
        "/transactions/score",
        json={"transaction_id": sample_ids[0], "label": "fraud", "is_fraud": True},
    )
    assert response.status_code == 422
    payload = response.json()
    assert payload["error"] == "validation_error"
    fields = {str(item["field"]) for item in payload["detail"]}
    assert any("label" in field or "is_fraud" in field for field in fields)


def test_score_requires_transaction_id(client: TestClient) -> None:
    """A body without the required field is a clean 422."""
    response = client.post("/transactions/score", json={})
    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"


def test_transaction_info(client: TestClient, sample_ids: list[str]) -> None:
    """GET /transactions/{id} returns attributes plus score context."""
    response = client.get(f"/transactions/{sample_ids[0]}")
    assert response.status_code == 200
    payload = response.json()
    assert payload["transaction"]["transaction_id"] == sample_ids[0]
    assert payload["split"] is not None
    assert payload["fraud_score"] is not None
    assert payload["risk_category"] in RISK_CATEGORIES
    assert "is_fraud" not in payload["transaction"]  # labels never leak


def test_transaction_info_unknown_404(client: TestClient) -> None:
    """Unknown transaction ids produce a clean 404."""
    response = client.get("/transactions/TXN_NOPE")
    assert response.status_code == 404
    assert response.json()["error"] == "not_found"


def test_transaction_graph(client: TestClient, sample_ids: list[str]) -> None:
    """GET /transactions/{id}/graph returns nodes and edges for the explorer."""
    response = client.get(f"/transactions/{sample_ids[0]}/graph")
    assert response.status_code == 200
    payload = response.json()
    assert payload["transaction_id"] == sample_ids[0]
    assert payload["center"] == {"node_type": "transaction", "node_id": sample_ids[0]}
    node_keys = {(node["node_type"], node["node_id"]) for node in payload["nodes"]}
    assert ("transaction", sample_ids[0]) in node_keys
    for edge in payload["edges"]:
        assert (edge["source_type"], edge["source_id"]) in node_keys
        assert (edge["target_type"], edge["target_id"]) in node_keys
    assert payload["bounds"]["max_hops"] >= 1


def test_transaction_graph_unknown_404(client: TestClient) -> None:
    """Unknown transaction ids produce a clean 404 for the graph route."""
    response = client.get("/transactions/TXN_NOPE/graph")
    assert response.status_code == 404
    assert response.json()["error"] == "not_found"


def test_alerts_list_and_filters(client: TestClient) -> None:
    """GET /alerts returns the queue; filters and limits behave."""
    response = client.get("/alerts")
    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == 2
    assert len(payload["alerts"]) == 2
    assert payload["model_name"] == "gnn_sage"
    for alert in payload["alerts"]:
        assert {"alert_id", "transaction_id", "fraud_score", "review_status", "evidence"} <= set(alert)

    high_only = client.get("/alerts", params={"risk_category": "HIGH"})
    assert high_only.status_code == 200
    assert high_only.json()["total"] == 1
    assert high_only.json()["alerts"][0]["risk_category"] == "HIGH"

    limited = client.get("/alerts", params={"limit": 1})
    assert limited.status_code == 200
    assert len(limited.json()["alerts"]) == 1
    assert limited.json()["total"] == 2


def test_alerts_invalid_filter_422(client: TestClient) -> None:
    """Unknown filter values are rejected cleanly."""
    response = client.get("/alerts", params={"risk_category": "ULTRA"})
    assert response.status_code == 422
    payload = response.json()
    assert payload["error"] == "validation_error"
    assert "unknown" in payload["detail"]


def test_review_workflow(client: TestClient) -> None:
    """The review workflow validates transitions and persists status."""
    response = client.get("/alerts", params={"risk_category": "HIGH"})
    alert = response.json()["alerts"][0]
    alert_id = alert["alert_id"]
    assert alert["review_status"] == "NEW"

    updated = client.put(f"/alerts/{alert_id}/review", json={"status": "IN_REVIEW"})
    assert updated.status_code == 200
    assert updated.json()["review_status"] == "IN_REVIEW"

    confirmed = client.put(f"/alerts/{alert_id}/review", json={"status": "CONFIRMED_FRAUD"})
    assert confirmed.status_code == 200
    assert confirmed.json()["review_status"] == "CONFIRMED_FRAUD"

    illegal = client.put(f"/alerts/{alert_id}/review", json={"status": "NEW"})
    assert illegal.status_code == 409
    assert illegal.json()["error"] == "conflict"

    # status persisted on read
    reread = client.get("/alerts")
    statuses = {item["alert_id"]: item["review_status"] for item in reread.json()["alerts"]}
    assert statuses[alert_id] == "CONFIRMED_FRAUD"


def test_review_unknown_alert_404(client: TestClient) -> None:
    """Reviewing an unknown alert is a clean 404."""
    response = client.put("/alerts/ALR_NOPE/review", json={"status": "IN_REVIEW"})
    assert response.status_code == 404
    assert response.json()["error"] == "not_found"


def test_review_invalid_status_422(client: TestClient) -> None:
    """An unknown review status is rejected by the request schema."""
    response = client.get("/alerts")
    alert_id = response.json()["alerts"][0]["alert_id"]
    bad = client.put(f"/alerts/{alert_id}/review", json={"status": "IGNORED"})
    assert bad.status_code == 422
    assert bad.json()["error"] == "validation_error"


def test_models(client: TestClient, service: ScoringService) -> None:
    """GET /models reports identity, threshold and snapshot provenance."""
    response = client.get("/models")
    assert response.status_code == 200
    payload = response.json()
    metadata = service.model_metadata()
    assert payload["model_name"] == metadata["model_name"]
    assert payload["model_version"] == metadata["model_version"]
    assert payload["threshold"] == metadata["threshold"]
    assert set(payload["splits"]) == {"train", "validation", "test"}
    for split in payload["splits"].values():
        assert split["cutoff"]
        assert split["transactions"] > 0


def test_metrics(client: TestClient, service: ScoringService) -> None:
    """GET /metrics combines score distribution, alert state and model info."""
    response = client.get("/metrics")
    assert response.status_code == 200
    payload = response.json()
    assert payload["generated_at"]
    assert payload["scores"]["total_transactions"] == service.score_summary()["total_transactions"]
    assert payload["scores"]["threshold"] == service.model_metadata()["threshold"]
    assert payload["alerts"]["total"] == 2
    assert sum(payload["alerts"]["by_risk"].values()) == 2
    assert sum(payload["alerts"]["by_review_status"].values()) == 2
    assert payload["model"]["model_name"] == "gnn_sage"


def test_unknown_route_clean_404(client: TestClient) -> None:
    """Unregistered routes produce a clean JSON 404."""
    response = client.get("/definitely-not-a-route")
    assert response.status_code == 404
    assert "error" in response.json()
