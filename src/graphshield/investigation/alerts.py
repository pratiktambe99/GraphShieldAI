"""Alert record schema and review-status workflow.

An alert is the unit of investigator work: one flagged transaction with its
model output (score, model, threshold), its risk band, its fact-derived
evidence and its bounded neighbourhood. Nothing in an alert is free text —
every claim traces back to ``evidence``/``neighbours`` grounded in the
snapshot.

Review statuses follow a small state machine:

    NEW -> IN_REVIEW -> CLEARED | CONFIRMED_FRAUD

``ReviewStore`` persists statuses to JSON and rejects illegal transitions, so
the review workflow itself is auditable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graphshield import __version__
from graphshield.investigation.evidence import EvidenceItem
from graphshield.investigation.neighbourhood import NeighbourRecord

RISK_HIGH = "HIGH"
RISK_MEDIUM = "MEDIUM"
RISK_LOW = "LOW"
RISK_CATEGORIES = (RISK_HIGH, RISK_MEDIUM, RISK_LOW)

STATUS_NEW = "NEW"
STATUS_IN_REVIEW = "IN_REVIEW"
STATUS_CLEARED = "CLEARED"
STATUS_CONFIRMED_FRAUD = "CONFIRMED_FRAUD"
REVIEW_STATUSES = (STATUS_NEW, STATUS_IN_REVIEW, STATUS_CLEARED, STATUS_CONFIRMED_FRAUD)

_ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    STATUS_NEW: frozenset({STATUS_IN_REVIEW}),
    STATUS_IN_REVIEW: frozenset({STATUS_CLEARED, STATUS_CONFIRMED_FRAUD}),
    STATUS_CLEARED: frozenset(),
    STATUS_CONFIRMED_FRAUD: frozenset(),
}


def risk_category(score: float, threshold: float, medium_fraction: float) -> str:
    """Map a fraud score to a risk band against the frozen threshold.

    HIGH at or above the alerting threshold, MEDIUM at or above
    ``threshold * medium_fraction`` (early-warning queue), LOW below. The
    threshold itself is never selected here — it comes from Phase 6.
    """
    if score >= threshold:
        return RISK_HIGH
    if score >= threshold * medium_fraction:
        return RISK_MEDIUM
    return RISK_LOW


@dataclass(frozen=True)
class AlertRecord:
    """One alert: a flagged transaction plus its grounded explanation.

    Attributes:
        alert_id: deterministic id derived from the transaction id.
        transaction_id: flagged transaction.
        fraud_score: model output in ``[0, 1]``.
        model_name: model that produced the score (e.g. ``"gnn_sage"``).
        model_version: package version of the scoring code.
        risk_category: HIGH/MEDIUM/LOW band.
        threshold: frozen alerting threshold the band was computed against.
        requires_investigation: True when score >= threshold.
        evidence: fact-derived evidence items (may be empty — an empty list
            means "no rule fired", never "fabricate something").
        neighbours: bounded neighbourhood records.
        created_at: ISO-8601 UTC creation time.
        review_status: initial workflow status (always NEW on creation).
    """

    alert_id: str
    transaction_id: str
    fraud_score: float
    model_name: str
    model_version: str
    risk_category: str
    threshold: float
    requires_investigation: bool
    evidence: tuple[EvidenceItem, ...]
    neighbours: tuple[NeighbourRecord, ...]
    created_at: str
    review_status: str = STATUS_NEW

    def to_json(self) -> dict[str, Any]:
        """JSON-serialisable dict for the alert store."""
        return {
            "alert_id": self.alert_id,
            "transaction_id": self.transaction_id,
            "fraud_score": round(self.fraud_score, 6),
            "model_name": self.model_name,
            "model_version": self.model_version,
            "risk_category": self.risk_category,
            "threshold": self.threshold,
            "requires_investigation": self.requires_investigation,
            "evidence": [item.to_json() for item in self.evidence],
            "neighbours": [record.to_json() for record in self.neighbours],
            "created_at": self.created_at,
            "review_status": self.review_status,
        }


def make_alert(
    transaction_id: str,
    fraud_score: float,
    model_name: str,
    threshold: float,
    medium_fraction: float,
    evidence: tuple[EvidenceItem, ...],
    neighbours: tuple[NeighbourRecord, ...],
    created_at: str,
) -> AlertRecord:
    """Build an alert record with deterministic id and default status NEW."""
    return AlertRecord(
        alert_id=f"ALR_{transaction_id}",
        transaction_id=str(transaction_id),
        fraud_score=float(fraud_score),
        model_name=model_name,
        model_version=__version__,
        risk_category=risk_category(fraud_score, threshold, medium_fraction),
        threshold=float(threshold),
        requires_investigation=bool(fraud_score >= threshold),
        evidence=evidence,
        neighbours=neighbours,
        created_at=created_at,
    )


class ReviewStore:
    """JSON-file store of alert review statuses with transition validation.

    The store maps ``alert_id -> review_status``. Transitions must follow
    ``NEW -> IN_REVIEW -> CLEARED | CONFIRMED_FRAUD``; anything else raises
    ``ValueError`` so the workflow cannot be silently bypassed.
    """

    def __init__(self, path: str | Path) -> None:
        """Bind the store to a JSON file (created empty on first save)."""
        self.path = Path(path)
        self._statuses: dict[str, str] = {}

    def load(self) -> dict[str, str]:
        """Load statuses from disk; missing file means an empty store."""
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self._statuses = {str(k): str(v) for k, v in data.items()}
        else:
            self._statuses = {}
        return dict(self._statuses)

    def get(self, alert_id: str, default: str = STATUS_NEW) -> str:
        """Current status of an alert (``default`` when unrecorded)."""
        return self._statuses.get(alert_id, default)

    def set_status(self, alert_id: str, status: str) -> str:
        """Validate and apply a status transition; returns the new status.

        Raises:
            ValueError: if ``status`` is unknown or the transition from the
                alert's current status is not allowed.
        """
        if status not in REVIEW_STATUSES:
            raise ValueError(f"unknown review status: {status!r}")
        current = self.get(alert_id)
        if status not in _ALLOWED_TRANSITIONS[current]:
            raise ValueError(f"illegal transition {current} -> {status} for alert {alert_id}")
        self._statuses[alert_id] = status
        return status

    def save(self) -> None:
        """Write statuses to disk (atomic-ish: write then replace)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._statuses, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.path)
