"""File-backed alert queue for the API.

Reads the Phase 7 artefacts (``alerts/alerts.json`` produced by
``scripts/run_investigation.py``) and layers the live review statuses from
``alerts/review_status.json`` on top via :class:`ReviewStore`. The store
validates every transition (``NEW -> IN_REVIEW -> CLEARED | CONFIRMED_FRAUD``)
so the investigation workflow cannot be silently bypassed.

Single-process by design (PoC): writes are atomic-ish (tmp file + replace)
and the process owns the whole file.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from graphshield.investigation import (
    REVIEW_STATUSES,
    RISK_CATEGORIES,
    STATUS_NEW,
    ReviewStore,
)

logger = logging.getLogger("graphshield.api.alerts")


class AlertFeed:
    """Alert list + review-status workflow backed by JSON files.

    Args:
        alerts_dir: directory holding ``alerts.json`` and ``review_status.json``
            (typically ``artifacts/alerts``).
    """

    def __init__(self, alerts_dir: str | Path) -> None:
        """Load the alert file (if present) and the review-status store."""
        self._alerts_path = Path(alerts_dir) / "alerts.json"
        self._review_store = ReviewStore(Path(alerts_dir) / "review_status.json")
        self._review_store.load()
        self.model_name: str | None = None
        self.threshold: float | None = None
        self._alerts: list[dict[str, Any]] = []
        if self._alerts_path.exists():
            payload: dict[str, Any] = json.loads(self._alerts_path.read_text(encoding="utf-8"))
            self._alerts = [dict(alert) for alert in payload.get("alerts", [])]
            name = payload.get("model_name")
            threshold = payload.get("threshold")
            self.model_name = str(name) if name is not None else None
            self.threshold = float(threshold) if threshold is not None else None
            logger.info("loaded %d alerts from %s", len(self._alerts), self._alerts_path)
        else:
            logger.warning(
                "no alert file at %s — run scripts/run_investigation.py (Phase 7) "
                "to populate the alert queue",
                self._alerts_path,
            )

    @property
    def available(self) -> bool:
        """True when an alerts.json was found at startup."""
        return self._alerts_path.exists()

    def _with_status(self, alert: dict[str, Any]) -> dict[str, Any]:
        """Copy of an alert with its live review status merged in."""
        merged = dict(alert)
        merged["review_status"] = self._review_store.get(
            str(alert.get("alert_id", "")), default=str(alert.get("review_status", STATUS_NEW))
        )
        return merged

    def list_alerts(
        self,
        risk_category: str | None = None,
        review_status: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """Filtered page of alerts plus the unfiltered total.

        Args:
            risk_category: keep only HIGH / MEDIUM / LOW alerts.
            review_status: keep only alerts in this review status.
            limit: page size.
            offset: page start.

        Returns:
            Tuple of (page of alert dicts, total matching count).
        """
        alerts = [self._with_status(alert) for alert in self._alerts]
        if risk_category is not None:
            alerts = [alert for alert in alerts if alert.get("risk_category") == risk_category]
        if review_status is not None:
            alerts = [alert for alert in alerts if alert.get("review_status") == review_status]
        total = len(alerts)
        return alerts[offset : offset + limit], total

    def get_alert(self, alert_id: str) -> dict[str, Any] | None:
        """One alert with live review status, or ``None`` when unknown."""
        for alert in self._alerts:
            if str(alert.get("alert_id")) == alert_id:
                return self._with_status(alert)
        return None

    def set_review(self, alert_id: str, status: str) -> dict[str, Any]:
        """Apply a validated review-status transition and persist it.

        Args:
            alert_id: target alert.
            status: new review status (workflow-validated).

        Returns:
            The updated alert with its new review status.

        Raises:
            KeyError: unknown alert id.
            ValueError: unknown status or illegal transition.
        """
        if self.get_alert(alert_id) is None:
            raise KeyError(alert_id)
        self._review_store.set_status(alert_id, status)
        self._review_store.save()
        logger.info("alert %s review status -> %s", alert_id, status)
        updated = self.get_alert(alert_id)
        assert updated is not None  # get_alert succeeded above
        return updated

    def summarize(self) -> dict[str, Any]:
        """Queue counts by risk band and review status (for ``/metrics``)."""
        by_risk: dict[str, int] = {category: 0 for category in RISK_CATEGORIES}
        by_status: dict[str, int] = {status: 0 for status in REVIEW_STATUSES}
        for alert in self._alerts:
            risk = str(alert.get("risk_category", ""))
            if risk in by_risk:
                by_risk[risk] += 1
            status = self._with_status(alert)["review_status"]
            if status in by_status:
                by_status[status] += 1
        return {"total": len(self._alerts), "by_risk": by_risk, "by_review_status": by_status}
