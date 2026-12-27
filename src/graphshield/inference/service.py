"""Serving-time scoring and investigation service (Phase 8).

The serving path is deliberately the *same* code path used in training and
evaluation (brief §66 — feature transformations use "the same versioned
preprocessing used in training"):

* snapshot graphs come from the Phase 3 builder at each split's cutoff;
* feature rows are the Phase 4 matrices produced by the train-fitted
  categorical encoder;
* the standardiser is fitted on the training split only;
* scores come from the Phase 6 ``build_bundle`` / ``score_bundle`` pair.

At startup the service scores every transaction of every split once;
requests then read from the in-memory score table, while evidence and
neighbourhood requests dispatch to the Phase 7 investigation layer against
the owning split's snapshot. Contract tests in ``tests/inference`` prove a
transaction scored here matches its batch score exactly.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray

from graphshield import __version__
from graphshield.features import FEATURE_COLUMNS, load_matrix
from graphshield.graph.builder import TemporalGraph, build_graph
from graphshield.investigation import (
    RISK_HIGH,
    RISK_LOW,
    RISK_MEDIUM,
    EvidenceItem,
    InvestigationContext,
    NeighbourRecord,
    extract_evidence,
    retrieve_neighbourhood,
    risk_category,
)
from graphshield.models.gnn import (
    GnnModel,
    build_bundle,
    fit_standardiser,
    score_bundle,
    snapshot_cutoffs,
)

logger = logging.getLogger("graphshield.inference")

_SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "test")
_REQUIRED_CONFIG_SECTIONS: tuple[str, ...] = (
    "seed",
    "model_name",
    "risk_bands",
    "neighbourhood",
    "evidence",
)


@dataclass(frozen=True)
class ScoredTransaction:
    """One transaction's serving-time result: model output plus its context.

    Attributes:
        transaction_id: the scored transaction.
        fraud_score: model output in ``[0, 1]``.
        risk_category: HIGH / MEDIUM / LOW band against the frozen threshold.
        split: dataset split the transaction belongs to (its scoring snapshot).
        threshold: the frozen Phase 6 alerting threshold.
        model_name: model that produced the score.
        model_version: package version the model was served under.
        requires_investigation: true when the score is at/above threshold.
    """

    transaction_id: str
    fraud_score: float
    risk_category: str
    split: str
    threshold: float
    model_name: str
    model_version: str
    requires_investigation: bool

    def to_json(self) -> dict[str, Any]:
        """Serializable form for the API response schema."""
        return {
            "transaction_id": self.transaction_id,
            "fraud_score": self.fraud_score,
            "risk_category": self.risk_category,
            "split": self.split,
            "threshold": self.threshold,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "requires_investigation": self.requires_investigation,
        }


@dataclass
class _Snapshot:
    """One split's snapshot graph plus its lazily built investigation context."""

    split_name: str
    cutoff: str
    graph: TemporalGraph
    transactions: int
    band_counts: dict[str, int]
    alerts: int
    context: InvestigationContext | None = None


def _load_frozen_threshold(metrics_path: Path, model_name: str) -> float:
    """Read the Phase 6 frozen threshold; refuse to serve without it."""
    if not metrics_path.exists():
        msg = f"missing {metrics_path} — run scripts/run_gnns.py (Phase 6) first"
        raise FileNotFoundError(msg)
    metrics: dict[str, Any] = json.loads(metrics_path.read_text(encoding="utf-8"))
    thresholds: dict[str, Any] = metrics.get("thresholds", {})
    if model_name not in thresholds:
        msg = f"model {model_name!r} has no frozen threshold in {metrics_path}"
        raise KeyError(msg)
    return float(thresholds[model_name])


class ScoringService:
    """Load-once serving service: scores, transaction info, evidence, bands.

    Args:
        dataset_dir: root of a generated dataset (``raw/`` tables).
        artifacts_dir: root holding ``features/``, ``models/`` artifacts.
        config: parsed investigation config (model name, risk bands,
            neighbourhood bounds, evidence rules).
        generation_config: parsed generation config used to derive the three
            snapshot cutoffs.
        device: ``"auto"``, ``"cuda"`` or ``"cpu"``.

    Raises:
        FileNotFoundError: missing dataset, artifacts or frozen threshold.
        ValueError: config sections missing or malformed.
    """

    def __init__(
        self,
        dataset_dir: str | Path,
        artifacts_dir: str | Path,
        config: dict[str, Any],
        generation_config: dict[str, Any],
        device: str = "auto",
    ) -> None:
        """Build the service, scoring every split's transactions at once."""
        for section in _REQUIRED_CONFIG_SECTIONS:
            if section not in config:
                msg = f"investigation config missing section: {section}"
                raise ValueError(msg)
        self._dataset_dir = Path(dataset_dir)
        self._artifacts_dir = Path(artifacts_dir)
        self.model_name = str(config["model_name"])
        self.threshold = _load_frozen_threshold(
            self._artifacts_dir / "models" / "gnn_metrics.json", self.model_name
        )
        self.medium_fraction = float(config["risk_bands"]["medium_fraction"])
        self.neighbourhood_cfg: dict[str, Any] = config["neighbourhood"]
        self.evidence_cfg: dict[str, Any] = config["evidence"]
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = str(device)

        cutoffs = snapshot_cutoffs(generation_config)
        train_frame = load_matrix(self._artifacts_dir / "features", "train")
        self._standardiser = fit_standardiser(train_frame, FEATURE_COLUMNS)

        self.model = GnnModel.load(self._artifacts_dir / "models" / self.model_name)
        self.model.to(self.device)
        self.model.eval()

        self._snapshots: dict[str, _Snapshot] = {}
        self._scores: dict[str, tuple[str, float]] = {}
        for split_name in _SPLIT_NAMES:
            graph = build_graph(self._dataset_dir, as_of=cutoffs[split_name] or None)
            frame = load_matrix(self._artifacts_dir / "features", split_name)
            bundle = build_bundle(
                split_name, graph, frame, FEATURE_COLUMNS, self._standardiser, data=graph.data
            )
            with torch.no_grad():
                scores = score_bundle(self.model, bundle.to(self.device))
            ids = [str(tx_id) for tx_id in bundle.transaction_ids]
            band_counts = {RISK_HIGH: 0, RISK_MEDIUM: 0, RISK_LOW: 0}
            alerts = 0
            for tx_id, score in zip(ids, scores, strict=True):
                self._scores[tx_id] = (split_name, float(score))
                band_counts[risk_category(float(score), self.threshold, self.medium_fraction)] += 1
                if float(score) >= self.threshold:
                    alerts += 1
            self._snapshots[split_name] = _Snapshot(
                split_name=split_name,
                cutoff=str(cutoffs[split_name]),
                graph=graph,
                transactions=len(ids),
                band_counts=band_counts,
                alerts=alerts,
            )
            # ``bundle.to`` moved cloned tensors to the device; dropping the
            # bundle frees them while ``graph.data`` stays on CPU.
            del bundle
            logger.info(
                "scored %d %s transactions (snapshot as_of=%s)",
                len(ids),
                split_name,
                cutoffs[split_name] or "full graph",
            )

        transactions = pd.read_csv(self._dataset_dir / "raw" / "transactions.csv")
        transactions["timestamp"] = pd.to_datetime(transactions["timestamp"], utc=True, format="ISO8601")
        self._transactions = transactions.set_index(transactions["transaction_id"].astype(str))

    # -- construction ---------------------------------------------------------

    @classmethod
    def load(
        cls,
        dataset_dir: str | Path,
        artifacts_dir: str | Path,
        config_path: str | Path = Path("configs/investigation.json"),
        generation_config_path: str | Path = Path("configs/dev.json"),
        device: str = "auto",
    ) -> ScoringService:
        """Build a service from on-disk configs (the app's entry point)."""
        config: dict[str, Any] = json.loads(Path(config_path).read_text(encoding="utf-8"))
        generation_config: dict[str, Any] = json.loads(
            Path(generation_config_path).read_text(encoding="utf-8")
        )
        return cls(dataset_dir, artifacts_dir, config, generation_config, device=device)

    # -- introspection --------------------------------------------------------

    @property
    def standardiser(self) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        """The train-fitted ``(mean, std)`` pair used for serving."""
        return self._standardiser

    @property
    def dataset_dir(self) -> Path:
        """Dataset root this service was loaded from (provenance for operators)."""
        return self._dataset_dir

    def split_of(self, transaction_id: str) -> str | None:
        """Split owning a transaction, or ``None`` when unknown."""
        entry = self._scores.get(str(transaction_id))
        return entry[0] if entry is not None else None

    def model_metadata(self) -> dict[str, Any]:
        """Model / threshold / snapshot provenance for the ``/models`` route."""
        return {
            "model_name": self.model_name,
            "model_version": __version__,
            "threshold": self.threshold,
            "medium_fraction": self.medium_fraction,
            "device": self.device,
            "feature_count": len(FEATURE_COLUMNS),
            "splits": {
                name: {
                    "cutoff": snapshot.cutoff or "full graph",
                    "transactions": snapshot.transactions,
                }
                for name, snapshot in self._snapshots.items()
            },
        }

    def score_summary(self) -> dict[str, Any]:
        """Per-split band counts and alert counts for the ``/metrics`` route."""
        return {
            "model_name": self.model_name,
            "threshold": self.threshold,
            "total_transactions": len(self._scores),
            "splits": {
                name: {
                    "transactions": snapshot.transactions,
                    "high": snapshot.band_counts[RISK_HIGH],
                    "medium": snapshot.band_counts[RISK_MEDIUM],
                    "low": snapshot.band_counts[RISK_LOW],
                    "alerts": snapshot.alerts,
                }
                for name, snapshot in self._snapshots.items()
            },
        }

    # -- scoring and investigation -------------------------------------------

    def score_transaction(self, transaction_id: str) -> ScoredTransaction | None:
        """Score one transaction, or ``None`` when the id is unknown."""
        entry = self._scores.get(str(transaction_id))
        if entry is None:
            return None
        split_name, score = entry
        return ScoredTransaction(
            transaction_id=str(transaction_id),
            fraud_score=score,
            risk_category=risk_category(score, self.threshold, self.medium_fraction),
            split=split_name,
            threshold=self.threshold,
            model_name=self.model_name,
            model_version=__version__,
            requires_investigation=score >= self.threshold,
        )

    def transaction_info(self, transaction_id: str) -> dict[str, Any] | None:
        """Raw attribute row of a transaction, or ``None`` when unknown."""
        try:
            row = self._transactions.loc[str(transaction_id)]
        except KeyError:
            return None
        if isinstance(row, pd.DataFrame):  # duplicate id — refuse to guess
            msg = f"duplicate transaction id in dataset: {transaction_id}"
            raise ValueError(msg)
        info: dict[str, Any] = {"transaction_id": str(transaction_id)}
        for column in row.index:
            value = row[column]
            if column == "timestamp":
                info[column] = pd.Timestamp(value).isoformat()
            elif pd.isna(value):
                info[column] = None
            elif isinstance(value, (np.integer, np.floating)):
                info[column] = value.item()
            else:
                info[column] = str(value)
        return info

    def _context(self, split_name: str) -> InvestigationContext:
        """Investigation context of a split, built on first use."""
        snapshot = self._snapshots[split_name]
        if snapshot.context is None:
            logger.info("building investigation context for %s snapshot", split_name)
            snapshot.context = InvestigationContext(snapshot.graph, self._dataset_dir)
        return snapshot.context

    def evidence_for(self, transaction_id: str) -> list[EvidenceItem]:
        """Phase 7 evidence for a transaction (empty when the id is unknown)."""
        split_name = self.split_of(transaction_id)
        if split_name is None:
            return []
        return extract_evidence(self._context(split_name), str(transaction_id), self.evidence_cfg)

    def neighbourhood_for(self, transaction_id: str) -> list[NeighbourRecord]:
        """Bounded neighbourhood for a transaction (empty when unknown)."""
        split_name = self.split_of(transaction_id)
        if split_name is None:
            return []
        return retrieve_neighbourhood(
            self._context(split_name),
            str(transaction_id),
            max_hops=int(self.neighbourhood_cfg["max_hops"]),
            max_nodes=int(self.neighbourhood_cfg["max_nodes"]),
            max_per_type=int(self.neighbourhood_cfg["max_per_type"]),
        )
