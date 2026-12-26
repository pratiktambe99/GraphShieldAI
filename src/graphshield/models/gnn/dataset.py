"""Leakage-safe graph dataset assembly for the Phase 6 GNN experiments.

Strategy (the brief's "documented safe snapshot" option, §8.3):

* Every split is scored on a graph snapshotted at the **end of that split's
  window** — ``train`` at ``start_date + train_end_day``, ``validation`` at
  ``start_date + validation_end_day``, ``test`` on the full graph (the test
  window is the last one, so "end of data" is its window end). Snapshots are
  built with the same deterministic :func:`graphshield.graph.builder.build_graph`
  used in Phase 3, so the point-in-time invariants tested there hold here.
* Training never sees validation or test transactions: the training snapshot
  cutoff precedes both windows.
* Transaction node features are the Phase 4 tabular contract features
  (point-in-time per transaction) plus label-free log-degree features;
  non-transaction node types carry only log-degree features. **No label or
  scenario information enters any node feature** — labels are attached to
  seed transactions only, at training/evaluation time.
* Seed alignment uses the graph's deterministic sorted-id mapping: a seed's
  node index is its position in ``mapping["transaction"]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from torch_geometric.data import HeteroData

from graphshield.graph.builder import TemporalGraph, build_graph

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.floating]


def snapshot_cutoffs(generation_config: dict[str, Any]) -> dict[str, str]:
    """Compute the three point-in-time snapshot cutoffs from a generation config.

    Args:
        generation_config: parsed ``configs/dev.json``-style dict with
            ``start_date``, ``train_end_day`` and ``validation_end_day``.

    Returns:
        ``{"train": iso_cutoff, "validation": iso_cutoff, "test": ""}`` where
        the empty test cutoff means "full graph, no cutoff".
    """
    start = pd.Timestamp(generation_config["start_date"])
    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    train_cutoff = start + pd.Timedelta(days=int(generation_config["train_end_day"]))
    val_cutoff = start + pd.Timedelta(days=int(generation_config["validation_end_day"]))
    return {
        "train": train_cutoff.isoformat(),
        "validation": val_cutoff.isoformat(),
        "test": "",
    }


def build_snapshots(dataset_dir: str | Path, cutoffs: dict[str, str]) -> dict[str, TemporalGraph]:
    """Build the train/validation/test snapshots for the three splits.

    Args:
        dataset_dir: root of a generated dataset.
        cutoffs: output of :func:`snapshot_cutoffs`; empty string = no cutoff.

    Returns:
        ``{split_name: TemporalGraph}``.
    """
    graphs: dict[str, TemporalGraph] = {}
    for split_name, cutoff in cutoffs.items():
        graphs[split_name] = build_graph(dataset_dir, as_of=cutoff or None)
    return graphs


def forward_stores(data: HeteroData) -> list[tuple[str, str, str]]:
    """All non-``rev_`` edge stores in deterministic sorted order.

    Reverse stores are materialised duplicates of forward edges; iterating
    forward stores only keeps degree features and relation counts free of
    double counting.
    """
    stores = [
        (str(src), str(rel), str(tgt))
        for (src, rel, tgt), _ in data.edge_items()
        if not str(rel).startswith("rev_")
    ]
    return sorted(stores)


def degree_features(data: HeteroData) -> dict[str, torch.Tensor]:
    """Label-free ``log1p`` degree features per node type.

    For every forward store ``(src, rel, tgt)`` the source type gains one
    out-degree column and the target type one in-degree column, in sorted
    store order. Degrees are computed from the snapshot graph itself, so they
    are automatically point-in-time correct and contain no label information.
    """
    columns: dict[str, list[torch.Tensor]] = {ntype: [] for ntype, _ in data.node_items()}
    for src, rel, tgt in forward_stores(data):
        edge_index: torch.Tensor = data[(src, rel, tgt)]["edge_index"]
        out_deg = torch.bincount(edge_index[0], minlength=int(data[src].num_nodes)).float()
        in_deg = torch.bincount(edge_index[1], minlength=int(data[tgt].num_nodes)).float()
        columns[src].append(torch.log1p(out_deg))
        columns[tgt].append(torch.log1p(in_deg))
    features: dict[str, torch.Tensor] = {}
    for ntype, _node in data.node_items():
        num = int(data[ntype].num_nodes)
        if columns[ntype]:
            features[ntype] = torch.stack(columns[ntype], dim=1)
        else:
            features[ntype] = torch.zeros(num, 0)
        assert features[ntype].shape[0] == num
    return features


@dataclass
class GnnBundle:
    """One split ready for GNN training or evaluation.

    Attributes:
        split_name: ``train`` / ``validation`` / ``test``.
        data: the snapshot ``HeteroData`` (CPU tensors by default).
        x: per-node-type feature matrices, aligned with ``data`` node order.
        seed_indices: node indices (into the ``transaction`` store) of the
            seed transactions, row-aligned with ``transaction_ids``.
        transaction_ids: seed transaction ids in row order.
        y: integer labels for the seeds (attached at training/evaluation
            time only — never part of ``x``).
        scenarios: per-seed fraud scenario strings (error analysis).
    """

    split_name: str
    data: HeteroData
    x: dict[str, torch.Tensor]
    seed_indices: torch.Tensor
    transaction_ids: list[str]
    y: IntArray | None = None
    scenarios: NDArray[np.object_] | None = None

    def to(self, device: str | torch.device) -> GnnBundle:
        """Return a copy of every tensor moved to ``device``."""
        return GnnBundle(
            split_name=self.split_name,
            data=self.data.to(device),
            x={ntype: tensor.to(device) for ntype, tensor in self.x.items()},
            seed_indices=self.seed_indices.to(device),
            transaction_ids=self.transaction_ids,
            y=self.y,
            scenarios=self.scenarios,
        )


def fit_standardiser(
    frame: pd.DataFrame, feature_columns: tuple[str, ...]
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Train-split-only mean/std for the contract features (zero-variance → 1.0)."""
    values = frame.loc[:, list(feature_columns)].to_numpy(dtype=np.float64)
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean.astype(np.float64), std.astype(np.float64)


def build_bundle(
    split_name: str,
    graph: TemporalGraph,
    frame: pd.DataFrame,
    feature_columns: tuple[str, ...],
    standardiser: tuple[NDArray[np.floating], NDArray[np.floating]] | None = None,
    y: IntArray | None = None,
    scenarios: NDArray[np.object_] | None = None,
    data: HeteroData | None = None,
) -> GnnBundle:
    """Assemble one :class:`GnnBundle` from a snapshot, a split frame and features.

    Args:
        split_name: name of the split this bundle represents.
        graph: the snapshot graph (used for mapping + degree features).
        frame: rows of one split's feature matrix (``transaction_id`` column
            plus the contract feature columns).
        feature_columns: the tabular contract columns, in contract order.
        standardiser: ``(mean, std)`` fitted on the **training** split only;
            ``None`` skips standardisation (toy tests only).
        y: seed labels (targets only — never features).
        scenarios: per-seed scenario labels for error analysis.
        data: optional pre-modified graph data (e.g. device edges removed for
            the ablation); defaults to ``graph.data``.

    Returns:
        A bundle whose seed rows of ``x["transaction"]`` are row-aligned
        with ``frame``.
    """
    data = graph.data if data is None else data
    degrees = degree_features(data)

    tx_ids = [str(t) for t in frame["transaction_id"].astype(str)]
    tx_index_map = {nid: i for i, nid in enumerate(graph.mapping["transaction"])}
    try:
        seed_positions = np.asarray([tx_index_map[t] for t in tx_ids], dtype=np.int64)
    except KeyError as exc:
        msg = f"seed transaction missing from snapshot: {exc.args[0]}"
        raise KeyError(msg) from exc

    tabular = frame.loc[:, list(feature_columns)].to_numpy(dtype=np.float64)
    if standardiser is not None:
        mean, std = standardiser
        tabular = (tabular - mean) / std
    tabular_tensor = torch.tensor(tabular, dtype=torch.float32)

    # Transaction nodes: degree features for every node, contract features
    # only at seed rows (non-seed transactions act as context, not seeds).
    degree_tx = degrees["transaction"]
    num_tx = int(data["transaction"].num_nodes)
    x_transaction = torch.zeros(num_tx, degree_tx.shape[1] + tabular_tensor.shape[1])
    x_transaction[:, : degree_tx.shape[1]] = degree_tx
    seed_rows = torch.tensor(seed_positions, dtype=torch.long)
    x_transaction[seed_rows, degree_tx.shape[1] :] = tabular_tensor

    x: dict[str, torch.Tensor] = {"transaction": x_transaction}
    for ntype, tensor in degrees.items():
        if ntype != "transaction":
            x[ntype] = tensor

    return GnnBundle(
        split_name=split_name,
        data=data,
        x=x,
        seed_indices=torch.tensor(seed_positions, dtype=torch.long),
        transaction_ids=tx_ids,
        y=y,
        scenarios=scenarios,
    )


def remove_device_stores(data: HeteroData) -> HeteroData:
    """Return a copy of ``data`` with every USES_DEVICE store removed.

    Used by the Phase 6 ablation: without device edges the model cannot see
    shared-device rings, so its recall on the ``shared_device`` scenario
    should collapse — the hypothesis test for "structure matters".
    """
    clone = data.clone()
    for store, _ in list(clone.edge_items()):
        src, rel, tgt = (str(part) for part in store)
        if rel in ("USES_DEVICE", "rev_USES_DEVICE"):
            del clone[(src, rel, tgt)]
    return clone
