"""Phase 3: temporal heterogeneous graph construction on PyTorch Geometric.

Turns the generated CSV dataset into a PyG ``HeteroData`` graph that obeys the
Phase 2 schema contract (``graphshield.graph.schema``), with two properties
the rest of the project depends on:

* **Point-in-time correctness** — ``build_graph(dataset_dir, as_of=...)``
  includes only nodes and edges whose observation time is at or before
  ``as_of``. Devices and merchants carry no absolute creation time: in the
  full graph the whole registry is present, but under a cutoff they appear
  only through usage observed at or before it.
* **Determinism** — node ids are mapped to contiguous indices in sorted id
  order, so the same dataset and cutoff always produce byte-identical
  artifacts (verified by hashing in the test suite).

Reverse relations (``rev_<relation>``) are materialised for every forward
relation so message-passing layers can aggregate in both directions.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch_geometric.data import HeteroData

from graphshield.graph.schema import NODE_TYPES, SchemaError, load_edges

# Node types whose source table carries an absolute creation timestamp.
# Devices and merchants have only relative ages, so they join the graph
# exclusively through usage edges observed before the cutoff.
_NODE_TIME_COLUMN: dict[str, str | None] = {
    "customer": "created_at",
    "account": "opened_at",
    "transaction": "timestamp",
    "device": None,
    "merchant": None,
}


def _parse_ts(frame: pd.DataFrame, column: str) -> pd.Series:
    """Parse an ISO-8601 column into timezone-aware UTC datetimes."""
    return pd.to_datetime(frame[column], utc=True, format="ISO8601")


def _to_ns(ts: pd.Series) -> list[int | None]:
    """Convert a datetime series to integer nanoseconds since the epoch."""
    epoch = pd.Timestamp(0, tz="UTC")
    out: list[int | None] = []
    for value in ts:
        out.append(None if pd.isna(value) else int((value - epoch) // pd.Timedelta(nanoseconds=1)))
    return out


@dataclass
class TemporalGraph:
    """A point-in-time heterogeneous graph plus its deterministic id mapping.

    Attributes:
        as_of: Inclusive UTC cutoff (ISO-8601) or ``None`` for the full graph.
        mapping: Per node type, the sorted list of entity ids; a node's index
            is its position in that list.
        node_times_ns: Per node type, observation time in epoch nanoseconds
            aligned with ``mapping`` (``None`` when the type has no absolute
            creation time — device, merchant).
        data: The PyG ``HeteroData`` container.
    """

    as_of: str | None
    mapping: dict[str, list[str]]
    node_times_ns: dict[str, list[int | None]]
    data: HeteroData

    def node_count(self, node_type: str) -> int:
        """Number of nodes of a given type in this graph."""
        return len(self.mapping[node_type])

    def relation_stores(self) -> list[tuple[str, str, str]]:
        """All (source, relation, target) store keys present in the graph."""
        return [store for store, _ in self.data.edge_items()]

    def validate(self) -> list[str]:
        """Self-check the built graph; returns human-readable violations.

        Checks: edge indices in range, reverse stores exist for every forward
        relation, and — when an ``as_of`` cutoff is set — no node time or edge
        timestamp exceeds it.
        """
        violations: list[str] = []
        cutoff = None
        if self.as_of is not None:
            cutoff = pd.Timestamp(self.as_of)
            if cutoff.tzinfo is None:
                cutoff = cutoff.tz_localize("UTC")

        # Node creation times must respect the cutoff.
        for node_type, times in self.node_times_ns.items():
            if cutoff is None:
                break
            for ts_ns in times:
                if ts_ns is not None and pd.Timestamp(ts_ns, unit="ns", tz="UTC") > cutoff:
                    violations.append(f"node of type {node_type} observed after as_of cutoff")
                    break

        stores = {(str(s), str(r), str(t)) for s, r, t in self.relation_stores()}
        for src, rel, tgt in sorted(stores):
            store = self.data[src, rel, tgt]
            edge_index: torch.Tensor = store["edge_index"]
            n_src = self.node_count(src)
            n_tgt = self.node_count(tgt)
            if edge_index.numel() and (
                int(edge_index[0].max()) >= n_src or int(edge_index[1].max()) >= n_tgt
            ):
                violations.append(f"edge_index out of range for store ({src}, {rel}, {tgt})")
            if not rel.startswith("rev_") and (tgt, f"rev_{rel}", src) not in stores:
                violations.append(f"missing reverse store for ({src}, {rel}, {tgt})")
            if cutoff is not None and "edge_timestamp" in store:
                edge_ts: torch.Tensor = store["edge_timestamp"]
                if edge_ts.numel():
                    latest = pd.Timestamp(int(edge_ts.max()), unit="ns", tz="UTC")
                    if latest > cutoff:
                        violations.append(f"store ({src}, {rel}, {tgt}) has edges after as_of cutoff")
        return violations

    def save(self, directory: str | Path) -> Path:
        """Persist mapping + graph deterministically; returns the directory."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = {
            "as_of": self.as_of,
            "mapping": self.mapping,
            "node_times_ns": self.node_times_ns,
        }
        (out / "graph_meta.json").write_text(json.dumps(meta, sort_keys=True), encoding="utf-8")
        torch.save(self.data, out / "graph.pt")
        return out

    @classmethod
    def load(cls, directory: str | Path) -> TemporalGraph:
        """Reload a graph persisted by :meth:`save`."""
        root = Path(directory)
        meta = json.loads((root / "graph_meta.json").read_text(encoding="utf-8"))
        data = torch.load(root / "graph.pt", weights_only=False)
        if not isinstance(data, HeteroData):
            raise SchemaError(f"not a HeteroData artifact: {root / 'graph.pt'}")
        return cls(
            as_of=meta["as_of"],
            mapping=meta["mapping"],
            node_times_ns=meta["node_times_ns"],
            data=data,
        )


def _entity_frame(dataset_dir: Path, node_type: str) -> pd.DataFrame:
    """Read one entity table with string dtype keys."""
    path = dataset_dir / NODE_TYPES[node_type].source_file
    if not path.exists():
        raise SchemaError(f"missing entity table: {path}")
    return pd.read_csv(path, dtype={NODE_TYPES[node_type].id_column: str})


def build_graph(dataset_dir: str | Path, as_of: str | pd.Timestamp | None = None) -> TemporalGraph:
    """Build the temporal heterogeneous graph for a generated dataset.

    Args:
        dataset_dir: Root of a Phase 1 generated dataset.
        as_of: Inclusive UTC cutoff. Nodes/edges observed after it are
            excluded, which is what makes Phase 4–6 evaluations leakage-free.

    Returns:
        A :class:`TemporalGraph` validated to be internally consistent.

    Raises:
        SchemaError: If the dataset violates referential integrity *within*
            the cutoff (an edge points at an entity excluded by the cutoff,
            or at an unknown id).
    """
    root = Path(dataset_dir)
    edges = load_edges(root).rename(columns={"timestamp": "event_timestamp"})

    cutoff: pd.Timestamp | None = None
    if as_of is not None:
        cutoff = pd.Timestamp(as_of)
        if cutoff.tzinfo is None:
            cutoff = cutoff.tz_localize("UTC")

    edges["ts_utc"] = pd.to_datetime(edges["event_timestamp"], utc=True, format="ISO8601")
    static = edges["relation"] == "OWNS"
    if cutoff is not None:
        edges = edges[static | (edges["ts_utc"] <= cutoff)]

    epoch = pd.Timestamp(0, tz="UTC")
    # Exact integer nanoseconds via Timestamp.value (no float rounding).
    edges["ts_ns"] = (
        edges["ts_utc"]
        .map(lambda v: None if pd.isna(v) else int(pd.Timestamp(v).value - epoch.value))
        .astype("Int64")
    )

    # --- Decide which nodes exist at the cutoff. -------------------------
    included: dict[str, set[str]] = {}
    node_times: dict[str, dict[str, int | None]] = {}
    for node_type in NODE_TYPES:
        frame = _entity_frame(root, node_type)
        time_col = _NODE_TIME_COLUMN[node_type]
        if time_col is None:
            continue  # device/merchant: usage-based, filled from edges below
        ts = _parse_ts(frame, time_col)
        keep = (
            frame[NODE_TYPES[node_type].id_column]
            if cutoff is None
            else frame.loc[ts <= cutoff, NODE_TYPES[node_type].id_column]
        )
        ids = keep.astype(str).tolist()
        included[node_type] = set(ids)
        kept_ts = ts if cutoff is None else ts[ts <= cutoff]
        node_times[node_type] = dict(zip(ids, _to_ns(kept_ts), strict=True))

    # Devices/merchants carry no absolute creation time. Without a cutoff the
    # full registry is included; with a cutoff only entities observed through
    # an edge at or before the cutoff may appear (leakage prevention).
    for node_type in ("device", "merchant"):
        if cutoff is None:
            registry = _entity_frame(root, node_type)
            included[node_type] = set(registry[NODE_TYPES[node_type].id_column].astype(str))
        else:
            used = edges.loc[edges["target_type"] == node_type, "target_id"].astype(str)
            included[node_type] = set(used)
        node_times[node_type] = {nid: None for nid in included[node_type]}

    # --- Map ids to contiguous indices (sorted → deterministic). ---------
    mapping = {ntype: sorted(ids) for ntype, ids in included.items()}
    index_of = {ntype: {nid: i for i, nid in enumerate(ids)} for ntype, ids in mapping.items()}

    # --- Build typed edge index arrays. -----------------------------------
    grouped: dict[tuple[str, str, str], list[tuple[int, int, int | None]]] = defaultdict(list)
    ts_column = edges["ts_ns"]
    for pos, row in enumerate(edges.itertuples(index=False)):
        src_ids = index_of.get(str(row.source_type))
        tgt_ids = index_of.get(str(row.target_type))
        if src_ids is None or str(row.source_id) not in src_ids:
            raise SchemaError(f"edge source excluded by cutoff or unknown: {row.source_id}")
        if tgt_ids is None or str(row.target_id) not in tgt_ids:
            raise SchemaError(f"edge target excluded by cutoff or unknown: {row.target_id}")
        ts_raw = ts_column.iat[pos]
        ts_ns = None if pd.isna(ts_raw) else int(ts_raw)
        key = (str(row.source_type), str(row.relation), str(row.target_type))
        grouped[key].append((src_ids[str(row.source_id)], tgt_ids[str(row.target_id)], ts_ns))

    data = HeteroData()
    for node_type, ids in mapping.items():
        data[node_type].num_nodes = len(ids)

    for (src, rel, tgt), entries in sorted(grouped.items()):
        edge_index = torch.tensor([[s, t] for s, t, _ in entries], dtype=torch.long).t().contiguous()
        data[src, rel, tgt].edge_index = edge_index
        data[tgt, f"rev_{rel}", src].edge_index = edge_index.flip(0).contiguous()
        timestamps = [ts for _, _, ts in entries]
        if any(ts is not None for ts in timestamps):
            ts_tensor = torch.tensor([ts if ts is not None else 0 for ts in timestamps], dtype=torch.long)
            data[src, rel, tgt].edge_timestamp = ts_tensor
            data[tgt, f"rev_{rel}", src].edge_timestamp = ts_tensor

    graph = TemporalGraph(
        as_of=None if cutoff is None else cutoff.isoformat(),
        mapping=mapping,
        node_times_ns={ntype: [node_times[ntype].get(nid) for nid in ids] for ntype, ids in mapping.items()},
        data=data,
    )
    violations = graph.validate()
    if violations:
        raise SchemaError("built graph failed self-validation: " + "; ".join(violations))
    return graph


def temporal_subgraph(
    graph: TemporalGraph,
    seed_transaction_ids: Iterable[str],
    max_hops: int = 2,
) -> tuple[HeteroData, dict[str, list[str]]]:
    """Extract the ``max_hops``-hop neighbourhood around seed transactions.

    Walks every relation in both directions (forward stores and their
    materialised ``rev_`` counterparts) via breadth-first search, then returns
    a fresh ``HeteroData`` with remapped contiguous indices.

    Returns:
        ``(subgraph, mapping)`` where mapping lists the entity ids retained
        per node type, indexed by position.
    """
    if max_hops < 1:
        raise ValueError("max_hops must be >= 1")

    # Adjacency: node (type, index) -> neighbour (type, index).
    adjacency: dict[tuple[str, int], list[tuple[str, int]]] = defaultdict(list)
    for store, _ in graph.data.edge_items():
        src, rel, tgt = (str(part) for part in store)
        edge_index: torch.Tensor = graph.data[store]["edge_index"]
        if rel.startswith("rev_"):
            continue  # reverse direction is already covered by the forward store
        for s, t in zip(edge_index[0].tolist(), edge_index[1].tolist(), strict=True):
            adjacency[(src, int(s))].append((tgt, int(t)))
            adjacency[(tgt, int(t))].append((src, int(s)))

    tx_index = {nid: i for i, nid in enumerate(graph.mapping["transaction"])}
    frontier: set[tuple[str, int]] = {
        ("transaction", tx_index[t]) for t in seed_transaction_ids if t in tx_index
    }
    collected: set[tuple[str, int]] = set(frontier)
    for _ in range(max_hops):
        nxt: set[tuple[str, int]] = set()
        for node in frontier:
            for neighbour in adjacency.get(node, ()):
                if neighbour not in collected:
                    nxt.add(neighbour)
        collected |= nxt
        frontier = nxt
        if not frontier:
            break

    # Remap collected nodes to contiguous per-type indices.
    per_type: dict[str, list[tuple[int, int]]] = defaultdict(list)  # (old_idx, new_idx)
    new_mapping: dict[str, list[str]] = defaultdict(list)
    for node_type, ids in graph.mapping.items():
        kept = sorted(old for t, old in collected if t == node_type)
        for new, old in enumerate(kept):
            per_type[node_type].append((old, new))
            new_mapping[node_type].append(ids[old])
    remap = {node_type: {old: new for old, new in pairs} for node_type, pairs in per_type.items()}

    sub = HeteroData()
    for node_type, ids in new_mapping.items():
        sub[node_type].num_nodes = len(ids)
    for store, _ in graph.data.edge_items():
        src, rel, tgt = (str(part) for part in store)
        edge_index = graph.data[store]["edge_index"]
        keep_s: list[int] = []
        keep_t: list[int] = []
        keep_pos: list[int] = []
        for pos, (s, t) in enumerate(zip(edge_index[0].tolist(), edge_index[1].tolist(), strict=True)):
            src_new = remap.get(src, {}).get(int(s))
            tgt_new = remap.get(tgt, {}).get(int(t))
            if src_new is not None and tgt_new is not None:
                keep_s.append(src_new)
                keep_t.append(tgt_new)
                keep_pos.append(pos)
        if not keep_s:
            continue
        new_index = torch.tensor([[s, t] for s, t in zip(keep_s, keep_t, strict=True)], dtype=torch.long).t()
        sub[store]["edge_index"] = new_index.contiguous()
        if "edge_timestamp" in graph.data[store]:
            old_ts: torch.Tensor = graph.data[store]["edge_timestamp"]
            sub[store]["edge_timestamp"] = old_ts[torch.tensor(keep_pos, dtype=torch.long)]
    return sub, dict(new_mapping)
