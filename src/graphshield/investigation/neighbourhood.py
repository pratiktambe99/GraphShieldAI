"""Bounded neighbourhood retrieval around a flagged transaction.

An investigator needs the *relevant* part of the graph, not the whole thing.
This module does a deterministic breadth-first search from the transaction
node up to ``max_hops``, collecting neighbours with a hard global cap
(``max_nodes``) and a per-type cap (``max_per_type``) so a hub device or a
busy account cannot blow up the alert payload.

Every record cites a real snapshot node and the relation that reached it, so
the neighbourhood is verifiable against the graph rather than described in
prose.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import pandas as pd

from graphshield.investigation.context import InvestigationContext


@dataclass(frozen=True)
class NeighbourRecord:
    """One node in the bounded neighbourhood of a flagged transaction.

    Attributes:
        node_type: entity type (``account``, ``device``, ...).
        node_id: entity id in the snapshot.
        hop: BFS distance from the transaction (1 = direct neighbour).
        relation: relation label that connected it to the previous hop.
        observed_at: ISO-8601 UTC edge time, or ``None`` for static relations.
        parent_type: entity type of the node that reached it (the BFS parent).
        parent_id: entity id of the BFS parent, enabling edge reconstruction.
    """

    node_type: str
    node_id: str
    hop: int
    relation: str
    observed_at: str | None
    parent_type: str
    parent_id: str

    def to_json(self) -> dict[str, object]:
        """JSON-serialisable dict for the alert store."""
        return {
            "node_type": self.node_type,
            "node_id": self.node_id,
            "hop": self.hop,
            "relation": self.relation,
            "observed_at": self.observed_at,
            "parent_type": self.parent_type,
            "parent_id": self.parent_id,
        }


def retrieve_neighbourhood(
    ctx: InvestigationContext,
    tx_id: str,
    max_hops: int,
    max_nodes: int,
    max_per_type: int,
) -> list[NeighbourRecord]:
    """Bounded BFS neighbourhood of a transaction node.

    Search order is deterministic: each node's adjacency is pre-sorted, and
    records are finally sorted by ``(hop, node_type, node_id)``. Per-type and
    global caps are applied during collection, so the payload never exceeds
    the configured bounds even for hub nodes.

    Args:
        ctx: point-in-time fact context.
        tx_id: transaction to investigate (must be in the snapshot).
        max_hops: maximum BFS depth from the transaction.
        max_nodes: hard cap on collected neighbours.
        max_per_type: cap per entity type.

    Returns:
        Neighbour records; empty when the transaction is unknown to the
        snapshot.
    """
    start = ctx.transaction_index(tx_id)
    if start is None:
        return []
    records: list[NeighbourRecord] = []
    per_type: dict[str, int] = {}
    visited: set[tuple[str, int]] = {("transaction", start)}
    queue: deque[tuple[str, int, int]] = deque([("transaction", start, 0)])
    while queue:
        node_type, index, hop = queue.popleft()
        if hop >= max_hops or len(records) >= max_nodes:
            continue
        for ntype, nindex, rel, _direction, edge_ts in ctx.neighbours(node_type, index):
            if len(records) >= max_nodes:
                break
            if (ntype, nindex) in visited:
                continue
            if per_type.get(ntype, 0) >= max_per_type:
                continue
            visited.add((ntype, nindex))
            per_type[ntype] = per_type.get(ntype, 0) + 1
            observed = str(pd.Timestamp(edge_ts, unit="ns", tz="UTC")) if edge_ts is not None else None
            records.append(
                NeighbourRecord(
                    node_type=ntype,
                    node_id=ctx.node_id(ntype, nindex),
                    hop=hop + 1,
                    relation=rel,
                    observed_at=observed,
                    parent_type=str(node_type),
                    parent_id=ctx.node_id(node_type, index),
                )
            )
            queue.append((ntype, nindex, hop + 1))
    records.sort(key=lambda r: (r.hop, r.node_type, r.node_id))
    return records
