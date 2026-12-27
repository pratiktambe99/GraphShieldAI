"""Point-in-time fact context for the investigation layer.

The evidence extractors (``graphshield.investigation.evidence``) may only
cite facts that were **observable at the snapshot's cutoff**: entities and
edges present in the point-in-time graph, plus attributes of transactions
that the graph contains. This module is the single gate for those facts:

* adjacency is built once per snapshot from the forward edge stores (both
  traversal directions per node), with edge timestamps where declared;
* transaction attributes come from ``raw/transactions.csv`` but are exposed
  **only for transactions present in the snapshot mapping** — a future
  transaction simply has no row, so no extractor can accidentally cite one;
* device sharing resolves through both the historical ``account USES_DEVICE``
  edges (``first_seen_at``) and per-transaction ``USES_DEVICE`` edges, so
  the count is "accounts as of time T", not "accounts ever".

Determinism: every lookup returns sorted or insertion-ordered results with
stable tie-breaks, so two runs over the same snapshot produce identical
evidence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from graphshield.graph.builder import TemporalGraph

# (node_type, node_index, relation, direction, observed_at_ns)
# direction is "out" when the edge leaves the node, "in" when it arrives.
# observed_at_ns is epoch nanoseconds for timestamped relations, None for
# static ones (OWNS).
AdjEntry = tuple[str, int, str, str, int | None]

_NS_PER_HOUR = 3_600 * 1_000_000_000


class InvestigationContext:
    """Read-only, point-in-time fact base for one graph snapshot.

    Attributes:
        graph: the snapshot the context was built from.
        cutoff_ns: snapshot cutoff in epoch nanoseconds, or ``None`` for the
            full (uncut) graph.
    """

    def __init__(self, graph: TemporalGraph, dataset_dir: str | Path) -> None:
        """Load entity tables and pre-compute adjacency and fact indices.

        Args:
            graph: a Phase 3 :class:`TemporalGraph` snapshot.
            dataset_dir: root of the generated dataset (raw CSVs).

        Raises:
            ValueError: if the graph has no transaction nodes.
        """
        self.graph = graph
        root = Path(dataset_dir)
        self.cutoff_ns: int | None = None
        if graph.as_of:
            cutoff = pd.Timestamp(graph.as_of)
            if cutoff.tzinfo is None:
                cutoff = cutoff.tz_localize("UTC")
            self.cutoff_ns = int((cutoff - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(nanoseconds=1))

        transactions = pd.read_csv(root / "raw" / "transactions.csv")
        devices = pd.read_csv(root / "raw" / "devices.csv")
        self._device_type = dict(
            zip(devices["device_id"].astype(str), devices["device_type"].astype(str), strict=True)
        )

        # Transaction attributes, keyed by id — restricted to the snapshot.
        self._tx_index: dict[str, int] = {tid: i for i, tid in enumerate(graph.mapping["transaction"])}
        self._tx_rows: dict[str, dict[str, Any]] = {}
        tx_frame = transactions[transactions["transaction_id"].astype(str).isin(self._tx_index)]
        for record in tx_frame.to_dict("records"):
            ts = pd.Timestamp(str(record["timestamp"]))
            destination = record["destination_account_id"]
            merchant = record["merchant_id"]
            device = record["device_id"]
            self._tx_rows[str(record["transaction_id"])] = {
                "timestamp_ns": int((ts - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(nanoseconds=1)),
                "timestamp": ts,
                "type": str(record["type"]),
                "amount": float(record["amount"]),
                "source_account_id": str(record["source_account_id"]),
                "destination_account_id": None if pd.isna(destination) else str(destination),
                "merchant_id": None if pd.isna(merchant) else str(merchant),
                "device_id": None if pd.isna(device) else str(device),
                "channel": str(record["channel"]),
                "currency": str(record["currency"]),
                "origin_country": str(record["origin_country"]),
                "destination_country": str(record["destination_country"]),
            }

        # Adjacency over forward stores (both directions per node).
        self._adjacency: dict[tuple[str, int], list[AdjEntry]] = {}
        self._account_tx: dict[int, list[tuple[int, int]]] = {}
        self._tx_destinations: dict[int, list[tuple[int, int]]] = {}
        self._tx_source_account: dict[int, int] = {}
        # device index -> (transaction index | None, account index | None, ts, via)
        self._device_accounts_raw: dict[int, list[tuple[int | None, int | None, int | None, str]]] = {}
        self._account_device_first_seen: dict[tuple[int, int], int] = {}
        self._build_facts()

    # -- construction helpers -------------------------------------------------

    def _add_adj(
        self, src: tuple[str, int], dst: tuple[str, int], relation: str, direction: str, ts: int | None
    ) -> None:
        """Register one directed adjacency entry on both endpoints."""
        self._adjacency.setdefault(src, []).append((dst[0], dst[1], relation, direction, ts))
        self._adjacency.setdefault(dst, []).append((src[0], src[1], relation, "rev_" + direction, ts))

    @staticmethod
    def _edge_ts(store: Any) -> list[int | None]:
        """Edge timestamps of a store as plain ints (None when absent)."""
        if "edge_timestamp" not in store:
            return []
        return [None if value is None else int(value) for value in store["edge_timestamp"].tolist()]

    def _build_facts(self) -> None:
        """Pre-compute adjacency and the fact indices used by extractors."""
        self._account_index = {aid: i for i, aid in enumerate(self.graph.mapping["account"])}
        self._device_index = {did: i for i, did in enumerate(self.graph.mapping["device"])}
        for (src_type, relation, tgt_type), store in self.graph.data.edge_items():
            src_type, relation, tgt_type = str(src_type), str(relation), str(tgt_type)
            if relation.startswith("rev_"):
                continue  # reverse stores are duplicates; forward stores cover both directions
            edge_index: Any = store["edge_index"]
            timestamps = self._edge_ts(store)
            srcs = edge_index[0].tolist()
            tgts = edge_index[1].tolist()
            for pos, (s, t) in enumerate(zip(srcs, tgts, strict=True)):
                ts = timestamps[pos] if pos < len(timestamps) else None
                src_node = (src_type, int(s))
                dst_node = (tgt_type, int(t))
                self._add_adj(src_node, dst_node, relation, "out", ts)
                if (src_type, relation) == ("account", "INITIATES") and (tgt_type == "transaction"):
                    self._account_tx.setdefault(int(s), []).append((int(t), ts if ts is not None else 0))
                    self._tx_source_account[int(t)] = int(s)
                elif (src_type, relation) == ("transaction", "TRANSFERS_TO"):
                    self._tx_destinations.setdefault(int(s), []).append((int(t), ts if ts is not None else 0))
                elif (src_type, relation) == ("transaction", "USES_DEVICE"):
                    self._device_accounts_raw.setdefault(int(t), []).append((int(s), None, ts, "transaction"))
                elif (src_type, relation) == ("account", "USES_DEVICE"):
                    self._device_accounts_raw.setdefault(int(t), []).append((None, int(s), ts, "historical"))
                    if ts is not None:
                        key = (int(s), int(t))
                        if (
                            key not in self._account_device_first_seen
                            or ts < self._account_device_first_seen[key]
                        ):
                            self._account_device_first_seen[key] = ts
        # Deterministic order inside every adjacency bucket.
        for entries in self._adjacency.values():
            entries.sort(key=lambda e: (e[0], e[1], e[2], e[3]))

    # -- id <-> index helpers --------------------------------------------------

    def transaction_index(self, transaction_id: str) -> int | None:
        """Node index of a transaction in this snapshot, or ``None``."""
        return self._tx_index.get(str(transaction_id))

    def node_id(self, node_type: str, index: int) -> str:
        """Entity id of a node index (KeyError for unknown types)."""
        return self.graph.mapping[node_type][index]

    def index_of(self, node_type: str, node_id: str) -> int | None:
        """Index of an entity id, or ``None`` when absent from the snapshot."""
        if node_type == "account":
            return self._account_index.get(str(node_id))
        if node_type == "device":
            return self._device_index.get(str(node_id))
        try:
            return self.graph.mapping[node_type].index(str(node_id))
        except ValueError:
            return None

    # -- fact accessors ---------------------------------------------------------

    def transaction_row(self, transaction_id: str) -> dict[str, Any] | None:
        """Attribute row of a transaction **if the snapshot contains it**.

        Returns ``None`` for transactions after the cutoff — the point-in-time
        gate that keeps extractors from citing future facts.
        """
        return self._tx_rows.get(str(transaction_id))

    def neighbours(self, node_type: str, index: int) -> list[AdjEntry]:
        """Sorted adjacency entries of one node (both directions)."""
        return list(self._adjacency.get((node_type, index), ()))

    def device_accounts(self, device_id: str, until_ns: int) -> list[tuple[str, int | None, str]]:
        """Distinct accounts linked to a device at or before ``until_ns``.

        Resolves both historical ``account USES_DEVICE`` edges (``first_seen_at``)
        and per-transaction ``USES_DEVICE`` edges (source account of the using
        transaction). Each account appears once with its earliest observation
        time and the relation that first linked it.

        Returns:
            ``(account_id, observed_at_ns, via)`` tuples sorted by account id.
        """
        device_index = self.index_of("device", device_id)
        if device_index is None:
            return []
        best: dict[str, tuple[int | None, str]] = {}
        for tx_idx, acc_idx, ts, via in self._device_accounts_raw.get(device_index, ()):
            if ts is None or ts > until_ns:
                continue
            if via == "transaction":
                if tx_idx is None:
                    continue
                src = self._tx_source_account.get(tx_idx)
                if src is None:
                    continue
                account_id = self.graph.mapping["account"][src]
            else:
                if acc_idx is None:
                    continue
                account_id = self.graph.mapping["account"][acc_idx]
            current = best.get(account_id)
            if current is None or current[0] is None or ts < current[0]:
                best[account_id] = (ts, via)
        return [(account_id, times[0], times[1]) for account_id, times in sorted(best.items())]

    def account_device_first_seen(self, account_id: str, device_id: str) -> int | None:
        """First-observed usage time (epoch ns) of a device by an account."""
        account_index = self.index_of("account", account_id)
        device_index = self.index_of("device", device_id)
        if account_index is None or device_index is None:
            return None
        return self._account_device_first_seen.get((account_index, device_index))

    def account_transactions(
        self, account_id: str, since_ns: int | None = None, until_ns: int | None = None
    ) -> list[tuple[str, int, float]]:
        """Transactions initiated by an account within ``[since_ns, until_ns]``.

        Returns:
            ``(transaction_id, timestamp_ns, amount)`` sorted by time then id.
            Amounts are attributes of transactions the snapshot contains, so
            they are observable at the cutoff.
        """
        account_index = self.index_of("account", account_id)
        if account_index is None:
            return []
        out: list[tuple[str, int, float]] = []
        for tx_idx, ts in self._account_tx.get(account_index, ()):
            if since_ns is not None and ts < since_ns:
                continue
            if until_ns is not None and ts > until_ns:
                continue
            tx_id = self.graph.mapping["transaction"][tx_idx]
            row = self._tx_rows.get(tx_id)
            amount = float(row["amount"]) if row is not None else float("nan")
            out.append((tx_id, ts, amount))
        out.sort(key=lambda item: (item[1], item[0]))
        return out

    def transaction_destinations(self, tx_index: int) -> list[tuple[str, int]]:
        """Destination accounts of a transaction (TRANSFERS_TO edges)."""
        out: list[tuple[str, int]] = []
        for acc_idx, ts in self._tx_destinations.get(tx_index, ()):
            out.append((self.graph.mapping["account"][acc_idx], ts))
        out.sort(key=lambda item: (item[1], item[0]))
        return out

    def transaction_source_account(self, tx_index: int) -> str | None:
        """Source account id of a transaction (INITIATES edge)."""
        acc_idx = self._tx_source_account.get(tx_index)
        if acc_idx is None:
            row_tx_id = self.graph.mapping["transaction"][tx_index]
            row = self._tx_rows.get(row_tx_id)
            return str(row["source_account_id"]) if row is not None else None
        return self.graph.mapping["account"][acc_idx]

    def device_type(self, device_id: str) -> str | None:
        """Device type attribute (MOBILE/DESKTOP/...), if the device exists."""
        return self._device_type.get(str(device_id))


def hours_to_ns(hours: float) -> int:
    """Convert a duration in hours to integer nanoseconds."""
    return int(hours * _NS_PER_HOUR)
