"""Ranked path retrieval for the investigation layer.

Two transparent, graph-fact-based path patterns are supported:

* **shared-device paths** — other accounts that used the same device as the
  flagged transaction, as of the transaction's timestamp;
* **transfer chains** — accounts the flagged transaction's destination went
  on to move funds to within a bounded time window (money-movement pattern).

Every record cites entity ids that exist in the snapshot, so an investigator
can retrace the path in the graph without trusting any narrative text.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import pandas as pd

from graphshield.investigation.context import InvestigationContext, hours_to_ns


@dataclass(frozen=True)
class PathRecord:
    """One ranked path through the snapshot graph.

    Attributes:
        entity_ids: ordered entity ids along the path (for shared-device
            paths the first element is the flagged transaction's source
            account; for transfer chains it is the destination account).
        observed_at_ns: epoch ns of the latest edge on the path.
        hops: number of edges traversed.
        relation: short pattern label ("shared_device" / "transfer_chain").
    """

    entity_ids: tuple[str, ...]
    observed_at_ns: int
    hops: int
    relation: str

    def observed_at_iso(self) -> str:
        """ISO-8601 UTC timestamp of the latest edge on the path."""
        return str(pd.Timestamp(self.observed_at_ns, unit="ns", tz="UTC"))


def _rank(records: list[PathRecord]) -> list[PathRecord]:
    """Deterministic ranking: more hops first, then most recent, then id order."""
    return sorted(records, key=lambda r: (-r.hops, -r.observed_at_ns, r.entity_ids))


def shared_device_partners(ctx: InvestigationContext, tx_id: str, limit: int = 10) -> list[PathRecord]:
    """Accounts sharing the flagged transaction's device, as of its timestamp.

    The flagged transaction's own source account is excluded — the interesting
    fact is *other* accounts linked to the same device.

    Args:
        ctx: point-in-time fact context.
        tx_id: transaction to investigate (must be in the snapshot).
        limit: maximum number of partner accounts returned.

    Returns:
        Ranked :class:`PathRecord` list; empty when the transaction has no
        device or no other accounts used that device by time T.
    """
    row = ctx.transaction_row(tx_id)
    if row is None or row["device_id"] is None:
        return []
    source_account = str(row["source_account_id"])
    device_id = str(row["device_id"])
    records: list[PathRecord] = []
    for account_id, observed_ns, _via in ctx.device_accounts(device_id, until_ns=row["timestamp_ns"]):
        if account_id == source_account or observed_ns is None:
            continue
        records.append(
            PathRecord(
                entity_ids=(source_account, device_id, account_id),
                observed_at_ns=observed_ns,
                hops=2,
                relation="shared_device",
            )
        )
    return _rank(records)[:limit]


def transfer_chain(
    ctx: InvestigationContext,
    tx_id: str,
    window_hours: float,
    max_depth: int = 3,
    limit: int = 5,
) -> list[PathRecord]:
    """Chains of onward money movement from the flagged transaction's destination.

    Starting at the destination account of ``tx_id``, follows ``INITIATES``
    edges forward in time (after the flagged transaction, within
    ``window_hours``) and ``TRANSFERS_TO`` edges to the next account, up to
    ``max_depth`` transactions deep. Only edges present in the snapshot are
    traversed, so chains never cite future activity.

    Args:
        ctx: point-in-time fact context.
        tx_id: transaction to investigate (must be in the snapshot).
        window_hours: how far after the flagged transaction to look.
        max_depth: maximum number of onward transactions in a chain.
        limit: maximum number of chains returned.

    Returns:
        Ranked :class:`PathRecord` list; empty when the transaction has no
        destination account or no onward movement within the window.
    """
    tx_index = ctx.transaction_index(tx_id)
    if tx_index is None:
        return []
    row = ctx.transaction_row(tx_id)
    if row is None:
        return []
    start_ns = row["timestamp_ns"]
    end_ns = start_ns + hours_to_ns(window_hours)
    records: list[PathRecord] = []

    # BFS over accounts: each queued account is "an account that received
    # funds". Expand one onward transaction step at a time.
    queue: deque[tuple[str, tuple[str, ...], int, int]] = deque()
    for dest_account, dest_ts in ctx.transaction_destinations(tx_index):
        queue.append((dest_account, (dest_account,), 0, dest_ts))
    seen_transactions: set[str] = set()
    while queue and len(records) < limit:
        account, prefix, depth, _last_ns = queue.popleft()
        if depth >= max_depth:
            continue
        for tx_id2, ts, _amount in ctx.account_transactions(account, since_ns=start_ns + 1, until_ns=end_ns):
            if tx_id2 == tx_id or tx_id2 in seen_transactions:
                continue
            seen_transactions.add(tx_id2)
            tx_index2 = ctx.transaction_index(tx_id2)
            if tx_index2 is None:  # pragma: no cover — edges imply snapshot membership
                continue
            for dest_account, dest_ts in ctx.transaction_destinations(tx_index2):
                if dest_ts > end_ns:
                    continue
                new_prefix = prefix + (tx_id2, dest_account)
                records.append(
                    PathRecord(
                        entity_ids=new_prefix,
                        observed_at_ns=max(ts, dest_ts),
                        hops=depth + 1,
                        relation="transfer_chain",
                    )
                )
                if len(records) >= limit:
                    break
                queue.append((dest_account, new_prefix, depth + 1, max(ts, dest_ts)))
    return _rank(records)[:limit]
