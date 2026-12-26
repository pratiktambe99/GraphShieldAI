"""Structural (graph-history) features computed point-in-time.

Currently: shared-device exposure. The full temporal PyG graph (Phase 3) is
the richer source for structural features, but per-transaction 2-hop sizes
are expensive; these counts capture the strongest fraud signal (accounts
sharing devices) with a cheap single pass over prior events (brief §8.4, §315).
"""

from __future__ import annotations

from collections import defaultdict

import pandas as pd


def compute_shared_device_features(transactions: pd.DataFrame) -> pd.DataFrame:
    """Distinct other accounts sharing any device used by the source account.

    Processes transactions in (timestamp, transaction_id) order; for each row
    the feature reflects only events strictly before it.

    Args:
        transactions: Transactions table with parsed UTC ``timestamp``.

    Returns:
        Single-column DataFrame (``acct_shared_device_count_hist``) indexed
        like ``transactions``.
    """
    ordered = transactions.sort_values(["timestamp", "transaction_id"], kind="stable")

    account_devices: dict[str, set[str]] = defaultdict(set)
    device_accounts: dict[str, set[str]] = defaultdict(set)

    values: list[float] = []
    for row in ordered.itertuples(index=False):
        src = str(row.source_account_id)
        device_id = "" if pd.isna(row.device_id) else str(row.device_id)

        shared = 0.0
        if device_id:
            neighbours: set[str] = set()
            for device in account_devices.get(src, ()):
                neighbours |= device_accounts[device]
            neighbours.discard(src)
            shared = float(len(neighbours))

        values.append(shared)

        if device_id:
            account_devices[src].add(device_id)
            device_accounts[device_id].add(src)

    out = pd.DataFrame(
        {"acct_shared_device_count_hist": values},
        index=ordered.index,
        dtype="float64",
    )
    return out.reindex(index=transactions.index)
