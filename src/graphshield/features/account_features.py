"""Point-in-time history engine: account, device and merchant aggregates.

Single pass over transactions sorted by (timestamp, transaction_id). Each
row's features are computed from events **strictly before** the current event
in that order, so the output for a transaction can never contain information
from later events (brief §269). Ties on the same timestamp are broken by
transaction_id, making the engine deterministic.

Windows use half-open intervals [t - W, t). Same-timestamp events processed
earlier in id order are included (they were knowable at t); the current
transaction's own event is never included.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field

import pandas as pd

_NS_PER_SECOND = 1_000_000_000
_NS_PER_DAY = 86_400 * _NS_PER_SECOND
_WINDOW_5M_NS = 300 * _NS_PER_SECOND
_WINDOW_1H_NS = 3_600 * _NS_PER_SECOND
_WINDOW_24H_NS = _NS_PER_DAY


@dataclass
class _AccountState:
    """Append-only event log for one account, used for windowed aggregates."""

    times_ns: list[int] = field(default_factory=list)
    prefix_out_amount: list[float] = field(default_factory=lambda: [0.0])
    prefix_in_amount: list[float] = field(default_factory=lambda: [0.0])
    prefix_out_count: list[int] = field(default_factory=lambda: [0])
    cp_last_seen_ns: dict[str, int] = field(default_factory=dict)
    devices: set[str] = field(default_factory=set)

    def append(self, ts_ns: int, amount: float, is_inbound: bool, counterparty: str) -> None:
        self.times_ns.append(ts_ns)
        out_amount = self.prefix_out_amount[-1] + (0.0 if is_inbound else amount)
        in_amount = self.prefix_in_amount[-1] + (amount if is_inbound else 0.0)
        out_count = self.prefix_out_count[-1] + (0 if is_inbound else 1)
        self.prefix_out_amount.append(out_amount)
        self.prefix_in_amount.append(in_amount)
        self.prefix_out_count.append(out_count)
        self.cp_last_seen_ns[counterparty] = ts_ns

    def window_stats(self, cutoff_ns: int) -> tuple[int, int, float, float, int]:
        """Return (count, out_count, out_amount, in_amount, unique_counterparties)."""
        lo = bisect_left(self.times_ns, cutoff_ns)
        count = len(self.times_ns) - lo
        out_count = self.prefix_out_count[-1] - self.prefix_out_count[lo]
        out_amount = self.prefix_out_amount[-1] - self.prefix_out_amount[lo]
        in_amount = self.prefix_in_amount[-1] - self.prefix_in_amount[lo]
        unique = sum(1 for seen in self.cp_last_seen_ns.values() if seen >= cutoff_ns)
        return count, out_count, out_amount, in_amount, unique


@dataclass
class _EntityState:
    """Simple counters/sets for devices and merchants."""

    times_ns: list[int] = field(default_factory=list)
    accounts: set[str] = field(default_factory=set)
    amount_sum: float = 0.0
    event_count: int = 0

    def record(self, ts_ns: int, account_id: str, amount: float) -> None:
        self.times_ns.append(ts_ns)
        self.accounts.add(account_id)
        self.amount_sum += amount
        self.event_count += 1

    def window_count(self, cutoff_ns: int) -> int:
        lo = bisect_left(self.times_ns, cutoff_ns)
        return len(self.times_ns) - lo


def _ns_since_epoch(value: pd.Timestamp) -> int:
    epoch = pd.Timestamp("1970-01-01T00:00:00+00:00")
    return int(value.value - epoch.value)


def _string_registry(frame: pd.DataFrame, key: str, value: str) -> dict[str, str]:
    if value not in frame.columns:
        return {}
    series = frame[value].astype("string").fillna("")
    return dict(zip(frame[key].astype("string"), series, strict=True))


def compute_history_features(
    transactions: pd.DataFrame,
    accounts: pd.DataFrame,
    devices: pd.DataFrame,
    merchants: pd.DataFrame,
) -> pd.DataFrame:
    """Compute point-in-time account/device/merchant history features.

    Args:
        transactions: Transactions table with parsed UTC ``timestamp`` and
            ``tx_type`` (renamed from ``type``).
        accounts: Accounts registry (``account_id``, ``opened_at``).
        devices: Devices registry (``device_id``, ``device_age_days``).
        merchants: Merchants registry (``merchant_id``, ``merchant_size``,
            ``merchant_category``).

    Returns:
        DataFrame indexed like ``transactions`` with history feature columns.
    """
    opened_at_series = pd.to_datetime(accounts["opened_at"], utc=True)
    opened_at_ns: dict[str, int] = {
        str(account_id): _ns_since_epoch(opened_ts)
        for account_id, opened_ts in zip(
            accounts["account_id"].astype("string"), opened_at_series, strict=True
        )
    }
    device_age_days: dict[str, float] = {
        str(device_id): float(age)
        for device_id, age in zip(
            devices["device_id"].astype("string"), devices["device_age_days"], strict=True
        )
    }
    merchant_size = _string_registry(merchants, "merchant_id", "merchant_size")
    merchant_category = _string_registry(merchants, "merchant_id", "merchant_category")

    ordered = transactions.sort_values(["timestamp", "transaction_id"], kind="stable")

    account_states: dict[str, _AccountState] = defaultdict(_AccountState)
    device_states: dict[str, _EntityState] = defaultdict(_EntityState)
    merchant_states: dict[str, _EntityState] = defaultdict(_EntityState)

    timestamps = pd.to_datetime(ordered["timestamp"], utc=True)
    amounts = ordered["amount"].astype("float64")
    sources = ordered["source_account_id"].astype("string")
    destinations = ordered["destination_account_id"].astype("string")
    device_column = ordered["device_id"].astype("string")
    merchant_column = ordered["merchant_id"].astype("string")

    rows: list[dict[str, float]] = []
    for pos in range(len(ordered)):
        ts_ns = _ns_since_epoch(timestamps.iat[pos])
        amount = float(amounts.iat[pos])
        src = str(sources.iat[pos])
        dst = str(destinations.iat[pos])
        device_raw = device_column.iat[pos]
        device_id = "" if pd.isna(device_raw) else str(device_raw)
        merchant_raw = merchant_column.iat[pos]
        merchant_id = "" if pd.isna(merchant_raw) else str(merchant_raw)

        src_state = account_states[src]
        dst_state = account_states[dst]

        count_5m, *_ = src_state.window_stats(ts_ns - _WINDOW_5M_NS)
        count_1h, *_ = src_state.window_stats(ts_ns - _WINDOW_1H_NS)
        (
            count_24h,
            out_count_24h,
            out_amount_24h,
            in_amount_24h,
            unique_cp_24h,
        ) = src_state.window_stats(ts_ns - _WINDOW_24H_NS)
        in_count_24h = count_24h - out_count_24h
        in_share_24h = (
            in_amount_24h / (in_amount_24h + out_amount_24h)
            if (in_amount_24h + out_amount_24h) > 0.0
            else -1.0
        )

        total_events = len(src_state.times_ns)
        total_out = src_state.prefix_out_amount[-1]
        total_in = src_state.prefix_in_amount[-1]
        avg_amount = (total_out + total_in) / total_events if total_events else 0.0

        opened_ns = opened_at_ns.get(src)
        acct_age_days = float((ts_ns - opened_ns) // _NS_PER_DAY) if opened_ns is not None else -1.0

        dest_count_24h, _, _, dest_in_amount_24h, _ = dst_state.window_stats(ts_ns - _WINDOW_24H_NS)

        device_state = device_states[device_id] if device_id else None
        device_account_count = float(len(device_state.accounts)) if device_state is not None else 0.0
        merchant_state = merchant_states[merchant_id] if merchant_id else None
        merchant_mean = (
            merchant_state.amount_sum / merchant_state.event_count
            if merchant_state is not None and merchant_state.event_count > 0
            else -1.0
        )

        rows.append(
            {
                "acct_tx_count_5m": float(count_5m),
                "acct_tx_count_1h": float(count_1h),
                "acct_tx_count_24h": float(count_24h),
                "acct_in_count_24h": float(in_count_24h),
                "acct_out_count_24h": float(out_count_24h),
                "acct_in_amount_24h": float(in_amount_24h),
                "acct_out_amount_24h": float(out_amount_24h),
                "acct_unique_counterparties_24h": float(unique_cp_24h),
                "acct_avg_amount": float(avg_amount),
                "acct_in_share_24h": float(in_share_24h),
                "acct_age_days": acct_age_days,
                "acct_device_count_hist": float(len(src_state.devices)),
                "dest_in_count_24h": float(dest_count_24h),
                "dest_in_amount_24h": float(dest_in_amount_24h),
                "device_tx_count_24h": float(device_state.window_count(ts_ns - _WINDOW_24H_NS))
                if device_state is not None
                else 0.0,
                "device_account_count_hist": device_account_count,
                "device_age_days": device_age_days.get(device_id, -1.0) if device_id else -1.0,
                "merchant_tx_count_hist": float(merchant_state.event_count)
                if merchant_state is not None
                else 0.0,
                "merchant_account_count_hist": float(len(merchant_state.accounts))
                if merchant_state is not None
                else 0.0,
                "merchant_amount_mean_hist": merchant_mean,
            }
        )

        # Record the event only after computing this row's features.
        src_state.append(ts_ns, amount, is_inbound=False, counterparty=dst)
        dst_state.append(ts_ns, amount, is_inbound=True, counterparty=src)
        if device_id:
            src_state.devices.add(device_id)
            if device_state is not None:
                device_state.record(ts_ns, src, amount)
        if merchant_id and merchant_state is not None:
            merchant_state.record(ts_ns, src, amount)

    out = pd.DataFrame(rows, index=ordered.index, dtype="float64")
    out["merchant_size"] = [merchant_size.get(str(mid), "") for mid in ordered["merchant_id"]]
    out["merchant_category"] = [merchant_category.get(str(mid), "") for mid in ordered["merchant_id"]]
    return out.reindex(index=transactions.index)
