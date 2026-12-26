"""Synthetic banking dataset generator.

Migrated from the standalone starter package (Phase 1). Generates customers,
accounts, devices, merchants, transactions, typed graph edges, labels,
scenario ground truth, and chronological splits into a directory tree:

    <output>/raw/         entity + transaction feature tables
    <output>/labels/      is_fraud labels and scenario ground truth (never features)
    <output>/processed/   typed graph edges
    <output>/splits/      chronological train/validation/test assignment
    <output>/generation_manifest.json

Design notes (project brief §5):
- Deterministic for a given seed (single ``numpy.random.default_rng`` stream).
- Ground-truth fields are written to separate label files, never merged into
  transaction features or graph edges.
- ``account_devices.first_seen_at`` is the earliest observed usage across the
  whole simulation window. Downstream code must treat association *existence*
  as temporal (a link is only knowable from its first-seen time onward);
  point-in-time filtering is enforced in the graph layer (Phase 3).
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from graphshield.data.config import SCENARIOS, validate_config


def _allocate_counts(total: int, weights: dict[str, float]) -> dict[str, int]:
    """Split ``total`` into integer counts proportional to ``weights``."""
    names = list(weights)
    values = np.asarray([float(weights[n]) for n in names], dtype=float)
    values = values / values.sum()
    raw = values * total
    base = np.floor(raw).astype(int)
    remainder = total - int(base.sum())
    order = np.argsort(-(raw - base))
    for idx in order[:remainder]:
        base[idx] += 1
    return {name: int(count) for name, count in zip(names, base, strict=True)}


def _iso(ts: pd.Timestamp) -> str:
    """Format a timestamp as an ISO-8601 UTC string with ``Z`` suffix."""
    return ts.isoformat().replace("+00:00", "Z")


def _make_entities(config: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    """Create customer, account, device and merchant tables plus device plan."""
    n_customers = int(config["n_customers"])
    n_accounts = int(config["n_accounts"])
    n_devices = int(config["n_devices"])
    n_merchants = int(config["n_merchants"])
    start = pd.Timestamp(config["start_date"])
    start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")

    customer_ids = np.asarray([f"CUST_{i:07d}" for i in range(n_customers)])
    account_ids = np.asarray([f"ACC_{i:07d}" for i in range(n_accounts)])
    device_ids = np.asarray([f"DEV_{i:06d}" for i in range(n_devices)])
    merchant_ids = np.asarray([f"MER_{i:06d}" for i in range(n_merchants)])

    customer_segments = rng.choice(
        ["CONSUMER", "SMALL_BUSINESS", "CORPORATE"],
        size=n_customers,
        p=[0.78, 0.17, 0.05],
    )
    countries = rng.choice(["IN", "GB", "SG", "AE"], size=n_customers, p=[0.88, 0.04, 0.04, 0.04])
    tenures = rng.integers(30, 3650, size=n_customers)
    customers = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "customer_segment": customer_segments,
            "country_code": countries,
            "customer_tenure_days": tenures,
            "age_band": rng.choice(
                ["18_25", "26_35", "36_50", "51_PLUS"], size=n_customers, p=[0.16, 0.34, 0.32, 0.18]
            ),
            # Derived from the same draw as tenure so the two columns agree.
            "created_at": [_iso(start - pd.Timedelta(days=int(x))) for x in tenures],
        }
    )

    owner_idx = rng.integers(0, n_customers, size=n_accounts)
    account_type = rng.choice(["SAVINGS", "CURRENT", "BUSINESS"], size=n_accounts, p=[0.68, 0.24, 0.08])
    opened_age = rng.integers(1, 2500, size=n_accounts)
    accounts = pd.DataFrame(
        {
            "account_id": account_ids,
            "customer_id": customer_ids[owner_idx],
            "account_type": account_type,
            "account_age_days": opened_age,
            "account_status": rng.choice(["ACTIVE", "DORMANT"], size=n_accounts, p=[0.96, 0.04]),
            "opened_at": [_iso(start - pd.Timedelta(days=int(x))) for x in opened_age],
        }
    )

    devices = pd.DataFrame(
        {
            "device_id": device_ids,
            "device_type": rng.choice(["MOBILE", "DESKTOP", "TABLET"], size=n_devices, p=[0.76, 0.20, 0.04]),
            "operating_system": rng.choice(
                ["ANDROID", "IOS", "WINDOWS", "MACOS", "LINUX"],
                size=n_devices,
                p=[0.48, 0.27, 0.17, 0.06, 0.02],
            ),
            "device_age_days": rng.integers(1, 1500, size=n_devices),
        }
    )

    merchant_categories = [
        "GROCERY",
        "FUEL",
        "E_COMMERCE",
        "TRAVEL",
        "FOOD",
        "UTILITIES",
        "ELECTRONICS",
        "OTHER",
    ]
    merchants = pd.DataFrame(
        {
            "merchant_id": merchant_ids,
            "merchant_category": rng.choice(merchant_categories, size=n_merchants),
            "merchant_size": rng.choice(["SMALL", "MEDIUM", "LARGE"], size=n_merchants, p=[0.65, 0.28, 0.07]),
            "country_code": rng.choice(
                ["IN", "GB", "SG", "AE"], size=n_merchants, p=[0.86, 0.05, 0.05, 0.04]
            ),
        }
    )

    # Give each account one or two ordinary devices. Accounts belonging to the
    # same customer may share a household device (legitimate sharing exists).
    customer_primary_device: dict[int, int] = {}
    for c_idx in np.unique(owner_idx):
        customer_primary_device[int(c_idx)] = int(rng.integers(0, n_devices))
    account_device_indices: list[list[int]] = []
    for c_idx in owner_idx:
        assigned = [customer_primary_device[int(c_idx)]]
        if rng.random() < 0.22:
            extra = int(rng.integers(0, n_devices))
            if extra not in assigned:
                assigned.append(extra)
        account_device_indices.append(assigned)

    return {
        "start": start,
        "customer_ids": customer_ids,
        "account_ids": account_ids,
        "device_ids": device_ids,
        "merchant_ids": merchant_ids,
        "owner_idx": owner_idx,
        "account_device_indices": account_device_indices,
        "customers": customers,
        "accounts": accounts,
        "devices": devices,
        "merchants": merchants,
    }


def _normal_events(
    config: dict[str, Any], entities: dict[str, Any], rng: np.random.Generator, count: int
) -> list[dict[str, Any]]:
    """Generate plausible normal-behaviour transaction records."""
    if count <= 0:
        return []
    account_ids = entities["account_ids"]
    device_ids = entities["device_ids"]
    merchant_ids = entities["merchant_ids"]
    n_accounts = len(account_ids)
    probs_cfg = config["transaction_type_probabilities"]
    types = rng.choice(
        ["TRANSFER", "PAYMENT"],
        size=count,
        p=[float(probs_cfg["TRANSFER"]), float(probs_cfg["PAYMENT"])],
    )
    sources = rng.integers(0, n_accounts, size=count)
    timestamps = entities["start"] + pd.to_timedelta(
        rng.integers(0, int(config["duration_days"]) * 86400, size=count), unit="s"
    )
    amounts = np.clip(rng.lognormal(mean=7.0, sigma=1.05, size=count), 20.0, 500000.0)
    channels = rng.choice(["MOBILE_APP", "WEB", "CARD"], size=count, p=[0.68, 0.22, 0.10])
    records: list[dict[str, Any]] = []
    for i in range(count):
        src = int(sources[i])
        tx_type = str(types[i])
        dest_id: str | None = None
        merchant_id: str | None = None
        if tx_type == "TRANSFER":
            dest = int(rng.integers(0, n_accounts - 1))
            if dest >= src:
                dest += 1
            dest_id = str(account_ids[dest])
        else:
            merchant_id = str(merchant_ids[int(rng.integers(0, len(merchant_ids)))])
        choices = entities["account_device_indices"][src]
        device_id = str(device_ids[int(rng.choice(choices))])
        records.append(
            {
                "timestamp": _iso(timestamps[i]),
                "type": tx_type,
                "amount": round(float(amounts[i]), 2),
                "source_account_id": str(account_ids[src]),
                "destination_account_id": dest_id,
                "merchant_id": merchant_id,
                "device_id": device_id,
                "channel": str(channels[i]),
                "currency": "INR",
                "origin_country": "IN",
                "destination_country": "IN",
                "_is_fraud": 0,
                "_scenario": None,
                "_group_id": None,
            }
        )
    return records


def _fraud_events(
    config: dict[str, Any],
    entities: dict[str, Any],
    rng: np.random.Generator,
    counts: dict[str, int],
) -> list[dict[str, Any]]:
    """Generate transaction records for the five fraud scenario families."""
    account_ids = entities["account_ids"]
    device_ids = entities["device_ids"]
    merchant_ids = entities["merchant_ids"]
    account_device_indices = entities["account_device_indices"]
    n_accounts = len(account_ids)
    duration = int(config["duration_days"])
    start = entities["start"]
    events: list[dict[str, Any]] = []
    group_counter = 0

    def choose_other_account(source_idx: int) -> int:
        idx = int(rng.integers(0, n_accounts - 1))
        return idx + 1 if idx >= source_idx else idx

    def add_event(
        src_idx: int,
        *,
        scenario: str,
        group_id: str,
        ts: pd.Timestamp,
        dst_idx: int | None = None,
        merchant_idx: int | None = None,
        device_idx: int | None = None,
        amount: float | None = None,
        tx_type: str | None = None,
    ) -> None:
        if tx_type is None:
            tx_type = (
                "TRANSFER"
                if (dst_idx is not None or (merchant_idx is None and rng.random() < 0.55))
                else "PAYMENT"
            )
        if tx_type == "TRANSFER":
            if dst_idx is None or dst_idx == src_idx:
                dst_idx = choose_other_account(src_idx)
            merchant_value: str | None = None
            destination_value = str(account_ids[dst_idx])
        else:
            destination_value = None
            if merchant_idx is None:
                merchant_idx = int(rng.integers(0, len(merchant_ids)))
            merchant_value = str(merchant_ids[merchant_idx])
        if device_idx is None:
            choices = account_device_indices[src_idx]
            device_idx = int(rng.choice(choices))
        events.append(
            {
                "timestamp": _iso(ts),
                "type": tx_type,
                "amount": round(
                    float(amount if amount is not None else np.clip(rng.lognormal(8.3, 0.9), 100, 750000)), 2
                ),
                "source_account_id": str(account_ids[src_idx]),
                "destination_account_id": destination_value,
                "merchant_id": merchant_value,
                "device_id": str(device_ids[device_idx]),
                "channel": str(rng.choice(["MOBILE_APP", "WEB", "CARD"], p=[0.76, 0.18, 0.06])),
                "currency": "INR",
                "origin_country": "IN",
                "destination_country": "IN",
                "_is_fraud": 1,
                "_scenario": scenario,
                "_group_id": group_id,
            }
        )

    # 1) Account takeover: a compromised account suddenly uses a device not
    # previously associated with that account.
    remaining = counts["account_takeover"]
    while remaining > 0:
        group_counter += 1
        take = min(remaining, 8)
        acct = int(rng.integers(0, n_accounts))
        known = set(account_device_indices[acct])
        unknown = [i for i in range(len(device_ids)) if i not in known]
        rogue_device = int(rng.choice(unknown))
        base = start + pd.Timedelta(days=int(rng.integers(0, duration)), hours=int(rng.integers(0, 24)))
        group_id = f"ATO_{group_counter:05d}"
        for _ in range(take):
            ts = base + pd.Timedelta(minutes=int(rng.integers(0, 90)))
            if rng.random() < 0.55:
                add_event(
                    acct,
                    scenario="account_takeover",
                    group_id=group_id,
                    ts=ts,
                    dst_idx=choose_other_account(acct),
                    device_idx=rogue_device,
                    tx_type="TRANSFER",
                )
            else:
                add_event(
                    acct,
                    scenario="account_takeover",
                    group_id=group_id,
                    ts=ts,
                    merchant_idx=int(rng.integers(0, len(merchant_ids))),
                    device_idx=rogue_device,
                    tx_type="PAYMENT",
                )
        remaining -= take

    # 2) Money mule: multiple feeder accounts send to a hub, which forwards funds.
    remaining = counts["money_mule"]
    while remaining > 0:
        group_counter += 1
        take = min(remaining, 10)
        hub = int(rng.integers(0, n_accounts))
        base = start + pd.Timedelta(days=int(rng.integers(0, duration)), hours=int(rng.integers(0, 24)))
        group_id = f"MULE_{group_counter:05d}"
        for j in range(take):
            ts = base + pd.Timedelta(minutes=int(rng.integers(0, 180)))
            if j % 3 != 2:
                feeder = choose_other_account(hub)
                add_event(
                    feeder,
                    scenario="money_mule",
                    group_id=group_id,
                    ts=ts,
                    dst_idx=hub,
                    tx_type="TRANSFER",
                    amount=float(rng.uniform(8000, 90000)),
                )
            else:
                recipient = choose_other_account(hub)
                add_event(
                    hub,
                    scenario="money_mule",
                    group_id=group_id,
                    ts=ts,
                    dst_idx=recipient,
                    tx_type="TRANSFER",
                    amount=float(rng.uniform(7000, 85000)),
                )
        remaining -= take

    # 3) Rapid layering: funds move along a short chain in quick succession.
    remaining = counts["rapid_layering"]
    while remaining > 0:
        group_counter += 1
        take = min(remaining, 5)
        path = rng.choice(n_accounts, size=take + 1, replace=False)
        base = start + pd.Timedelta(days=int(rng.integers(0, duration)), hours=int(rng.integers(0, 24)))
        group_id = f"LAYER_{group_counter:05d}"
        amount = float(rng.uniform(15000, 120000))
        for j in range(take):
            ts = base + pd.Timedelta(minutes=2 * j + int(rng.integers(0, 2)))
            add_event(
                int(path[j]),
                scenario="rapid_layering",
                group_id=group_id,
                ts=ts,
                dst_idx=int(path[j + 1]),
                tx_type="TRANSFER",
                amount=amount * float(rng.uniform(0.94, 1.0)),
            )
        remaining -= take

    # 4) Shared-device coordination: unrelated accounts use the same device in
    # a concentrated period.
    remaining = counts["shared_device"]
    while remaining > 0:
        group_counter += 1
        take = min(remaining, 8)
        shared_device = int(rng.integers(0, len(device_ids)))
        involved_accounts = rng.choice(n_accounts, size=min(max(2, take), n_accounts), replace=False)
        base = start + pd.Timedelta(days=int(rng.integers(0, duration)), hours=int(rng.integers(0, 24)))
        group_id = f"SHARED_{group_counter:05d}"
        for j in range(take):
            acct = int(involved_accounts[j % len(involved_accounts)])
            ts = base + pd.Timedelta(minutes=int(rng.integers(0, 120)))
            add_event(
                acct,
                scenario="shared_device",
                group_id=group_id,
                ts=ts,
                device_idx=shared_device,
                dst_idx=choose_other_account(acct) if rng.random() < 0.5 else None,
                merchant_idx=int(rng.integers(0, len(merchant_ids))) if rng.random() < 0.5 else None,
            )
        remaining -= take

    # 5) Suspicious merchant concentration: multiple accounts transact with the
    # same merchant during a bounded time window.
    remaining = counts["suspicious_merchant"]
    while remaining > 0:
        group_counter += 1
        take = min(remaining, 10)
        merchant = int(rng.integers(0, len(merchant_ids)))
        involved_accounts = rng.choice(n_accounts, size=min(max(2, take), n_accounts), replace=False)
        base = start + pd.Timedelta(days=int(rng.integers(0, duration)), hours=int(rng.integers(0, 24)))
        group_id = f"MERCH_{group_counter:05d}"
        for j in range(take):
            acct = int(involved_accounts[j % len(involved_accounts)])
            ts = base + pd.Timedelta(minutes=int(rng.integers(0, 360)))
            add_event(
                acct,
                scenario="suspicious_merchant",
                group_id=group_id,
                ts=ts,
                merchant_idx=merchant,
                tx_type="PAYMENT",
                amount=float(rng.uniform(5000, 60000)),
            )
        remaining -= take

    if len(events) != sum(counts.values()):
        raise RuntimeError(f"Fraud event count mismatch: expected {sum(counts.values())}, got {len(events)}")
    return events


def _write_frame(frame: pd.DataFrame, path: Path, write_parquet: bool) -> None:
    """Write a table as CSV, plus Parquet when requested and available."""
    frame.to_csv(path.with_suffix(".csv"), index=False)
    if write_parquet:
        with contextlib.suppress(ImportError, ModuleNotFoundError):
            frame.to_parquet(path.with_suffix(".parquet"), index=False)


def generate_dataset(config: dict[str, Any], output_dir: str | Path) -> dict[str, Any]:
    """Generate a reproducible synthetic banking dataset and save it to disk.

    Args:
        config: Validated generation configuration (see ``configs/dev.json``).
        output_dir: Directory to write the dataset tree into.

    Returns:
        Summary dictionary (also written to ``generation_manifest.json``).

    Raises:
        ValueError: If the configuration is invalid.
    """
    validate_config(config)
    rng = np.random.default_rng(int(config["seed"]))
    out = Path(output_dir)
    raw_dir = out / "raw"
    labels_dir = out / "labels"
    processed_dir = out / "processed"
    splits_dir = out / "splits"
    for directory in (raw_dir, labels_dir, processed_dir, splits_dir):
        directory.mkdir(parents=True, exist_ok=True)

    entities = _make_entities(config, rng)
    total_tx = int(config["n_transactions"])
    fraud_count = int(round(total_tx * float(config["fraud_prevalence"])))
    fraud_counts = _allocate_counts(fraud_count, config["fraud_scenario_weights"])
    normal_count = total_tx - fraud_count

    normal = _normal_events(config, entities, rng, normal_count)
    fraud = _fraud_events(config, entities, rng, fraud_counts)
    all_events: Sequence[dict[str, Any]] = normal + fraud
    order = rng.permutation(len(all_events))
    tx = pd.DataFrame([all_events[int(i)] for i in order])
    tx["timestamp"] = pd.to_datetime(tx["timestamp"], utc=True)
    tx = tx.sort_values(["timestamp"], kind="stable").reset_index(drop=True)
    tx.insert(0, "transaction_id", [f"TXN_{i:09d}" for i in range(1, len(tx) + 1)])

    # Ground-truth fields are deliberately written to separate label files.
    labels = tx[["transaction_id", "_is_fraud", "timestamp"]].rename(columns={"_is_fraud": "is_fraud"}).copy()
    labels["label_available_at"] = labels["timestamp"] + pd.to_timedelta(
        int(config["label_delay_hours"]), unit="h"
    )
    labels["timestamp"] = labels["timestamp"].map(_iso)
    labels["label_available_at"] = labels["label_available_at"].map(_iso)
    labels["is_fraud"] = labels["is_fraud"].astype("int8")

    ground_truth = (
        tx.loc[tx["_is_fraud"] == 1, ["transaction_id", "_scenario", "_group_id"]]
        .rename(columns={"_scenario": "fraud_scenario", "_group_id": "scenario_group_id"})
        .copy()
    )

    transaction_features = tx.drop(columns=["_is_fraud", "_scenario", "_group_id"]).copy()
    transaction_features["timestamp"] = transaction_features["timestamp"].map(_iso)
    transaction_features["step_hour"] = (
        (pd.to_datetime(transaction_features["timestamp"], utc=True) - entities["start"])
        .dt.total_seconds()
        .div(3600)
        .astype("int32")
    )
    transaction_features = transaction_features[
        [
            "transaction_id",
            "timestamp",
            "step_hour",
            "type",
            "amount",
            "source_account_id",
            "destination_account_id",
            "merchant_id",
            "device_id",
            "channel",
            "currency",
            "origin_country",
            "destination_country",
        ]
    ]

    # Split by event time, not randomly. Day indexes are zero-based internally.
    tx_times = pd.to_datetime(transaction_features["timestamp"], utc=True)
    day_index = ((tx_times - entities["start"]).dt.total_seconds() // 86400).astype(int)
    train_end = int(config["train_end_day"])
    val_end = int(config["validation_end_day"])
    split_name = np.where(day_index < train_end, "train", np.where(day_index < val_end, "validation", "test"))
    split_frame = pd.DataFrame(
        {
            "transaction_id": transaction_features["transaction_id"],
            "day_index": day_index.astype("int16"),
            "split": split_name,
        }
    )

    # Materialise typed graph edges. For temporal evaluation, downstream code
    # must filter timestamped edges to information available at scoring time.
    edges: list[dict[str, Any]] = []
    accounts = entities["accounts"]
    for row in accounts.itertuples(index=False):
        edges.append(
            {
                "source_type": "customer",
                "source_id": row.customer_id,
                "relation": "OWNS",
                "target_type": "account",
                "target_id": row.account_id,
                "timestamp": None,
            }
        )
    for row in transaction_features.itertuples(index=False):
        edges.append(
            {
                "source_type": "account",
                "source_id": row.source_account_id,
                "relation": "INITIATES",
                "target_type": "transaction",
                "target_id": row.transaction_id,
                "timestamp": row.timestamp,
            }
        )
        if row.type == "TRANSFER" and pd.notna(row.destination_account_id):
            edges.append(
                {
                    "source_type": "transaction",
                    "source_id": row.transaction_id,
                    "relation": "TRANSFERS_TO",
                    "target_type": "account",
                    "target_id": row.destination_account_id,
                    "timestamp": row.timestamp,
                }
            )
        if row.type == "PAYMENT" and pd.notna(row.merchant_id):
            edges.append(
                {
                    "source_type": "transaction",
                    "source_id": row.transaction_id,
                    "relation": "PAID_TO",
                    "target_type": "merchant",
                    "target_id": row.merchant_id,
                    "timestamp": row.timestamp,
                }
            )
        edges.append(
            {
                "source_type": "transaction",
                "source_id": row.transaction_id,
                "relation": "USES_DEVICE",
                "target_type": "device",
                "target_id": row.device_id,
                "timestamp": row.timestamp,
            }
        )

    # Historical account-device relationships are derived from observed usage.
    account_devices = (
        transaction_features.groupby(["source_account_id", "device_id"], as_index=False)
        .agg(first_seen_at=("timestamp", "min"))
        .rename(columns={"source_account_id": "account_id"})
    )
    account_devices["relationship_type"] = "OBSERVED_USAGE"
    for row in account_devices.itertuples(index=False):
        edges.append(
            {
                "source_type": "account",
                "source_id": row.account_id,
                "relation": "USES_DEVICE",
                "target_type": "device",
                "target_id": row.device_id,
                "timestamp": row.first_seen_at,
            }
        )
    edge_frame = pd.DataFrame(edges)

    # Save entities and data. Labels and scenario ground truth are never merged
    # into transaction features or graph edge tables.
    write_parquet = bool(config.get("write_parquet_when_available", True))
    _write_frame(entities["customers"], raw_dir / "customers", write_parquet)
    _write_frame(entities["accounts"], raw_dir / "accounts", write_parquet)
    _write_frame(entities["devices"], raw_dir / "devices", write_parquet)
    _write_frame(entities["merchants"], raw_dir / "merchants", write_parquet)
    _write_frame(transaction_features, raw_dir / "transactions", write_parquet)
    _write_frame(account_devices, raw_dir / "account_devices", write_parquet)
    _write_frame(labels, labels_dir / "transaction_labels", write_parquet)
    _write_frame(ground_truth, labels_dir / "fraud_scenario_ground_truth", write_parquet)
    _write_frame(edge_frame, processed_dir / "edges", write_parquet)
    _write_frame(split_frame, splits_dir / "transaction_splits", write_parquet)

    fraud_by_scenario = {
        str(k): int(v) for k, v in ground_truth["fraud_scenario"].value_counts().to_dict().items()
    }
    summary: dict[str, Any] = {
        "project": "GraphShield AI",
        "dataset_kind": "synthetic_banking_transactions",
        "seed": int(config["seed"]),
        "start_date": _iso(entities["start"]),
        "duration_days": int(config["duration_days"]),
        "counts": {
            "customers": int(len(entities["customers"])),
            "accounts": int(len(entities["accounts"])),
            "devices": int(len(entities["devices"])),
            "merchants": int(len(entities["merchants"])),
            "transactions": int(len(transaction_features)),
            "fraud_transactions": int(labels["is_fraud"].sum()),
            "normal_transactions": int((labels["is_fraud"] == 0).sum()),
            "edges": int(len(edge_frame)),
            "account_device_relationships": int(len(account_devices)),
        },
        "fraud_prevalence_actual": float(labels["is_fraud"].mean()),
        "fraud_scenario_counts": {name: fraud_by_scenario.get(name, 0) for name in SCENARIOS},
        "split_counts": {str(k): int(v) for k, v in split_frame["split"].value_counts().to_dict().items()},
        "split_boundaries_zero_based_days": {
            "train_end_exclusive": train_end,
            "validation_end_exclusive": val_end,
        },
        "important_note": (
            "Synthetic ground-truth labels and scenario names are stored separately. "
            "Do not use label or scenario files as model input features."
        ),
    }
    (out / "generation_manifest.json").write_text(
        json.dumps({"config": config, "summary": summary}, indent=2), encoding="utf-8"
    )
    return summary
