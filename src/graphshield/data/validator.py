"""Data validation for generated GraphShield AI datasets.

Implements the acceptance checks from the project brief §6. The validator is
read-only: it loads the dataset tree written by :mod:`graphshield.data.generator`
and reports pass/fail per check plus summary statistics. It must never mutate
the dataset.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_TRANSACTION_COLUMNS = [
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
FORBIDDEN_LABEL_COLUMNS = {
    "is_fraud",
    "fraud_scenario",
    "scenario_group_id",
    "_is_fraud",
    "_scenario",
    "_group_id",
}
VALID_RELATIONS = {"OWNS", "INITIATES", "TRANSFERS_TO", "PAID_TO", "USES_DEVICE"}


@dataclass(frozen=True)
class CheckResult:
    """Outcome of a single validation check."""

    name: str
    passed: bool
    detail: str


@dataclass
class ValidationResult:
    """Aggregate result of :func:`validate_dataset`."""

    dataset_dir: str
    checks: list[CheckResult] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        """True only if every check passed."""
        return all(c.passed for c in self.checks)

    @property
    def failures(self) -> list[CheckResult]:
        """All failed checks."""
        return [c for c in self.checks if not c.passed]


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def validate_dataset(dataset_dir: str | Path) -> ValidationResult:
    """Run all brief-§6 acceptance checks against a generated dataset.

    Args:
        dataset_dir: Root of a generated dataset (contains ``raw/``, ``labels/``,
            ``processed/``, ``splits/`` and ``generation_manifest.json``).

    Returns:
        A :class:`ValidationResult` with per-check outcomes and statistics.
    """
    root = Path(dataset_dir)
    result = ValidationResult(dataset_dir=str(root))

    def add(name: str, passed: bool, detail: str) -> None:
        result.checks.append(CheckResult(name=name, passed=passed, detail=detail))

    required_files = [
        root / "raw" / "customers.csv",
        root / "raw" / "accounts.csv",
        root / "raw" / "devices.csv",
        root / "raw" / "merchants.csv",
        root / "raw" / "transactions.csv",
        root / "raw" / "account_devices.csv",
        root / "labels" / "transaction_labels.csv",
        root / "labels" / "fraud_scenario_ground_truth.csv",
        root / "processed" / "edges.csv",
        root / "splits" / "transaction_splits.csv",
        root / "generation_manifest.json",
    ]
    missing = [str(p) for p in required_files if not p.exists()]
    add("files_present", not missing, "all expected files exist" if not missing else f"missing: {missing}")
    if missing:
        return result

    customers = _read_csv(root / "raw" / "customers.csv")
    accounts = _read_csv(root / "raw" / "accounts.csv")
    devices = _read_csv(root / "raw" / "devices.csv")
    merchants = _read_csv(root / "raw" / "merchants.csv")
    tx = _read_csv(root / "raw" / "transactions.csv")
    account_devices = _read_csv(root / "raw" / "account_devices.csv")
    labels = _read_csv(root / "labels" / "transaction_labels.csv")
    ground_truth = _read_csv(root / "labels" / "fraud_scenario_ground_truth.csv")
    edges = _read_csv(root / "processed" / "edges.csv")
    splits = _read_csv(root / "splits" / "transaction_splits.csv")
    manifest = json.loads((root / "generation_manifest.json").read_text(encoding="utf-8"))

    # --- ID uniqueness ---
    for name, frame, col in [
        ("customers", customers, "customer_id"),
        ("accounts", accounts, "account_id"),
        ("devices", devices, "device_id"),
        ("merchants", merchants, "merchant_id"),
        ("transactions", tx, "transaction_id"),
        ("labels", labels, "transaction_id"),
        ("splits", splits, "transaction_id"),
    ]:
        dupes = int(frame[col].duplicated().sum())
        add(f"unique_{name}_ids", dupes == 0, f"{dupes} duplicate {col} values")

    # --- Referential integrity ---
    orphan_accounts = int((~accounts["customer_id"].isin(set(customers["customer_id"]))).sum())
    add(
        "accounts_reference_customers",
        orphan_accounts == 0,
        f"{orphan_accounts} accounts reference unknown customers",
    )
    orphan_tx_src = int((~tx["source_account_id"].isin(set(accounts["account_id"]))).sum())
    add(
        "transactions_reference_accounts",
        orphan_tx_src == 0,
        f"{orphan_tx_src} transactions reference unknown source accounts",
    )
    dest_known = set(accounts["account_id"])
    orphan_tx_dst = int((~tx["destination_account_id"].dropna().isin(dest_known)).sum())
    add(
        "transactions_reference_destination_accounts",
        orphan_tx_dst == 0,
        f"{orphan_tx_dst} unknown destination accounts",
    )
    orphan_tx_merch = int((~tx["merchant_id"].dropna().isin(set(merchants["merchant_id"]))).sum())
    add("transactions_reference_merchants", orphan_tx_merch == 0, f"{orphan_tx_merch} unknown merchants")
    orphan_tx_dev = int((~tx["device_id"].isin(set(devices["device_id"]))).sum())
    add("transactions_reference_devices", orphan_tx_dev == 0, f"{orphan_tx_dev} unknown devices")
    orphan_ad = int(
        (
            ~account_devices["account_id"].isin(set(accounts["account_id"]))
            | ~account_devices["device_id"].isin(set(devices["device_id"]))
        ).sum()
    )
    add("account_devices_referential_integrity", orphan_ad == 0, f"{orphan_ad} invalid account-device links")

    # --- Timestamps ---
    tx_ts = pd.to_datetime(tx["timestamp"], utc=True, errors="coerce")
    bad_ts = int(tx_ts.isna().sum())
    add("transactions_timestamps_parse", bad_ts == 0, f"{bad_ts} unparseable timestamps")
    start = pd.Timestamp(manifest["summary"]["start_date"])
    end = start + pd.Timedelta(days=int(manifest["config"]["duration_days"]))
    out_of_range = int(((tx_ts < start) | (tx_ts >= end)).sum())
    add(
        "transactions_within_time_range",
        out_of_range == 0,
        f"{out_of_range} timestamps outside configured window",
    )
    label_ts = pd.to_datetime(labels["label_available_at"], utc=True, errors="coerce")
    add("label_timestamps_parse", bool(label_ts.notna().all()), "all label_available_at values parse as UTC")
    # Deduplicate defensively: uniqueness is already checked above, and a strict
    # merge would otherwise crash the validator instead of reporting the problem.
    tx_unique = tx[~tx["transaction_id"].duplicated()]
    merged = labels.merge(
        tx_unique[["transaction_id", "timestamp"]].rename(columns={"timestamp": "tx_ts"}),
        on="transaction_id",
        validate="one_to_one",
    )
    merged_tx_ts = pd.to_datetime(merged["tx_ts"], utc=True)
    negative_delay = int((label_ts.to_numpy()[: len(merged)] < merged_tx_ts.to_numpy()).sum())
    add(
        "labels_available_after_transaction",
        negative_delay == 0,
        f"{negative_delay} labels available before their transaction",
    )

    # --- Amount sanity ---
    bad_amounts = int((~tx["amount"].notna() | (tx["amount"] <= 0) | tx["amount"].isin([float("inf")])).sum())
    add("amounts_positive_finite", bad_amounts == 0, f"{bad_amounts} non-positive or non-finite amounts")

    # --- Type/destination consistency ---
    transfers = tx[tx["type"] == "TRANSFER"]
    payments = tx[tx["type"] == "PAYMENT"]
    add(
        "transfers_have_destination",
        bool(transfers["destination_account_id"].notna().all())
        and bool(transfers["merchant_id"].isna().all()),
        "all TRANSFER rows have destination account and no merchant",
    )
    add(
        "payments_have_merchant",
        bool(payments["merchant_id"].notna().all()) and bool(payments["destination_account_id"].isna().all()),
        "all PAYMENT rows have merchant and no destination account",
    )

    # --- Label hygiene (no leakage into features) ---
    leaked_tx = FORBIDDEN_LABEL_COLUMNS & set(tx.columns)
    leaked_edges = FORBIDDEN_LABEL_COLUMNS & set(edges.columns)
    add(
        "no_labels_in_transaction_features",
        not leaked_tx,
        f"forbidden columns in transactions.csv: {sorted(leaked_tx)}",
    )
    add("no_labels_in_edges", not leaked_edges, f"forbidden columns in edges.csv: {sorted(leaked_edges)}")
    add(
        "ground_truth_only_fraud",
        bool(
            ground_truth["transaction_id"]
            .isin(set(labels.loc[labels["is_fraud"] == 1, "transaction_id"]))
            .all()
        ),
        "ground-truth file covers only fraud-labelled transactions",
    )
    gt_dupes = int(ground_truth["transaction_id"].duplicated().sum())
    add("ground_truth_one_row_per_fraud_tx", gt_dupes == 0, f"{gt_dupes} duplicate ground-truth rows")

    # --- Splits ---
    split_join = tx_unique[["transaction_id", "timestamp"]].merge(
        splits, on="transaction_id", validate="one_to_one"
    )
    add(
        "splits_cover_all_transactions",
        len(split_join) == len(tx_unique),
        f"{len(split_join)} vs {len(tx)} transactions",
    )
    ordered = split_join.sort_values("timestamp")
    rank = ordered["split"].map({"train": 0, "validation": 1, "test": 2}).to_numpy()
    monotonic = bool((rank[1:] >= rank[:-1]).all()) if len(rank) > 1 else True
    add("splits_chronological", monotonic, "split rank never decreases as time advances")

    # --- Edges ---
    add(
        "edges_relations_valid",
        bool(edges["relation"].isin(VALID_RELATIONS).all()),
        "unknown relation types present"
        if not bool(edges["relation"].isin(VALID_RELATIONS).all())
        else "all relations valid",
    )
    edge_target_checks = {
        "account": set(accounts["account_id"]),
        "customer": set(customers["customer_id"]),
        "device": set(devices["device_id"]),
        "merchant": set(merchants["merchant_id"]),
        "transaction": set(tx["transaction_id"]),
    }
    bad_edge_targets = 0
    for etype, known in edge_target_checks.items():
        mask = edges["target_type"] == etype
        bad_edge_targets += int((~edges.loc[mask, "target_id"].isin(known)).sum())
    add(
        "edges_targets_exist",
        bad_edge_targets == 0,
        f"{bad_edge_targets} edges reference non-existent targets",
    )

    # --- Manifest reconciliation ---
    summary = manifest["summary"]
    counts_ok = (
        summary["counts"]["transactions"] == len(tx)
        and summary["counts"]["customers"] == len(customers)
        and summary["counts"]["accounts"] == len(accounts)
        and summary["counts"]["devices"] == len(devices)
        and summary["counts"]["merchants"] == len(merchants)
        and summary["counts"]["edges"] == len(edges)
        and summary["counts"]["fraud_transactions"] == int(labels["is_fraud"].sum())
    )
    add("manifest_counts_match_files", counts_ok, "manifest counts equal recomputed file counts")

    result.stats = {
        "rows": {
            "customers": len(customers),
            "accounts": len(accounts),
            "devices": len(devices),
            "merchants": len(merchants),
            "transactions": len(tx),
            "labels": len(labels),
            "ground_truth": len(ground_truth),
            "edges": len(edges),
            "account_device_relationships": len(account_devices),
            "splits": len(splits),
        },
        "fraud_prevalence_actual": round(float(labels["is_fraud"].mean()), 6),
        "split_distribution": {str(k): int(v) for k, v in splits["split"].value_counts().items()},
        "null_counts": {col: int(tx[col].isna().sum()) for col in tx.columns},
        "amount_min": round(float(tx["amount"].min()), 2),
        "amount_max": round(float(tx["amount"].max()), 2),
        "time_range": [str(tx_ts.min()), str(tx_ts.max())],
    }
    return result
