"""Exploratory data analysis for the GraphShield AI synthetic dataset (Phase 2).

Profiles entity/transaction distributions, verifies that each fraud scenario
leaves its expected structural signature in the data, and summarises time and
label distributions per split. All functions are pure (they take loaded
frames/paths and return plain data) so the report renderer and tests can
reuse them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class Profile:
    """Collected EDA results, rendered to Markdown by ``render_markdown``."""

    dataset_dir: str
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    findings: list[str] = field(default_factory=list)
    scenario_signatures: dict[str, dict[str, Any]] = field(default_factory=dict)


def load_tables(dataset_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load the core tables of a generated dataset into memory."""
    root = Path(dataset_dir)
    names = {
        "customers": "raw/customers.csv",
        "accounts": "raw/accounts.csv",
        "devices": "raw/devices.csv",
        "merchants": "raw/merchants.csv",
        "transactions": "raw/transactions.csv",
        "account_devices": "raw/account_devices.csv",
        "labels": "labels/transaction_labels.csv",
        "ground_truth": "labels/fraud_scenario_ground_truth.csv",
        "edges": "processed/edges.csv",
        "splits": "splits/transaction_splits.csv",
    }
    return {name: pd.read_csv(root / rel) for name, rel in names.items()}


def entity_distributions(profile: Profile) -> None:
    """Describe entity counts and key structural distributions."""
    t = profile.tables
    profile.findings.append(
        f"Entities: {len(t['customers'])} customers, {len(t['accounts'])} accounts, "
        f"{len(t['devices'])} devices, {len(t['merchants'])} merchants, "
        f"{len(t['transactions'])} transactions, {len(t['edges'])} edges."
    )
    per_customer = t["accounts"].groupby("customer_id").size()
    profile.findings.append(
        f"Accounts per customer: min {per_customer.min()}, median {per_customer.median():.0f}, "
        f"max {per_customer.max()}."
    )
    devices_per_account = t["account_devices"].groupby("account_id").size()
    profile.findings.append(
        f"Observed devices per account: min {devices_per_account.min()}, "
        f"median {devices_per_account.median():.0f}, max {devices_per_account.max()}."
    )


def transaction_profile(profile: Profile) -> None:
    """Summarise transaction amounts, types and daily volume."""
    tx = profile.tables["transactions"]
    profile.findings.append(
        f"Transaction types: {tx['type'].value_counts().to_dict()}; "
        f"amount median {tx['amount'].median():.2f}, p99 {tx['amount'].quantile(0.99):.2f}, "
        f"max {tx['amount'].max():.2f}."
    )
    daily = tx.groupby(tx["timestamp"].str[:10]).size()
    profile.findings.append(
        f"Daily volume: min {daily.min()}, median {daily.median():.0f}, max {daily.max()} "
        f"across {len(daily)} days."
    )


def fraud_prevalence_by_split(profile: Profile) -> None:
    """Confirm the ~1% prevalence holds within every split."""
    joined = profile.tables["labels"].merge(profile.tables["splits"], on="transaction_id")
    by_split = joined.groupby("split")["is_fraud"].agg(["mean", "sum", "count"])
    lines = [
        f"{name}: {row['mean']:.4%} ({int(row['sum'])}/{int(row['count'])})"
        for name, row in by_split.iterrows()
    ]
    profile.findings.append("Fraud prevalence by split — " + "; ".join(lines) + ".")
    worst = float(by_split["mean"].max())
    if worst > 0.03:
        profile.findings.append(f"WARNING: a split exceeds 3% prevalence ({worst:.2%}); review generator.")


def scenario_signatures(profile: Profile) -> None:
    """Verify each fraud scenario leaves the structural signature it was designed with.

    Uses `scenario_group_id` (analysis-only metadata, never a model feature)
    to reconstruct each fraud ring and validate the generator's design contract:
      * account_takeover: bursts of <=8 transactions from one account, inside a
        90-minute window, on a device the account never used before;
      * money_mule: a hub receives transfers from several distinct feeder
        accounts inside a 3-hour window, then forwards funds onward;
      * rapid_layering: short chains A->B->C->... where each hop follows the
        previous one within minutes and amounts do not grow;
      * shared_device: several accounts concentrated on one device in a 2-hour
        window;
      * suspicious_merchant: several accounts paying one merchant in a 6-hour
        window with elevated amounts.
    """
    t = profile.tables
    gt = t["ground_truth"]
    tx = t["transactions"].set_index("transaction_id")

    def fraud_rows(scenario: str) -> pd.DataFrame:
        sel = gt[gt["fraud_scenario"] == scenario]
        rows = tx.loc[sel["transaction_id"].astype(str).tolist()].reset_index()
        joined = rows.merge(sel, on="transaction_id", how="left")
        joined["_ts"] = pd.to_datetime(joined["timestamp"])
        return joined

    def span_minutes(grp: pd.DataFrame) -> float:
        return float((grp["_ts"].max() - grp["_ts"].min()).total_seconds() / 60)

    # 1) account_takeover: short burst on a device the account never used
    # before. account_devices is derived from observed usage, so "unknown
    # device" is verified as: the device's first observed use for this account
    # happens inside the fraud burst window.
    ato = fraud_rows("account_takeover")
    if len(ato):
        first_seen = pd.to_datetime(
            t["account_devices"].set_index(["account_id", "device_id"])["first_seen_at"]
        )
        sizes: list[float] = []
        spans: list[float] = []
        rogue_window: list[float] = []
        for _, grp in ato.groupby("scenario_group_id"):
            sizes.append(float(len(grp)))
            spans.append(span_minutes(grp))
            acct = str(grp["source_account_id"].iloc[0])
            dev = str(grp["device_id"].iloc[0])
            fs = first_seen.get((acct, dev))
            if fs is None:
                rogue_window.append(0.0)
            else:
                rogue_window.append(float(grp["_ts"].min() <= pd.Timestamp(fs) <= grp["_ts"].max()))
        profile.scenario_signatures["account_takeover"] = {
            "fraud_tx": len(ato),
            "groups": int(ato["scenario_group_id"].nunique()),
            "median_tx_per_group": float(pd.Series(sizes).median()),
            "median_span_minutes": round(float(pd.Series(spans).median()), 1),
            "share_groups_where_device_first_seen_during_burst": round(
                float(pd.Series(rogue_window).mean()), 3
            ),
        }

    # 2) money_mule: hub receives from many distinct feeders, then forwards.
    mm = fraud_rows("money_mule")
    if len(mm):
        feeders: list[float] = []
        spans = []
        forwarding: list[float] = []
        for _, grp in mm.groupby("scenario_group_id"):
            incoming = grp.groupby("destination_account_id")["source_account_id"].nunique()
            feeders.append(float(incoming.max()))
            spans.append(span_minutes(grp))
            hub = str(incoming.idxmax())
            forwarding.append(float((grp["source_account_id"] == hub).any()))
        profile.scenario_signatures["money_mule"] = {
            "fraud_tx": len(mm),
            "groups": int(mm["scenario_group_id"].nunique()),
            "median_distinct_feeders_per_hub": float(pd.Series(feeders).median()),
            "max_distinct_feeders_per_hub": int(max(feeders)),
            "median_span_minutes": round(float(pd.Series(spans).median()), 1),
            "share_groups_with_forwarding_leg": round(float(pd.Series(forwarding).mean()), 3),
        }

    # 3) rapid_layering: each hop continues the chain within minutes.
    rl = fraud_rows("rapid_layering")
    if len(rl):
        chains_ok: list[float] = []
        spans = []
        for _, grp in rl.groupby("scenario_group_id"):
            g = grp.sort_values("_ts")
            links_ok = all(
                g.iloc[i]["destination_account_id"] == g.iloc[i + 1]["source_account_id"]
                for i in range(len(g) - 1)
            )
            amounts = g["amount"].tolist()
            amounts_ok = all(nxt <= prev * 1.07 for prev, nxt in zip(amounts, amounts[1:], strict=False))
            chains_ok.append(float(links_ok and amounts_ok))
            spans.append(span_minutes(g))
        profile.scenario_signatures["rapid_layering"] = {
            "fraud_tx": len(rl),
            "groups": int(rl["scenario_group_id"].nunique()),
            "share_groups_with_intact_chain": round(float(pd.Series(chains_ok).mean()), 3),
            "median_span_minutes": round(float(pd.Series(spans).median()), 1),
        }

    # 4) shared_device: one device, several accounts, short window.
    sd = fraud_rows("shared_device")
    if len(sd):
        accounts_per_group: list[float] = []
        devices_per_group: list[float] = []
        spans = []
        for _, grp in sd.groupby("scenario_group_id"):
            accounts_per_group.append(float(grp["source_account_id"].nunique()))
            devices_per_group.append(float(grp["device_id"].nunique()))
            spans.append(span_minutes(grp))
        profile.scenario_signatures["shared_device"] = {
            "fraud_tx": len(sd),
            "groups": int(sd["scenario_group_id"].nunique()),
            "median_accounts_per_group": float(pd.Series(accounts_per_group).median()),
            "share_groups_on_single_device": round(float(pd.Series(devices_per_group).eq(1).mean()), 3),
            "median_span_minutes": round(float(pd.Series(spans).median()), 1),
        }

    # 5) suspicious_merchant: one merchant, several accounts, elevated amounts.
    sm = fraud_rows("suspicious_merchant")
    if len(sm):
        sm_accounts: list[float] = []
        merchants_per_group: list[float] = []
        spans = []
        for _, grp in sm.groupby("scenario_group_id"):
            sm_accounts.append(float(grp["source_account_id"].nunique()))
            merchants_per_group.append(float(grp["merchant_id"].nunique()))
            spans.append(span_minutes(grp))
        profile.scenario_signatures["suspicious_merchant"] = {
            "fraud_tx": len(sm),
            "groups": int(sm["scenario_group_id"].nunique()),
            "median_accounts_per_group": float(pd.Series(sm_accounts).median()),
            "share_groups_on_single_merchant": round(float(pd.Series(merchants_per_group).eq(1).mean()), 3),
            "median_span_minutes": round(float(pd.Series(spans).median()), 1),
            "median_fraud_amount": round(float(sm["amount"].median()), 2),
        }


def render_markdown(profile: Profile) -> str:
    """Render the collected profile as a Markdown report."""
    lines = [
        "# Exploratory Data Analysis — GraphShield AI (Phase 2)",
        "",
        f"- **Dataset:** `{profile.dataset_dir}`",
        "- **Generated by:** `python scripts/run_eda.py` (deterministic; seed 42)",
        "",
        "## Findings",
        "",
    ]
    for f in profile.findings:
        lines.append(f"- {f}")
    lines += ["", "## Fraud scenario signatures", "", "| Scenario | Metric | Value |", "|---|---|---|"]
    for scenario, metrics in profile.scenario_signatures.items():
        for key, value in metrics.items():
            lines.append(f"| `{scenario}` | {key} | {value} |")
    lines += [
        "",
        "> Labels were used in this report only to group fraud rows for",
        "> inspection. They are never model features (project brief §5).",
        "",
    ]
    return "\n".join(lines)


def run_eda(dataset_dir: str | Path) -> Profile:
    """Run the full Phase 2 profiling pipeline over a generated dataset."""
    profile = Profile(dataset_dir=str(Path(dataset_dir).resolve()))
    profile.tables = load_tables(dataset_dir)
    entity_distributions(profile)
    transaction_profile(profile)
    fraud_prevalence_by_split(profile)
    scenario_signatures(profile)
    return profile
