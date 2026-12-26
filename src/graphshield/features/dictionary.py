"""Feature contract: the single source of truth for the Phase 4 matrix schema.

Every model-facing column must appear in :data:`FEATURE_SPECS` with its
formula, availability time and leakage-risk note (brief §277). The build
script renders these specs to ``docs/features/feature_dictionary.md``; tests
assert the produced matrix matches the contract exactly, and that forbidden
label/scenario columns never appear.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

FeatureGroup = Literal[
    "transaction_raw",
    "account_history",
    "graph_history",
    "device_history",
    "merchant_history",
    "entity_static",
    "encoded",
]

# Columns that must never appear in a model feature matrix (brief §172, §271).
FORBIDDEN_COLUMNS: frozenset[str] = frozenset(
    {"is_fraud", "fraud_scenario", "scenario_group_id", "label", "split", "day_index"}
)

# Identifier/audit columns allowed alongside features (never model inputs).
AUDIT_COLUMNS: frozenset[str] = frozenset({"transaction_id", "timestamp"})


@dataclass(frozen=True)
class FeatureSpec:
    """One documented model feature."""

    name: str
    group: FeatureGroup
    formula: str
    availability: str
    leakage_risk: str


_NO_HISTORY = "0 (or -1.0 for share/mean sentinels) when no prior history"

FEATURE_SPECS: dict[str, FeatureSpec] = {
    spec.name: spec
    for spec in [
        # --- transaction_raw: knowable at the transaction timestamp --------
        FeatureSpec(
            "log_amount",
            "transaction_raw",
            "log1p(amount)",
            "at transaction time",
            "none",
        ),
        FeatureSpec(
            "is_payment",
            "transaction_raw",
            "1 if type == PAYMENT else 0",
            "at transaction time",
            "none",
        ),
        FeatureSpec(
            "hour_sin",
            "transaction_raw",
            "sin(2*pi*hour_of_day/24), hour includes minutes",
            "at transaction time",
            "none",
        ),
        FeatureSpec(
            "hour_cos",
            "transaction_raw",
            "cos(2*pi*hour_of_day/24)",
            "at transaction time",
            "none",
        ),
        FeatureSpec(
            "dow_sin",
            "transaction_raw",
            "sin(2*pi*day_of_week/7)",
            "at transaction time",
            "none",
        ),
        FeatureSpec(
            "dow_cos",
            "transaction_raw",
            "cos(2*pi*day_of_week/7)",
            "at transaction time",
            "none",
        ),
        FeatureSpec(
            "is_cross_border",
            "transaction_raw",
            "1 if origin_country != destination_country else 0",
            "at transaction time",
            "none; degenerate (all-zero) on this single-country dataset",
        ),
        # --- account_history: strictly-prior events of the source account --
        FeatureSpec(
            "acct_tx_count_5m",
            "account_history",
            f"count of source-account transactions in [t-5m, t), {_NO_HISTORY}",
            "events strictly before the transaction timestamp",
            "point-in-time engine; future events excluded by construction",
        ),
        FeatureSpec(
            "acct_tx_count_1h",
            "account_history",
            "same as acct_tx_count_5m over 1 hour",
            "events strictly before the transaction timestamp",
            "point-in-time engine",
        ),
        FeatureSpec(
            "acct_tx_count_24h",
            "account_history",
            "same as acct_tx_count_5m over 24 hours",
            "events strictly before the transaction timestamp",
            "point-in-time engine",
        ),
        FeatureSpec(
            "acct_in_count_24h",
            "account_history",
            "inbound (destination-role) count in [t-24h, t)",
            "events strictly before the transaction timestamp",
            "point-in-time engine",
        ),
        FeatureSpec(
            "acct_out_count_24h",
            "account_history",
            "outbound (source-role) count in [t-24h, t)",
            "events strictly before the transaction timestamp",
            "point-in-time engine",
        ),
        FeatureSpec(
            "acct_in_amount_24h",
            "account_history",
            "sum of inbound amounts in [t-24h, t)",
            "events strictly before the transaction timestamp",
            "point-in-time engine",
        ),
        FeatureSpec(
            "acct_out_amount_24h",
            "account_history",
            "sum of outbound amounts in [t-24h, t)",
            "events strictly before the transaction timestamp",
            "point-in-time engine",
        ),
        FeatureSpec(
            "acct_unique_counterparties_24h",
            "account_history",
            "distinct counterparties in [t-24h, t)",
            "events strictly before the transaction timestamp",
            "point-in-time engine",
        ),
        FeatureSpec(
            "acct_avg_amount",
            "account_history",
            "mean amount over all prior source-account transactions",
            "events strictly before the transaction timestamp",
            "point-in-time engine",
        ),
        FeatureSpec(
            "acct_in_share_24h",
            "account_history",
            "in_amount/(in_amount+out_amount) over [t-24h, t); -1.0 when no history",
            "events strictly before the transaction timestamp",
            "point-in-time engine",
        ),
        FeatureSpec(
            "acct_age_days",
            "account_history",
            "floor((t - account.opened_at) / 1 day)",
            "registry attribute + transaction timestamp",
            "none",
        ),
        FeatureSpec(
            "acct_device_count_hist",
            "account_history",
            "distinct devices used by the source account in prior transactions",
            "events strictly before the transaction timestamp",
            "point-in-time engine",
        ),
        FeatureSpec(
            "dest_in_count_24h",
            "account_history",
            "inbound count of the destination account in [t-24h, t)",
            "events strictly before the transaction timestamp",
            "point-in-time engine",
        ),
        FeatureSpec(
            "dest_in_amount_24h",
            "account_history",
            "sum of inbound amounts of the destination account in [t-24h, t)",
            "events strictly before the transaction timestamp",
            "point-in-time engine",
        ),
        # --- graph_history: structural counts on the point-in-time graph ---
        FeatureSpec(
            "acct_shared_device_count_hist",
            "graph_history",
            "distinct other accounts that used any device the source account "
            "used before t (shared-device exposure)",
            "events strictly before the transaction timestamp",
            "point-in-time engine; computed from prior usage only",
        ),
        FeatureSpec(
            "device_account_count_hist",
            "graph_history",
            "distinct accounts observed on this device before t",
            "events strictly before the transaction timestamp",
            "point-in-time engine",
        ),
        # --- device_history -------------------------------------------------
        FeatureSpec(
            "device_tx_count_24h",
            "device_history",
            "transactions observed on this device in [t-24h, t)",
            "events strictly before the transaction timestamp",
            "point-in-time engine",
        ),
        FeatureSpec(
            "device_age_days",
            "entity_static",
            "devices.csv device_age_days registry attribute",
            "static registry attribute",
            "none (relative age, no absolute timestamp to violate)",
        ),
        # --- merchant_history ----------------------------------------------
        FeatureSpec(
            "merchant_tx_count_hist",
            "merchant_history",
            "prior transactions paid to this merchant",
            "events strictly before the transaction timestamp",
            "point-in-time engine",
        ),
        FeatureSpec(
            "merchant_account_count_hist",
            "merchant_history",
            "distinct source accounts that paid this merchant before t",
            "events strictly before the transaction timestamp",
            "point-in-time engine",
        ),
        FeatureSpec(
            "merchant_amount_mean_hist",
            "merchant_history",
            "mean prior payment amount; -1.0 when no merchant or no history",
            "events strictly before the transaction timestamp",
            "point-in-time engine",
        ),
        # --- encoded: fitted on training split only -------------------------
        FeatureSpec(
            "channel_enc",
            "encoded",
            "label-encoded channel; encoder fitted on train split, unseen -> -1",
            "at transaction time",
            "encoder never sees validation/test categories during fit",
        ),
        FeatureSpec(
            "merchant_size_enc",
            "encoded",
            "label-encoded merchant_size (empty string when no merchant)",
            "at transaction time",
            "encoder fitted on train split only",
        ),
        FeatureSpec(
            "merchant_category_enc",
            "encoded",
            "label-encoded merchant_category (empty string when no merchant)",
            "at transaction time",
            "encoder fitted on train split only",
        ),
    ]
}

FEATURE_COLUMNS: tuple[str, ...] = tuple(FEATURE_SPECS)


def validate_feature_frame(frame: pd.DataFrame) -> list[str]:
    """Check a frame against the feature contract; returns violations.

    Args:
        frame: Candidate feature matrix (may include audit columns).

    Returns:
        Human-readable violations; empty when the frame conforms.
    """
    violations: list[str] = []
    columns = set(frame.columns)

    forbidden = sorted(FORBIDDEN_COLUMNS & columns)
    if forbidden:
        violations.append(f"forbidden label/split columns present: {forbidden}")

    missing = sorted(set(FEATURE_COLUMNS) - columns)
    if missing:
        violations.append(f"missing feature columns: {missing}")

    extra = sorted(columns - set(FEATURE_COLUMNS) - AUDIT_COLUMNS)
    if extra:
        violations.append(f"undeclared columns (not in feature dictionary): {extra}")

    return violations


def render_dictionary_markdown() -> str:
    """Render the feature dictionary as Markdown for docs/features/."""
    lines = [
        "# Feature dictionary — GraphShield AI",
        "",
        "> Machine-generated from `src/graphshield/features/dictionary.py` — the",
        "> single source of truth for the Phase 4 feature matrix. Do not edit by hand.",
        "",
        f"{len(FEATURE_COLUMNS)} model features. All history features use events",
        "**strictly before** the transaction timestamp (point-in-time engine).",
        "Encoders are fitted on the training split only.",
        "",
        "| Feature | Group | Formula | Availability | Leakage risk |",
        "|---|---|---|---|---|",
    ]
    for spec in FEATURE_SPECS.values():
        lines.append(
            f"| `{spec.name}` | {spec.group} | {spec.formula} | {spec.availability} | {spec.leakage_risk} |"
        )
    lines += [
        "",
        "## Forbidden columns",
        "",
        "Never part of a model matrix (enforced by tests): "
        + ", ".join(f"`{c}`" for c in sorted(FORBIDDEN_COLUMNS)),
        "",
    ]
    return "\n".join(lines)
