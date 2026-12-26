"""Configuration loading and validation for synthetic dataset generation.

All generation parameters live in config files (``configs/*.json``); generator
code must never hardcode dataset values (project brief §5.2).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

SCENARIOS: tuple[str, ...] = (
    "account_takeover",
    "money_mule",
    "rapid_layering",
    "shared_device",
    "suspicious_merchant",
)


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a JSON generation config from disk.

    Args:
        path: Path to a JSON config file, e.g. ``configs/dev.json``.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    parsed: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    return parsed


def validate_config(config: dict[str, Any]) -> None:
    """Validate a generation config, raising ``ValueError`` on any violation.

    Args:
        config: Configuration dictionary as loaded by :func:`load_config`.

    Raises:
        KeyError: If a required key is missing.
        ValueError: If a value is out of the allowed range or inconsistent.
    """
    required_positive = (
        "duration_days",
        "n_customers",
        "n_accounts",
        "n_devices",
        "n_merchants",
        "n_transactions",
    )
    for key in required_positive:
        if int(config[key]) <= 0:
            raise ValueError(f"{key} must be greater than zero")
    if int(config["n_accounts"]) < 2:
        raise ValueError("n_accounts must be at least 2")

    prevalence = float(config["fraud_prevalence"])
    if not 0 <= prevalence < 0.5:
        raise ValueError("fraud_prevalence must be between 0 and 0.5")

    weights = config["fraud_scenario_weights"]
    if set(weights) != set(SCENARIOS):
        raise ValueError(f"fraud_scenario_weights must contain exactly: {SCENARIOS}")
    if any(float(v) < 0 for v in weights.values()) or sum(map(float, weights.values())) <= 0:
        raise ValueError("fraud scenario weights must be non-negative and sum to > 0")

    tx_probs = config["transaction_type_probabilities"]
    if set(tx_probs) != {"TRANSFER", "PAYMENT"}:
        raise ValueError("transaction_type_probabilities must contain TRANSFER and PAYMENT")
    if any(float(v) < 0 for v in tx_probs.values()) or not math.isclose(
        sum(map(float, tx_probs.values())), 1.0, abs_tol=1e-6
    ):
        raise ValueError("transaction type probabilities must be non-negative and sum to 1")

    if not (
        1 <= int(config["train_end_day"]) < int(config["validation_end_day"]) < int(config["duration_days"])
    ):
        raise ValueError("Require 1 <= train_end_day < validation_end_day < duration_days")

    if int(config["label_delay_hours"]) < 0:
        raise ValueError("label_delay_hours must be non-negative")
