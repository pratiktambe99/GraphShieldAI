"""Rule-based evidence extraction from actual graph facts.

Every :class:`EvidenceItem` is produced by a transparent rule that reads
point-in-time facts from an :class:`~graphshield.investigation.context.InvestigationContext`
and cites them in ``description``, ``facts`` and ``provenance``. Two
properties are guaranteed by construction and tested:

1. **No fabricated numbers.** Descriptions interpolate only values that are
   also stored in ``facts``; a test re-derives every number in a description
   from the facts dict.
2. **Point-in-time correctness.** Facts come from the snapshot graph and the
   attributes of transactions the snapshot contains; a future transaction has
   no row and can never be cited.

Start with these transparent rules; richer explainers (e.g. GNNExplainer) can
be evaluated later as *additional* extractors, never as a replacement for
fact-derived evidence.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from graphshield.investigation.context import InvestigationContext, hours_to_ns
from graphshield.investigation.paths import transfer_chain

_NS_PER_DAY = 86_400 * 1_000_000_000
_MAX_LISTED_IDS = 20


@dataclass(frozen=True)
class EvidenceItem:
    """One fact-derived reason a transaction was flagged.

    Attributes:
        evidence_id: stable content hash (type + transaction + facts).
        evidence_type: rule name, e.g. ``"shared_device"``.
        description: human-readable sentence built only from ``facts`` values.
        observed_at: ISO-8601 UTC time the fact was observed at.
        severity: rule-configured severity in ``[0, 1]``.
        facts: the raw values the description was built from.
        provenance: graph entities the fact is grounded in.
    """

    evidence_id: str
    evidence_type: str
    description: str
    observed_at: str
    severity: float
    facts: dict[str, Any]
    provenance: tuple[dict[str, str], ...] = field(default_factory=tuple)

    def to_json(self) -> dict[str, Any]:
        """JSON-serialisable dict for the alert store."""
        return {
            "evidence_id": self.evidence_id,
            "evidence_type": self.evidence_type,
            "description": self.description,
            "observed_at": self.observed_at,
            "severity": self.severity,
            "facts": self.facts,
            "provenance": list(self.provenance),
        }


def _iso(ns: int) -> str:
    """Epoch nanoseconds to ISO-8601 UTC string."""
    return str(pd.Timestamp(ns, unit="ns", tz="UTC"))


def make_evidence_id(evidence_type: str, tx_id: str, facts: dict[str, Any]) -> str:
    """Stable content-addressed id for an evidence item.

    The id is a sha256 prefix over the rule name, the transaction and the
    canonical JSON of ``facts`` — the same facts always produce the same id,
    which makes evidence deduplication and tamper checks trivial.
    """
    payload = json.dumps({"type": evidence_type, "tx": tx_id, "facts": facts}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _provenance(*entries: tuple[str, str]) -> tuple[dict[str, str], ...]:
    """Build provenance dicts from ``(node_type, node_id)`` pairs."""
    return tuple({"node_type": nt, "node_id": nid} for nt, nid in entries)


# -- individual rules -----------------------------------------------------------


def _shared_device(
    ctx: InvestigationContext, row: dict[str, Any], params: dict[str, Any]
) -> EvidenceItem | None:
    """Device shared by at least ``min_accounts`` accounts as of time T."""
    device_id = row["device_id"]
    if device_id is None:
        return None
    accounts = ctx.device_accounts(str(device_id), until_ns=row["timestamp_ns"])
    n_accounts = len(accounts)
    if n_accounts < int(params["min_accounts"]):
        return None
    account_ids = [account_id for account_id, _, _ in accounts]
    facts: dict[str, Any] = {
        "device_id": str(device_id),
        "device_type": ctx.device_type(str(device_id)),
        "n_accounts": n_accounts,
        "account_ids": account_ids[:_MAX_LISTED_IDS],
        "as_of": _iso(row["timestamp_ns"]),
    }
    provenance: list[tuple[str, str]] = [("device", str(device_id))]
    provenance += [("account", account_id) for account_id in account_ids[:_MAX_LISTED_IDS]]
    return EvidenceItem(
        evidence_id=make_evidence_id("shared_device", str(row["transaction_id"]), facts),
        evidence_type="shared_device",
        description=(
            f"Device {device_id} ({facts['device_type']}) was used by {n_accounts} "
            f"distinct accounts as of {facts['as_of']}"
        ),
        observed_at=_iso(row["timestamp_ns"]),
        severity=float(params["severity"]),
        facts=facts,
        provenance=_provenance(*provenance),
    )


def _velocity(ctx: InvestigationContext, row: dict[str, Any], params: dict[str, Any]) -> EvidenceItem | None:
    """At least ``min_transactions`` initiated by the source account in a window."""
    window_hours = float(params["window_hours"])
    source_account = str(row["source_account_id"])
    since_ns = row["timestamp_ns"] - hours_to_ns(window_hours)
    txs = ctx.account_transactions(source_account, since_ns=since_ns, until_ns=row["timestamp_ns"])
    n_transactions = len(txs)
    if n_transactions < int(params["min_transactions"]):
        return None
    total_amount = round(sum(amount for _, _, amount in txs if amount == amount), 2)
    facts: dict[str, Any] = {
        "account_id": source_account,
        "window_hours": window_hours,
        "n_transactions": n_transactions,
        "total_amount": total_amount,
        "ending_at": _iso(row["timestamp_ns"]),
        "transaction_ids": [tx_id for tx_id, _, _ in txs][:_MAX_LISTED_IDS],
    }
    return EvidenceItem(
        evidence_id=make_evidence_id("velocity", str(row["transaction_id"]), facts),
        evidence_type="velocity",
        description=(
            f"Account {source_account} initiated {n_transactions} transactions "
            f"totalling {total_amount:.2f} within {window_hours:g} hours ending {facts['ending_at']}"
        ),
        observed_at=_iso(row["timestamp_ns"]),
        severity=float(params["severity"]),
        facts=facts,
        provenance=_provenance(
            *(("account", source_account),),
            *(("transaction", tx_id) for tx_id in facts["transaction_ids"]),
        ),
    )


def _amount_spike(
    ctx: InvestigationContext, row: dict[str, Any], params: dict[str, Any]
) -> EvidenceItem | None:
    """Amount is at least ``min_multiplier`` x the account's prior mean."""
    source_account = str(row["source_account_id"])
    prior = [
        (tx_id, ts, amount)
        for tx_id, ts, amount in ctx.account_transactions(source_account, until_ns=row["timestamp_ns"])
        if ts < row["timestamp_ns"] and amount == amount
    ]
    n_prior = len(prior)
    if n_prior < int(params["min_history_transactions"]):
        return None
    prior_mean = sum(amount for _, _, amount in prior) / n_prior
    if prior_mean <= 0:
        return None
    ratio = row["amount"] / prior_mean
    if ratio < float(params["min_multiplier"]):
        return None
    facts: dict[str, Any] = {
        "account_id": source_account,
        "amount": round(float(row["amount"]), 2),
        "prior_mean": round(prior_mean, 2),
        "ratio": round(ratio, 1),
        "n_prior": n_prior,
    }
    return EvidenceItem(
        evidence_id=make_evidence_id("amount_spike", str(row["transaction_id"]), facts),
        evidence_type="amount_spike",
        description=(
            f"Amount {facts['amount']:.2f} is {facts['ratio']:.1f}x the prior mean "
            f"{facts['prior_mean']:.2f} over {n_prior} transactions by account {source_account}"
        ),
        observed_at=_iso(row["timestamp_ns"]),
        severity=float(params["severity"]),
        facts=facts,
        provenance=_provenance(("account", source_account)),
    )


def _new_device(
    ctx: InvestigationContext, row: dict[str, Any], params: dict[str, Any]
) -> EvidenceItem | None:
    """Account-device relationship first observed within ``first_seen_days``."""
    device_id = row["device_id"]
    if device_id is None:
        return None
    source_account = str(row["source_account_id"])
    first_seen = ctx.account_device_first_seen(source_account, str(device_id))
    if first_seen is None:
        return None
    age_days = (row["timestamp_ns"] - first_seen) / _NS_PER_DAY
    if age_days > float(params["first_seen_days"]):
        return None
    facts: dict[str, Any] = {
        "account_id": source_account,
        "device_id": str(device_id),
        "device_type": ctx.device_type(str(device_id)),
        "first_seen": _iso(first_seen),
        "age_days": round(age_days, 2),
        "first_seen_days": float(params["first_seen_days"]),
    }
    if first_seen == row["timestamp_ns"]:
        description = (
            f"Flagged transaction is the first observed use of device {device_id} "
            f"by account {source_account} (first seen {facts['first_seen']})"
        )
    else:
        description = (
            f"Account {source_account} first used device {device_id} {facts['age_days']:.2f} "
            f"days before the transaction (first seen {facts['first_seen']})"
        )
    return EvidenceItem(
        evidence_id=make_evidence_id("new_device", str(row["transaction_id"]), facts),
        evidence_type="new_device",
        description=description,
        observed_at=_iso(row["timestamp_ns"]),
        severity=float(params["severity"]),
        facts=facts,
        provenance=_provenance(("account", source_account), ("device", str(device_id))),
    )


def _layering_chain(
    ctx: InvestigationContext, row: dict[str, Any], params: dict[str, Any]
) -> EvidenceItem | None:
    """Onward money movement chains within ``window_hours`` after the transaction."""
    window_hours = float(params["window_hours"])
    min_hops = int(params["min_hops"])
    chains = transfer_chain(ctx, str(row["transaction_id"]), window_hours, max_depth=min_hops + 2, limit=5)
    qualifying = [chain for chain in chains if chain.hops >= min_hops]
    if not qualifying:
        return None
    max_hops_found = max(chain.hops for chain in qualifying)
    latest_ns = max(chain.observed_at_ns for chain in qualifying)
    facts: dict[str, Any] = {
        "start_account": str(row["destination_account_id"]),
        "window_hours": window_hours,
        "max_hops_found": max_hops_found,
        "n_chains": len(qualifying),
        "chains": [list(chain.entity_ids) for chain in qualifying[:3]],
        "latest_observation": _iso(latest_ns),
    }
    return EvidenceItem(
        evidence_id=make_evidence_id("layering_chain", str(row["transaction_id"]), facts),
        evidence_type="layering_chain",
        description=(
            f"Funds from the flagged transaction moved onward through {max_hops_found} "
            f"additional account hop(s) within {window_hours:g} hours "
            f"({len(qualifying)} chain(s) observed, latest {facts['latest_observation']})"
        ),
        observed_at=_iso(latest_ns),
        severity=float(params["severity"]),
        facts=facts,
        provenance=_provenance(("account", str(row["destination_account_id"]))),
    )


def _cross_border_high_value(
    ctx: InvestigationContext, row: dict[str, Any], params: dict[str, Any]
) -> EvidenceItem | None:
    """Cross-border transaction at or above ``min_amount``."""
    amount = float(row["amount"])
    origin = str(row["origin_country"])
    destination = str(row["destination_country"])
    if origin == destination or amount < float(params["min_amount"]):
        return None
    facts: dict[str, Any] = {
        "amount": round(amount, 2),
        "min_amount": float(params["min_amount"]),
        "origin_country": origin,
        "destination_country": destination,
        "currency": str(row["currency"]),
        "type": str(row["type"]),
    }
    return EvidenceItem(
        evidence_id=make_evidence_id("cross_border_high_value", str(row["transaction_id"]), facts),
        evidence_type="cross_border_high_value",
        description=(
            f"Cross-border {facts['type']} of {facts['amount']:.2f} {facts['currency']} "
            f"from {origin} to {destination}"
        ),
        observed_at=_iso(row["timestamp_ns"]),
        severity=float(params["severity"]),
        facts=facts,
        provenance=_provenance(("transaction", str(row["transaction_id"]))),
    )


# Registry: rule name -> (extractor, required params present in config).
_EXTRACTORS: dict[
    str, Callable[[InvestigationContext, dict[str, Any], dict[str, Any]], EvidenceItem | None]
] = {
    "shared_device": _shared_device,
    "velocity": _velocity,
    "amount_spike": _amount_spike,
    "new_device": _new_device,
    "layering_chain": _layering_chain,
    "cross_border_high_value": _cross_border_high_value,
}


def extract_evidence(
    ctx: InvestigationContext,
    tx_id: str,
    evidence_config: dict[str, dict[str, Any]],
) -> list[EvidenceItem]:
    """Run every enabled rule for one transaction and collect its evidence.

    Args:
        ctx: point-in-time fact context (the snapshot being investigated).
        tx_id: transaction id; must be present in the snapshot.
        evidence_config: mapping of rule name -> rule parameters (from
            ``configs/investigation.json``). Rules absent from the config are
            skipped.

    Returns:
        Evidence items sorted by ``(evidence_type, evidence_id)`` for a stable
        alert payload. Empty when no rule fires or the transaction is unknown
        to the snapshot.
    """
    row = ctx.transaction_row(tx_id)
    if row is None:
        return []
    row = dict(row)
    row["transaction_id"] = str(tx_id)
    items: list[EvidenceItem] = []
    for name in sorted(_EXTRACTORS):
        params = evidence_config.get(name)
        if params is None:
            continue
        item = _EXTRACTORS[name](ctx, row, params)
        if item is not None:
            items.append(item)
    items.sort(key=lambda item: (item.evidence_type, item.evidence_id))
    return items
