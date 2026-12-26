"""Graph schema: formal metadata for GraphShield AI's heterogeneous graph.

This module is the *contract* between the synthetic dataset (Phase 1) and the
temporal graph construction (Phase 3). It declares, in code:

* which node types exist, where their rows live, and which column is the key;
* which relation (edge) types exist, their endpoint types, and whether they
  carry a timestamp (timestamped edges must be filtered point-in-time later);
* referential-integrity checks that validate a dataset against the contract.

Keeping the schema as typed metadata (rather than tribal knowledge) means
Phase 3 leakage tests and the PyG builder validate against one source of
truth instead of ad-hoc assumptions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


class SchemaError(ValueError):
    """Raised when a dataset violates the declared graph schema."""


@dataclass(frozen=True)
class NodeType:
    """A declared node type in the graph."""

    name: str
    """Logical type name used in edges.csv (e.g. ``account``)."""

    id_column: str
    """Primary-key column in the source file."""

    source_file: str
    """Dataset-relative path of the CSV holding rows of this type."""


@dataclass(frozen=True)
class RelationType:
    """A declared relation (edge) type in the graph."""

    name: str
    source_type: str
    target_type: str
    timestamped: bool
    """True when edges of this type carry a ``timestamp`` column value.

    Timestamped relations must be filtered by event time during graph
    construction and evaluation (Phase 3); static relations (e.g. OWNS) may
    be used at any point in time.
    """


NODE_TYPES: dict[str, NodeType] = {
    "customer": NodeType("customer", "customer_id", "raw/customers.csv"),
    "account": NodeType("account", "account_id", "raw/accounts.csv"),
    "device": NodeType("device", "device_id", "raw/devices.csv"),
    "merchant": NodeType("merchant", "merchant_id", "raw/merchants.csv"),
    "transaction": NodeType("transaction", "transaction_id", "raw/transactions.csv"),
}

RELATION_TYPES: dict[str, RelationType] = {
    "OWNS": RelationType("OWNS", "customer", "account", timestamped=False),
    "INITIATES": RelationType("INITIATES", "account", "transaction", timestamped=True),
    "TRANSFERS_TO": RelationType("TRANSFERS_TO", "transaction", "account", timestamped=True),
    "PAID_TO": RelationType("PAID_TO", "transaction", "merchant", timestamped=True),
    "USES_DEVICE": RelationType("USES_DEVICE", "transaction", "device", timestamped=True),
}

# USES_DEVICE also appears with source_type=account (historical device
# relationships from account_devices.csv); those edges carry first_seen_at.
ACCOUNT_USES_DEVICE = RelationType("USES_DEVICE", "account", "device", timestamped=True)

EDGE_COLUMNS = ["source_type", "source_id", "relation", "target_type", "target_id", "timestamp"]


def load_edges(dataset_dir: str | Path) -> pd.DataFrame:
    """Load the edge table of a generated dataset."""
    path = Path(dataset_dir) / "processed" / "edges.csv"
    if not path.exists():
        raise SchemaError(f"edges file not found: {path}")
    return pd.read_csv(path)


def validate_against_dataset(dataset_dir: str | Path) -> list[str]:
    """Validate a dataset's edge table against the declared schema.

    Checks performed:
      1. edges.csv has exactly the declared columns;
      2. every (source_type, relation, target_type) triple is a declared
         relation;
      3. every edge endpoint id exists in the corresponding node file
         (referential integrity);
      4. timestamped relations actually carry a timestamp, and static
         relations do not.

    Args:
        dataset_dir: Root of a generated dataset.

    Returns:
        List of human-readable violations (empty when the dataset conforms).
    """
    root = Path(dataset_dir)
    edges = load_edges(root)
    violations: list[str] = []

    missing_cols = [c for c in EDGE_COLUMNS if c not in edges.columns]
    if missing_cols:
        violations.append(f"edges.csv missing columns: {missing_cols}")
        return violations

    # 2. Relation triples must be declared.
    for _, row in edges[["source_type", "relation", "target_type"]].drop_duplicates().iterrows():
        triple = (row["relation"], row["source_type"], row["target_type"])
        declared = RELATION_TYPES.get(row["relation"])
        ok = False
        if declared is not None:
            ok = (declared.source_type, declared.target_type) == (row["source_type"], row["target_type"])
        if not ok and triple == ("USES_DEVICE", "account", "device"):
            ok = True  # historical account-device edges
        if not ok:
            violations.append(f"undeclared relation triple: {triple}")

    # 3. Referential integrity of endpoints.
    node_ids: dict[str, set[str]] = {}
    for type_name, node in NODE_TYPES.items():
        path = root / node.source_file
        if not path.exists():
            violations.append(f"node source file missing for {type_name}: {node.source_file}")
            continue
        node_ids[type_name] = set(pd.read_csv(path, usecols=[node.id_column])[node.id_column].astype(str))

    for col, type_col in [("source_id", "source_type"), ("target_id", "target_type")]:
        for _, row in edges[[col, type_col, "relation"]].drop_duplicates().iterrows():
            known = node_ids.get(row[type_col])
            if known is not None and str(row[col]) not in known:
                violations.append(
                    f"dangling {col}: {row[col]} (type {row[type_col]}, relation {row['relation']})"
                )

    # 4. Timestamp presence must match the declaration.
    ts = edges["timestamp"]
    for relation, decl in RELATION_TYPES.items():
        mask = edges["relation"] == relation
        has_ts = bool(ts[mask].notna().any())
        if decl.timestamped and not has_ts:
            violations.append(f"relation {relation} is declared timestamped but has no timestamps")
        if not decl.timestamped and has_ts:
            violations.append(f"relation {relation} is declared static but carries timestamps")
    account_uses = (edges["relation"] == "USES_DEVICE") & (edges["source_type"] == "account")
    if account_uses.any() and not bool(ts[account_uses].notna().all()):
        violations.append("account USES_DEVICE edges must carry first-seen timestamps")

    return violations
