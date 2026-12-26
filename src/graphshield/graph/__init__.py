"""Graph layer: schema contract (Phase 2) and temporal PyG construction (Phase 3).

The builder lives in ``graphshield.graph.builder`` and is imported directly —
keeping it out of this package ``__init__`` means schema-only consumers never
pull in torch.
"""

from graphshield.graph.schema import (
    EDGE_COLUMNS,
    NODE_TYPES,
    RELATION_TYPES,
    NodeType,
    RelationType,
    SchemaError,
    load_edges,
    validate_against_dataset,
)

__all__ = [
    "EDGE_COLUMNS",
    "NODE_TYPES",
    "RELATION_TYPES",
    "NodeType",
    "RelationType",
    "SchemaError",
    "load_edges",
    "validate_against_dataset",
]
