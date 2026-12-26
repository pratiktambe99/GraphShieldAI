"""Phase 4 feature engineering: point-in-time matrices with a strict contract.

Public surface:
- :mod:`~graphshield.features.dictionary` — feature contract (allowlist, specs).
- :func:`~graphshield.features.pipeline.build_raw_feature_frame` — assemble
  the unencoded feature frame for a dataset.
- :func:`~graphshield.features.pipeline.fit_and_encode` — fit encoders on the
  train split only and encode every split.
"""

from graphshield.features.dictionary import (
    AUDIT_COLUMNS,
    FEATURE_COLUMNS,
    FORBIDDEN_COLUMNS,
    FeatureSpec,
    render_dictionary_markdown,
    validate_feature_frame,
)
from graphshield.features.pipeline import (
    CategoricalEncoder,
    build_raw_feature_frame,
    fit_and_encode,
    load_matrix,
    load_splits,
    load_transactions,
    save_feature_artifacts,
    validate_matrices,
    verify_artifacts,
)

__all__ = [
    "AUDIT_COLUMNS",
    "CategoricalEncoder",
    "FEATURE_COLUMNS",
    "FORBIDDEN_COLUMNS",
    "FeatureSpec",
    "build_raw_feature_frame",
    "fit_and_encode",
    "load_matrix",
    "load_splits",
    "load_transactions",
    "render_dictionary_markdown",
    "save_feature_artifacts",
    "validate_feature_frame",
    "validate_matrices",
    "verify_artifacts",
]
