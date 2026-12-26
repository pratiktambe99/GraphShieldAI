"""Phase 6 graph neural networks: dataset assembly, architectures, training.

Importing this package pulls in torch and torch_geometric; schema-only and
tabular consumers should not import it (same convention as ``graphshield.graph``).
"""

from graphshield.models.gnn.dataset import (
    GnnBundle,
    build_bundle,
    build_snapshots,
    degree_features,
    fit_standardiser,
    forward_stores,
    remove_device_stores,
    snapshot_cutoffs,
)
from graphshield.models.gnn.models import (
    GnnModel,
    HeteroSAGEClassifier,
    RGCNClassifier,
    build_model,
)
from graphshield.models.gnn.train import (
    GnnTrainConfig,
    GnnTrainResult,
    score_bundle,
    train_gnn,
)

__all__ = [
    "GnnBundle",
    "GnnModel",
    "GnnTrainConfig",
    "GnnTrainResult",
    "HeteroSAGEClassifier",
    "RGCNClassifier",
    "build_bundle",
    "build_model",
    "build_snapshots",
    "degree_features",
    "fit_standardiser",
    "forward_stores",
    "remove_device_stores",
    "score_bundle",
    "snapshot_cutoffs",
    "train_gnn",
]
