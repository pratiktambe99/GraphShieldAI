"""Shared training loop for the Phase 6 GNN experiments.

One loop serves both architectures: full-batch message passing on the
snapshot graph, BCE-with-logits loss (class-weighted for the ~1% fraud
prevalence) on the split's seed transactions only, and early stopping on
**validation PR-AUC** with best-state restore — the same protocol as the
Phase 5 MLP, so the comparison isolates architecture, not training.

Reproducibility notes:

* ``torch.manual_seed`` + ``numpy.random.seed`` are set from the config seed
  before construction, so parameter initialisation and dropout streams are
  reproducible on CPU.
* On CUDA, scatter-based aggregation can introduce tiny float
  non-determinism between runs; the manifest records the device so any
  observed drift is attributable. Tests pin CPU for exact determinism.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray

from graphshield.evaluation.metrics import pr_auc
from graphshield.models.gnn.dataset import GnnBundle
from graphshield.models.gnn.models import GnnModel

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.floating]


@dataclass(frozen=True)
class GnnTrainConfig:
    """Training hyperparameters shared by both GNN architectures."""

    seed: int
    lr: float
    weight_decay: float
    epochs: int
    patience: int


@dataclass
class GnnTrainResult:
    """Outcome of one training run (recorded in the experiment manifest)."""

    best_val_pr_auc: float
    best_epoch: int
    epochs_run: int
    final_train_loss: float


def score_bundle(model: GnnModel, bundle: GnnBundle) -> FloatArray:
    """Fraud scores in ``[0, 1]`` for the bundle's seed transactions.

    Runs the model in the current (eval) mode; callers wrap this in
    ``torch.no_grad`` for inference.
    """
    if bundle.seed_indices.numel() == 0:
        return np.zeros(0, dtype=np.float64)
    logits = model(bundle.data, bundle.x)
    scores = torch.sigmoid(logits[bundle.seed_indices]).detach().cpu().numpy()
    return np.asarray(scores, dtype=np.float64)


def train_gnn(
    model: GnnModel,
    train_bundle: GnnBundle,
    val_bundle: GnnBundle,
    config: GnnTrainConfig,
    device: str | torch.device,
) -> GnnTrainResult:
    """Train ``model`` with early stopping on validation PR-AUC.

    Args:
        model: freshly initialised architecture (seeded internally).
        train_bundle: training snapshot bundle with labels attached.
        val_bundle: validation snapshot bundle with labels attached (used
            only for early stopping / threshold selection, never headline).
        config: training hyperparameters.
        device: ``"cuda"`` / ``"cpu"`` / torch device.

    Returns:
        The :class:`GnnTrainResult` for the manifest; the model is left
        holding the best-validation weights in eval mode.

    Raises:
        ValueError: if either bundle lacks labels (the loop needs targets).
    """
    if train_bundle.y is None or val_bundle.y is None:
        msg = "train_gnn requires labels on both bundles (targets only, never features)"
        raise ValueError(msg)

    torch.manual_seed(config.seed)
    np.random.seed(config.seed % (2**31 - 1))
    torch_device = torch.device(device)
    model = model.to(torch_device)

    train = train_bundle.to(torch_device)
    val = val_bundle.to(torch_device)
    y_train = torch.tensor(train_bundle.y, dtype=torch.float32, device=torch_device)
    n_pos = float(y_train.sum().item())
    n_neg = float(y_train.numel() - n_pos)
    pos_weight = torch.tensor([max(n_neg, 1.0) / max(n_pos, 1.0)], device=torch_device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    best_pr_auc = -1.0
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    final_loss = float("nan")
    epochs_run = 0

    for epoch in range(config.epochs):
        epochs_run = epoch + 1
        model.train()
        optimizer.zero_grad()
        logits = model(train.data, train.x)
        loss = criterion(logits[train.seed_indices], y_train)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        final_loss = float(loss.item())

        model.eval()
        with torch.no_grad():
            val_scores = score_bundle(model, val)
        val_pr = float(pr_auc(val_bundle.y, val_scores))
        if val_pr > best_pr_auc + 1e-6:
            best_pr_auc = val_pr
            best_epoch = epoch
            stale_epochs = 0
            best_state = {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return GnnTrainResult(
        best_val_pr_auc=best_pr_auc,
        best_epoch=best_epoch,
        epochs_run=epochs_run,
        final_train_loss=final_loss,
    )
