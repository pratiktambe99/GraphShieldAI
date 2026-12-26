"""MLP tabular baseline (PyTorch).

Same features and splits as XGBoost — the point of this baseline is to
isolate what neural feature learning adds on *fixed tabular inputs*
before any graph structure enters (brief §9.1).

Design notes:

* Standardisation statistics (mean/std) are fitted on the **training
  split only** and persisted, mirroring the encoder discipline.
* Class imbalance is handled with ``BCEWithLogitsLoss(pos_weight=...)``
  computed from the training split.
* Early stopping monitors validation PR-AUC; the best-epoch weights are
  restored before returning.
* Runs on CUDA when available (RTX 5060 Ti) and falls back to CPU.
* All seeds (Python / NumPy / torch) are set from the config seed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from graphshield.models.baselines.base import BaselineModel, FloatArray, IntArray

MODEL_FILE = "mlp.pt"
SCALER_FILE = "scaler.json"


def _average_precision(scores: NDArray[np.floating], labels: NDArray[np.int64]) -> float:
    """Average precision for early-stopping monitoring (no sklearn import)."""
    total = int(np.count_nonzero(labels == 1))
    if total == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    ordered = labels[order]
    tp = np.cumsum(ordered)
    precision = tp / np.arange(1, ordered.size + 1)
    increments = np.where(ordered == 1, 1.0 / total, 0.0)
    return float(np.sum(precision * increments))


class _Net(nn.Module):
    """Plain fully-connected net with ReLU + dropout."""

    def __init__(self, n_features: int, hidden_dims: list[int], dropout: float) -> None:
        """Build the MLP from the config hyperparameters."""
        super().__init__()
        layers: list[nn.Module] = []
        previous = n_features
        for width in hidden_dims:
            layers.append(nn.Linear(previous, width))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            previous = width
        layers.append(nn.Linear(previous, 1))
        self.body = nn.Sequential(*layers)

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Map a feature batch to logits."""
        output: torch.Tensor = self.body(batch)
        return output.squeeze(-1)


class MlpBaseline(BaselineModel):
    """PyTorch MLP with train-only standardisation and PR-AUC early stop."""

    name = "mlp"

    def __init__(self, params: dict[str, Any], seed: int = 42) -> None:
        """Store hyperparameters; tensors are built in ``fit``."""
        self.params = dict(params)
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net: _Net | None = None
        self.mean: NDArray[np.floating] = np.zeros(0)
        self.std: NDArray[np.floating] = np.ones(0)
        self.pos_weight: float = 1.0

    def _scale(self, frame: pd.DataFrame) -> NDArray[np.floating]:
        """Apply the train-fitted standardiser to a feature frame."""
        values: NDArray[np.floating] = frame.to_numpy(dtype=np.float64)
        scaled: NDArray[np.floating] = (values - self.mean) / self.std
        return scaled

    def fit(
        self,
        x_train: pd.DataFrame,
        y_train: IntArray,
        x_val: pd.DataFrame | None = None,
        y_val: IntArray | None = None,
    ) -> None:
        """Fit standardisation, then train with optional PR-AUC early stop."""
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        train_values = x_train.to_numpy(dtype=np.float64)
        self.mean = train_values.mean(axis=0)
        std = train_values.std(axis=0)
        self.std = np.where(std > 0.0, std, 1.0)

        n_positives = int(np.count_nonzero(y_train == 1))
        n_negatives = int(y_train.size - n_positives)
        self.pos_weight = n_negatives / n_positives if n_positives else 1.0

        batch_size = int(self.params.get("batch_size", 1024))
        max_epochs = int(self.params.get("max_epochs", 100))
        patience = int(self.params.get("patience", 10))
        learning_rate = float(self.params.get("learning_rate", 1e-3))
        weight_decay = float(self.params.get("weight_decay", 1e-4))
        hidden_dims = [int(w) for w in self.params.get("hidden_dims", [64, 32])]
        dropout = float(self.params.get("dropout", 0.3))

        x_tensor = torch.tensor(self._scale(x_train), dtype=torch.float32, device=self.device)
        y_tensor = torch.tensor(y_train, dtype=torch.float32, device=self.device)
        loader = DataLoader(TensorDataset(x_tensor, y_tensor), batch_size=batch_size, shuffle=True)

        self.net = _Net(x_train.shape[1], hidden_dims, dropout).to(self.device)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=learning_rate, weight_decay=weight_decay)
        loss_fn = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(self.pos_weight, dtype=torch.float32, device=self.device)
        )

        if x_val is not None and y_val is not None and int(np.count_nonzero(y_val == 1)) > 0:
            val_scaled: NDArray[np.floating] | None = self._scale(x_val)
            val_labels: NDArray[np.int64] | None = np.asarray(y_val)
        else:
            val_scaled = None
            val_labels = None

        best_ap = -1.0
        best_state: dict[str, Any] | None = None
        epochs_without_improvement = 0
        for _epoch in range(max_epochs):
            self.net.train()
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                loss = loss_fn(self.net(batch_x), batch_y)
                loss.backward()
                optimizer.step()
            if val_scaled is None or val_labels is None:
                continue
            val_ap = _average_precision(self._predict_logits(val_scaled).detach().cpu().numpy(), val_labels)
            if val_ap > best_ap:
                best_ap = val_ap
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    break

        if best_state is not None:
            self.net.load_state_dict(best_state)

    def _predict_logits(self, scaled: NDArray[np.floating]) -> torch.Tensor:
        """Logits for pre-scaled features on the model device."""
        if self.net is None:
            msg = "model is not fitted"
            raise RuntimeError(msg)
        self.net.eval()
        with torch.no_grad():
            tensor = torch.tensor(scaled, dtype=torch.float32, device=self.device)
            logits: torch.Tensor = self.net(tensor)
            return logits

    def predict_proba(self, frame: pd.DataFrame) -> FloatArray:
        """Sigmoid probabilities in ``[0, 1]``."""
        if self.net is None:
            msg = "model is not fitted"
            raise RuntimeError(msg)
        logits = self._predict_logits(self._scale(frame))
        return torch.sigmoid(logits).detach().cpu().numpy().astype(np.float64)

    def state_json(self) -> dict[str, Any]:
        """Persisted hyperparameters and the imbalance weight used."""
        return {"params": self.params, "pos_weight": self.pos_weight, "seed": self.seed}

    def _save(self, directory: Path) -> None:
        if self.net is None:
            msg = "cannot save an unfitted model"
            raise RuntimeError(msg)
        torch.save(self.net.state_dict(), directory / MODEL_FILE)
        payload = {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "state": self.state_json(),
            "n_features": int(self.mean.size),
        }
        (directory / SCALER_FILE).write_text(json.dumps(payload), encoding="utf-8")

    def _load(self, directory: Path) -> None:
        # ``BaselineModel.load`` bypasses __init__, so re-establish device.
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        payload = json.loads((directory / SCALER_FILE).read_text(encoding="utf-8"))
        self.mean = np.asarray(payload["mean"], dtype=np.float64)
        self.std = np.asarray(payload["std"], dtype=np.float64)
        state = payload["state"]
        self.params = dict(state["params"])
        self.seed = int(state["seed"])
        self.pos_weight = float(state["pos_weight"])
        hidden_dims = [int(w) for w in self.params.get("hidden_dims", [64, 32])]
        dropout = float(self.params.get("dropout", 0.3))
        self.net = _Net(int(payload["n_features"]), hidden_dims, dropout).to(self.device)
        self.net.load_state_dict(torch.load(directory / MODEL_FILE, map_location=self.device))
        self.net.eval()
