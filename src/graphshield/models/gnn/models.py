"""Phase 6 GNN architectures: heterogeneous GraphSAGE and R-GCN.

Both models consume the same :class:`~graphshield.models.gnn.dataset.GnnBundle`
per-node-type feature dicts and the heterogeneous store structure built in
Phase 3, and both emit one logit per transaction node (scored at the seed
transactions only).

* ``HeteroSAGEClassifier`` — a heterogeneous GraphSAGE composed of
  ``HeteroConv`` + per-relation ``SAGEConv`` (the documented PyG 2.x
  composition; this install ships no ready-made ``HeteroSAGEConv``).
* ``RGCNClassifier`` — an R-GCN on the homogenised view of the same graph:
  node types are projected to a shared width and concatenated, every store
  (forward *and* ``rev_``) becomes one relation, and message passing runs
  through ``RGCNConv``. Direction-specific relations let it distinguish,
  e.g., "account initiated transaction" from the reverse edge.

Keeping both architectures behind one ``forward(data, x)`` signature and one
save/load protocol lets the experiment runner train, early-stop, freeze
thresholds and evaluate them identically.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, RGCNConv, SAGEConv

Store = tuple[str, str, str]


class GnnModel(nn.Module):
    """Shared base: per-type input projections, graph layers, transaction head.

    Subclasses implement ``_message_passing`` for one layer; the head and the
    save/load protocol are shared so the runner treats both alike.
    """

    def __init__(
        self,
        in_dims: dict[str, int],
        stores: list[Store],
        hidden_dim: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        """Store shared hyperparameters and build per-type input projections.

        Args:
            in_dims: feature width per node type (from the bundle builder).
            stores: every edge store used for message passing, sorted.
            hidden_dim: shared hidden width.
            num_layers: number of message-passing layers.
            dropout: dropout probability between layers.
        """
        super().__init__()
        if num_layers < 1:
            msg = "num_layers must be >= 1"
            raise ValueError(msg)
        self.in_dims = dict(in_dims)
        self.stores = sorted(stores)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.projections = nn.ModuleDict(
            {ntype: nn.Linear(dim, hidden_dim) for ntype, dim in in_dims.items()}
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def _message_passing(
        self, h: dict[str, torch.Tensor], data: HeteroData, layer_index: int
    ) -> dict[str, torch.Tensor]:
        """Run one round of typed message passing; subclass hook."""
        raise NotImplementedError

    def forward(self, data: HeteroData, x: dict[str, torch.Tensor]) -> torch.Tensor:
        """Logits for **every** transaction node (scored at seeds by callers)."""
        missing = set(self.in_dims) ^ set(x)
        if missing:
            msg = f"feature types do not match model projections: {sorted(missing)}"
            raise ValueError(msg)
        h = {ntype: self.projections[ntype](x[ntype]) for ntype in x}
        for layer_index in range(self.num_layers):
            h = self._message_passing(h, data, layer_index)
            if layer_index < self.num_layers - 1:
                h = {
                    ntype: F.dropout(F.relu(value), p=self.dropout, training=self.training)
                    for ntype, value in h.items()
                }
        logits: torch.Tensor = self.head(h["transaction"])
        return logits.squeeze(-1)

    def state_json(self) -> dict[str, Any]:
        """JSON-serialisable description of the architecture."""
        return {
            "class": type(self).__name__,
            "in_dims": self.in_dims,
            "stores": [list(store) for store in self.stores],
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
        }

    def save(self, directory: str | Path) -> Path:
        """Persist weights + architecture description; returns the directory."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), out / "model.pt")
        (out / "model_config.json").write_text(json.dumps(self.state_json(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, directory: str | Path) -> GnnModel:
        """Reconstruct a saved model (architecture is read from its config)."""
        root = Path(directory)
        config: dict[str, Any] = json.loads((root / "model_config.json").read_text(encoding="utf-8"))
        model = build_model(
            str(config["class"]),
            in_dims={str(k): int(v) for k, v in config["in_dims"].items()},
            stores=[(str(s), str(r), str(t)) for s, r, t in config["stores"]],
            hidden_dim=int(config["hidden_dim"]),
            num_layers=int(config["num_layers"]),
            dropout=float(config["dropout"]),
        )
        model.load_state_dict(torch.load(root / "model.pt", map_location="cpu", weights_only=True))
        model.eval()
        return model


class HeteroSAGEClassifier(GnnModel):
    """Heterogeneous GraphSAGE: ``HeteroConv`` over per-relation ``SAGEConv``."""

    def __init__(
        self,
        in_dims: dict[str, int],
        stores: list[Store],
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        """Build the SAGE stack (see :class:`GnnModel` for shared arguments)."""
        super().__init__(in_dims, stores, hidden_dim, num_layers, dropout)
        self.convs = nn.ModuleList(
            [
                HeteroConv(
                    {store: SAGEConv(hidden_dim, hidden_dim, aggr="sum") for store in self.stores},
                    aggr="sum",
                )
                for _ in range(self.num_layers)
            ]
        )

    def _message_passing(
        self, h: dict[str, torch.Tensor], data: HeteroData, layer_index: int
    ) -> dict[str, torch.Tensor]:
        """One HeteroConv round over all stores (forward and rev_)."""
        edge_index_dict = {store: data[store]["edge_index"] for store in self.stores}
        out: dict[str, torch.Tensor] = self.convs[layer_index](h, edge_index_dict)
        return out


class RGCNClassifier(GnnModel):
    """R-GCN on the homogenised graph; every store is one relation."""

    def __init__(
        self,
        in_dims: dict[str, int],
        stores: list[Store],
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        """Build the R-GCN stack (see :class:`GnnModel` for shared arguments)."""
        super().__init__(in_dims, stores, hidden_dim, num_layers, dropout)
        self.convs = nn.ModuleList(
            [RGCNConv(hidden_dim, hidden_dim, num_relations=len(self.stores)) for _ in range(self.num_layers)]
        )

    def _message_passing(
        self, h: dict[str, torch.Tensor], data: HeteroData, layer_index: int
    ) -> dict[str, torch.Tensor]:
        """Homogenise, run one RGCNConv round, split back per type."""
        type_order = sorted(h)
        offsets: dict[str, int] = {}
        cursor = 0
        for ntype in type_order:
            offsets[ntype] = cursor
            cursor += h[ntype].shape[0]
        x_homo = torch.cat([h[ntype] for ntype in type_order], dim=0)

        edge_parts: list[torch.Tensor] = []
        type_parts: list[torch.Tensor] = []
        for rel_id, store in enumerate(self.stores):
            src, _rel, tgt = store
            edge_index: torch.Tensor = data[store]["edge_index"]
            shifted = torch.stack([edge_index[0] + offsets[src], edge_index[1] + offsets[tgt]], dim=0)
            edge_parts.append(shifted)
            type_parts.append(torch.full((edge_index.shape[1],), rel_id, dtype=torch.long))
        edge_index = torch.cat(edge_parts, dim=1)
        edge_type = torch.cat(type_parts, dim=0)

        out: torch.Tensor = self.convs[layer_index](x_homo, edge_index, edge_type)
        return {ntype: out[offsets[ntype] : offsets[ntype] + h[ntype].shape[0]] for ntype in type_order}


def build_model(
    class_name: str,
    in_dims: dict[str, int],
    stores: list[Store],
    hidden_dim: int,
    num_layers: int,
    dropout: float,
) -> GnnModel:
    """Instantiate one of the Phase 6 architectures by name (load path)."""
    registry: dict[str, type[GnnModel]] = {
        "HeteroSAGEClassifier": HeteroSAGEClassifier,
        "RGCNClassifier": RGCNClassifier,
    }
    if class_name not in registry:
        msg = f"unknown GNN model class: {class_name}"
        raise ValueError(msg)
    return registry[class_name](
        in_dims=in_dims, stores=stores, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout
    )
