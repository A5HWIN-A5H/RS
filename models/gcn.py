"""
models/gcn.py
-------------
Graph Convolutional Network (GCN) detector.

Architecture:
  [x] → GCNConv → BN → ReLU → Dropout          (×num_layers)
      → Linear(hidden → 1)
      → Sigmoid  (applied at inference; omitted during training for BCEWithLogitsLoss)

Optional residual connections project input features into hidden_dim on the
first layer, then add the skip connection after each subsequent GCN layer.

Reference:
  Kipf & Welling (2017). "Semi-Supervised Classification with Graph
  Convolutional Networks." ICLR 2017.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class GCNDetector(nn.Module):
    """
    Multi-layer GCN for binary node classification (shilling detection).

    Parameters
    ----------
    in_channels    : int  — number of input node features
    hidden_channels: int  — size of hidden embeddings
    num_layers     : int  — number of GCN layers
    dropout        : float
    residual       : bool — add skip connections between layers
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_layers: int = 3,
        dropout: float = 0.4,
        residual: bool = True,
    ):
        super().__init__()
        self.dropout  = dropout
        self.residual = residual
        self.num_layers = num_layers

        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()

        for i in range(num_layers):
            in_ch = in_channels if i == 0 else hidden_channels
            self.convs.append(GCNConv(in_ch, hidden_channels))
            self.bns.append(nn.BatchNorm1d(hidden_channels))

        # Residual projection: in_channels → hidden_channels (only needed once)
        if residual and in_channels != hidden_channels:
            self.res_proj = nn.Linear(in_channels, hidden_channels, bias=False)
        else:
            self.res_proj = None

        self.classifier = nn.Linear(hidden_channels, 1)

    def forward(self, x, edge_index, edge_attr=None) -> torch.Tensor:
        """
        Parameters
        ----------
        x          : FloatTensor [N, in_channels]
        edge_index : LongTensor  [2, E]
        edge_attr  : FloatTensor [E, 1] — optional edge weights

        Returns
        -------
        FloatTensor [N] — raw logits (use BCEWithLogitsLoss during training)
        """
        # Optional: use edge weights as GCNConv edge_weight (1-D)
        edge_weight = edge_attr.squeeze(-1) if edge_attr is not None else None

        h = x
        prev = None

        for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            h_new = conv(h, edge_index, edge_weight=edge_weight)
            h_new = bn(h_new)
            h_new = F.relu(h_new)
            h_new = F.dropout(h_new, p=self.dropout, training=self.training)

            if self.residual:
                if i == 0 and self.res_proj is not None:
                    h_new = h_new + self.res_proj(h)
                elif i > 0 and prev is not None:
                    h_new = h_new + prev

            prev = h_new
            h = h_new

        return self.classifier(h).squeeze(-1)

    def get_embeddings(self, x, edge_index, edge_attr=None) -> torch.Tensor:
        """Return the final hidden representation before classification."""
        edge_weight = edge_attr.squeeze(-1) if edge_attr is not None else None
        h = x
        prev = None
        for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            h_new = conv(h, edge_index, edge_weight=edge_weight)
            h_new = bn(h_new)
            h_new = F.relu(h_new)
            if self.residual:
                if i == 0 and self.res_proj is not None:
                    h_new = h_new + self.res_proj(h)
                elif i > 0 and prev is not None:
                    h_new = h_new + prev
            prev = h_new
            h = h_new
        return h
