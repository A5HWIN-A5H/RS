"""
models/gat.py
-------------
Graph Attention Network (GAT) detector.

GAT uses learnable attention coefficients to weight neighbour messages,
making it more expressive than GCN for heterogeneous graphs.

Architecture:
  [x] → GATConv(heads=H, concat=True)  → BN → ELU → Dropout  (×L-1 layers)
      → GATConv(heads=H, concat=False)  → BN → ELU → Dropout  (last layer)
      → Linear(hidden → 1)

Reference:
  Veličković et al. (2018). "Graph Attention Networks." ICLR 2018.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class GATDetector(nn.Module):
    """
    Multi-layer GAT for binary node classification.

    Parameters
    ----------
    in_channels     : int
    hidden_channels : int  — per-head hidden size
    num_layers      : int
    dropout         : float
    heads           : int  — number of attention heads
    concat          : bool — if True, concatenate multi-head outputs (except last layer)
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_layers: int = 3,
        dropout: float = 0.4,
        heads: int = 4,
        concat: bool = True,
    ):
        super().__init__()
        self.dropout = dropout
        self.heads   = heads
        self.concat  = concat

        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()

        for i in range(num_layers):
            is_last = (i == num_layers - 1)

            if i == 0:
                in_ch = in_channels
            elif concat:
                in_ch = hidden_channels * heads
            else:
                in_ch = hidden_channels

            # Final layer always averages heads (concat=False) to keep dim fixed
            out_heads  = 1     if is_last else heads
            out_concat = False if is_last else concat

            self.convs.append(
                GATConv(
                    in_channels=in_ch,
                    out_channels=hidden_channels,
                    heads=out_heads,
                    concat=out_concat,
                    dropout=dropout,
                )
            )
            self.bns.append(nn.BatchNorm1d(hidden_channels))

        self.classifier = nn.Linear(hidden_channels, 1)

    def forward(self, x, edge_index, edge_attr=None) -> torch.Tensor:
        h = x
        for conv, bn in zip(self.convs, self.bns):
            h = conv(h, edge_index)
            h = bn(h)
            h = F.elu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
        return self.classifier(h).squeeze(-1)

    def get_embeddings(self, x, edge_index, edge_attr=None) -> torch.Tensor:
        h = x
        for conv, bn in zip(self.convs, self.bns):
            h = conv(h, edge_index)
            h = bn(h)
            h = F.elu(h)
        return h
