"""
models/sage.py
--------------
GraphSAGE detector.

GraphSAGE uses neighbourhood aggregation (mean/max/lstm) and is better
suited to large or inductive graphs than vanilla GCN because it samples
a fixed-size neighbourhood rather than using the full adjacency.

Reference:
  Hamilton et al. (2017). "Inductive Representation Learning on Large Graphs."
  NeurIPS 2017.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class SAGEDetector(nn.Module):
    """
    Multi-layer GraphSAGE for binary node classification.

    Parameters
    ----------
    in_channels     : int
    hidden_channels : int
    num_layers      : int
    dropout         : float
    aggr            : str — aggregation method: 'mean' | 'max' | 'lstm'
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_layers: int = 3,
        dropout: float = 0.4,
        aggr: str = "mean",
    ):
        super().__init__()
        self.dropout = dropout

        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()

        for i in range(num_layers):
            in_ch = in_channels if i == 0 else hidden_channels
            self.convs.append(SAGEConv(in_ch, hidden_channels, aggr=aggr))
            self.bns.append(nn.BatchNorm1d(hidden_channels))

        self.classifier = nn.Linear(hidden_channels, 1)

    def forward(self, x, edge_index, edge_attr=None) -> torch.Tensor:
        h = x
        for conv, bn in zip(self.convs, self.bns):
            h = conv(h, edge_index)
            h = bn(h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
        return self.classifier(h).squeeze(-1)

    def get_embeddings(self, x, edge_index, edge_attr=None) -> torch.Tensor:
        h = x
        for conv, bn in zip(self.convs, self.bns):
            h = conv(h, edge_index)
            h = bn(h)
            h = F.relu(h)
        return h
