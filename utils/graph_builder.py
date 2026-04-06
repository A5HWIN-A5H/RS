"""
utils/graph_builder.py
-----------------------
Constructs a bipartite user-item graph in PyTorch Geometric (PyG) format.

Node numbering convention:
  - Users  : indices [0,          n_users)
  - Items  : indices [n_users,    n_users + n_items)

Graph is made undirected by adding both (user→item) and (item→user) edges,
which is required for correct message passing in GCN/SAGE/GAT.
"""

import logging
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

logger = logging.getLogger(__name__)


def build_bipartite_graph(
    ratings_df: pd.DataFrame,
    n_users: int,
    n_items: int,
    cfg: dict,
) -> Data:
    """
    Build a PyG Data object representing the bipartite user-item graph.

    Parameters
    ----------
    ratings_df : pd.DataFrame
        Rating data with columns [user_id, item_id, rating, timestamp].
        user_id ∈ [0, n_users), item_id ∈ [0, n_items).
    n_users : int
        Total number of users (real + fake).
    n_items : int
        Total number of items.
    cfg : dict
        Full configuration dictionary.

    Returns
    -------
    torch_geometric.data.Data
        Graph data object with:
          - edge_index : LongTensor [2, 2*E]  (undirected)
          - edge_attr  : FloatTensor [2*E, 1]  (normalised ratings, optional)
          - num_nodes  : int
    """
    use_edge_weights = cfg["graph"].get("use_edge_weights", True)

    user_ids = torch.tensor(ratings_df["user_id"].values, dtype=torch.long)
    # Shift item IDs so they don't overlap with user IDs
    item_ids = torch.tensor(
        ratings_df["item_id"].values + n_users, dtype=torch.long
    )
    ratings = torch.tensor(ratings_df["rating"].values, dtype=torch.float32)

    # Normalise ratings to [0, 1] for use as edge weights
    r_min, r_max = ratings.min().item(), ratings.max().item()
    if r_max > r_min:
        norm_ratings = (ratings - r_min) / (r_max - r_min)
    else:
        norm_ratings = torch.ones_like(ratings)

    # Undirected: user→item AND item→user
    edge_index = torch.stack(
        [
            torch.cat([user_ids, item_ids]),  # source
            torch.cat([item_ids, user_ids]),  # target
        ],
        dim=0,
    )

    edge_attr = None
    if use_edge_weights:
        edge_attr = torch.cat([norm_ratings, norm_ratings]).unsqueeze(1)

    num_nodes = n_users + n_items

    data = Data(
        edge_index=edge_index,
        edge_attr=edge_attr,
        num_nodes=num_nodes,
    )

    logger.info(
        "Graph built: %d nodes (%d users + %d items) | %d undirected edges",
        num_nodes, n_users, n_items, edge_index.shape[1] // 2,
    )
    return data
