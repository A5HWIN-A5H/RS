"""
utils/feature_engineering.py
-----------------------------
Computes handcrafted node features for both users and items, and
attaches them to the PyG Data object as Data.x.

User features (for the classification task):
  - mean_rating        : average rating given
  - rating_variance    : variance of ratings
  - n_ratings          : activity level (# ratings)
  - rating_entropy     : entropy of rating distribution
  - pct_high_ratings   : fraction of ratings >= 4
  - rating_skewness    : skewness of rating distribution
  - pct_target_ratings : (optional) fraction of ratings == 5.0

Item features (for richer message passing):
  - mean_rating        : average rating received
  - n_ratings          : popularity (# ratings)
  - popularity_rank    : normalised rank (0=least popular, 1=most popular)

All features are StandardScaler-normalised unless cfg says otherwise.
"""

import logging

import numpy as np
import pandas as pd
import torch
from scipy.stats import skew, entropy as scipy_entropy
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data

logger = logging.getLogger(__name__)


def build_node_features(
    ratings_df: pd.DataFrame,
    n_users: int,
    n_items: int,
    graph_data: Data,
    cfg: dict,
) -> Data:
    """
    Compute node features and attach to the PyG Data object.

    Parameters
    ----------
    ratings_df : pd.DataFrame
    n_users    : int
    n_items    : int
    graph_data : torch_geometric.data.Data
    cfg        : dict — full config

    Returns
    -------
    Data
        Same Data object with .x populated (shape [n_users+n_items, F]).
    """
    should_normalise = cfg["features"].get("normalise", True)

    user_feat = _compute_user_features(ratings_df, n_users)
    item_feat = _compute_item_features(ratings_df, n_items)

    # Concatenate: rows 0..n_users-1 = users, rows n_users..end = items
    all_feat = np.vstack([user_feat, item_feat])
    all_feat = np.nan_to_num(all_feat, nan=0.0, posinf=0.0, neginf=0.0)

    if should_normalise:
        scaler = StandardScaler()
        all_feat = scaler.fit_transform(all_feat)
        all_feat = np.nan_to_num(all_feat, nan=0.0, posinf=0.0, neginf=0.0)

    graph_data.x = torch.tensor(all_feat, dtype=torch.float32)

    logger.info(
        "Node features: shape=%s | users=%d features, items=%d features",
        graph_data.x.shape, user_feat.shape[1], item_feat.shape[1],
    )
    return graph_data


# ─────────────────────────────────────────────────────────────────────────────

def _compute_user_features(df: pd.DataFrame, n_users: int) -> np.ndarray:
    """
    Build a [n_users, F_user] feature matrix.
    """
    n_rating_bins = 5  # ratings 1..5
    F = 6 + n_rating_bins  # 6 scalar features + 5-bin histogram

    feat = np.zeros((n_users, F), dtype=np.float32)

    grouped = df.groupby("user_id")["rating"]

    for uid, ratings in grouped:
        r = ratings.values.astype(np.float32)
        if len(r) == 0:
            continue

        mean_r    = r.mean()
        var_r     = r.var() if len(r) > 1 else 0.0
        n_r       = len(r)
        pct_high  = float((r >= 4.0).mean())
        if len(r) > 2 and not np.isclose(r.std(), 0.0):
            skewness = float(skew(r))
        else:
            skewness = 0.0
        if not np.isfinite(skewness):
            skewness = 0.0
        pct_five  = float((r == 5.0).mean())

        # 5-bin rating histogram (counts for ratings 1,2,3,4,5)
        hist, _ = np.histogram(r, bins=n_rating_bins, range=(0.5, 5.5))
        hist_norm = hist.astype(np.float32) / max(hist.sum(), 1)

        # Rating entropy from histogram
        ent = float(scipy_entropy(hist_norm + 1e-9))

        feat[uid] = [mean_r, var_r, n_r, pct_high, skewness, pct_five] + hist_norm.tolist()

    return feat


def _compute_item_features(df: pd.DataFrame, n_items: int) -> np.ndarray:
    """
    Build a [n_items, F_item] feature matrix.
    Feature count must match F_user for a uniform x tensor.
    We pad with zeros to match user feature width.
    """
    n_rating_bins = 5
    F_user = 6 + n_rating_bins
    feat = np.zeros((n_items, F_user), dtype=np.float32)

    grouped = df.groupby("item_id")["rating"]
    n_ratings_per_item = grouped.count()
    max_count = n_ratings_per_item.max() if len(n_ratings_per_item) > 0 else 1

    for iid, ratings in grouped:
        r = ratings.values.astype(np.float32)
        mean_r = r.mean()
        n_r    = len(r)
        # popularity_rank: normalise count to [0, 1]
        pop_rank = n_r / max_count

        # Use first 3 slots; rest remain 0 (items don't have same features)
        feat[iid, 0] = mean_r
        feat[iid, 2] = n_r
        feat[iid, 3] = pop_rank  # re-use pct_high slot as popularity rank

    return feat
