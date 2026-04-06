"""
utils/feature_engineering.py
-----------------------------
Computes handcrafted node features for both users and items, and
attaches them to the PyG Data object as Data.x.

Unlike a fixed feature layout, this module honours the feature names
listed in config.yaml so experiments can enable/disable feature columns
without code changes.
"""

import logging
from typing import Dict, List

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
    user_feature_names = cfg["features"].get("user", [])
    item_feature_names = cfg["features"].get("item", [])

    user_feat = _compute_user_features(ratings_df, n_users, user_feature_names)
    item_feat = _compute_item_features(ratings_df, n_items, item_feature_names)

    # Keep a uniform node feature width by padding each block to the same size.
    max_width = max(user_feat.shape[1], item_feat.shape[1], 1)
    user_feat = _pad_feature_block(user_feat, max_width)
    item_feat = _pad_feature_block(item_feat, max_width)

    # Concatenate: rows 0..n_users-1 = users, rows n_users..end = items
    all_feat = np.vstack([user_feat, item_feat])
    all_feat = np.nan_to_num(all_feat, nan=0.0, posinf=0.0, neginf=0.0)

    if should_normalise:
        scaler = StandardScaler()
        all_feat = scaler.fit_transform(all_feat)
        all_feat = np.nan_to_num(all_feat, nan=0.0, posinf=0.0, neginf=0.0)

    graph_data.x = torch.tensor(all_feat, dtype=torch.float32)

    logger.info(
        "Node features: shape=%s | users=%d features %s | items=%d features %s",
        graph_data.x.shape, user_feat.shape[1], user_feature_names,
        item_feat.shape[1], item_feature_names,
    )
    return graph_data


# ─────────────────────────────────────────────────────────────────────────────

def _compute_user_features(
    df: pd.DataFrame,
    n_users: int,
    feature_names: List[str],
) -> np.ndarray:
    """Build a [n_users, F_user] feature matrix based on config feature names."""
    if not feature_names:
        return np.zeros((n_users, 1), dtype=np.float32)

    feature_values = _build_user_feature_columns(df)
    _validate_feature_names(feature_names, feature_values, entity="user")
    feat = np.zeros((n_users, len(feature_names)), dtype=np.float32)

    for col_idx, name in enumerate(feature_names):
        feat[:, col_idx] = feature_values[name]

    return feat


def _compute_item_features(
    df: pd.DataFrame,
    n_items: int,
    feature_names: List[str],
) -> np.ndarray:
    """Build a [n_items, F_item] feature matrix based on config feature names."""
    if not feature_names:
        return np.zeros((n_items, 1), dtype=np.float32)

    feature_values = _build_item_feature_columns(df, n_items)
    _validate_feature_names(feature_names, feature_values, entity="item")
    feat = np.zeros((n_items, len(feature_names)), dtype=np.float32)

    for col_idx, name in enumerate(feature_names):
        feat[:, col_idx] = feature_values[name]

    return feat


def _build_user_feature_columns(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Compute all supported user feature columns once, then select by name."""
    n_users = int(df["user_id"].max()) + 1 if not df.empty else 0
    feature_values = {
        "mean_rating": np.zeros(n_users, dtype=np.float32),
        "rating_variance": np.zeros(n_users, dtype=np.float32),
        "n_ratings": np.zeros(n_users, dtype=np.float32),
        "rating_entropy": np.zeros(n_users, dtype=np.float32),
        "pct_high_ratings": np.zeros(n_users, dtype=np.float32),
        "rating_skewness": np.zeros(n_users, dtype=np.float32),
        "pct_target_ratings": np.zeros(n_users, dtype=np.float32),
    }

    grouped = df.groupby("user_id")["rating"]

    for uid, ratings in grouped:
        r = ratings.values.astype(np.float32)
        if len(r) == 0:
            continue

        hist, _ = np.histogram(r, bins=5, range=(0.5, 5.5))
        hist_norm = hist.astype(np.float32) / max(hist.sum(), 1)

        skewness = 0.0
        if len(r) > 2 and not np.isclose(r.std(), 0.0):
            skewness = float(skew(r))
            if not np.isfinite(skewness):
                skewness = 0.0

        feature_values["mean_rating"][uid] = float(r.mean())
        feature_values["rating_variance"][uid] = float(r.var()) if len(r) > 1 else 0.0
        feature_values["n_ratings"][uid] = float(len(r))
        feature_values["rating_entropy"][uid] = float(scipy_entropy(hist_norm + 1e-9))
        feature_values["pct_high_ratings"][uid] = float((r >= 4.0).mean())
        feature_values["rating_skewness"][uid] = skewness
        feature_values["pct_target_ratings"][uid] = float((r == 5.0).mean())

    return feature_values


def _build_item_feature_columns(df: pd.DataFrame, n_items: int) -> Dict[str, np.ndarray]:
    """Compute all supported item feature columns once, then select by name."""
    feature_values = {
        "mean_rating": np.zeros(n_items, dtype=np.float32),
        "n_ratings": np.zeros(n_items, dtype=np.float32),
        "popularity_rank": np.zeros(n_items, dtype=np.float32),
    }

    grouped = df.groupby("item_id")["rating"]
    counts = grouped.count()
    max_count = float(counts.max()) if len(counts) > 0 else 1.0

    for iid, ratings in grouped:
        r = ratings.values.astype(np.float32)
        feature_values["mean_rating"][iid] = float(r.mean())
        feature_values["n_ratings"][iid] = float(len(r))
        feature_values["popularity_rank"][iid] = float(len(r) / max_count)

    return feature_values


def _pad_feature_block(feat: np.ndarray, width: int) -> np.ndarray:
    """Pad a feature matrix with zeros so all node types share the same width."""
    if feat.shape[1] == width:
        return feat

    padded = np.zeros((feat.shape[0], width), dtype=np.float32)
    padded[:, :feat.shape[1]] = feat
    return padded


def _validate_feature_names(
    requested: List[str],
    available: Dict[str, np.ndarray],
    entity: str,
) -> None:
    """Fail fast when config requests unsupported feature names."""
    unknown = [name for name in requested if name not in available]
    if unknown:
        raise ValueError(
            f"Unsupported {entity} feature(s): {unknown}. "
            f"Available: {sorted(available.keys())}"
        )
