"""
data/preprocessor.py
--------------------
Loads and preprocesses the raw MovieLens rating data.

Output contract:
  - ratings_df  : pd.DataFrame with columns [user_id, item_id, rating, timestamp]
                  user_id and item_id are zero-based contiguous integers.
  - n_users     : int — number of unique users
  - n_items     : int — number of unique items
  - user_encoder: dict  original_id → new_id
  - item_encoder: dict  original_id → new_id
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def load_and_preprocess(cfg: dict, data_dir: Path) -> tuple:
    """
    Load raw MovieLens data and return a clean, re-indexed DataFrame.

    Parameters
    ----------
    cfg : dict
        Full configuration dictionary.
    data_dir : Path
        Path to the directory containing the raw rating file (u.data or
        ratings.dat depending on the dataset variant).

    Returns
    -------
    tuple
        (ratings_df, n_users, n_items, user_encoder, item_encoder)
    """
    dataset_name = cfg["dataset"]["name"]
    feedback_type = cfg["dataset"]["feedback_type"]
    threshold = cfg["dataset"].get("implicit_threshold", 3.5)
    min_ratings = cfg["dataset"].get("min_user_ratings", 5)

    # ── Load raw file ─────────────────────────────────────────────────────────
    rating_path = data_dir / "u.data"   # ml-100k format
    if not rating_path.exists():
        # ml-1m uses a different file layout
        rating_path = data_dir / "ratings.dat"

    if not rating_path.exists():
        raise FileNotFoundError(
            f"Cannot find rating file in {data_dir}. "
            "Expected 'u.data' (ml-100k) or 'ratings.dat' (ml-1m)."
        )

    sep = "\t" if rating_path.suffix == ".data" else "::"
    logger.info("Loading ratings from %s …", rating_path)

    df = pd.read_csv(
        rating_path,
        sep=sep,
        header=None,
        names=["user_id", "item_id", "rating", "timestamp"],
        engine="python",
    )

    logger.info("Raw data: %d ratings, %d users, %d items",
                len(df), df["user_id"].nunique(), df["item_id"].nunique())

    # ── Filter cold-start users ───────────────────────────────────────────────
    user_counts = df["user_id"].value_counts()
    active_users = user_counts[user_counts >= min_ratings].index
    df = df[df["user_id"].isin(active_users)].copy()
    logger.info("After cold-start filter (min %d ratings): %d users remaining",
                min_ratings, df["user_id"].nunique())

    # ── Convert to implicit feedback if requested ─────────────────────────────
    if feedback_type == "implicit":
        df["rating"] = (df["rating"] >= threshold).astype(np.float32)
        logger.info("Converted to implicit feedback (threshold=%.1f)", threshold)
    else:
        df["rating"] = df["rating"].astype(np.float32)

    # ── Re-index user and item IDs to zero-based contiguous integers ──────────
    unique_users = sorted(df["user_id"].unique())
    unique_items = sorted(df["item_id"].unique())

    user_encoder = {uid: idx for idx, uid in enumerate(unique_users)}
    item_encoder = {iid: idx for idx, iid in enumerate(unique_items)}

    df["user_id"] = df["user_id"].map(user_encoder)
    df["item_id"] = df["item_id"].map(item_encoder)

    n_users = len(unique_users)
    n_items = len(unique_items)

    logger.info(
        "Preprocessed: %d ratings | %d users | %d items",
        len(df), n_users, n_items
    )

    # ── Sort by timestamp for reproducibility ─────────────────────────────────
    df = df.sort_values("timestamp").reset_index(drop=True)

    return df, n_users, n_items, user_encoder, item_encoder
