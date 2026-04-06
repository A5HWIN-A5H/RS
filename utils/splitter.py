"""
utils/splitter.py
-----------------
Stratified train / validation / test split for user nodes.

Only user nodes (0..n_users-1) are labelled; item nodes are excluded
from the supervised classification masks.

Returns boolean tensors of shape [n_users + n_items] — True indicates
that a given node participates in that split.
"""

import logging
from typing import Tuple

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit

logger = logging.getLogger(__name__)


def stratified_split(
    labels: np.ndarray,
    n_users: int,
    n_items: int,
    cfg: dict,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Produce stratified train / val / test masks over *all* graph nodes.

    Parameters
    ----------
    labels : np.ndarray  shape [n_users]
        Binary labels for user nodes (0=real, 1=fake).
    n_users : int
    n_items : int
    cfg : dict — full config

    Returns
    -------
    train_mask, val_mask, test_mask : BoolTensor [n_users + n_items]
        Only user-node positions can be True; item positions are always False.
    """
    train_ratio = cfg["training"]["train_ratio"]
    val_ratio   = cfg["training"]["val_ratio"]
    seed        = cfg["training"]["random_seed"]

    test_ratio = 1.0 - train_ratio - val_ratio
    assert test_ratio > 0, "train_ratio + val_ratio must be < 1.0"

    user_indices = np.arange(n_users)

    # ── First split: train vs (val + test) ────────────────────────────────────
    sss1 = StratifiedShuffleSplit(
        n_splits=1,
        test_size=(val_ratio + test_ratio),
        random_state=seed,
    )
    train_idx, temp_idx = next(sss1.split(user_indices, labels))

    # ── Second split: val vs test ──────────────────────────────────────────────
    val_fraction_of_temp = val_ratio / (val_ratio + test_ratio)
    sss2 = StratifiedShuffleSplit(
        n_splits=1,
        test_size=(1.0 - val_fraction_of_temp),
        random_state=seed,
    )
    val_idx_local, test_idx_local = next(
        sss2.split(temp_idx, labels[temp_idx])
    )
    val_idx  = temp_idx[val_idx_local]
    test_idx = temp_idx[test_idx_local]

    # ── Build full-graph masks ─────────────────────────────────────────────────
    n_total = n_users + n_items
    train_mask = torch.zeros(n_total, dtype=torch.bool)
    val_mask   = torch.zeros(n_total, dtype=torch.bool)
    test_mask  = torch.zeros(n_total, dtype=torch.bool)

    train_mask[train_idx] = True
    val_mask[val_idx]     = True
    test_mask[test_idx]   = True

    # Log class balance in each split
    _log_split("train", labels[train_idx])
    _log_split("val",   labels[val_idx])
    _log_split("test",  labels[test_idx])

    return train_mask, val_mask, test_mask


def _log_split(name: str, split_labels: np.ndarray) -> None:
    n_fake = split_labels.sum()
    n_real = len(split_labels) - n_fake
    logger.info(
        "Split %-5s | %d users | real=%d (%.1f%%) | fake=%d (%.1f%%)",
        name, len(split_labels),
        n_real, 100 * n_real / max(len(split_labels), 1),
        n_fake, 100 * n_fake / max(len(split_labels), 1),
    )
