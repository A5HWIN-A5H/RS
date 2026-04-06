"""
attacks/base_attack.py
----------------------
Abstract base class for all shilling attack strategies.

Every attack subclass must implement the `generate()` method, which
produces a DataFrame of fake ratings with the same schema as the
real ratings DataFrame:

    [user_id, item_id, rating, timestamp]

The user_id values in the returned DataFrame should be *offset*
by a caller-supplied value so that fake IDs do not clash with real ones.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np
import pandas as pd


class BaseAttack(ABC):
    """
    Abstract base class for shilling attack strategies.

    Parameters
    ----------
    cfg : dict
        The 'attack' section of config.yaml.
    rng : np.random.Generator
        Shared random number generator for reproducibility.
    """

    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        # Attack hyper-params with sensible defaults
        self.n_target_items: int = cfg.get("n_target_items", 5)
        self.filler_ratio: float = cfg.get("filler_ratio", 0.05)
        self.target_rating: float = cfg.get("target_rating", 5.0)

    @abstractmethod
    def generate(
        self,
        n_attackers: int,
        n_items: int,
        target_items: List[int],
        ratings_df: pd.DataFrame,
        user_id_offset: int,
    ) -> pd.DataFrame:
        """
        Generate fake rating profiles.

        Parameters
        ----------
        n_attackers : int
            Number of fake users to create.
        n_items : int
            Total number of items in the catalogue.
        target_items : list[int]
            Item IDs that the attacker wants to promote.
        ratings_df : pd.DataFrame
            Real ratings (used to compute item statistics).
        user_id_offset : int
            Fake user IDs will start at this value (avoids ID collision).

        Returns
        -------
        pd.DataFrame
            Fake ratings with columns [user_id, item_id, rating, timestamp].
        """

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _select_filler_items(
        self,
        n_items: int,
        exclude: List[int],
        weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Select filler items for an attacker profile (excluding target items).

        Parameters
        ----------
        n_items : int
            Total catalogue size.
        exclude : list[int]
            Items to exclude (usually the target items).
        weights : np.ndarray or None
            Optional sampling weights of length *n_items*.

        Returns
        -------
        np.ndarray
            Array of selected filler item IDs.
        """
        n_filler = max(1, int(n_items * self.filler_ratio))
        all_items = np.arange(n_items)
        candidates = np.setdiff1d(all_items, exclude)

        # Adjust weights to exclude disallowed items
        if weights is not None:
            w = weights[candidates]
            w = w / w.sum()
        else:
            w = None

        n_filler = min(n_filler, len(candidates))
        filler = self.rng.choice(candidates, size=n_filler, replace=False, p=w)
        return filler

    @staticmethod
    def _make_fake_timestamp(n: int) -> np.ndarray:
        """Return a dummy timestamp array (current epoch, all same value)."""
        import time
        return np.full(n, int(time.time()), dtype=np.int64)
