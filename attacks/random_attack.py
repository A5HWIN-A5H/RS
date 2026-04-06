"""
attacks/random_attack.py
------------------------
Random Attack Strategy
----------------------
Filler items are selected uniformly at random from the catalogue.
Their ratings are drawn from a Gaussian centred on the dataset mean.
Target items receive the maximum rating (push attack).

Reference:
  Lam & Riedl (2004). "Shilling Recommender Systems for Fun and Profit."
  WWW 2004, pp. 393-402.
"""

import logging
from typing import List

import numpy as np
import pandas as pd

from attacks.base_attack import BaseAttack

logger = logging.getLogger(__name__)


class RandomAttack(BaseAttack):
    """
    Random shilling attack.

    Filler-item ratings ~ N(μ_global, σ_global) clipped to [1, 5].
    Target-item ratings = target_rating (default 5.0).
    """

    def generate(
        self,
        n_attackers: int,
        n_items: int,
        target_items: List[int],
        ratings_df: pd.DataFrame,
        user_id_offset: int,
    ) -> pd.DataFrame:
        global_mean = ratings_df["rating"].mean()
        global_std = max(ratings_df["rating"].std(), 0.5)

        rows = []
        for i in range(n_attackers):
            fake_uid = user_id_offset + i

            # ── Filler items: uniform random selection ─────────────────────
            filler = self._select_filler_items(n_items, exclude=target_items)
            filler_ratings = np.clip(
                self.rng.normal(global_mean, global_std, size=len(filler)),
                1.0, 5.0,
            ).round().astype(np.float32)

            # ── Target items: max rating ───────────────────────────────────
            target_ratings = np.full(len(target_items), self.target_rating, dtype=np.float32)

            all_items = np.concatenate([filler, target_items])
            all_ratings = np.concatenate([filler_ratings, target_ratings])
            ts = self._make_fake_timestamp(len(all_items))

            for iid, r, t in zip(all_items, all_ratings, ts):
                rows.append({"user_id": fake_uid, "item_id": int(iid),
                             "rating": float(r), "timestamp": int(t)})

        logger.debug("RandomAttack: generated %d fake profiles.", n_attackers)
        return pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"])
