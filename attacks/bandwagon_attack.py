"""
attacks/bandwagon_attack.py
---------------------------
Bandwagon Attack Strategy
--------------------------
Filler items = the most popular items in the dataset (top-K by interaction
count).  The attacker mimic genuine popular-taste users, making this attack
harder to detect via profile similarity metrics.

Reference:
  Gunes et al. (2014). "Shilling Attacks against Recommender Systems:
  A Comprehensive Survey." AI Review.
"""

import logging
from typing import List

import numpy as np
import pandas as pd

from attacks.base_attack import BaseAttack

logger = logging.getLogger(__name__)


class BandwagonAttack(BaseAttack):
    """
    Bandwagon shilling attack.

    Filler items = top-K most popular items.
    Filler ratings      = target_rating (the attacker consistently praises popular items).
    Target item ratings = target_rating.
    """

    def generate(
        self,
        n_attackers: int,
        n_items: int,
        target_items: List[int],
        ratings_df: pd.DataFrame,
        user_id_offset: int,
    ) -> pd.DataFrame:
        top_k = self.cfg.get("bandwagon_top_k", 20)

        # ── Identify the most popular filler candidates ────────────────────
        popularity = (
            ratings_df.groupby("item_id")["item_id"]
            .count()
            .rename("count")
            .sort_values(ascending=False)
        )
        # Remove target items from filler candidates
        popularity = popularity.drop(
            index=[t for t in target_items if t in popularity.index],
            errors="ignore",
        )
        top_popular = popularity.head(top_k).index.tolist()

        rows = []
        for i in range(n_attackers):
            fake_uid = user_id_offset + i

            # Randomly sample from the top-K popular items (to add variance)
            n_filler = max(1, int(n_items * self.filler_ratio))
            n_filler = min(n_filler, len(top_popular))
            filler = self.rng.choice(top_popular, size=n_filler, replace=False)

            # Bandwagon attackers give high ratings everywhere
            filler_ratings = np.full(len(filler), self.target_rating, dtype=np.float32)
            target_ratings = np.full(len(target_items), self.target_rating, dtype=np.float32)

            all_items = np.concatenate([filler, target_items])
            all_ratings = np.concatenate([filler_ratings, target_ratings])
            ts = self._make_fake_timestamp(len(all_items))

            for iid, r, t in zip(all_items, all_ratings, ts):
                rows.append({"user_id": fake_uid, "item_id": int(iid),
                             "rating": float(r), "timestamp": int(t)})

        logger.debug("BandwagonAttack: generated %d fake profiles.", n_attackers)
        return pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"])
