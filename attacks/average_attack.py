"""
attacks/average_attack.py
-------------------------
Average Attack Strategy
-----------------------
Filler items are selected uniformly at random.  Their ratings are set
to the *per-item average* in the real dataset ± small Gaussian noise,
making this attack harder to detect statistically than the random attack.

Reference:
  Burke et al. (2005). "Detecting Profile Injection Attacks in
  Collaborative Filtering." ICDM 2005 Workshop.
"""

import logging
from typing import List

import numpy as np
import pandas as pd

from attacks.base_attack import BaseAttack

logger = logging.getLogger(__name__)


class AverageAttack(BaseAttack):
    """
    Average shilling attack.

    Filler-item ratings ≈ item_mean ± ε  (ε ~ N(0, 0.5)).
    Target-item ratings = target_rating.
    """

    def generate(
        self,
        n_attackers: int,
        n_items: int,
        target_items: List[int],
        ratings_df: pd.DataFrame,
        user_id_offset: int,
    ) -> pd.DataFrame:
        # Pre-compute per-item statistics
        item_stats = (
            ratings_df.groupby("item_id")["rating"]
            .agg(["mean", "std"])
            .rename(columns={"mean": "item_mean", "std": "item_std"})
        )
        item_stats["item_std"] = item_stats["item_std"].fillna(0.5).clip(lower=0.3)

        global_mean = ratings_df["rating"].mean()

        rows = []
        for i in range(n_attackers):
            fake_uid = user_id_offset + i

            # ── Filler items ───────────────────────────────────────────────
            filler = self._select_filler_items(n_items, exclude=target_items)
            filler_ratings = []
            for iid in filler:
                if iid in item_stats.index:
                    mu = item_stats.loc[iid, "item_mean"]
                    sigma = item_stats.loc[iid, "item_std"] * 0.5
                else:
                    mu, sigma = global_mean, 0.5
                r = float(np.clip(self.rng.normal(mu, sigma), 1.0, 5.0))
                filler_ratings.append(round(r))
            filler_ratings = np.array(filler_ratings, dtype=np.float32)

            # ── Target items ───────────────────────────────────────────────
            target_ratings = np.full(len(target_items), self.target_rating, dtype=np.float32)

            all_items = np.concatenate([filler, target_items])
            all_ratings = np.concatenate([filler_ratings, target_ratings])
            ts = self._make_fake_timestamp(len(all_items))

            for iid, r, t in zip(all_items, all_ratings, ts):
                rows.append({"user_id": fake_uid, "item_id": int(iid),
                             "rating": float(r), "timestamp": int(t)})

        logger.debug("AverageAttack: generated %d fake profiles.", n_attackers)
        return pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"])
