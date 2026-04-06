"""
attacks/injector.py
-------------------
High-level entry point for attack injection.

Selects the correct attack class, generates fake profiles, appends them
to the real ratings DataFrame, and returns both the merged DataFrame and
a numpy label array (0 = real, 1 = fake).
"""

import logging
from typing import List, Tuple

import numpy as np
import pandas as pd

from attacks.random_attack import RandomAttack
from attacks.average_attack import AverageAttack
from attacks.bandwagon_attack import BandwagonAttack

logger = logging.getLogger(__name__)

# Registry: config name → class
_ATTACK_REGISTRY = {
    "random": RandomAttack,
    "average": AverageAttack,
    "bandwagon": BandwagonAttack,
}


def inject_fake_users(
    ratings_df: pd.DataFrame,
    n_real_users: int,
    n_items: int,
    cfg: dict,
    rng: np.random.Generator,
) -> Tuple[pd.DataFrame, np.ndarray, int]:
    """
    Inject fake rating profiles into a real ratings DataFrame.

    Parameters
    ----------
    ratings_df : pd.DataFrame
        Real ratings with columns [user_id, item_id, rating, timestamp].
        user_id values must be in [0, n_real_users).
    n_real_users : int
        Number of genuine users (used to compute n_attackers and offset IDs).
    n_items : int
        Total number of items in the catalogue.
    cfg : dict
        Full configuration dictionary.
    rng : np.random.Generator
        Random number generator for reproducibility.

    Returns
    -------
    merged_df : pd.DataFrame
        Real + fake ratings, sorted by user_id.
    labels : np.ndarray  shape [n_real_users + n_attackers]
        Binary labels: 0 for real users, 1 for fake users.
    n_total_users : int
        n_real_users + n_attackers
    """
    attack_cfg = cfg["attack"]
    attack_type = attack_cfg["type"].lower()

    if attack_type not in _ATTACK_REGISTRY:
        raise ValueError(
            f"Unknown attack type '{attack_type}'. "
            f"Choose from: {list(_ATTACK_REGISTRY.keys())}"
        )

    fake_ratio = attack_cfg["fake_ratio"]
    n_attackers = max(1, int(n_real_users * fake_ratio))

    # ── Select target items ───────────────────────────────────────────────────
    target_items = _select_target_items(
        ratings_df, n_items, attack_cfg["n_target_items"], rng
    )
    logger.info(
        "Attack: type=%s | n_attackers=%d (%.0f%%) | targets=%s",
        attack_type, n_attackers, fake_ratio * 100, target_items,
    )

    # ── Generate fake profiles ────────────────────────────────────────────────
    AttackClass = _ATTACK_REGISTRY[attack_type]
    attacker = AttackClass(cfg=attack_cfg, rng=rng)
    fake_df = attacker.generate(
        n_attackers=n_attackers,
        n_items=n_items,
        target_items=target_items,
        ratings_df=ratings_df,
        user_id_offset=n_real_users,  # fake IDs start right after real IDs
    )

    # ── Merge & build labels ──────────────────────────────────────────────────
    merged_df = pd.concat([ratings_df, fake_df], ignore_index=True)

    n_total_users = n_real_users + n_attackers
    labels = np.zeros(n_total_users, dtype=np.int64)
    labels[n_real_users:] = 1  # fake users are at the end

    logger.info(
        "Injection complete: %d real + %d fake = %d total users | "
        "%d total ratings",
        n_real_users, n_attackers, n_total_users, len(merged_df),
    )

    return merged_df, labels, n_total_users


def _select_target_items(
    ratings_df: pd.DataFrame,
    n_items: int,
    n_targets: int,
    rng: np.random.Generator,
) -> List[int]:
    """
    Select *n_targets* items to be promoted by the attack.
    Preference: low-popularity items (the attacker wants to boost obscure ones).
    """
    item_counts = ratings_df.groupby("item_id")["item_id"].count()
    # Pick from the bottom 30% most obscure items
    n_obscure = max(n_targets, int(len(item_counts) * 0.3))
    obscure_items = item_counts.nsmallest(n_obscure).index.tolist()
    n_targets = min(n_targets, len(obscure_items))
    return rng.choice(obscure_items, size=n_targets, replace=False).tolist()
