"""
attacks/__init__.py
Exposes the public API of the attacks package.
"""

from attacks.injector import inject_fake_users
from attacks.random_attack import RandomAttack
from attacks.average_attack import AverageAttack
from attacks.bandwagon_attack import BandwagonAttack

__all__ = [
    "inject_fake_users",
    "RandomAttack",
    "AverageAttack",
    "BandwagonAttack",
]
