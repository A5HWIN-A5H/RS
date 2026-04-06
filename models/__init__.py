"""
models/__init__.py
Exposes the public API of the models package.
"""

from models.model_factory import get_model

__all__ = ["get_model"]
