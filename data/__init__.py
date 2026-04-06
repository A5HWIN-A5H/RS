"""
data/__init__.py
Exposes the public API of the data package.
"""

from data.downloader import download_dataset
from data.preprocessor import load_and_preprocess

__all__ = ["download_dataset", "load_and_preprocess"]
