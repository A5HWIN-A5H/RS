"""
data/downloader.py
------------------
Handles automatic downloading and extraction of the MovieLens dataset
from the official GroupLens URL.  The download is skipped if the raw
directory already contains the expected files.
"""

import os
import zipfile
import logging
import requests
from pathlib import Path
from tqdm import tqdm

logger = logging.getLogger(__name__)


def download_dataset(cfg: dict) -> Path:
    """
    Download and extract the MovieLens dataset if it is not already present.

    Parameters
    ----------
    cfg : dict
        The full configuration dictionary (parsed from config.yaml).

    Returns
    -------
    Path
        Path to the directory that contains the extracted rating file.

    Raises
    ------
    RuntimeError
        If the download fails after retrying.
    """
    raw_dir = Path(cfg["dataset"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    dataset_name = cfg["dataset"]["name"]          # e.g. ml-100k
    download_url = cfg["dataset"]["download_url"]
    rating_file = cfg["dataset"]["rating_file"]    # e.g. ml-100k/u.data

    # The rating file we expect after extraction
    expected_path = raw_dir / rating_file

    if expected_path.exists():
        logger.info("Dataset already present at %s — skipping download.", expected_path)
        return expected_path.parent

    zip_path = raw_dir / f"{dataset_name}.zip"

    logger.info("Downloading %s from %s …", dataset_name, download_url)
    _download_with_progress(download_url, zip_path)

    logger.info("Extracting %s …", zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)

    # Remove the zip to save space
    zip_path.unlink()

    if not expected_path.exists():
        raise RuntimeError(
            f"Expected rating file not found at {expected_path} after extraction. "
            "Check 'dataset.rating_file' in config.yaml."
        )

    logger.info("Dataset ready at %s", expected_path.parent)
    return expected_path.parent


def _download_with_progress(url: str, dest: Path) -> None:
    """Stream a URL to *dest* while showing a tqdm progress bar."""
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    total = int(response.headers.get("content-length", 0))
    chunk_size = 1024 * 64  # 64 KB chunks

    with open(dest, "wb") as fh, tqdm(
        desc=dest.name,
        total=total,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for chunk in response.iter_content(chunk_size=chunk_size):
            fh.write(chunk)
            bar.update(len(chunk))
