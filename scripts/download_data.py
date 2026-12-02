"""Download the example recordings for Chapter 1 from Zenodo.

Only the Python standard library is used, so that the data can be downloaded
without installing the analysis packages.

Usage (from the repository root):

    python scripts/download_data.py
"""

import argparse
import hashlib
import logging
import shutil
import urllib.request
import zipfile
from pathlib import Path

logger = logging.getLogger(__name__)

ROOT = Path(__file__).absolute().parent.parent

# Raw data archive on Zenodo (https://doi.org/10.5281/zenodo.23211340)
ZENODO_RECORD = "23211340"
ARCHIVE = "cardiac-mps-chapter1-data.zip"
ARCHIVE_MD5 = "3d18607e87c6c4d6337b093ada17010f"
DATASETS = ("fl_data.npy", "motion_data.npy", "tpe.npy")


def is_valid_npy(path: Path) -> bool:
    with open(path, "rb") as f:
        return f.read(6) == b"\x93NUMPY"


def download_data(datadir: Path) -> None:
    """Download the raw data archive from Zenodo and extract it to ``datadir``."""
    missing = [
        name
        for name in DATASETS
        if not ((datadir / name).is_file() and is_valid_npy(datadir / name))
    ]
    if not missing:
        return
    datadir.mkdir(exist_ok=True, parents=True)
    archive = datadir / ARCHIVE
    link = f"https://zenodo.org/records/{ZENODO_RECORD}/files/{ARCHIVE}?download=1"
    logger.info(f"Downloading {link}")
    urllib.request.urlretrieve(link, archive)
    md5 = hashlib.md5(archive.read_bytes()).hexdigest()
    if md5 != ARCHIVE_MD5:
        archive.unlink()
        raise RuntimeError(f"Checksum mismatch for {ARCHIVE}: {md5} != {ARCHIVE_MD5}")
    with zipfile.ZipFile(archive) as zf:
        # Only extract the expected files, without any directory components
        for name in missing:
            with zf.open(name) as src, open(datadir / name, "wb") as dst:
                shutil.copyfileobj(src, dst)
    archive.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    download_data(args.data_dir)
    logger.info(f"Data available in {args.data_dir}")


if __name__ == "__main__":
    main()
