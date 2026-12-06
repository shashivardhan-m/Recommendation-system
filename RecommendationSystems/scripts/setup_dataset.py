#!/usr/bin/env python3
"""
Automated MovieLens 100K dataset verification and optional download CLI.

Usage:
  python3 RecommendationSystems/scripts/setup_dataset.py --verify-only
  python3 RecommendationSystems/scripts/setup_dataset.py --download
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from typing import Any, Dict, Optional, Sequence

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from recommendation.config import DATASET_SOURCE, resolve_ml100k_dir
from recommendation.data_loader import compute_dataset_fingerprints, load_ml100k
from recommendation.logging_utils import configure_structured_logger

ML100K_DOWNLOAD_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
REQUIRED_FILES = ("u.data", "u.item", "u.genre", "u.info", "u.user")


def is_dataset_present(dataset_dir: str) -> bool:
    """Return True if all required MovieLens 100K files exist in dataset_dir."""
    return all(os.path.isfile(os.path.join(dataset_dir, fname)) for fname in REQUIRED_FILES)


def download_and_extract_ml100k(target_dir: str, url: str = ML100K_DOWNLOAD_URL) -> str:
    """Download official MovieLens 100K zip and safely extract into target_dir."""
    if not url.startswith("https://"):
        raise ValueError(f"Refusing non-HTTPS download URL: {url}")

    os.makedirs(target_dir, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        archive_path = os.path.join(tmpdir, "ml-100k.zip")
        urllib.request.urlretrieve(url, archive_path)
        extract_root = os.path.join(tmpdir, "extracted")
        os.makedirs(extract_root, exist_ok=True)
        real_root = os.path.realpath(extract_root)

        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                member_dest = os.path.realpath(os.path.join(real_root, member.filename))
                if not (member_dest == real_root or member_dest.startswith(real_root + os.sep)):
                    raise ValueError(f"Blocked unsafe zip path: {member.filename}")
            zf.extractall(real_root)

        source_dir = os.path.join(real_root, "ml-100k")
        if not os.path.isdir(source_dir):
            source_dir = real_root

        for fname in os.listdir(source_dir):
            src = os.path.join(source_dir, fname)
            dst = os.path.join(target_dir, fname)
            if os.path.isfile(src):
                shutil.copy2(src, dst)

    return target_dir


def verify_and_setup_dataset(
    dataset_dir: Optional[str] = None,
    download: bool = False,
    persist_metadata: bool = True,
) -> Dict[str, Any]:
    """Ensure MovieLens 100K exists, verify integrity, and compute fingerprints."""
    logger = configure_structured_logger("recsys.setup_dataset")
    resolved_dir = resolve_ml100k_dir(dataset_dir)

    if not is_dataset_present(resolved_dir):
        if not download:
            raise FileNotFoundError(
                f"MovieLens 100K files missing in {resolved_dir}. "
                f"Re-run with --download or place the GroupLens archive from {DATASET_SOURCE}."
            )
        logger.info("Downloading MovieLens 100K dataset to %s", resolved_dir)
        download_and_extract_ml100k(resolved_dir)

    loader = load_ml100k(path=resolved_dir, verify=True)
    loader.split_train_val_test()
    if persist_metadata:
        loader.save_split_metadata()

    fingerprints = compute_dataset_fingerprints(resolved_dir)
    logger.info(
        "Verified MovieLens 100K (%d ratings, %d users, %d items) in %s",
        loader.integrity_report["n_ratings"],
        loader.integrity_report["n_users"],
        loader.integrity_report["n_items"],
        resolved_dir,
    )
    return {
        "dataset_dir": resolved_dir,
        "integrity_report": loader.integrity_report,
        "split_stats": loader.split_stats,
        "fingerprints": fingerprints,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Setup and verify MovieLens 100K dataset")
    parser.add_argument("--dataset-dir", type=str, default=None, help="Target ML-100K directory")
    parser.add_argument("--download", action="store_true", help="Download ML-100K if missing")
    parser.add_argument("--verify-only", action="store_true", help="Verify dataset without writing split metadata")
    parser.add_argument("--json", action="store_true", help="Print verification summary as JSON")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    summary = verify_and_setup_dataset(
        dataset_dir=args.dataset_dir,
        download=args.download and not args.verify_only,
        persist_metadata=not args.verify_only,
    )
    if args.json:
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
