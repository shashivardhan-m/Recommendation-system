#!/usr/bin/env python3
"""
Automated MovieLens 100K dataset verification and optional download CLI.

Usage:
  python3 RecommendationSystems/scripts/setup_dataset.py --verify-only
  python3 RecommendationSystems/scripts/setup_dataset.py --download
"""

import argparse
import hashlib
import json
import os
import ssl
import urllib.error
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
ML100K_SHA256 = "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"
REQUIRED_FILES = ("u.data", "u.item", "u.genre", "u.info", "u.user", "u.occupation")


# Independent of ZIP packaging, each extracted file must match the official archive.
MIRROR_COMMIT = "e49256c12c465d88e5ca5c49a97719035f8bcea1"
MIRROR_URL = f"https://codeload.github.com/ChristianGWalsh/ml-100k/zip/{MIRROR_COMMIT}"
OFFICIAL_INPUTS = {
    "u.data": (1979173, "06416e597f82b7342361e41163890c81036900f418ad91315590814211dca490"),
    "u.item": (236344, "553841ebc7de3a0fd0d6b62a204ea30c1e651aacfb2814c7a6584ac52f2c5701"),
    "u.genre": (202, "9757e0d3e6b298159a80dd48eaf938114690e911e39af97a76949ef1663610bb"),
    "u.info": (36, "5b0a40b2e47a729ee6203063f6dcf8790c2e63f5a18663e6ee318a72c5f3c27b"),
    "u.user": (22628, "f120e114da2e8cf314fd28f99417c94ae9ddf1cb6db8ce0e4b5995d40e90e62c"),
    "u.occupation": (193, "cd5fbec9afe345d993a62fc7817df1a4a9079c4feb267b3118763b8fd942137d"),
    "README": (6750, "4883b8cf340ed0059971b33f56ad3adc88a40792108ebca3d24aafc4c82e8b52"),
}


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
        prefix = "ml-100k"
        try:
            urllib.request.urlretrieve(url, archive_path)
        except urllib.error.URLError as exc:
            if url != ML100K_DOWNLOAD_URL or not isinstance(exc.reason, ssl.SSLCertVerificationError):
                raise
            # Keep HTTPS verification enabled. Never fall back on checksum failure.
            print("GroupLens certificate unavailable. Checking pinned GitHub mirror.", file=sys.stderr)
            prefix = f"ml-100k-{MIRROR_COMMIT}"
            urllib.request.urlretrieve(MIRROR_URL, archive_path)
        else:
            with open(archive_path, "rb") as handle:
                if hashlib.sha256(handle.read()).hexdigest() != ML100K_SHA256:
                    raise ValueError("MovieLens archive checksum mismatch")

        verified = {}
        with zipfile.ZipFile(archive_path) as zf:
            for name, (size, expected) in OFFICIAL_INPUTS.items():
                with zf.open(prefix + "/" + name) as source:
                    content = source.read(size + 1)
                if len(content) != size or hashlib.sha256(content).hexdigest() != expected:
                    raise ValueError(f"MovieLens input checksum mismatch: {name}")
                verified[name] = content
        for name, content in verified.items():
            with open(os.path.join(target_dir, name), "wb") as dest:
                dest.write(content)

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
