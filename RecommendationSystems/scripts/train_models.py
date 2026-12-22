#!/usr/bin/env python3
"""
Reproducible model training CLI for SVD Collaborative Filtering and Popularity Baseline.

Trains exclusively on the 70% chronological training split, verifies dataset integrity,
persists binary artifacts, and emits a SHA-256 versioned model_manifest.json.
"""

import argparse
import json
import os
import pickle
import random
import sys
from typing import Any, Dict, Optional, Sequence

import numpy as np

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from recommendation.artifact_versioning import (
    ARTIFACT_SCHEMA_VERSION,
    default_svd_hyperparameters,
    write_model_manifest,
)
from recommendation.collaborative import save_svd_model, train_svd_model
from recommendation.config import CONFIG, MODEL_SAVE_PATH
from recommendation.data_loader import load_ml100k
from recommendation.logging_utils import configure_structured_logger
from recommendation.popularity import fit_popularity_baseline


def train_and_persist_models(
    *,
    dataset_path: Optional[str] = None,
    output_dir: str = MODEL_SAVE_PATH,
    seed: int = CONFIG["svd_random_state"],
    n_factors: int = CONFIG["svd_n_factors"],
    n_epochs: int = CONFIG["svd_n_epochs"],
    lr_all: float = CONFIG["svd_lr_all"],
    reg_all: float = CONFIG["svd_reg_all"],
    version_tag: str = ARTIFACT_SCHEMA_VERSION,
) -> Dict[str, Any]:
    """Deterministically train SVD and Popularity models on train split and version artifacts."""
    random.seed(seed)
    np.random.seed(seed)

    logger = configure_structured_logger("recsys.train_models")
    logger.info(
        "Training reproducible models | seed=%d | factors=%d | epochs=%d | reg=%.4f",
        seed,
        n_factors,
        n_epochs,
        reg_all,
    )

    loader = load_ml100k(path=dataset_path, verify=True)
    trainset, _, _ = loader.split_train_val_test()
    os.makedirs(output_dir, exist_ok=True)
    loader.save_split_metadata(filepath=os.path.join(output_dir, "ml100k_split_metadata.json"))

    svd, trainset = train_svd_model(
        trainset=trainset,
        n_factors=n_factors,
        n_epochs=n_epochs,
        lr_all=lr_all,
        reg_all=reg_all,
        random_state=seed,
    )
    svd_path = os.path.join(output_dir, "svd_model.pkl")
    save_svd_model(svd, trainset, svd_path)

    pop_model = fit_popularity_baseline(trainset=trainset)
    pop_path = os.path.join(output_dir, "popularity_model.pkl")
    with open(pop_path, "wb") as handle:
        pickle.dump(pop_model, handle, protocol=pickle.HIGHEST_PROTOCOL)

    hyperparameters = {
        **default_svd_hyperparameters(),
        "svd_n_factors": n_factors,
        "svd_n_epochs": n_epochs,
        "svd_lr_all": lr_all,
        "svd_reg_all": reg_all,
        "svd_random_state": seed,
    }
    manifest_path = write_model_manifest(
        artifacts={"svd": svd_path, "popularity": pop_path},
        hyperparameters=hyperparameters,
        split_stats=loader.split_stats,
        version_tag=version_tag,
        output_dir=output_dir,
        dataset_path=dataset_path,
    )

    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    logger.info("Saved versioned model manifest to %s", manifest_path)
    return {
        "svd_path": svd_path,
        "popularity_path": pop_path,
        "manifest_path": manifest_path,
        "manifest": manifest,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train reproducible MovieLens 100K models")
    parser.add_argument("--dataset-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=MODEL_SAVE_PATH)
    parser.add_argument("--seed", type=int, default=CONFIG["svd_random_state"])
    parser.add_argument("--n-factors", type=int, default=CONFIG["svd_n_factors"])
    parser.add_argument("--n-epochs", type=int, default=CONFIG["svd_n_epochs"])
    parser.add_argument("--lr-all", type=float, default=CONFIG["svd_lr_all"])
    parser.add_argument("--reg-all", type=float, default=CONFIG["svd_reg_all"])
    parser.add_argument("--version", type=str, default=ARTIFACT_SCHEMA_VERSION)
    parser.add_argument("--json", action="store_true", help="Print model manifest as JSON")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    result = train_and_persist_models(
        dataset_path=args.dataset_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        n_factors=args.n_factors,
        n_epochs=args.n_epochs,
        lr_all=args.lr_all,
        reg_all=args.reg_all,
        version_tag=args.version,
    )
    if args.json:
        print(json.dumps(result["manifest"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
