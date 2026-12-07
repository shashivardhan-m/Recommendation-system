"""
Data Loader Module for MovieLens 100K Dataset.

Provides integrity verification, timestamp preservation, deterministic
chronological train/validation/test splitting (70/15/15), leak-free prompt
context builders, MovieLens-vs-application user separation, and metadata
fingerprint persistence.
"""

from datetime import datetime, timezone
import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Set, Tuple
import pandas as pd
from surprise import Dataset, Reader
from surprise.model_selection import train_test_split

from .config import (
    CONFIG,
    DATASET_CITATION,
    DATASET_LICENSE,
    DATASET_SOURCE,
    MIN_HISTORY_FOR_SPLIT,
    POSITIVE_RATING_THRESHOLD,
    SPLIT_METADATA_PATH,
    SPLIT_RATIOS,
    resolve_ml100k_dir,
    resolve_ml100k_file,
)
from .content_based import load_item_details

DATASET_PATH = resolve_ml100k_file("u.data")

DATASET_INFO: Dict[str, Any] = {
    "name": "MovieLens 100K",
    "source": DATASET_SOURCE,
    "license": DATASET_LICENSE,
    "citation": DATASET_CITATION,
    "description": "100,000 ratings from 943 users on 1,682 movies",
    "n_users": 943,
    "n_items": 1682,
    "n_ratings": 100000,
    "rating_scale": (1, 5),
    "positive_relevance_threshold": POSITIVE_RATING_THRESHOLD,
    "note": (
        "Ratings collected 1997-09-20 to 1998-04-22 UTC with Unix timestamps; "
        "supports deterministic per-user chronological train/val/test splits."
    ),
}


def compute_file_sha256(filepath: str) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_dataset_fingerprints(path: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Compute file sizes and SHA-256 checksums for core ML-100K dataset files."""
    dataset_dir = resolve_ml100k_dir(path)
    fingerprints: Dict[str, Dict[str, Any]] = {}
    for fname in ("u.data", "u.item", "u.genre", "u.user", "u.info", "u.occupation"):
        fpath = os.path.join(dataset_dir, fname)
        if os.path.isfile(fpath):
            fingerprints[fname] = {
                "size_bytes": os.path.getsize(fpath),
                "sha256": compute_file_sha256(fpath),
            }
    return fingerprints


def verify_dataset_integrity(
    ratings_df: pd.DataFrame,
    item_details: Optional[Dict[int, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Validate ML-100K rating ranges, nulls, duplicate pairs, and item alignment."""
    if ratings_df is None or ratings_df.empty:
        raise ValueError("Ratings DataFrame is empty")

    required_cols = {"user_id", "item_id", "rating", "timestamp"}
    missing_cols = required_cols - set(ratings_df.columns)
    if missing_cols:
        raise ValueError(f"Missing required rating columns: {sorted(missing_cols)}")

    null_counts = {col: int(ratings_df[col].isnull().sum()) for col in required_cols}
    if any(cnt > 0 for cnt in null_counts.values()):
        raise ValueError(f"Null values detected in ratings: {null_counts}")

    min_rating = float(ratings_df["rating"].min())
    max_rating = float(ratings_df["rating"].max())
    if min_rating < 1.0 or max_rating > 5.0:
        raise ValueError(f"Ratings out of [1, 5] bounds: [{min_rating}, {max_rating}]")

    exact_dups = int(ratings_df.duplicated().sum())
    pair_dups = int(ratings_df.duplicated(subset=["user_id", "item_id"]).sum())
    if exact_dups > 0 or pair_dups > 0:
        raise ValueError(
            f"Duplicate records detected: exact={exact_dups}, user_item_pairs={pair_dups}"
        )

    rating_items = set(int(i) for i in ratings_df["item_id"].unique())
    unmatched_items: Set[int] = set()
    if item_details is not None:
        unmatched_items = rating_items - set(item_details.keys())
        if unmatched_items:
            raise ValueError(f"Ratings reference unknown items not in u.item: {len(unmatched_items)}")

    min_ts = int(ratings_df["timestamp"].min())
    max_ts = int(ratings_df["timestamp"].max())
    user_counts = ratings_df.groupby("user_id").size()

    return {
        "n_ratings": int(len(ratings_df)),
        "n_users": int(ratings_df["user_id"].nunique()),
        "n_items": int(ratings_df["item_id"].nunique()),
        "rating_min": min_rating,
        "rating_max": max_rating,
        "positive_ratings_ge_4": int((ratings_df["rating"] >= POSITIVE_RATING_THRESHOLD).sum()),
        "duplicate_exact_rows": exact_dups,
        "duplicate_user_item_pairs": pair_dups,
        "min_ratings_per_user": int(user_counts.min()),
        "median_ratings_per_user": float(user_counts.median()),
        "max_ratings_per_user": int(user_counts.max()),
        "timestamp_min": min_ts,
        "timestamp_max": max_ts,
        "timestamp_min_utc": datetime.fromtimestamp(min_ts, tz=timezone.utc).isoformat(),
        "timestamp_max_utc": datetime.fromtimestamp(max_ts, tz=timezone.utc).isoformat(),
        "unmatched_item_count": len(unmatched_items),
        "integrity_passed": True,
    }


def validate_movielens_user_id(
    user_id: Any,
    known_users: Optional[Set[int]] = None,
    user_source: str = "movielens",
) -> int:
    """Enforce separation between MovieLens benchmark user IDs and Django application users."""
    if user_source != "movielens":
        raise ValueError(
            f"Refusing user_source={user_source!r}: Django application users must not "
            "be conflated with MovieLens benchmark user IDs."
        )
    if isinstance(user_id, bool):
        raise ValueError("Boolean is not a valid MovieLens user ID")
    try:
        uid = int(user_id)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid MovieLens user ID: {user_id!r}") from exc

    if uid <= 0:
        raise ValueError(f"MovieLens user ID must be positive, got {uid}")
    if known_users is not None and uid not in known_users:
        raise ValueError(f"Unknown MovieLens benchmark user ID: {uid}")
    return uid


def build_safe_user_prompt_context(
    user_id: int,
    train_df: pd.DataFrame,
    item_details: Optional[Dict[int, Dict[str, Any]]] = None,
    val_df: Optional[pd.DataFrame] = None,
    test_df: Optional[pd.DataFrame] = None,
    max_timestamp: Optional[int] = None,
    positive_threshold: float = POSITIVE_RATING_THRESHOLD,
    max_items: int = 10,
) -> Dict[str, Any]:
    """Construct a leak-free user preference summary exclusively from training history.

    Explicitly verifies that no validation, test, or future-timestamp items
    can enter recommendation prompts.
    """
    uid = validate_movielens_user_id(user_id, user_source="movielens")
    if train_df is None:
        raise ValueError("train_df is required for prompt context construction")

    user_train = train_df[train_df["user_id"] == uid].copy()
    if max_timestamp is not None and not user_train.empty:
        future_rows = user_train[user_train["timestamp"] > int(max_timestamp)]
        if not future_rows.empty:
            raise ValueError(
                f"Future interactions detected for user {uid} after max_timestamp={max_timestamp}"
            )

    forbidden_items: Set[int] = set()
    for split_name, df in (("validation", val_df), ("test", test_df)):
        if df is not None and not df.empty:
            split_user = df[df["user_id"] == uid]
            forbidden_items |= set(int(i) for i in split_user["item_id"].tolist())
            if max_timestamp is None and not user_train.empty and not split_user.empty:
                min_future = int(split_user["timestamp"].min())
                max_hist = int(user_train["timestamp"].max())
                if max_hist > min_future:
                    raise ValueError(
                        f"Chronological violation: user {uid} train history ({max_hist}) "
                        f"exceeds {split_name} start ({min_future})"
                    )

    train_items = set(int(i) for i in user_train["item_id"].tolist())
    overlap = train_items & forbidden_items
    if overlap:
        raise ValueError(
            f"Data leakage detected: items {sorted(overlap)} appear in both train and val/test"
        )

    user_train = user_train.sort_values(["rating", "timestamp", "item_id"], ascending=[False, False, True])
    positives = user_train[user_train["rating"] >= positive_threshold].head(max_items)

    details = item_details if item_details is not None else load_item_details()
    liked_movies: List[Dict[str, Any]] = []
    genre_counts: Dict[str, int] = {}

    for row in positives.itertuples():
        iid = int(row.item_id)
        info = details.get(iid, {})
        genres = info.get("genres", [])
        for g in genres:
            genre_counts[g] = genre_counts.get(g, 0) + 1
        liked_movies.append(
            {
                "item_id": iid,
                "title": info.get("title", f"Movie {iid}"),
                "release_year": info.get("release_year"),
                "genres": genres,
                "rating": float(row.rating),
                "timestamp": int(row.timestamp),
            }
        )

    top_genres = [
        g for g, _ in sorted(genre_counts.items(), key=lambda pair: (-pair[1], pair[0]))[:5]
    ]

    return {
        "user_id": uid,
        "n_train_interactions": int(len(user_train)),
        "max_observed_timestamp": int(user_train["timestamp"].max()) if not user_train.empty else None,
        "favorite_genres": top_genres,
        "positive_history": liked_movies,
        "excluded_item_ids": sorted(train_items),
    }


def _split_summary(df: pd.DataFrame, positive_threshold: float) -> Dict[str, Any]:
    """Compute descriptive statistics for a split DataFrame."""
    if df is None or df.empty:
        return {
            "n_ratings": 0,
            "n_users": 0,
            "n_items": 0,
            "positive_ratings": 0,
            "positive_rate": 0.0,
            "timestamp_min": None,
            "timestamp_max": None,
        }
    pos_count = int((df["rating"] >= positive_threshold).sum())
    return {
        "n_ratings": int(len(df)),
        "n_users": int(df["user_id"].nunique()),
        "n_items": int(df["item_id"].nunique()),
        "positive_ratings": pos_count,
        "positive_rate": round(pos_count / len(df), 6),
        "timestamp_min": int(df["timestamp"].min()),
        "timestamp_max": int(df["timestamp"].max()),
        "timestamp_min_utc": datetime.fromtimestamp(
            int(df["timestamp"].min()), tz=timezone.utc
        ).isoformat(),
        "timestamp_max_utc": datetime.fromtimestamp(
            int(df["timestamp"].max()), tz=timezone.utc
        ).isoformat(),
    }


class ML100KLoader:
    """Loader, verifier, and chronological splitter for MovieLens 100K."""

    def __init__(self, path: Optional[str] = None, verify: bool = True):
        self.path = resolve_ml100k_file("u.data", path)
        self.dataset_dir = resolve_ml100k_dir(self.path)
        self.ratings_df: Optional[pd.DataFrame] = None
        self.item_details: Dict[int, Dict[str, Any]] = {}
        self.integrity_report: Dict[str, Any] = {}
        self.data = None
        self.full_trainset = None
        self.trainset = None
        self.valset = None
        self.testset = None
        self.train_df: Optional[pd.DataFrame] = None
        self.val_df: Optional[pd.DataFrame] = None
        self.test_df: Optional[pd.DataFrame] = None
        self.split_stats: Dict[str, Any] = {}
        self._load_data(verify=verify)

    def _load_data(self, verify: bool = True) -> None:
        """Load ratings from u.data including timestamps without interactive fallback."""
        if not os.path.isfile(self.path):
            raise FileNotFoundError(f"MovieLens 100K ratings file not found at {self.path}")

        ratings_df = pd.read_csv(
            self.path,
            sep="\t",
            names=["user_id", "item_id", "rating", "timestamp"],
            dtype={"user_id": int, "item_id": int, "rating": float, "timestamp": int},
        )
        self.ratings_df = ratings_df
        item_file = os.path.join(self.dataset_dir, "u.item")
        self.item_details = load_item_details(item_file) if os.path.isfile(item_file) else {}

        if verify:
            self.integrity_report = verify_dataset_integrity(
                ratings_df,
                self.item_details if self.item_details else None,
            )

        reader = Reader(rating_scale=(1, 5))
        self.data = Dataset.load_from_df(
            ratings_df[["user_id", "item_id", "rating"]],
            reader,
        )
        self.full_trainset = self.data.build_full_trainset()

    def split_train_val_test(
        self,
        train_ratio: float = SPLIT_RATIOS[0],
        val_ratio: float = SPLIT_RATIOS[1],
        test_ratio: float = SPLIT_RATIOS[2],
        min_history: int = MIN_HISTORY_FOR_SPLIT,
        positive_threshold: float = POSITIVE_RATING_THRESHOLD,
    ) -> Tuple[object, list, list]:
        """Perform a deterministic per-user chronological 70/15/15 train/val/test split.

        Users with fewer than ``min_history`` ratings are placed exclusively into
        ``train_df`` (zero validation/test records) so no user fails or leaks.
        """
        if self.ratings_df is None:
            raise RuntimeError("Dataset is not loaded")
        if any(r <= 0.0 for r in (train_ratio, val_ratio, test_ratio)):
            raise ValueError("Split ratios must all be positive")
        if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
            raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")
        if min_history < 3:
            raise ValueError("min_history must be at least 3 for a 3-way split")

        ordered = self.ratings_df.sort_values(
            ["user_id", "timestamp", "item_id"], kind="mergesort"
        )

        train_parts: List[pd.DataFrame] = []
        val_parts: List[pd.DataFrame] = []
        test_parts: List[pd.DataFrame] = []
        insufficient_users: List[int] = []

        for uid, group in ordered.groupby("user_id", sort=True):
            n_total = len(group)
            if n_total < min_history:
                insufficient_users.append(int(uid))
                train_parts.append(group)
                continue

            n_val = max(1, int(round(n_total * val_ratio)))
            n_test = max(1, int(round(n_total * test_ratio)))
            n_train = n_total - n_val - n_test
            if n_train < 1:
                insufficient_users.append(int(uid))
                train_parts.append(group)
                continue

            train_parts.append(group.iloc[:n_train])
            val_parts.append(group.iloc[n_train : n_train + n_val])
            test_parts.append(group.iloc[n_train + n_val :])

        cols = ["user_id", "item_id", "rating", "timestamp"]
        self.train_df = (
            pd.concat(train_parts, ignore_index=True) if train_parts else ordered.iloc[0:0][cols]
        )
        self.val_df = (
            pd.concat(val_parts, ignore_index=True) if val_parts else ordered.iloc[0:0][cols]
        )
        self.test_df = (
            pd.concat(test_parts, ignore_index=True) if test_parts else ordered.iloc[0:0][cols]
        )

        # Verify strict disjointness across splits
        train_pairs = set(zip(self.train_df["user_id"], self.train_df["item_id"]))
        val_pairs = set(zip(self.val_df["user_id"], self.val_df["item_id"]))
        test_pairs = set(zip(self.test_df["user_id"], self.test_df["item_id"]))

        overlap_tv = len(train_pairs & val_pairs)
        overlap_tt = len(train_pairs & test_pairs)
        overlap_vt = len(val_pairs & test_pairs)
        if overlap_tv or overlap_tt or overlap_vt:
            raise AssertionError(
                f"Overlapping records detected between splits: "
                f"train-val={overlap_tv}, train-test={overlap_tt}, val-test={overlap_vt}"
            )

        reader = Reader(rating_scale=(1, 5))
        self.trainset = Dataset.load_from_df(
            self.train_df[["user_id", "item_id", "rating"]], reader
        ).build_full_trainset()
        self.valset = [
            (int(u), int(i), float(r))
            for u, i, r in self.val_df[["user_id", "item_id", "rating"]].itertuples(
                index=False, name=None
            )
        ]
        self.testset = [
            (int(u), int(i), float(r))
            for u, i, r in self.test_df[["user_id", "item_id", "rating"]].itertuples(
                index=False, name=None
            )
        ]

        total_n = len(self.ratings_df)
        self.split_stats = {
            "protocol": "per_user_chronological_70_15_15",
            "target_ratios": {
                "train": train_ratio,
                "val": val_ratio,
                "test": test_ratio,
            },
            "actual_ratios": {
                "train": round(len(self.train_df) / total_n, 6) if total_n else 0.0,
                "val": round(len(self.val_df) / total_n, 6) if total_n else 0.0,
                "test": round(len(self.test_df) / total_n, 6) if total_n else 0.0,
            },
            "min_history_for_split": min_history,
            "insufficient_history_user_count": len(insufficient_users),
            "insufficient_history_users": insufficient_users,
            "positive_relevance_threshold": positive_threshold,
            "overlap_checks": {
                "train_val_overlap": overlap_tv,
                "train_test_overlap": overlap_tt,
                "val_test_overlap": overlap_vt,
            },
            "splits": {
                "train": _split_summary(self.train_df, positive_threshold),
                "val": _split_summary(self.val_df, positive_threshold),
                "test": _split_summary(self.test_df, positive_threshold),
            },
        }
        return self.trainset, self.valset, self.testset

    def split_global_temporal(
        self,
        train_ratio: float = SPLIT_RATIOS[0],
        val_ratio: float = SPLIT_RATIOS[1],
        test_ratio: float = SPLIT_RATIOS[2],
        positive_threshold: float = POSITIVE_RATING_THRESHOLD,
        strict_boundary: bool = True,
    ) -> Tuple[object, list, list]:
        """Perform a deterministic global wall-clock 70/15/15 chronological split.

        All interactions are ordered globally by ``(timestamp, user_id, item_id)``
        so no user's training interaction occurs after any validation or test
        interaction anywhere in the dataset (eliminating cross-user temporal leakage).
        """
        if self.ratings_df is None:
            raise RuntimeError("Dataset is not loaded")
        if any(r <= 0.0 for r in (train_ratio, val_ratio, test_ratio)):
            raise ValueError("Split ratios must all be positive")
        if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
            raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

        ordered = self.ratings_df.sort_values(
            ["timestamp", "user_id", "item_id"], kind="mergesort"
        ).reset_index(drop=True)

        total_n = len(ordered)
        idx1 = max(1, min(total_n - 2, int(round(total_n * train_ratio))))
        idx2 = max(idx1 + 1, min(total_n - 1, int(round(total_n * (train_ratio + val_ratio)))))

        if strict_boundary:
            while idx1 < total_n - 2 and int(ordered.iloc[idx1 - 1]["timestamp"]) == int(ordered.iloc[idx1]["timestamp"]):
                idx1 += 1
            idx2 = max(idx2, idx1 + 1)
            while idx2 < total_n - 1 and int(ordered.iloc[idx2 - 1]["timestamp"]) == int(ordered.iloc[idx2]["timestamp"]):
                idx2 += 1

        self.train_df = ordered.iloc[:idx1].copy().reset_index(drop=True)
        self.val_df = ordered.iloc[idx1:idx2].copy().reset_index(drop=True)
        self.test_df = ordered.iloc[idx2:].copy().reset_index(drop=True)

        if strict_boundary and not self.train_df.empty and not self.val_df.empty and not self.test_df.empty:
            t_train_max = int(self.train_df["timestamp"].max())
            t_val_min = int(self.val_df["timestamp"].min())
            t_val_max = int(self.val_df["timestamp"].max())
            t_test_min = int(self.test_df["timestamp"].min())
            if not (t_train_max < t_val_min and t_val_max < t_test_min):
                raise AssertionError(
                    f"Global temporal boundary violation: train_max={t_train_max}, "
                    f"val=[{t_val_min}, {t_val_max}], test_min={t_test_min}"
                )

        train_pairs = set(zip(self.train_df["user_id"], self.train_df["item_id"]))
        val_pairs = set(zip(self.val_df["user_id"], self.val_df["item_id"]))
        test_pairs = set(zip(self.test_df["user_id"], self.test_df["item_id"]))

        overlap_tv = len(train_pairs & val_pairs)
        overlap_tt = len(train_pairs & test_pairs)
        overlap_vt = len(val_pairs & test_pairs)
        if overlap_tv or overlap_tt or overlap_vt:
            raise AssertionError(
                f"Overlapping records detected in global split: "
                f"train-val={overlap_tv}, train-test={overlap_tt}, val-test={overlap_vt}"
            )

        reader = Reader(rating_scale=(1, 5))
        self.trainset = Dataset.load_from_df(
            self.train_df[["user_id", "item_id", "rating"]], reader
        ).build_full_trainset()
        self.valset = [
            (int(u), int(i), float(r))
            for u, i, r in self.val_df[["user_id", "item_id", "rating"]].itertuples(
                index=False, name=None
            )
        ]
        self.testset = [
            (int(u), int(i), float(r))
            for u, i, r in self.test_df[["user_id", "item_id", "rating"]].itertuples(
                index=False, name=None
            )
        ]

        train_users = set(int(u) for u in self.train_df["user_id"].unique())
        val_users = set(int(u) for u in self.val_df["user_id"].unique())
        test_users = set(int(u) for u in self.test_df["user_id"].unique())
        train_items = set(int(i) for i in self.train_df["item_id"].unique())
        val_items = set(int(i) for i in self.val_df["item_id"].unique())
        test_items = set(int(i) for i in self.test_df["item_id"].unique())

        self.split_stats = {
            "protocol": "global_chronological_70_15_15",
            "strict_timestamp_separation": bool(strict_boundary),
            "target_ratios": {
                "train": train_ratio,
                "val": val_ratio,
                "test": test_ratio,
            },
            "actual_ratios": {
                "train": round(len(self.train_df) / total_n, 6) if total_n else 0.0,
                "val": round(len(self.val_df) / total_n, 6) if total_n else 0.0,
                "test": round(len(self.test_df) / total_n, 6) if total_n else 0.0,
            },
            "positive_relevance_threshold": positive_threshold,
            "boundary_timestamps": {
                "train_max": int(self.train_df["timestamp"].max()),
                "val_min": int(self.val_df["timestamp"].min()),
                "val_max": int(self.val_df["timestamp"].max()),
                "test_min": int(self.test_df["timestamp"].min()),
            },
            "cold_entities": {
                "cold_users_in_val_not_in_train": len(val_users - train_users),
                "cold_users_in_test_not_in_train": len(test_users - train_users),
                "cold_users_in_test_not_in_train_or_val": len(test_users - (train_users | val_users)),
                "unseen_items_in_val_not_in_train": len(val_items - train_items),
                "unseen_items_in_test_not_in_train": len(test_items - train_items),
            },
            "overlap_checks": {
                "train_val_overlap": overlap_tv,
                "train_test_overlap": overlap_tt,
                "val_test_overlap": overlap_vt,
            },
            "splits": {
                "train": _split_summary(self.train_df, positive_threshold),
                "val": _split_summary(self.val_df, positive_threshold),
                "test": _split_summary(self.test_df, positive_threshold),
            },
        }
        return self.trainset, self.valset, self.testset

    def split_data(
        self,
        test_size: float = 0.25,
        random_state: int = 42,
        temporal: bool = False,
        min_train_per_user: int = 1,
    ) -> Tuple[object, list]:
        """Split ratings into 2-way trainset and testset (chronological or random)."""
        if not (0.0 < test_size < 1.0):
            raise ValueError("test_size must be strictly between 0 and 1")
        if self.data is None or self.ratings_df is None:
            raise RuntimeError("Dataset is not loaded")

        if not temporal:
            self.trainset, self.testset = train_test_split(
                self.data, test_size=test_size, random_state=random_state
            )
            return self.trainset, self.testset

        ordered = self.ratings_df.sort_values(
            ["user_id", "timestamp", "item_id"], kind="mergesort"
        )
        train_parts: List[pd.DataFrame] = []
        test_parts: List[pd.DataFrame] = []
        for _, group in ordered.groupby("user_id", sort=True):
            n_total = len(group)
            if n_total <= min_train_per_user:
                train_parts.append(group)
                continue
            n_test = max(1, int(round(n_total * test_size)))
            n_test = min(n_test, n_total - min_train_per_user)
            if n_test <= 0:
                train_parts.append(group)
            else:
                train_parts.append(group.iloc[:-n_test])
                test_parts.append(group.iloc[-n_test:])

        self.train_df = (
            pd.concat(train_parts, ignore_index=True) if train_parts else ordered.iloc[0:0]
        )
        self.test_df = (
            pd.concat(test_parts, ignore_index=True) if test_parts else ordered.iloc[0:0]
        )

        reader = Reader(rating_scale=(1, 5))
        self.trainset = Dataset.load_from_df(
            self.train_df[["user_id", "item_id", "rating"]], reader
        ).build_full_trainset()
        self.testset = [
            (int(uid), int(iid), float(r))
            for uid, iid, r in self.test_df[["user_id", "item_id", "rating"]].itertuples(
                index=False, name=None
            )
        ]
        return self.trainset, self.testset

    def get_user_interactions(
        self,
        user_id: int,
        trainset=None,
        min_rating: Optional[float] = None,
    ) -> List[Tuple[int, float]]:
        """Return ``[(raw_item_id, rating), ...]`` for a raw MovieLens user ID."""
        ts = trainset if trainset is not None else self.full_trainset
        if ts is None:
            return []

        try:
            raw_uid = validate_movielens_user_id(user_id, user_source="movielens")
            inner_uid = ts.to_inner_uid(raw_uid)
        except ValueError:
            return []

        interactions = []
        for inner_iid, rating in ts.ur[inner_uid]:
            if min_rating is None or rating >= min_rating:
                interactions.append((int(ts.to_raw_iid(inner_iid)), float(rating)))
        return interactions

    def get_all_user_ids(self) -> Set[int]:
        """Return the set of all raw MovieLens user IDs."""
        if self.ratings_df is None:
            return set()
        return set(int(u) for u in self.ratings_df["user_id"].unique())

    def get_all_item_ids(self) -> Set[int]:
        """Return the set of all raw MovieLens item IDs."""
        if self.ratings_df is None:
            return set()
        return set(int(i) for i in self.ratings_df["item_id"].unique())

    def save_split_metadata(
        self,
        filepath: Optional[str] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Persist split statistics, SHA-256 dataset fingerprints, and config metadata."""
        if not self.split_stats:
            self.split_train_val_test()

        target_path = os.path.abspath(filepath or SPLIT_METADATA_PATH)
        parent = os.path.dirname(target_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        sanitized_cfg = {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in CONFIG.items()
            if k != "gemini_api_key"
        }

        payload: Dict[str, Any] = {
            "dataset": {
                "name": DATASET_INFO["name"],
                "source": DATASET_INFO["source"],
                "license": DATASET_INFO["license"],
                "citation": DATASET_INFO["citation"],
                "fingerprints": compute_dataset_fingerprints(self.dataset_dir),
                "integrity_report": self.integrity_report,
            },
            "split_statistics": self.split_stats,
            "configuration": sanitized_cfg,
        }
        if extra_metadata:
            payload["evaluation_metadata"] = extra_metadata

        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=False)

        return target_path

    @property
    def n_users(self) -> int:
        return self.full_trainset.n_users if self.full_trainset is not None else 0

    @property
    def n_items(self) -> int:
        return self.full_trainset.n_items if self.full_trainset is not None else 0

    @property
    def n_ratings(self) -> int:
        return self.full_trainset.n_ratings if self.full_trainset is not None else 0


def load_ml100k(path: Optional[str] = None, verify: bool = True) -> ML100KLoader:
    """Instantiate and return an ML100KLoader."""
    return ML100KLoader(path=path, verify=verify)


def get_dataset_info() -> Dict[str, Any]:
    """Return a copy of dataset metadata."""
    return DATASET_INFO.copy()
