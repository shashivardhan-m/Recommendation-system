"""
Popularity-Based Recommendation Baseline.

Computes damped Bayesian average rating and interaction-count popularity
from training data only, excluding previously rated items per user.
"""

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union
import pandas as pd

from .collaborative import _get_rated_raw_items
from .data_loader import load_ml100k


def fit_popularity_baseline(
    trainset=None,
    ratings_df: Optional[pd.DataFrame] = None,
    damping: float = 10.0,
) -> Dict[str, Any]:
    """Fit popularity scores from a Surprise Trainset or DataFrame."""
    if damping < 0:
        raise ValueError("damping must be non-negative")

    rating_sums: Dict[int, float] = defaultdict(float)
    rating_counts: Dict[int, int] = defaultdict(int)
    total_rating = 0.0
    total_count = 0

    if trainset is not None:
        for _, inner_iid, rating in trainset.all_ratings():
            raw_iid = int(trainset.to_raw_iid(inner_iid))
            r_val = float(rating)
            rating_sums[raw_iid] += r_val
            rating_counts[raw_iid] += 1
            total_rating += r_val
            total_count += 1
    else:
        if ratings_df is None:
            ratings_df = load_ml100k().ratings_df
        if ratings_df is not None:
            for iid, rating in zip(ratings_df["item_id"], ratings_df["rating"]):
                raw_iid = int(iid)
                r_val = float(rating)
                rating_sums[raw_iid] += r_val
                rating_counts[raw_iid] += 1
                total_rating += r_val
                total_count += 1

    global_mean = (total_rating / total_count) if total_count > 0 else 3.0

    bayesian_scores: Dict[int, float] = {}
    mean_ratings: Dict[int, float] = {}
    for iid, count in rating_counts.items():
        mean_r = rating_sums[iid] / count
        mean_ratings[iid] = mean_r
        bayesian_scores[iid] = (count * mean_r + damping * global_mean) / (count + damping)

    ranked_bayesian = sorted(
        bayesian_scores.items(), key=lambda pair: (-pair[1], -rating_counts[pair[0]], pair[0])
    )
    ranked_counts = sorted(
        ((iid, float(cnt)) for iid, cnt in rating_counts.items()),
        key=lambda pair: (-pair[1], -bayesian_scores[pair[0]], pair[0]),
    )

    return {
        "bayesian_scores": bayesian_scores,
        "item_counts": dict(rating_counts),
        "item_means": mean_ratings,
        "ranked_bayesian": ranked_bayesian,
        "ranked_counts": ranked_counts,
        "global_mean": global_mean,
        "known_items": set(rating_counts.keys()),
    }


def get_popularity_recommendations(
    model: Dict[str, Any],
    user_id: Optional[Union[int, str]] = None,
    trainset=None,
    n: int = 10,
    exclude_rated: bool = True,
    candidate_items: Optional[Iterable[int]] = None,
    strategy: str = "bayesian",
) -> List[Tuple[int, float]]:
    """Return top-N popular unseen items for a user (supports unknown users)."""
    if n <= 0 or not model:
        return []

    if strategy == "bayesian":
        ranked_pool = model.get("ranked_bayesian", [])
    elif strategy == "count":
        ranked_pool = model.get("ranked_counts", [])
    else:
        raise ValueError("strategy must be 'bayesian' or 'count'")

    rated = (
        _get_rated_raw_items(trainset, user_id)
        if (exclude_rated and user_id is not None and trainset is not None)
        else set()
    )

    allowed: Optional[Set[int]] = None
    if candidate_items is not None:
        allowed = set()
        for raw_iid in candidate_items:
            try:
                allowed.add(int(raw_iid))
            except (TypeError, ValueError):
                continue

    results: List[Tuple[int, float]] = []
    seen: Set[int] = set()
    for iid, score in ranked_pool:
        if iid in rated or iid in seen:
            continue
        if allowed is not None and iid not in allowed:
            continue
        seen.add(iid)
        results.append((int(iid), float(score)))
        if len(results) >= n:
            break

    return results
