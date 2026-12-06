"""
Evaluation Module for Recommendation System.

Implements order-aware, duplicate-safe accuracy, rating-prediction,
beyond-accuracy, and operational metrics:
- Precision@K, Recall@K, NDCG@K, Hit Rate@K, MAP@K, MRR@K
- RMSE, MAE (for explicit rating-prediction models only)
- Aggregate Catalog Coverage, Intra-List Diversity, Novelty, Popularity Bias
"""

import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
import numpy as np

from .diversity import intra_list_diversity


def _dedupe_ordered(items: Iterable[int]) -> List[int]:
    """Deduplicate items while preserving original ranking order."""
    seen: Set[int] = set()
    ordered: List[int] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def precision_at_k(relevant: Set[int], recommended: Sequence[int], k: int) -> float:
    """Compute Precision@K = |Rec[:k] ∩ Rel| / k."""
    if k <= 0 or not relevant or not recommended:
        return 0.0
    top_k = list(recommended)[:k] if isinstance(recommended, set) else _dedupe_ordered(recommended)[:k]
    hits = sum(1 for item_id in top_k if item_id in relevant)
    return float(hits / float(k))


def recall_at_k(relevant: Set[int], recommended: Sequence[int], k: int) -> float:
    """Compute Recall@K = |Rec[:k] ∩ Rel| / |Rel|."""
    if k <= 0 or not relevant or not recommended:
        return 0.0
    top_k = list(recommended)[:k] if isinstance(recommended, set) else _dedupe_ordered(recommended)[:k]
    hits = sum(1 for item_id in top_k if item_id in relevant)
    return float(hits / float(len(relevant)))


def hit_rate_at_k(relevant: Set[int], ranked_list: Sequence[int], k: int) -> float:
    """Compute Hit Rate@K (1.0 if at least one relevant item appears in top-k, else 0.0)."""
    if k <= 0 or not relevant or not ranked_list:
        return 0.0
    top_k = _dedupe_ordered(ranked_list)[:k]
    return 1.0 if any(item_id in relevant for item_id in top_k) else 0.0


def ndcg_at_k(relevant: Set[int], ranked_list: Sequence[int], k: int) -> float:
    """Compute NDCG@K with duplicate-safe binary relevance."""
    if k <= 0 or not relevant or not ranked_list:
        return 0.0

    deduped_top_k = _dedupe_ordered(ranked_list)[:k]
    dcg = 0.0
    for i, item_id in enumerate(deduped_top_k):
        if item_id in relevant:
            dcg += 1.0 / math.log2(i + 2)

    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    if idcg == 0.0:
        return 0.0
    return float(dcg / idcg)


def average_precision_at_k(relevant: Set[int], ranked_list: Sequence[int], k: int) -> float:
    """Compute AP@K = (1 / min(|Rel|, k)) * sum_{i=1..min(k, |Rec|)} P@i * rel(i)."""
    if k <= 0 or not relevant or not ranked_list:
        return 0.0
    deduped_top_k = _dedupe_ordered(ranked_list)[:k]
    hits = 0
    precision_sum = 0.0
    for idx, item_id in enumerate(deduped_top_k, start=1):
        if item_id in relevant:
            hits += 1
            precision_sum += hits / float(idx)
    denom = float(min(len(relevant), k))
    return float(precision_sum / denom) if denom > 0.0 else 0.0


def map_at_k(
    user_interactions: Dict[int, Set[int]],
    recommendations: Dict[int, List[int]],
    k: int = 10,
) -> float:
    """Compute Mean Average Precision@K across users with non-empty relevant sets."""
    scores = [
        average_precision_at_k(rel, recommendations[uid], k)
        for uid, rel in user_interactions.items()
        if rel and uid in recommendations
    ]
    return float(np.mean(scores)) if scores else 0.0


def reciprocal_rank_at_k(relevant: Set[int], ranked_list: Sequence[int], k: int) -> float:
    """Compute RR@K = 1 / rank_of_first_relevant_item (or 0.0 if none in top-k)."""
    if k <= 0 or not relevant or not ranked_list:
        return 0.0
    deduped_top_k = _dedupe_ordered(ranked_list)[:k]
    for idx, item_id in enumerate(deduped_top_k, start=1):
        if item_id in relevant:
            return float(1.0 / float(idx))
    return 0.0


def mrr_at_k(
    user_interactions: Dict[int, Set[int]],
    recommendations: Dict[int, List[int]],
    k: int = 10,
) -> float:
    """Compute Mean Reciprocal Rank@K across users with non-empty relevant sets."""
    scores = [
        reciprocal_rank_at_k(rel, recommendations[uid], k)
        for uid, rel in user_interactions.items()
        if rel and uid in recommendations
    ]
    return float(np.mean(scores)) if scores else 0.0


def rmse_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Compute Root Mean Squared Error over explicit rating predictions."""
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and equal length")
    err = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean(err ** 2)))


def mae_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Compute Mean Absolute Error over explicit rating predictions."""
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and equal length")
    err = np.abs(np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64))
    return float(np.mean(err))


def novelty_at_k(
    ranked_list: Sequence[int],
    item_counts: Dict[int, int],
    total_train_interactions: int,
    catalog_size: int,
    k: int = 10,
) -> float:
    """Compute mean self-information novelty (bits): -log2(p(i)) with Laplace smoothing."""
    if k <= 0 or not ranked_list or total_train_interactions <= 0 or catalog_size <= 0:
        return 0.0
    top_k = _dedupe_ordered(ranked_list)[:k]
    if not top_k:
        return 0.0
    denom = float(total_train_interactions + catalog_size)
    vals = []
    for iid in top_k:
        prob = (float(item_counts.get(int(iid), 0)) + 1.0) / denom
        vals.append(-math.log2(prob))
    return float(np.mean(vals))


def popularity_bias_at_k(
    ranked_list: Sequence[int],
    item_counts: Dict[int, int],
    k: int = 10,
) -> float:
    """Compute Average Recommendation Popularity (mean training interaction count in top-k)."""
    if k <= 0 or not ranked_list:
        return 0.0
    top_k = _dedupe_ordered(ranked_list)[:k]
    if not top_k:
        return 0.0
    return float(np.mean([float(item_counts.get(int(iid), 0)) for iid in top_k]))


def catalog_coverage(recommended_items: Iterable[int], all_items: Set[int]) -> float:
    """Compute aggregate catalog coverage percentage (0-100)."""
    if not all_items:
        return 0.0
    recommended_set = set(recommended_items)
    if not recommended_set:
        return 0.0
    return float(len(recommended_set & all_items) / len(all_items) * 100.0)


def compute_user_metrics(
    relevant: Set[int],
    ranked_list: Sequence[int],
    k: int = 10,
    sim_matrix: Optional[np.ndarray] = None,
    item_ids: Optional[Sequence[int]] = None,
    item_counts: Optional[Dict[int, int]] = None,
    total_train_interactions: int = 0,
    catalog_size: int = 0,
) -> Dict[str, float]:
    """Compute all ranking and beyond-accuracy metrics for a single user at cutoff k."""
    top_k = _dedupe_ordered(ranked_list)[:k]
    metrics: Dict[str, float] = {
        f"precision@{k}": precision_at_k(relevant, top_k, k),
        f"recall@{k}": recall_at_k(relevant, top_k, k),
        f"ndcg@{k}": ndcg_at_k(relevant, top_k, k),
        f"hit_rate@{k}": hit_rate_at_k(relevant, top_k, k),
        f"map@{k}": average_precision_at_k(relevant, top_k, k),
        f"mrr@{k}": reciprocal_rank_at_k(relevant, top_k, k),
    }
    if sim_matrix is not None and item_ids is not None:
        metrics[f"ild@{k}"] = intra_list_diversity(top_k, sim_matrix, item_ids)
    if item_counts is not None and total_train_interactions > 0 and catalog_size > 0:
        metrics[f"novelty@{k}"] = novelty_at_k(
            top_k, item_counts, total_train_interactions, catalog_size, k=k
        )
        metrics[f"popularity_bias@{k}"] = popularity_bias_at_k(top_k, item_counts, k=k)
    return metrics


def evaluate_recommendations(
    user_interactions: Dict[int, Set[int]],
    recommendations: Dict[int, List[int]],
    k: int = 10,
    all_items: Optional[Set[int]] = None,
    sim_matrix: Optional[np.ndarray] = None,
    item_ids: Optional[Sequence[int]] = None,
    item_counts: Optional[Dict[int, int]] = None,
    total_train_interactions: int = 0,
) -> Dict[str, float]:
    """Evaluate recommendation quality across users, reporting zero-relevant counts safely."""
    metrics: Dict[str, float] = {
        "precision_at_k": 0.0,
        "recall_at_k": 0.0,
        "ndcg_at_k": 0.0,
        "hit_rate_at_k": 0.0,
        "map_at_k": 0.0,
        "mrr_at_k": 0.0,
        "catalog_coverage": 0.0,
        "ild": 0.0,
        "novelty": 0.0,
        "popularity_bias": 0.0,
        "n_users": 0,
        "n_zero_relevant_users": 0,
        "n_recommendations": 0,
    }

    precisions: List[float] = []
    recalls: List[float] = []
    ndcgs: List[float] = []
    hit_rates: List[float] = []
    aps: List[float] = []
    rrs: List[float] = []
    ilds: List[float] = []
    novelties: List[float] = []
    pop_biases: List[float] = []
    all_rec_items: List[int] = []
    catalog_size = len(all_items) if all_items else (len(item_ids) if item_ids else 0)

    for user_id, relevant in user_interactions.items():
        if not relevant:
            metrics["n_zero_relevant_users"] += 1
            continue
        if user_id not in recommendations:
            continue

        ranked = _dedupe_ordered(recommendations[user_id])
        top_k = ranked[:k]

        precisions.append(precision_at_k(relevant, ranked, k))
        recalls.append(recall_at_k(relevant, ranked, k))
        ndcgs.append(ndcg_at_k(relevant, ranked, k))
        hit_rates.append(hit_rate_at_k(relevant, ranked, k))
        aps.append(average_precision_at_k(relevant, ranked, k))
        rrs.append(reciprocal_rank_at_k(relevant, ranked, k))

        if sim_matrix is not None and item_ids is not None:
            ilds.append(intra_list_diversity(top_k, sim_matrix, item_ids))
        if item_counts is not None and total_train_interactions > 0 and catalog_size > 0:
            novelties.append(
                novelty_at_k(top_k, item_counts, total_train_interactions, catalog_size, k)
            )
            pop_biases.append(popularity_bias_at_k(top_k, item_counts, k))

        all_rec_items.extend(top_k)
        metrics["n_users"] += 1
        metrics["n_recommendations"] += len(top_k)

    if precisions:
        metrics["precision_at_k"] = float(np.mean(precisions))
        metrics["recall_at_k"] = float(np.mean(recalls))
        metrics["ndcg_at_k"] = float(np.mean(ndcgs))
        metrics["hit_rate_at_k"] = float(np.mean(hit_rates))
        metrics["map_at_k"] = float(np.mean(aps))
        metrics["mrr_at_k"] = float(np.mean(rrs))
    if ilds:
        metrics["ild"] = float(np.mean(ilds))
    if novelties:
        metrics["novelty"] = float(np.mean(novelties))
    if pop_biases:
        metrics["popularity_bias"] = float(np.mean(pop_biases))
    if all_items:
        metrics["catalog_coverage"] = catalog_coverage(all_rec_items, all_items)

    return metrics


if __name__ == "__main__":
    sample_interactions = {
        1: {1, 2, 3, 4, 5},
        2: {3, 4, 5, 6, 7},
    }
    sample_recommendations = {
        1: [1, 2, 3, 5, 7],
        2: [3, 4, 5, 6, 8],
    }
    catalog = set(range(1, 21))
    results = evaluate_recommendations(
        sample_interactions, sample_recommendations, k=5, all_items=catalog
    )
    print("Evaluation results:")
    for metric, value in results.items():
        print(f"  {metric}: {value:.4f}")
