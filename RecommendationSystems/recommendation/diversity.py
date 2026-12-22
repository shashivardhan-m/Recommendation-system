"""
Diversity Reranking Module using Maximum Marginal Relevance (MMR).

Balances candidate relevance against pairwise content similarity to reduce
redundancy and filter-bubble effects while preserving valid, unique item IDs.
"""

from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
import numpy as np


def normalize_score_dict(scores: Dict[int, float]) -> Dict[int, float]:
    """Min-max normalize a {item_id: score} dictionary to [0.0, 1.0]."""
    if not scores:
        return {}
    vals = list(scores.values())
    min_v = min(vals)
    max_v = max(vals)
    if max_v == min_v:
        fill = 1.0 if max_v > 0.0 else 0.0
        return {iid: fill for iid in scores}
    span = max_v - min_v
    return {iid: (val - min_v) / span for iid, val in scores.items()}


def _normalize_candidate_scores(
    candidates: Sequence[Tuple[int, float]],
    valid_catalog: Optional[Set[int]] = None,
) -> Tuple[List[int], dict]:
    """Deduplicate, validate against catalog, and min-max normalize scores to [0, 1]."""
    best_scores: dict = {}
    for raw_iid, raw_score in candidates:
        try:
            iid = int(raw_iid)
            score = float(raw_score)
        except (TypeError, ValueError):
            continue
        if valid_catalog is not None and iid not in valid_catalog:
            continue
        if np.isnan(score) or np.isinf(score):
            continue
        if iid not in best_scores or score > best_scores[iid]:
            best_scores[iid] = score

    if not best_scores:
        return [], {}

    norm_scores = normalize_score_dict(best_scores)
    ordered_ids = sorted(norm_scores.keys(), key=lambda iid: (-norm_scores[iid], iid))
    return ordered_ids, norm_scores


def mmr_rerank(
    candidates: Sequence[Tuple[int, float]],
    sim_matrix: Optional[np.ndarray],
    item_ids: Optional[Sequence[int]],
    n: int = 10,
    lambda_param: float = 0.5,
    known_item_ids: Optional[Iterable[int]] = None,
) -> List[Tuple[int, float]]:
    """Rerank candidates using Maximum Marginal Relevance (MMR).

    MMR(i) = lambda * rel(i) - (1 - lambda) * max_{j in S} sim(i, j)

    Parameters
    ----------
    candidates : sequence of (item_id, relevance_score)
        Candidate items with relevance scores.
    sim_matrix : np.ndarray, optional
        Precomputed item-item similarity matrix aligned with ``item_ids``.
    item_ids : sequence of int, optional
        Item IDs corresponding to rows/columns of ``sim_matrix``.
    n : int
        Number of items to return.
    lambda_param : float
        Tradeoff in [0, 1]: 1.0 = pure relevance, 0.0 = pure diversity.
    known_item_ids : iterable of int, optional
        Allowed catalog item IDs; defaults to ``item_ids`` if provided.
    """
    if isinstance(lambda_param, bool) or not (0.0 <= float(lambda_param) <= 1.0):
        raise ValueError("lambda_param must be between 0.0 and 1.0")
    lam = float(lambda_param)

    if n <= 0 or not candidates:
        return []

    valid_catalog: Optional[Set[int]] = None
    if known_item_ids is not None:
        valid_catalog = {int(i) for i in known_item_ids}
    elif item_ids is not None:
        valid_catalog = {int(i) for i in item_ids}

    remaining, rel_scores = _normalize_candidate_scores(candidates, valid_catalog)
    if not remaining:
        return []

    id_to_idx = (
        {int(iid): idx for idx, iid in enumerate(item_ids)}
        if (sim_matrix is not None and item_ids is not None)
        else {}
    )

    # First selection: highest normalized relevance
    first_id = remaining.pop(0)
    selected: List[Tuple[int, float]] = [(first_id, float(rel_scores[first_id]))]
    selected_ids: List[int] = [first_id]

    while remaining and len(selected) < n:
        best_id = None
        best_mmr = -float("inf")

        for cand_id in remaining:
            rel = rel_scores[cand_id]
            max_sim = 0.0
            if sim_matrix is not None and cand_id in id_to_idx:
                cand_idx = id_to_idx[cand_id]
                sims = [
                    float(sim_matrix[cand_idx, id_to_idx[sel_id]])
                    for sel_id in selected_ids
                    if sel_id in id_to_idx
                ]
                if sims:
                    max_sim = max(sims)

            mmr_score = lam * rel - (1.0 - lam) * max_sim
            if (
                best_id is None
                or mmr_score > best_mmr
                or (mmr_score == best_mmr and cand_id < best_id)
            ):
                best_mmr = mmr_score
                best_id = cand_id

        remaining.remove(best_id)
        selected_ids.append(best_id)
        selected.append((best_id, float(best_mmr)))

    return selected


def intra_list_diversity(
    recommended_ids: Sequence[int],
    sim_matrix: Optional[np.ndarray],
    item_ids: Optional[Sequence[int]],
) -> float:
    """Compute Intra-List Diversity: 1 - average pairwise cosine similarity."""
    if sim_matrix is None or not item_ids or len(recommended_ids) < 2:
        return 0.0

    id_to_idx = {int(iid): idx for idx, iid in enumerate(item_ids)}
    indices = [id_to_idx[int(iid)] for iid in recommended_ids if int(iid) in id_to_idx]
    if len(indices) < 2:
        return 0.0

    pair_sims: List[float] = []
    for i in range(len(indices)):
        for j in range(i + 1, len(indices)):
            pair_sims.append(float(sim_matrix[indices[i], indices[j]]))

    if not pair_sims:
        return 0.0
    return float(1.0 - np.mean(pair_sims))
