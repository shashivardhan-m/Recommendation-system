"""
Hybrid Recommendation Module combining collaborative and content-based signals.

Implements normalized weighted hybrid ranking, personalized user content
profiles, configurable/validated weights, popularity cold-start fallback, and
optional MMR diversity reranking.
"""

from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union
import numpy as np

from .collaborative import (
    _get_rated_raw_items,
    get_top_n_predictions,
    score_svd_fold_in,
    train_svd_model,
)
from .config import (
    HYBRID_ALPHA,
    HYBRID_WEIGHTING_STRATEGY,
    POSITIVE_RATING_THRESHOLD,
    SVD_LR_ALL,
    SVD_N_EPOCHS,
    SVD_N_FACTORS,
    SVD_RANDOM_STATE,
    SVD_REG_ALL,
    VALID_WEIGHTING_STRATEGIES,
)
from .content_based import (
    compute_content_features,
    get_content_based_recommendations,
    get_user_content_recommendations,
)
from .data_loader import ML100KLoader
from .diversity import mmr_rerank, normalize_score_dict
from .popularity import fit_popularity_baseline, get_popularity_recommendations


def validate_hybrid_params(alpha: float, weighting: str) -> Tuple[float, str]:
    """Validate hybrid weight alpha in [0, 1] and weighting strategy."""
    if isinstance(alpha, bool):
        raise ValueError("alpha must be a float between 0.0 and 1.0")
    try:
        alpha_val = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError("alpha must be numeric") from exc

    if np.isnan(alpha_val) or np.isinf(alpha_val) or not (0.0 <= alpha_val <= 1.0):
        raise ValueError("alpha must be between 0.0 and 1.0")

    if not isinstance(weighting, str) or weighting.strip() not in VALID_WEIGHTING_STRATEGIES:
        raise ValueError(
            f"weighting must be one of {VALID_WEIGHTING_STRATEGIES}, got {weighting!r}"
        )

    return alpha_val, weighting.strip()


_normalize_score_dict = normalize_score_dict


def compute_adaptive_weights(
    k_total: int,
    k_pos: int,
    w_cf_max: float,
    w_cb_max: float,
    tau_cf: float,
    tau_cb: float,
) -> Tuple[float, float, float]:
    """Compute smooth convex history-gated weights ``(w_pop, w_cf, w_cb)``."""
    w_cf = 0.0
    if k_total > 0 and float(w_cf_max) > 0.0:
        denom_cf = float(k_total) + float(tau_cf)
        w_cf = (
            float(w_cf_max) * (float(k_total) / denom_cf)
            if denom_cf > 0.0
            else float(w_cf_max)
        )

    w_cb = 0.0
    if k_pos > 0 and float(w_cb_max) > 0.0:
        denom_cb = float(k_pos) + float(tau_cb)
        w_cb = (
            float(w_cb_max) * (float(k_pos) / denom_cb)
            if denom_cb > 0.0
            else float(w_cb_max)
        )

    if (w_cf + w_cb) > 1.0:
        scale = 1.0 / (w_cf + w_cb)
        w_cf *= scale
        w_cb *= scale
    w_pop = max(0.0, 1.0 - w_cf - w_cb)
    return w_pop, w_cf, w_cb


def _resolve_candidate_pool(
    user_id: Union[int, str],
    ts,
    item_ids: Optional[Sequence[int]],
    user_interactions: Optional[Iterable[Tuple[int, float]]],
    popularity_model: Optional[Dict[str, Any]],
    exclude_rated: bool,
    candidate_items: Optional[Iterable[int]],
) -> Tuple[List[Tuple[int, float]], Set[int], Set[int], List[int]]:
    """Resolve user interactions, rated items, valid catalog IDs, and candidate pool."""
    interactions = _extract_user_interactions(user_id, ts, user_interactions)
    rated_items: Set[int] = (
        {iid for iid, _ in interactions} if exclude_rated else set()
    )
    if exclude_rated and ts is not None:
        rated_items |= _get_rated_raw_items(ts, user_id)

    catalog_ids: Set[int] = set()
    if item_ids is not None:
        catalog_ids |= {int(iid) for iid in item_ids}
    if ts is not None:
        catalog_ids |= {int(ts.to_raw_iid(inner_iid)) for inner_iid in ts.all_items()}
    if popularity_model is not None:
        catalog_ids |= set(popularity_model.get("known_items", set()))

    if not catalog_ids:
        return interactions, rated_items, catalog_ids, []

    if candidate_items is not None:
        pool_set: Set[int] = set()
        for raw_iid in candidate_items:
            try:
                iid = int(raw_iid)
            except (TypeError, ValueError):
                continue
            if iid in catalog_ids and iid not in rated_items:
                pool_set.add(iid)
        pool = sorted(pool_set)
    else:
        pool = sorted(catalog_ids - rated_items)

    return interactions, rated_items, catalog_ids, pool


def _extract_user_interactions(
    user_id: Union[int, str],
    trainset,
    user_interactions: Optional[Iterable[Tuple[int, float]]] = None,
) -> List[Tuple[int, float]]:
    """Extract [(raw_item_id, rating), ...] from trainset or explicit interactions."""
    if user_interactions is not None:
        cleaned: List[Tuple[int, float]] = []
        for raw_iid, rating in user_interactions:
            try:
                cleaned.append((int(raw_iid), float(rating)))
            except (TypeError, ValueError):
                continue
        return cleaned

    if trainset is None:
        return []

    try:
        raw_uid = int(user_id)
        inner_uid = trainset.to_inner_uid(raw_uid)
    except (TypeError, ValueError):
        return []

    return [
        (int(trainset.to_raw_iid(inner_iid)), float(rating))
        for inner_iid, rating in trainset.ur[inner_uid]
    ]


def hybrid_recommendations(
    user_id: Union[int, str],
    item_id: Optional[int] = None,
    sim_matrix: Optional[np.ndarray] = None,
    weighting: str = HYBRID_WEIGHTING_STRATEGY,
    alpha: float = HYBRID_ALPHA,
    n: int = 10,
    svd=None,
    trainset=None,
    item_ids: Optional[Sequence[int]] = None,
    genre_matrix: Optional[np.ndarray] = None,
    user_interactions: Optional[Iterable[Tuple[int, float]]] = None,
    popularity_model: Optional[Dict[str, Any]] = None,
    positive_threshold: float = POSITIVE_RATING_THRESHOLD,
    mmr_lambda: Optional[float] = None,
    exclude_rated: bool = True,
    candidate_items: Optional[Iterable[int]] = None,
    hybrid_system: Optional[Dict[str, Any]] = None,
) -> List[Tuple[int, float]]:
    """Generate validated, duplicate-free hybrid recommendations for a user."""
    alpha_val, strategy = validate_hybrid_params(alpha, weighting)
    if mmr_lambda is not None:
        if isinstance(mmr_lambda, bool) or not (0.0 <= float(mmr_lambda) <= 1.0):
            raise ValueError("mmr_lambda must be between 0.0 and 1.0")

    if n <= 0:
        return []

    if hybrid_system is not None:
        svd = svd if svd is not None else hybrid_system.get("svd")
        trainset = trainset if trainset is not None else hybrid_system.get("trainset")
        sim_matrix = sim_matrix if sim_matrix is not None else hybrid_system.get("sim_matrix")
        item_ids = item_ids if item_ids is not None else hybrid_system.get("item_ids")
        genre_matrix = (
            genre_matrix if genre_matrix is not None else hybrid_system.get("genre_matrix")
        )
        popularity_model = (
            popularity_model
            if popularity_model is not None
            else hybrid_system.get("popularity_model")
        )

    ts = trainset if trainset is not None else getattr(svd, "trainset", None)
    interactions, rated_items, catalog_ids, pool = _resolve_candidate_pool(
        user_id=user_id,
        ts=ts,
        item_ids=item_ids,
        user_interactions=user_interactions,
        popularity_model=popularity_model,
        exclude_rated=exclude_rated,
        candidate_items=candidate_items,
    )
    if not pool:
        return []

    # 1. Collaborative filtering scores over unseen valid candidates
    collab_raw: Dict[int, float] = {}
    if svd is not None and ts is not None:
        collab_preds = get_top_n_predictions(
            svd,
            trainset=ts,
            n=len(pool),
            user_ids=[user_id],
            candidate_items=pool,
            exclude_rated=exclude_rated,
        )
        for iid, est in collab_preds.get(user_id, []):
            collab_raw[iid] = est

    # 2. Content-based scores (item-seeded or personalized user preference profile)
    content_raw: Dict[int, float] = {}
    if item_id is not None and sim_matrix is not None and item_ids is not None:
        cont_recs = get_content_based_recommendations(
            item_id=item_id,
            sim_matrix=sim_matrix,
            item_ids=item_ids,
            n=len(pool) + len(rated_items) + 1,
            exclude_items=rated_items,
        )
        pool_lookup = set(pool)
        for iid, score in cont_recs:
            if iid in pool_lookup:
                content_raw[iid] = score
    elif genre_matrix is not None and item_ids is not None and interactions:
        cont_recs = get_user_content_recommendations(
            user_interactions=interactions,
            genre_matrix=genre_matrix,
            item_ids=item_ids,
            n=len(pool),
            positive_threshold=positive_threshold,
            exclude_rated=exclude_rated,
            candidate_items=pool,
        )
        for iid, score in cont_recs:
            content_raw[iid] = score

    # Cold-start / missing-signal fallback to popularity baseline
    if not collab_raw and not content_raw:
        if popularity_model is not None:
            pop_recs = get_popularity_recommendations(
                popularity_model,
                user_id=user_id,
                trainset=ts,
                n=n if mmr_lambda is None else max(n * 3, 30),
                exclude_rated=exclude_rated,
                candidate_items=pool,
            )
            if mmr_lambda is not None and sim_matrix is not None and item_ids is not None:
                return mmr_rerank(
                    pop_recs,
                    sim_matrix=sim_matrix,
                    item_ids=item_ids,
                    n=n,
                    lambda_param=mmr_lambda,
                    known_item_ids=catalog_ids,
                )
            return pop_recs[:n]
        return []

    collab_norm = _normalize_score_dict(collab_raw)
    content_norm = _normalize_score_dict(content_raw)

    # 3. Combine normalized signals
    hybrid_scores: Dict[int, float] = {}
    all_candidates = sorted(set(collab_norm.keys()) | set(content_norm.keys()))

    if strategy == "wrec":
        rrf_k = 60.0
        collab_ranks = {
            iid: rank
            for rank, (iid, _) in enumerate(
                sorted(collab_norm.items(), key=lambda p: (-p[1], p[0])), start=1
            )
        }
        content_ranks = {
            iid: rank
            for rank, (iid, _) in enumerate(
                sorted(content_norm.items(), key=lambda p: (-p[1], p[0])), start=1
            )
        }
        for iid in all_candidates:
            score = 0.0
            if iid in collab_ranks and alpha_val > 0.0:
                score += alpha_val / (rrf_k + collab_ranks[iid])
            if iid in content_ranks and (1.0 - alpha_val) > 0.0:
                score += (1.0 - alpha_val) / (rrf_k + content_ranks[iid])
            if score > 0.0:
                hybrid_scores[iid] = score
    else:
        for iid in all_candidates:
            c_score = collab_norm.get(iid, 0.0)
            cont_score = content_norm.get(iid, 0.0)
            if strategy == "alpha":
                hybrid_scores[iid] = alpha_val * c_score + (1.0 - alpha_val) * cont_score
            elif strategy == "ce":
                if collab_norm and content_norm:
                    hybrid_scores[iid] = 0.5 * c_score + 0.5 * cont_score
                elif collab_norm:
                    hybrid_scores[iid] = c_score
                else:
                    hybrid_scores[iid] = cont_score

    sorted_items = sorted(hybrid_scores.items(), key=lambda pair: (-pair[1], pair[0]))

    if mmr_lambda is not None and sim_matrix is not None and item_ids is not None:
        pool_size = max(n * 3, 30)
        return mmr_rerank(
            sorted_items[:pool_size],
            sim_matrix=sim_matrix,
            item_ids=item_ids,
            n=n,
            lambda_param=mmr_lambda,
            known_item_ids=catalog_ids,
        )

    return sorted_items[:n]


def adaptive_hybrid_recommendations(
    user_id: Union[int, str],
    *,
    svd=None,
    trainset=None,
    genre_matrix: Optional[np.ndarray] = None,
    sim_matrix: Optional[np.ndarray] = None,
    item_ids: Optional[Sequence[int]] = None,
    user_interactions: Optional[Iterable[Tuple[int, float]]] = None,
    popularity_model: Optional[Dict[str, Any]] = None,
    positive_threshold: float = POSITIVE_RATING_THRESHOLD,
    reg_fold: float = 10.0,
    tau_cf: float = 10.0,
    tau_cb: float = 3.0,
    w_cf_max: float = 0.65,
    w_cb_max: float = 0.25,
    exclude_rated: bool = True,
    candidate_items: Optional[Iterable[int]] = None,
    n: int = 10,
) -> List[Tuple[int, float]]:
    """History-dependent adaptive hybrid combining Bayesian Popularity, Content, and SVD fold-in.

    Weights transition smoothly with available user history:
      - k = |I_u| interactions, k_+ = |{i in I_u : r_ui >= threshold}|
      - w_cf(k) = w_cf_max * k / (k + tau_cf)
      - w_cb(k_+) = w_cb_max * k_+ / (k_+ + tau_cb)
      - w_pop(k, k_+) = 1.0 - w_cf(k) - w_cb(k_+)
    Exact Popularity fallback occurs naturally at k = 0 (w_pop = 1.0).
    """
    if n <= 0:
        return []
    for name, val in (
        ("w_cf_max", w_cf_max),
        ("w_cb_max", w_cb_max),
        ("tau_cf", tau_cf),
        ("tau_cb", tau_cb),
    ):
        if isinstance(val, bool) or float(val) < 0.0:
            raise ValueError(f"{name} must be non-negative")
    if float(w_cf_max) > 1.0 or float(w_cb_max) > 1.0:
        raise ValueError("w_cf_max and w_cb_max must be <= 1.0")
    if isinstance(reg_fold, bool) or float(reg_fold) <= 0.0:
        raise ValueError("reg_fold must be strictly positive")

    ts = trainset if trainset is not None else getattr(svd, "trainset", None)
    interactions, _, _, pool = _resolve_candidate_pool(
        user_id=user_id,
        ts=ts,
        item_ids=item_ids,
        user_interactions=user_interactions,
        popularity_model=popularity_model,
        exclude_rated=exclude_rated,
        candidate_items=candidate_items,
    )
    if not pool:
        return []

    k_total = len(interactions)
    k_pos = sum(1 for _, r in interactions if float(r) >= float(positive_threshold))
    w_pop, w_cf, w_cb = compute_adaptive_weights(
        k_total=k_total,
        k_pos=k_pos,
        w_cf_max=float(w_cf_max),
        w_cb_max=float(w_cb_max),
        tau_cf=float(tau_cf),
        tau_cb=float(tau_cb),
    )

    pop_norm: Dict[int, float] = {}
    if popularity_model is not None:
        bayes = popularity_model.get("bayesian_scores", {})
        pop_raw = {iid: float(bayes[iid]) for iid in pool if iid in bayes}
        pop_norm = _normalize_score_dict(pop_raw)

    cf_norm: Dict[int, float] = {}
    if w_cf > 0.0 and svd is not None and ts is not None and interactions:
        cf_raw = score_svd_fold_in(
            svd=svd,
            trainset=ts,
            user_ratings=interactions,
            candidate_items=pool,
            reg=float(reg_fold),
        )
        cf_norm = _normalize_score_dict(cf_raw)

    cb_norm: Dict[int, float] = {}
    if w_cb > 0.0 and genre_matrix is not None and item_ids is not None and k_pos > 0:
        cont_recs = get_user_content_recommendations(
            user_interactions=interactions,
            genre_matrix=genre_matrix,
            item_ids=item_ids,
            n=len(pool),
            positive_threshold=positive_threshold,
            exclude_rated=exclude_rated,
            candidate_items=pool,
        )
        cb_norm = _normalize_score_dict({iid: float(sc) for iid, sc in cont_recs})

    # Rebalance missing components cleanly while keeping convex weights
    active_weights = {
        "pop": w_pop if pop_norm else 0.0,
        "cf": w_cf if cf_norm else 0.0,
        "cb": w_cb if cb_norm else 0.0,
    }
    w_sum = sum(active_weights.values())
    if w_sum <= 0.0:
        if pop_norm:
            active_weights = {"pop": 1.0, "cf": 0.0, "cb": 0.0}
            w_sum = 1.0
        else:
            return []

    eff_pop = active_weights["pop"] / w_sum
    eff_cf = active_weights["cf"] / w_sum
    eff_cb = active_weights["cb"] / w_sum

    combined: Dict[int, float] = {}
    for iid in pool:
        combined[iid] = (
            eff_pop * pop_norm.get(iid, 0.0)
            + eff_cf * cf_norm.get(iid, 0.0)
            + eff_cb * cb_norm.get(iid, 0.0)
        )

    ranked = sorted(combined.items(), key=lambda pair: (-pair[1], pair[0]))
    return ranked[:n]


def train_hybrid_system(
    alpha: float = HYBRID_ALPHA,
    n_factors: int = SVD_N_FACTORS,
    n_epochs: int = SVD_N_EPOCHS,
    lr_all: float = SVD_LR_ALL,
    reg_all: float = SVD_REG_ALL,
    random_state: int = SVD_RANDOM_STATE,
    trainset=None,
    data_path: Optional[str] = None,
    item_path: Optional[str] = None,
    weighting: str = HYBRID_WEIGHTING_STRATEGY,
) -> Dict[str, Any]:
    """Train collaborative SVD, content-based genre features, and popularity baseline."""
    alpha_val, strategy = validate_hybrid_params(alpha, weighting)

    if trainset is None:
        loader = ML100KLoader(path=data_path)
        trainset = loader.full_trainset

    svd, trainset = train_svd_model(
        trainset=trainset,
        n_factors=n_factors,
        n_epochs=n_epochs,
        lr_all=lr_all,
        reg_all=reg_all,
        random_state=random_state,
    )

    resolved_item_path = item_path if item_path is not None else data_path
    genre_matrix, sim_matrix, item_ids, titles, genre_names = compute_content_features(
        path=resolved_item_path
    )
    popularity_model = fit_popularity_baseline(trainset=trainset)

    return {
        "svd": svd,
        "trainset": trainset,
        "genre_matrix": genre_matrix,
        "sim_matrix": sim_matrix,
        "item_ids": item_ids,
        "titles": titles,
        "genre_names": genre_names,
        "popularity_model": popularity_model,
        "alpha": alpha_val,
        "weighting": strategy,
    }


if __name__ == "__main__":
    print("Training hybrid system with alpha=0.5...")
    system = train_hybrid_system(alpha=0.5)

    print("\nGenerating hybrid recommendations...")
    recs = hybrid_recommendations(
        user_id=1,
        hybrid_system=system,
        alpha=system["alpha"],
        weighting=system["weighting"],
        n=5,
    )

    print("Top-5 hybrid recommendations for user 1:")
    for iid, score in recs[:5]:
        print(f"  Item {iid}: hybrid score {score:.4f}")
