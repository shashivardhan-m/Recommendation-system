"""
Collaborative Filtering Module using Surprise SVD.

Provides reproducible SVD training, raw/internal ID-safe rating prediction,
top-N unseen item recommendation, and model persistence.
"""

import os
import pickle
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
from surprise import SVD

from .config import (
    MODEL_SAVE_PATH,
    SVD_LR_ALL,
    SVD_N_EPOCHS,
    SVD_N_FACTORS,
    SVD_RANDOM_STATE,
    SVD_REG_ALL,
)
from .data_loader import load_ml100k


def _normalize_raw_id(raw_id: Union[int, str]) -> Union[int, str]:
    """Convert numeric string IDs to int to match ML-100K raw integer IDs."""
    if isinstance(raw_id, bool):
        raise ValueError("Boolean is not a valid ID")
    if isinstance(raw_id, int):
        return raw_id
    if isinstance(raw_id, str) and raw_id.strip().isdigit():
        return int(raw_id.strip())
    return raw_id


def train_svd_model(
    trainset=None,
    n_factors: int = SVD_N_FACTORS,
    n_epochs: int = SVD_N_EPOCHS,
    lr_all: float = SVD_LR_ALL,
    reg_all: float = SVD_REG_ALL,
    random_state: int = SVD_RANDOM_STATE,
    data_path: Optional[str] = None,
) -> Tuple[SVD, object]:
    """Train a reproducible Surprise SVD model on a trainset (or full ML-100K)."""
    if n_factors <= 0:
        raise ValueError("n_factors must be positive")
    if n_epochs <= 0:
        raise ValueError("n_epochs must be positive")

    if trainset is None:
        loader = load_ml100k(path=data_path)
        trainset = loader.full_trainset

    svd = SVD(
        n_factors=n_factors,
        n_epochs=n_epochs,
        lr_all=lr_all,
        reg_all=reg_all,
        random_state=random_state,
    )
    svd.fit(trainset)
    return svd, trainset


def predict_rating(
    svd: Optional[SVD],
    user_id: Union[int, str],
    item_id: Union[int, str],
    trainset=None,
    clip_bounds: Tuple[float, float] = (1.0, 5.0),
) -> float:
    """Predict rating for a (raw user_id, raw item_id) pair, handling unknown IDs gracefully."""
    low, high = clip_bounds
    if svd is None:
        return float(max(low, min(high, 3.0)))

    ts = trainset if trainset is not None else getattr(svd, "trainset", None)
    default_rating = float(getattr(ts, "global_mean", 3.0)) if ts is not None else 3.0

    if user_id is None or item_id is None:
        return float(max(low, min(high, default_rating)))

    try:
        uid = _normalize_raw_id(user_id)
        iid = _normalize_raw_id(item_id)
    except ValueError:
        return float(max(low, min(high, default_rating)))

    try:
        pred = svd.predict(uid, iid)
        est = float(pred.est)
    except Exception:
        est = default_rating

    return float(max(low, min(high, est)))


def _get_rated_raw_items(trainset, raw_uid: Union[int, str]) -> Set[int]:
    """Return raw item IDs already rated by raw_uid in trainset, or empty set if unknown."""
    if trainset is None:
        return set()
    try:
        uid = _normalize_raw_id(raw_uid)
        inner_uid = trainset.to_inner_uid(uid)
    except (ValueError, TypeError):
        return set()
    return {int(trainset.to_raw_iid(inner_iid)) for inner_iid, _ in trainset.ur[inner_uid]}


def get_top_n_predictions(
    svd: Optional[SVD],
    trainset=None,
    n: int = 10,
    user_ids: Optional[Iterable[Union[int, str]]] = None,
    candidate_items: Optional[Iterable[int]] = None,
    exclude_rated: bool = True,
) -> Dict[Union[int, str], List[Tuple[int, float]]]:
    """Generate top-N unseen item predictions per raw user ID."""
    if n <= 0:
        if user_ids is None:
            return {}
        return {uid: [] for uid in user_ids}

    ts = trainset if trainset is not None else getattr(svd, "trainset", None)
    if svd is None or ts is None:
        return {}

    known_raw_items = [int(ts.to_raw_iid(inner_iid)) for inner_iid in ts.all_items()]
    known_item_set = set(known_raw_items)

    if candidate_items is not None:
        seen_candidates: Set[int] = set()
        item_pool: List[int] = []
        for raw_iid in candidate_items:
            try:
                iid = int(raw_iid)
            except (TypeError, ValueError):
                continue
            if iid in known_item_set and iid not in seen_candidates:
                seen_candidates.add(iid)
                item_pool.append(iid)
    else:
        item_pool = sorted(known_raw_items)

    if user_ids is None:
        target_users: List[Union[int, str]] = [
            int(ts.to_raw_uid(inner_uid)) for inner_uid in ts.all_users()
        ]
    else:
        target_users = list(user_ids)

    can_vectorize = (
        getattr(svd, "trainset", None) is ts
        and hasattr(svd, "pu")
        and hasattr(svd, "qi")
        and hasattr(svd, "bu")
        and hasattr(svd, "bi")
    )
    if can_vectorize:
        import numpy as np
        raw_to_inner_item = {
            int(ts.to_raw_iid(ii)): ii for ii in range(ts.n_items)
        }
        pool_inner_pairs = [
            (iid, raw_to_inner_item[iid]) for iid in item_pool if iid in raw_to_inner_item
        ]
        pool_raw_arr = [p[0] for p in pool_inner_pairs]
        pool_inner_arr = [p[1] for p in pool_inner_pairs]
        item_bias_vec = svd.bi[pool_inner_arr]
        item_factors_mat = svd.qi[pool_inner_arr]

    top_n: Dict[Union[int, str], List[Tuple[int, float]]] = {}
    for raw_uid in target_users:
        rated = _get_rated_raw_items(ts, raw_uid) if exclude_rated else set()
        scored: List[Tuple[int, float]] = []
        used_vec = False
        if can_vectorize:
            try:
                norm_uid = _normalize_raw_id(raw_uid)
                inner_u = ts.to_inner_uid(norm_uid)
                preds = np.clip(
                    ts.global_mean
                    + svd.bu[inner_u]
                    + item_bias_vec
                    + (item_factors_mat @ svd.pu[inner_u]),
                    1.0,
                    5.0,
                )
                for raw_iid, est in zip(pool_raw_arr, preds):
                    if raw_iid not in rated:
                        scored.append((int(raw_iid), float(est)))
                used_vec = True
            except (ValueError, TypeError):
                used_vec = False

        if not used_vec:
            for raw_iid in item_pool:
                if raw_iid in rated:
                    continue
                est = predict_rating(svd, raw_uid, raw_iid, trainset=ts)
                scored.append((int(raw_iid), float(est)))

        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        top_n[raw_uid] = scored[:n]

    return top_n


def score_svd_fold_in(
    svd: Optional[SVD],
    trainset,
    user_ratings: Iterable[Tuple[int, float]],
    candidate_items: Sequence[int],
    reg: float = 0.5,
    clip_bounds: Tuple[float, float] = (1.0, 5.0),
) -> Dict[int, float]:
    """Infer a ridge-regularized latent user vector p_u on frozen SVD item factors.

    Solves ``(Q^T Q + reg * I) p_u = Q^T (r - mu - b_i)`` over observed item factors ``Q``.
    Returns ``{}`` when ``user_ratings`` has no items known to ``trainset``.
    """
    if isinstance(reg, bool) or float(reg) <= 0.0:
        raise ValueError("reg must be strictly positive")
    if svd is None or trainset is None or not user_ratings:
        return {}

    mu = float(trainset.global_mean)
    qi_rows = []
    residuals = []
    for raw_iid, rating in user_ratings:
        try:
            inner_iid = trainset.to_inner_iid(int(raw_iid))
        except (ValueError, TypeError):
            continue
        qi_rows.append(svd.qi[inner_iid])
        residuals.append(float(rating) - mu - float(svd.bi[inner_iid]))

    if not qi_rows:
        return {}

    Q = np.vstack(qi_rows)
    r = np.asarray(residuals, dtype=np.float64)
    n_factors = Q.shape[1]
    p_u = np.linalg.solve(Q.T @ Q + float(reg) * np.eye(n_factors), Q.T @ r)

    low, high = clip_bounds
    default_est = float(max(low, min(high, mu)))

    raw_to_inner: Dict[int, int] = {}
    known_raws: List[int] = []
    known_inners: List[int] = []
    for raw_iid in candidate_items:
        try:
            iid = int(raw_iid)
            inner = trainset.to_inner_iid(iid)
            raw_to_inner[iid] = inner
            known_raws.append(iid)
            known_inners.append(inner)
        except (ValueError, TypeError):
            continue

    scores: Dict[int, float] = {int(iid): default_est for iid in candidate_items}
    if known_inners:
        idx_arr = np.asarray(known_inners, dtype=np.intp)
        ests = np.clip(mu + svd.bi[idx_arr] + (svd.qi[idx_arr] @ p_u), low, high)
        for iid, est in zip(known_raws, ests):
            scores[iid] = float(est)
    return scores


def save_svd_model(
    svd: SVD,
    trainset=None,
    filepath: Optional[str] = None,
) -> str:
    """Persist trained SVD model and trainset to disk."""
    if svd is None:
        raise ValueError("Cannot save a None SVD model")
    target_path = filepath or os.path.join(MODEL_SAVE_PATH, "svd_model.pkl")
    parent_dir = os.path.dirname(os.path.abspath(target_path))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    payload = {
        "svd": svd,
        "trainset": trainset if trainset is not None else getattr(svd, "trainset", None),
    }
    with open(target_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    return os.path.abspath(target_path)


def load_svd_model(filepath: Optional[str] = None) -> Tuple[SVD, object]:
    """Load persisted SVD model and trainset from disk after optional manifest SHA-256 verification."""
    from .artifact_versioning import verify_artifact_checksum

    target_path = os.path.abspath(filepath or os.path.join(MODEL_SAVE_PATH, "svd_model.pkl"))
    if not os.path.isfile(target_path):
        raise FileNotFoundError(f"Saved SVD model not found at {target_path}")

    verify_artifact_checksum(target_path, "svd", manifest_dir=os.path.dirname(target_path))

    with open(target_path, "rb") as f:
        payload = pickle.load(f)

    if not isinstance(payload, dict) or "svd" not in payload or "trainset" not in payload:
        raise ValueError(f"Invalid SVD model artifact at {target_path}")

    return payload["svd"], payload["trainset"]
