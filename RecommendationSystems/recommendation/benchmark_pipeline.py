"""
Reproducible Evaluation & Controlled Cold-Start Pipeline.

Enforces strict train/validation/test isolation:
- Models train exclusively on training interactions.
- Hyperparameters tune exclusively on validation interactions.
- Test interactions stay isolated until final evaluation.
- Positive relevance is defined as rating >= 4.
- Controlled cold-start evaluation uses identical held-out targets across
  0, 1, 3, and 5 observed interactions and across all compared methods.
"""

from collections import defaultdict
import logging
import random
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np
import pandas as pd
from surprise import Dataset, Reader

from .collaborative import get_top_n_predictions, score_svd_fold_in, train_svd_model
from .config import COLD_START_LEVELS, POSITIVE_RATING_THRESHOLD, SVD_RANDOM_STATE
from .content_based import get_user_content_recommendations, load_item_details
from .data_loader import build_safe_user_prompt_context
from .diversity import intra_list_diversity, mmr_rerank
from .evaluator import (
    average_precision_at_k,
    evaluate_recommendations,
    hit_rate_at_k,
    ndcg_at_k,
    novelty_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)
from .hybrid import (
    adaptive_hybrid_recommendations,
    compute_adaptive_weights,
    hybrid_recommendations,
    normalize_score_dict,
)
from .popularity import fit_popularity_baseline, get_popularity_recommendations
from .statistics import bootstrap_mean_ci, run_paired_comparisons


def extract_relevant_targets(
    split_df: pd.DataFrame,
    positive_threshold: float = POSITIVE_RATING_THRESHOLD,
) -> Dict[int, Set[int]]:
    """Map each user_id to their set of positive items (rating >= 4)."""
    targets: Dict[int, Set[int]] = defaultdict(set)
    if split_df is None or split_df.empty:
        return {}
    positives = split_df[split_df["rating"] >= positive_threshold]
    for row in positives.itertuples():
        targets[int(row.user_id)].add(int(row.item_id))
    return dict(targets)


def _df_to_trainset(df: pd.DataFrame):
    """Build a Surprise Trainset from a ratings DataFrame."""
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(df[["user_id", "item_id", "rating"]], reader)
    return data.build_full_trainset()


def tune_hyperparameters_on_validation(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    genre_matrix,
    sim_matrix,
    item_ids: Sequence[int],
    k: int = 10,
    max_val_users: Optional[int] = 100,
    svd_grid: Optional[Sequence[Dict[str, Any]]] = None,
    alpha_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    positive_threshold: float = POSITIVE_RATING_THRESHOLD,
    random_state: int = SVD_RANDOM_STATE,
    *,
    candidate_pool_size: int = 20,
    tune_mmr: bool = False,
    mmr_grid: Sequence[float] = (0.3, 0.5, 0.7, 0.9),
    logger: Optional[logging.Logger] = None,
) -> Dict[str, Any]:
    """Tune SVD, hybrid alpha, and optional MMR lambda exclusively on validation data."""
    if svd_grid is None:
        svd_grid = (
            {"n_factors": 20, "n_epochs": 15, "reg_all": 0.02},
            {"n_factors": 50, "n_epochs": 20, "reg_all": 0.02},
            {"n_factors": 50, "n_epochs": 20, "reg_all": 0.05},
        )

    trainset = _df_to_trainset(train_df)
    val_targets = extract_relevant_targets(val_df, positive_threshold=positive_threshold)
    sorted_val_users = sorted(val_targets.keys())
    eval_users = (
        sorted_val_users[:max_val_users] if max_val_users is not None else sorted_val_users
    )
    eval_gt = {u: val_targets[u] for u in eval_users}
    all_items = set(int(i) for i in item_ids)

    best_svd_cfg = None
    best_svd_model = None
    best_svd_score = (-1.0, -1.0)
    svd_history: List[Dict[str, Any]] = []
    svd_trials: List[Dict[str, Any]] = []

    for cfg in svd_grid:
        svd, _ = train_svd_model(
            trainset=trainset,
            n_factors=cfg["n_factors"],
            n_epochs=cfg["n_epochs"],
            reg_all=cfg["reg_all"],
            random_state=random_state,
        )
        raw_preds = get_top_n_predictions(svd, trainset, n=k, user_ids=eval_users)
        recs = {u: [iid for iid, _ in raw_preds[u]] for u in eval_users}
        metrics = evaluate_recommendations(eval_gt, recs, k=k, all_items=all_items)
        score = (metrics["ndcg_at_k"], metrics["precision_at_k"])
        svd_history.append({"params": dict(cfg), "val_metrics": metrics})
        svd_trials.append(
            {
                "params": dict(cfg),
                f"ndcg@{k}": metrics["ndcg_at_k"],
                f"precision@{k}": metrics["precision_at_k"],
            }
        )
        if score > best_svd_score:
            best_svd_score = score
            best_svd_cfg = dict(cfg)
            best_svd_model = svd

    if logger is not None:
        logger.info("Validation SVD tuning best params: %s (NDCG@%d=%.4f)", best_svd_cfg, k, best_svd_score[0])

    pop_model = fit_popularity_baseline(trainset=trainset)
    best_alpha = 0.5
    best_hybrid_score = (-1.0, -1.0)
    alpha_history: List[Dict[str, Any]] = []
    alpha_trials: List[Dict[str, Any]] = []

    for alpha in alpha_grid:
        recs = {
            u: [
                iid
                for iid, _ in hybrid_recommendations(
                    user_id=u,
                    svd=best_svd_model,
                    trainset=trainset,
                    genre_matrix=genre_matrix,
                    sim_matrix=sim_matrix,
                    item_ids=item_ids,
                    popularity_model=pop_model,
                    positive_threshold=positive_threshold,
                    alpha=alpha,
                    weighting="alpha",
                    n=k,
                )
            ]
            for u in eval_users
        }
        metrics = evaluate_recommendations(eval_gt, recs, k=k, all_items=all_items)
        score = (metrics["ndcg_at_k"], metrics["precision_at_k"])
        alpha_history.append({"alpha": float(alpha), "val_metrics": metrics})
        alpha_trials.append(
            {
                "alpha": float(alpha),
                f"ndcg@{k}": metrics["ndcg_at_k"],
                f"precision@{k}": metrics["precision_at_k"],
            }
        )
        if score > best_hybrid_score:
            best_hybrid_score = score
            best_alpha = float(alpha)

    if logger is not None:
        logger.info("Validation Hybrid alpha=%s (NDCG@%d=%.4f)", best_alpha, k, best_hybrid_score[0])

    if not tune_mmr:
        return {
            "best_svd_params": best_svd_cfg,
            "best_alpha": best_alpha,
            "svd_tuning_history": svd_history,
            "alpha_tuning_history": alpha_history,
            "n_val_users_evaluated": len(eval_users),
        }

    val_pools = {
        u: hybrid_recommendations(
            user_id=u,
            svd=best_svd_model,
            trainset=trainset,
            genre_matrix=genre_matrix,
            sim_matrix=sim_matrix,
            item_ids=item_ids,
            popularity_model=pop_model,
            positive_threshold=positive_threshold,
            alpha=best_alpha,
            weighting="alpha",
            n=candidate_pool_size,
        )
        for u in eval_users
    }

    best_lambda = 0.5
    best_mmr_key = (-1.0, -1.0)
    mmr_trials: List[Dict[str, Any]] = []
    for lam in mmr_grid:
        recs = {
            u: [
                iid
                for iid, _ in mmr_rerank(
                    val_pools[u],
                    sim_matrix=sim_matrix,
                    item_ids=item_ids,
                    n=k,
                    lambda_param=lam,
                )
            ]
            for u in eval_users
        }
        m = evaluate_recommendations(
            eval_gt, recs, k=k, all_items=all_items, sim_matrix=sim_matrix, item_ids=item_ids
        )
        mmr_trials.append(
            {"mmr_lambda": float(lam), f"ndcg@{k}": m["ndcg_at_k"], f"ild@{k}": m["ild"]}
        )
        key = (m["ndcg_at_k"], m["ild"])
        if key > best_mmr_key:
            best_mmr_key = key
            best_lambda = float(lam)

    if logger is not None:
        logger.info(
            "Validation MMR lambda=%s (NDCG@%d=%.4f, ILD@%d=%.4f)",
            best_lambda,
            k,
            best_mmr_key[0],
            k,
            best_mmr_key[1],
        )

    return {
        "best_svd_params": best_svd_cfg,
        "best_hybrid_alpha": best_alpha,
        "best_mmr_lambda": best_lambda,
        "n_val_users": len(eval_users),
        "svd_trials": svd_trials,
        "alpha_trials": alpha_trials,
        "mmr_trials": mmr_trials,
    }


def _vec_normalize_01(vals: np.ndarray) -> np.ndarray:
    """Min-max normalize a 1D array to [0, 1] safely."""
    if vals.size == 0:
        return vals
    min_v = float(vals.min())
    max_v = float(vals.max())
    if max_v == min_v:
        return np.ones_like(vals) if max_v > 0.0 else np.zeros_like(vals)
    return (vals - min_v) / (max_v - min_v)


def _compute_per_user_cold_start_metrics(
    eval_users: Sequence[int],
    held_out_targets: Dict[int, Set[int]],
    recs_map: Dict[int, List[int]],
    *,
    k: int,
    sim_matrix,
    item_ids: Sequence[int],
    item_counts: Dict[int, int],
    total_train_interactions: int,
    catalog_size: int,
) -> Dict[int, Dict[str, float]]:
    """Compute per-user cold-start ranking & diversity metrics for CIs and paired tests."""
    per_user: Dict[int, Dict[str, float]] = {}
    for uid in eval_users:
        rel = held_out_targets[uid]
        ranked = recs_map.get(uid, [])
        per_user[uid] = {
            f"precision@{k}": precision_at_k(rel, ranked, k),
            f"recall@{k}": recall_at_k(rel, ranked, k),
            f"ndcg@{k}": ndcg_at_k(rel, ranked, k),
            f"hit_rate@{k}": hit_rate_at_k(rel, ranked, k),
            f"map@{k}": average_precision_at_k(rel, ranked, k),
            f"mrr@{k}": reciprocal_rank_at_k(rel, ranked, k),
            f"ild@{k}": intra_list_diversity(ranked[:k], sim_matrix, item_ids),
            f"novelty@{k}": novelty_at_k(
                ranked, item_counts, total_train_interactions, catalog_size, k=k
            ),
        }
    return per_user


def tune_adaptive_cold_start_on_validation(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    genre_matrix,
    sim_matrix,
    item_ids: Sequence[int],
    svd_params: Dict[str, Any],
    k_levels: Sequence[int] = COLD_START_LEVELS,
    k: int = 10,
    max_val_users: int = 100,
    positive_threshold: float = POSITIVE_RATING_THRESHOLD,
    random_state: int = SVD_RANDOM_STATE,
) -> Dict[str, Any]:
    """Tune adaptive cold-start variants exclusively on simulated validation prefixes.

    Uses only ``train_df`` and ``val_df`` (zero ``test_df`` access) across
    ``k_obs in k_levels`` to select hyperparameters for:
      - ``SVD-FoldIn`` (``reg_fold``)
      - ``Pop+Content`` (``w_cb_max``, ``tau_cb``)
      - ``Adaptive-Hybrid`` (``reg_fold``, ``w_cf_max``, ``w_cb_max``, ``tau_cf``, ``tau_cb``)
    """
    max_obs = max(k_levels)
    val_targets = extract_relevant_targets(val_df, positive_threshold=positive_threshold)
    ordered_train = train_df.sort_values(
        ["user_id", "timestamp", "item_id"], kind="mergesort"
    )
    user_train_groups = {
        int(uid): grp for uid, grp in ordered_train.groupby("user_id", sort=True)
    }

    val_users = [
        uid
        for uid in sorted(val_targets.keys())
        if uid in user_train_groups and len(user_train_groups[uid]) >= max_obs
    ][:max_val_users]
    if not val_users:
        raise ValueError("No eligible validation users for cold-start tuning")

    val_user_set = set(val_users)
    bg_df = ordered_train[~ordered_train["user_id"].isin(val_user_set)]
    bg_ts = _df_to_trainset(bg_df)
    bg_svd, _ = train_svd_model(
        trainset=bg_ts,
        n_factors=svd_params["n_factors"],
        n_epochs=svd_params["n_epochs"],
        reg_all=svd_params["reg_all"],
        random_state=random_state,
    )
    bg_pop = fit_popularity_baseline(trainset=bg_ts)
    bayes_map = bg_pop["bayesian_scores"]

    all_iids_list = [int(i) for i in item_ids]
    reg_grid = (1.0, 5.0, 10.0, 25.0, 50.0)

    # Precompute normalized candidate pool vectors per (k_obs, u) on validation users
    precomputed: Dict[int, Dict[int, Dict[str, Any]]] = {}
    for k_obs in k_levels:
        level_data: Dict[int, Dict[str, Any]] = {}
        for u in val_users:
            obs = [
                (int(r.item_id), float(r.rating))
                for r in user_train_groups[u].iloc[:k_obs].itertuples()
            ]
            obs_ids = {iid for iid, _ in obs}
            pool = [iid for iid in all_iids_list if iid not in obs_ids]
            pool_arr = np.asarray(pool, dtype=np.int64)
            pop_vec = _vec_normalize_01(
                np.asarray([float(bayes_map.get(iid, 0.0)) for iid in pool], dtype=np.float64)
            )
            k_pos = sum(1 for _, r in obs if float(r) >= float(positive_threshold))
            if k_pos > 0:
                cb_pairs = get_user_content_recommendations(
                    user_interactions=obs,
                    genre_matrix=genre_matrix,
                    item_ids=item_ids,
                    n=len(pool),
                    positive_threshold=positive_threshold,
                    exclude_rated=False,
                    candidate_items=pool,
                )
                cb_dict = normalize_score_dict({iid: float(sc) for iid, sc in cb_pairs})
                cb_vec = np.asarray([cb_dict.get(iid, 0.0) for iid in pool], dtype=np.float64)
            else:
                cb_vec = None

            cf_vecs: Dict[float, Optional[np.ndarray]] = {}
            if k_obs > 0 and obs:
                for reg_val in reg_grid:
                    cf_raw = score_svd_fold_in(
                        svd=bg_svd,
                        trainset=bg_ts,
                        user_ratings=obs,
                        candidate_items=pool,
                        reg=reg_val,
                    )
                    if cf_raw:
                        cf_norm = normalize_score_dict(cf_raw)
                        cf_vecs[reg_val] = np.asarray(
                            [cf_norm.get(iid, 0.0) for iid in pool], dtype=np.float64
                        )
                    else:
                        cf_vecs[reg_val] = None
            else:
                for reg_val in reg_grid:
                    cf_vecs[reg_val] = None

            level_data[u] = {
                "pool": pool_arr,
                "k_total": len(obs),
                "k_pos": k_pos,
                "pop_vec": pop_vec,
                "cb_vec": cb_vec,
                "cf_vecs": cf_vecs,
            }
        precomputed[int(k_obs)] = level_data

    def _score_combo(
        *,
        reg_fold: float,
        w_cf_max: float,
        w_cb_max: float,
        tau_cf: float,
        tau_cb: float,
    ) -> Tuple[float, Dict[int, float]]:
        ndcg_by_k: Dict[int, float] = {}
        for k_obs in k_levels:
            lvl_scores: List[float] = []
            for u in val_users:
                entry = precomputed[int(k_obs)][u]
                w_pop, w_cf, w_cb = compute_adaptive_weights(
                    k_total=entry["k_total"],
                    k_pos=entry["k_pos"],
                    w_cf_max=w_cf_max,
                    w_cb_max=w_cb_max,
                    tau_cf=tau_cf,
                    tau_cb=tau_cb,
                )

                cb_v = entry["cb_vec"]
                cf_v = entry["cf_vecs"][reg_fold]
                pop_v = entry["pop_vec"]

                eff_pop = w_pop
                eff_cf = w_cf if cf_v is not None else 0.0
                eff_cb = w_cb if cb_v is not None else 0.0
                w_sum = eff_pop + eff_cf + eff_cb
                if w_sum <= 0.0:
                    eff_pop, eff_cf, eff_cb = 1.0, 0.0, 0.0
                else:
                    eff_pop /= w_sum
                    eff_cf /= w_sum
                    eff_cb /= w_sum

                comb = eff_pop * pop_v
                if eff_cf > 0.0 and cf_v is not None:
                    comb = comb + eff_cf * cf_v
                if eff_cb > 0.0 and cb_v is not None:
                    comb = comb + eff_cb * cb_v

                top_idx = np.argsort(-comb, kind="mergesort")[:k]
                top_iids = entry["pool"][top_idx].tolist()
                lvl_scores.append(ndcg_at_k(val_targets[u], top_iids, k))
            ndcg_by_k[int(k_obs)] = float(np.mean(lvl_scores))
        macro_ndcg = float(np.mean(list(ndcg_by_k.values())))
        return macro_ndcg, ndcg_by_k

    # 1. Pure Popularity baseline reference on val cold-start
    pop_macro, pop_by_k = _score_combo(
        reg_fold=10.0, w_cf_max=0.0, w_cb_max=0.0, tau_cf=0.0, tau_cb=0.0
    )

    # 2. Regularized SVD User Fold-In tuning
    best_fold_score = -1.0
    best_fold_params: Dict[str, Any] = {}
    fold_trials = []
    for reg_val in reg_grid:
        macro, by_k = _score_combo(
            reg_fold=reg_val, w_cf_max=1.0, w_cb_max=0.0, tau_cf=0.0, tau_cb=0.0
        )
        fold_trials.append({"reg_fold": reg_val, "macro_val_ndcg@10": macro, "by_k": by_k})
        if macro > best_fold_score:
            best_fold_score = macro
            best_fold_params = {
                "reg_fold": reg_val,
                "w_cf_max": 1.0,
                "w_cb_max": 0.0,
                "tau_cf": 0.0,
                "tau_cb": 0.0,
                "val_macro_ndcg@10": macro,
                "val_ndcg@10_by_k": by_k,
            }

    # 3. Popularity + Content-Based tuning
    best_pc_score = -1.0
    best_pc_params: Dict[str, Any] = {}
    pc_trials = []
    for w_cb_max in (0.10, 0.20, 0.35, 0.50):
        for tau_cb in (1.0, 2.0, 4.0):
            macro, by_k = _score_combo(
                reg_fold=10.0, w_cf_max=0.0, w_cb_max=w_cb_max, tau_cf=0.0, tau_cb=tau_cb
            )
            pc_trials.append(
                {"w_cb_max": w_cb_max, "tau_cb": tau_cb, "macro_val_ndcg@10": macro}
            )
            if macro > best_pc_score:
                best_pc_score = macro
                best_pc_params = {
                    "reg_fold": 10.0,
                    "w_cf_max": 0.0,
                    "w_cb_max": w_cb_max,
                    "tau_cf": 0.0,
                    "tau_cb": tau_cb,
                    "val_macro_ndcg@10": macro,
                    "val_ndcg@10_by_k": by_k,
                }

    # 4. History-dependent Adaptive Hybrid tuning (reg_fold, w_cf_max, w_cb_max, tau_cf, tau_cb)
    best_adap_score = -1.0
    best_adap_params: Dict[str, Any] = {}
    adap_trials = []
    for reg_val in (5.0, 10.0, 25.0):
        for w_cf_max in (0.20, 0.40, 0.65):
            for w_cb_max in (0.10, 0.20, 0.35):
                if (w_cf_max + w_cb_max) > 1.0:
                    continue
                for tau_cf in (5.0, 10.0, 20.0):
                    for tau_cb in (1.0, 3.0):
                        macro, by_k = _score_combo(
                            reg_fold=reg_val,
                            w_cf_max=w_cf_max,
                            w_cb_max=w_cb_max,
                            tau_cf=tau_cf,
                            tau_cb=tau_cb,
                        )
                        adap_trials.append(
                            {
                                "reg_fold": reg_val,
                                "w_cf_max": w_cf_max,
                                "w_cb_max": w_cb_max,
                                "tau_cf": tau_cf,
                                "tau_cb": tau_cb,
                                "macro_val_ndcg@10": macro,
                            }
                        )
                        if macro > best_adap_score:
                            best_adap_score = macro
                            best_adap_params = {
                                "reg_fold": reg_val,
                                "w_cf_max": w_cf_max,
                                "w_cb_max": w_cb_max,
                                "tau_cf": tau_cf,
                                "tau_cb": tau_cb,
                                "val_macro_ndcg@10": macro,
                                "val_ndcg@10_by_k": by_k,
                            }

    return {
        "n_val_users": len(val_users),
        "k_levels": [int(x) for x in k_levels],
        "val_pop_macro_ndcg@10": pop_macro,
        "val_pop_by_k": pop_by_k,
        "svd_fold_in": best_fold_params,
        "pop_content": best_pc_params,
        "adaptive_hybrid": best_adap_params,
        "fold_trials": fold_trials,
        "pop_content_trials": pc_trials,
        "n_adaptive_trials": len(adap_trials),
    }


def evaluate_controlled_cold_start(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    genre_matrix,
    sim_matrix,
    item_ids: Sequence[int],
    svd_params: Dict[str, Any],
    hybrid_alpha: float = 0.5,
    k_levels: Sequence[int] = COLD_START_LEVELS,
    k: int = 10,
    max_eval_users: int = 50,
    positive_threshold: float = POSITIVE_RATING_THRESHOLD,
    random_state: int = SVD_RANDOM_STATE,
    val_df: Optional[pd.DataFrame] = None,
    mmr_lambda: Optional[float] = None,
    candidate_pool_size: int = 20,
    item_details: Optional[Dict[int, Dict[str, Any]]] = None,
    adaptive_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Controlled cold-start evaluation with 0, 1, 3, and 5 observed interactions.

    Uses identical held-out test targets across every cold-start level and across
    all compared methods (Popularity, SVD, Content-Profile, Hybrid, and optional MMR).
    Excludes both ``observed[:k_obs]`` and ``val_df`` items from candidate pools
    consistently with full-cohort evaluation while ensuring hidden interactions
    (``train[k_obs:]``, ``val_df``, ``test_df``) never influence collaborative factors,
    popularity counts, content profiles, hybrid scores, or LLM prompt contexts.
    """
    max_obs = max(k_levels)
    test_targets = extract_relevant_targets(test_df, positive_threshold=positive_threshold)

    ordered_train = train_df.sort_values(
        ["user_id", "timestamp", "item_id"], kind="mergesort"
    )
    user_train_groups = {
        int(uid): grp for uid, grp in ordered_train.groupby("user_id", sort=True)
    }

    val_items_by_user: Dict[int, Set[int]] = defaultdict(set)
    if val_df is not None and not val_df.empty:
        for row in val_df.itertuples():
            val_items_by_user[int(row.user_id)].add(int(row.item_id))

    all_test_items_by_user: Dict[int, Set[int]] = defaultdict(set)
    if test_df is not None and not test_df.empty:
        for row in test_df.itertuples():
            all_test_items_by_user[int(row.user_id)].add(int(row.item_id))

    eligible_users = [
        uid
        for uid in sorted(test_targets.keys())
        if uid in user_train_groups and len(user_train_groups[uid]) >= max_obs
    ]
    eval_users = eligible_users[:max_eval_users]
    if not eval_users:
        raise ValueError("No eligible users found for controlled cold-start evaluation")

    # Identical held-out evaluation targets across all levels & methods
    held_out_targets = {u: set(test_targets[u]) for u in eval_users}
    eval_user_set = set(eval_users)
    background_df = ordered_train[~ordered_train["user_id"].isin(eval_user_set)]
    all_items = set(int(i) for i in item_ids)
    details = item_details if item_details is not None else load_item_details()

    results_by_level: Dict[int, Dict[str, Dict[str, float]]] = {}
    cis_by_level: Dict[int, Dict[str, Dict[str, Dict[str, float]]]] = {}
    paired_comparisons_rows: List[Dict[str, Any]] = []
    isolation_audit: Dict[int, Dict[str, Any]] = {}

    for k_obs in k_levels:
        if k_obs > 0:
            prefix_parts = [user_train_groups[u].iloc[:k_obs] for u in eval_users]
            level_train_df = pd.concat([background_df] + prefix_parts, ignore_index=True)
        else:
            level_train_df = background_df.copy()

        # Verify hidden train_df[k_obs:] rows for eval_users are completely absent
        hidden_train_parts = [user_train_groups[u].iloc[k_obs:] for u in eval_users]
        hidden_train_df = (
            pd.concat(hidden_train_parts, ignore_index=True)
            if hidden_train_parts
            else ordered_train.iloc[0:0]
        )

        level_trainset = _df_to_trainset(level_train_df)
        svd, _ = train_svd_model(
            trainset=level_trainset,
            n_factors=svd_params["n_factors"],
            n_epochs=svd_params["n_epochs"],
            reg_all=svd_params["reg_all"],
            random_state=random_state,
        )
        pop_model = fit_popularity_baseline(trainset=level_trainset)

        observed_by_user: Dict[int, List[Tuple[int, float]]] = {
            u: [
                (int(r.item_id), float(r.rating))
                for r in user_train_groups[u].iloc[:k_obs].itertuples()
            ]
            for u in eval_users
        }

        # Verify collaborative/popularity/content/prompt isolation for every cold-start user
        forbidden_parts = [hidden_train_df]
        if val_df is not None and not val_df.empty:
            forbidden_parts.append(val_df)
        forbidden_val_and_hidden_df = pd.concat(forbidden_parts, ignore_index=True) if forbidden_parts else hidden_train_df

        for u in eval_users:
            obs_ids = {iid for iid, _ in observed_by_user[u]}
            hidden_ids_u = set(int(x) for x in user_train_groups[u].iloc[k_obs:]["item_id"].tolist())
            val_ids_u = val_items_by_user.get(u, set())
            test_ids_u = all_test_items_by_user.get(u, set())
            all_hidden_u = hidden_ids_u | val_ids_u | test_ids_u

            assert obs_ids.isdisjoint(all_hidden_u), f"Cold-start leakage detected for user {u}"

            # 1. Trainset seen by SVD & popularity must contain ONLY obs_ids for eval user u
            try:
                inner_u = level_trainset.to_inner_uid(u)
                ts_items_u = {int(level_trainset.to_raw_iid(ii)) for ii, _ in level_trainset.ur[inner_u]}
            except ValueError:
                ts_items_u = set()
            assert ts_items_u == obs_ids, f"Trainset interaction mismatch for user {u}"
            assert ts_items_u.isdisjoint(all_hidden_u), f"Hidden items leaked into SVD/pop trainset for user {u}"

            # 2. LLM prompt builder must include 0 hidden interactions
            max_obs_ts = (
                int(user_train_groups[u].iloc[:k_obs]["timestamp"].max())
                if k_obs > 0
                else None
            )
            prompt_ctx = build_safe_user_prompt_context(
                user_id=u,
                train_df=level_train_df,
                item_details=details,
                val_df=forbidden_val_and_hidden_df,
                test_df=test_df,
                max_timestamp=max_obs_ts,
                positive_threshold=positive_threshold,
            )
            prompt_ids = {m["item_id"] for m in prompt_ctx["positive_history"]}
            assert prompt_ids.issubset(obs_ids)
            assert prompt_ids.isdisjoint(all_hidden_u)

        pop_recs: Dict[int, List[int]] = {}
        svd_recs: Dict[int, List[int]] = {}
        cb_recs: Dict[int, List[int]] = {}
        hyb_recs: Dict[int, List[int]] = {}
        mmr_recs: Dict[int, List[int]] = {}
        pc_recs: Dict[int, List[int]] = {}
        fold_recs: Dict[int, List[int]] = {}
        adap_recs: Dict[int, List[int]] = {}

        for u in eval_users:
            obs_interactions = observed_by_user[u]
            obs_ids = {iid for iid, _ in obs_interactions}
            val_ids_u = val_items_by_user.get(u, set())
            excluded_pool_ids = obs_ids | val_ids_u
            candidate_pool = [iid for iid in item_ids if int(iid) not in excluded_pool_ids]

            pop_recs[u] = [
                iid
                for iid, _ in get_popularity_recommendations(
                    pop_model,
                    user_id=u,
                    trainset=level_trainset,
                    n=k,
                    exclude_rated=False,
                    candidate_items=candidate_pool,
                )
            ]
            svd_recs[u] = [
                iid
                for iid, _ in get_top_n_predictions(
                    svd,
                    level_trainset,
                    n=k,
                    user_ids=[u],
                    exclude_rated=False,
                    candidate_items=candidate_pool,
                )[u]
            ]
            cb_recs[u] = [
                iid
                for iid, _ in get_user_content_recommendations(
                    obs_interactions,
                    genre_matrix,
                    item_ids,
                    n=k,
                    positive_threshold=positive_threshold,
                    exclude_rated=False,
                    candidate_items=candidate_pool,
                )
            ]
            hyb_pool = hybrid_recommendations(
                user_id=u,
                svd=svd,
                trainset=level_trainset,
                genre_matrix=genre_matrix,
                sim_matrix=sim_matrix,
                item_ids=item_ids,
                user_interactions=obs_interactions,
                popularity_model=pop_model,
                positive_threshold=positive_threshold,
                alpha=hybrid_alpha,
                weighting="alpha",
                exclude_rated=False,
                candidate_items=candidate_pool,
                n=max(k, candidate_pool_size),
            )
            hyb_recs[u] = [iid for iid, _ in hyb_pool[:k]]
            if mmr_lambda is not None:
                mmr_recs[u] = [
                    iid
                    for iid, _ in mmr_rerank(
                        hyb_pool,
                        sim_matrix=sim_matrix,
                        item_ids=item_ids,
                        n=k,
                        lambda_param=mmr_lambda,
                        known_item_ids=all_items,
                    )
                ]

            recs_to_check = [pop_recs[u], svd_recs[u], cb_recs[u], hyb_recs[u]]
            if mmr_lambda is not None:
                recs_to_check.append(mmr_recs[u])

            if adaptive_config is not None:
                pc_cfg = adaptive_config["pop_content"]
                fold_cfg = adaptive_config["svd_fold_in"]
                adap_cfg = adaptive_config["adaptive_hybrid"]

                pc_recs[u] = [
                    iid
                    for iid, _ in adaptive_hybrid_recommendations(
                        user_id=u,
                        svd=svd,
                        trainset=level_trainset,
                        genre_matrix=genre_matrix,
                        sim_matrix=sim_matrix,
                        item_ids=item_ids,
                        user_interactions=obs_interactions,
                        popularity_model=pop_model,
                        positive_threshold=positive_threshold,
                        reg_fold=pc_cfg["reg_fold"],
                        tau_cf=pc_cfg["tau_cf"],
                        tau_cb=pc_cfg["tau_cb"],
                        w_cf_max=pc_cfg["w_cf_max"],
                        w_cb_max=pc_cfg["w_cb_max"],
                        exclude_rated=False,
                        candidate_items=candidate_pool,
                        n=k,
                    )
                ]
                fold_recs[u] = [
                    iid
                    for iid, _ in adaptive_hybrid_recommendations(
                        user_id=u,
                        svd=svd,
                        trainset=level_trainset,
                        genre_matrix=genre_matrix,
                        sim_matrix=sim_matrix,
                        item_ids=item_ids,
                        user_interactions=obs_interactions,
                        popularity_model=pop_model,
                        positive_threshold=positive_threshold,
                        reg_fold=fold_cfg["reg_fold"],
                        tau_cf=fold_cfg["tau_cf"],
                        tau_cb=fold_cfg["tau_cb"],
                        w_cf_max=fold_cfg["w_cf_max"],
                        w_cb_max=fold_cfg["w_cb_max"],
                        exclude_rated=False,
                        candidate_items=candidate_pool,
                        n=k,
                    )
                ]
                adap_recs[u] = [
                    iid
                    for iid, _ in adaptive_hybrid_recommendations(
                        user_id=u,
                        svd=svd,
                        trainset=level_trainset,
                        genre_matrix=genre_matrix,
                        sim_matrix=sim_matrix,
                        item_ids=item_ids,
                        user_interactions=obs_interactions,
                        popularity_model=pop_model,
                        positive_threshold=positive_threshold,
                        reg_fold=adap_cfg["reg_fold"],
                        tau_cf=adap_cfg["tau_cf"],
                        tau_cb=adap_cfg["tau_cb"],
                        w_cf_max=adap_cfg["w_cf_max"],
                        w_cb_max=adap_cfg["w_cb_max"],
                        exclude_rated=False,
                        candidate_items=candidate_pool,
                        n=k,
                    )
                ]
                recs_to_check.extend([pc_recs[u], fold_recs[u], adap_recs[u]])

            for method_recs in recs_to_check:
                assert excluded_pool_ids.isdisjoint(set(method_recs)), (
                    f"Observed or validation item recommended at k_obs={k_obs} for user {u}"
                )

        lvl_counts = pop_model["item_counts"]
        lvl_total = int(len(level_train_df))
        method_recs_map: Dict[str, Dict[int, List[int]]] = {
            "Popularity": pop_recs,
            "SVD": svd_recs,
            "Content-Profile": cb_recs,
            "Hybrid": hyb_recs,
        }
        if mmr_lambda is not None:
            method_recs_map["Hybrid+MMR"] = mmr_recs
        if adaptive_config is not None:
            method_recs_map["Pop+Content"] = pc_recs
            method_recs_map["SVD-FoldIn"] = fold_recs
            method_recs_map["Adaptive-Hybrid"] = adap_recs

        level_metrics: Dict[str, Dict[str, float]] = {}
        level_cis: Dict[str, Dict[str, Dict[str, float]]] = {}
        per_user_level: Dict[str, Dict[int, Dict[str, float]]] = {}

        for m_name, r_map in method_recs_map.items():
            level_metrics[m_name] = evaluate_recommendations(
                held_out_targets, r_map, k=k, all_items=all_items,
                sim_matrix=sim_matrix, item_ids=item_ids,
                item_counts=lvl_counts, total_train_interactions=lvl_total,
            )
            pu_m = _compute_per_user_cold_start_metrics(
                eval_users,
                held_out_targets,
                r_map,
                k=k,
                sim_matrix=sim_matrix,
                item_ids=item_ids,
                item_counts=lvl_counts,
                total_train_interactions=lvl_total,
                catalog_size=len(all_items),
            )
            per_user_level[m_name] = pu_m
            level_cis[m_name] = {
                metric_key: bootstrap_mean_ci(
                    [pu_m[u][metric_key] for u in eval_users],
                    n_bootstrap=2000,
                    seed=random_state,
                )
                for metric_key in (f"precision@{k}", f"recall@{k}", f"ndcg@{k}", f"hit_rate@{k}", f"mrr@{k}", f"ild@{k}", f"novelty@{k}")
            }

        if adaptive_config is not None:
            pairs = [
                ("Popularity", "Adaptive-Hybrid"),
                ("SVD", "Adaptive-Hybrid"),
                ("Hybrid", "Adaptive-Hybrid"),
                ("Pop+Content", "Adaptive-Hybrid"),
                ("SVD-FoldIn", "Adaptive-Hybrid"),
                ("Popularity", "Pop+Content"),
                ("SVD", "SVD-FoldIn"),
            ]
            if "Hybrid+MMR" in per_user_level:
                pairs.append(("Hybrid+MMR", "Adaptive-Hybrid"))
            comp_rows = run_paired_comparisons(
                per_user_level,
                pairs,
                [f"precision@{k}", f"recall@{k}", f"ndcg@{k}", f"ild@{k}"],
                n_bootstrap=2000,
                seed=random_state,
            )
            for row in comp_rows:
                paired_comparisons_rows.append({"k_obs": int(k_obs), **row})

        results_by_level[int(k_obs)] = level_metrics
        cis_by_level[int(k_obs)] = level_cis
        isolation_audit[int(k_obs)] = {
            "n_level_train_rows": lvl_total,
            "val_items_excluded": val_df is not None and not val_df.empty,
            "hidden_train_leakage_checked": True,
            "llm_prompt_leakage_checked": True,
        }

    return {
        "n_eval_users": len(eval_users),
        "eval_users": eval_users,
        "held_out_target_counts": {u: len(held_out_targets[u]) for u in eval_users},
        "k": k,
        "val_items_excluded": val_df is not None and not val_df.empty,
        "isolation_audit": isolation_audit,
        "levels": results_by_level,
        "cis_by_level": cis_by_level,
        "paired_comparisons": paired_comparisons_rows,
    }


def _history_summary_stats(lengths: Sequence[int]) -> Dict[str, float]:
    """Compute descriptive statistics for observed training history lengths."""
    if not lengths:
        return {"count": 0, "min": 0.0, "q25": 0.0, "median": 0.0, "q75": 0.0, "max": 0.0, "mean": 0.0}
    arr = np.asarray(lengths, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "q25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "q75": float(np.percentile(arr, 75)),
        "max": float(np.max(arr)),
        "mean": round(float(np.mean(arr)), 4),
    }


def sample_stratified_users(
    eligible_users: Sequence[int],
    train_hist_counts: Dict[int, int],
    n_users: Optional[int],
    *,
    seed: int = 42,
    n_strata: int = 4,
    method: str = "stratified_random",
) -> Tuple[List[int], Dict[str, Any]]:
    """Select an evaluation subset reproducibly with optional history-length stratification.

    Uses only observed training interaction counts (zero validation/test leakage).
    """
    population = sorted(int(u) for u in eligible_users)
    pop_size = len(population)
    pop_lengths = [int(train_hist_counts.get(u, 0)) for u in population]

    if n_users is None or int(n_users) >= pop_size:
        selected = list(population)
        info = {
            "sampling_method": "full_population" if n_users is None else method,
            "seed": int(seed),
            "stratification_variable": "observed_train_history_length",
            "n_strata": 1,
            "population_size": pop_size,
            "sample_size": len(selected),
            "population_history_stats": _history_summary_stats(pop_lengths),
            "sample_history_stats": _history_summary_stats(pop_lengths),
            "strata": [],
            "selected_user_ids": selected,
        }
        return selected, info

    target_n = max(1, int(n_users))
    rng = random.Random(int(seed))

    if method == "first_sorted":
        selected = population[:target_n]
        sel_lengths = [int(train_hist_counts.get(u, 0)) for u in selected]
        info = {
            "sampling_method": "first_sorted",
            "seed": int(seed),
            "stratification_variable": None,
            "n_strata": 1,
            "population_size": pop_size,
            "sample_size": len(selected),
            "population_history_stats": _history_summary_stats(pop_lengths),
            "sample_history_stats": _history_summary_stats(sel_lengths),
            "strata": [],
            "selected_user_ids": selected,
        }
        return selected, info

    if method == "random":
        selected = sorted(rng.sample(population, target_n))
        sel_lengths = [int(train_hist_counts.get(u, 0)) for u in selected]
        info = {
            "sampling_method": "random",
            "seed": int(seed),
            "stratification_variable": None,
            "n_strata": 1,
            "population_size": pop_size,
            "sample_size": len(selected),
            "population_history_stats": _history_summary_stats(pop_lengths),
            "sample_history_stats": _history_summary_stats(sel_lengths),
            "strata": [],
            "selected_user_ids": selected,
        }
        return selected, info

    if method != "stratified_random":
        raise ValueError(f"Unsupported user sampling method: {method!r}")

    effective_strata = max(1, min(int(n_strata), target_n, pop_size))
    ordered_by_len = sorted(population, key=lambda uid: (int(train_hist_counts.get(uid, 0)), uid))
    bins = [list(chunk) for chunk in np.array_split(ordered_by_len, effective_strata) if len(chunk) > 0]

    # Proportional Hamilton apportionment across quantile strata
    raw_quotas = [target_n * len(b) / pop_size for b in bins]
    quotas = [min(len(b), int(q)) for b, q in zip(bins, raw_quotas)]
    remainder = target_n - sum(quotas)
    if remainder > 0:
        order = sorted(
            range(len(bins)),
            key=lambda idx: (-(raw_quotas[idx] - quotas[idx]), idx),
        )
        for idx in order:
            if remainder <= 0:
                break
            if quotas[idx] < len(bins[idx]):
                quotas[idx] += 1
                remainder -= 1

    selected_all: List[int] = []
    strata_summary: List[Dict[str, Any]] = []
    for s_idx, (stratum_users_raw, q_n) in enumerate(zip(bins, quotas), start=1):
        stratum_users = [int(u) for u in stratum_users_raw]
        stratum_lens = [int(train_hist_counts.get(u, 0)) for u in stratum_users]
        sampled = sorted(rng.sample(stratum_users, q_n))
        selected_all.extend(sampled)
        strata_summary.append(
            {
                "stratum": s_idx,
                "train_history_min": int(min(stratum_lens)),
                "train_history_max": int(max(stratum_lens)),
                "population_count": len(stratum_users),
                "sample_count": len(sampled),
                "sample_history_mean": round(
                    float(np.mean([int(train_hist_counts.get(u, 0)) for u in sampled])), 2
                ) if sampled else 0.0,
            }
        )

    selected_sorted = sorted(selected_all)
    sel_lengths = [int(train_hist_counts.get(u, 0)) for u in selected_sorted]
    info = {
        "sampling_method": "stratified_random",
        "seed": int(seed),
        "stratification_variable": "observed_train_history_length",
        "n_strata": len(bins),
        "population_size": pop_size,
        "sample_size": len(selected_sorted),
        "population_history_stats": _history_summary_stats(pop_lengths),
        "sample_history_stats": _history_summary_stats(sel_lengths),
        "strata": strata_summary,
        "selected_user_ids": selected_sorted,
    }
    return selected_sorted, info
