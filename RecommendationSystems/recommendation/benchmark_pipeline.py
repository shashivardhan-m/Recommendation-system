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
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import pandas as pd
from surprise import Dataset, Reader

from .collaborative import get_top_n_predictions, train_svd_model
from .config import COLD_START_LEVELS, POSITIVE_RATING_THRESHOLD, SVD_RANDOM_STATE
from .content_based import compute_content_features, get_user_content_recommendations
from .data_loader import ML100KLoader
from .evaluator import evaluate_recommendations
from .hybrid import hybrid_recommendations
from .popularity import fit_popularity_baseline, get_popularity_recommendations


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
    max_val_users: int = 100,
    svd_grid: Optional[Sequence[Dict[str, Any]]] = None,
    alpha_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    positive_threshold: float = POSITIVE_RATING_THRESHOLD,
    random_state: int = SVD_RANDOM_STATE,
) -> Dict[str, Any]:
    """Tune SVD hyperparameters and hybrid alpha exclusively on validation data."""
    if svd_grid is None:
        svd_grid = (
            {"n_factors": 20, "n_epochs": 15, "reg_all": 0.02},
            {"n_factors": 50, "n_epochs": 20, "reg_all": 0.02},
            {"n_factors": 50, "n_epochs": 20, "reg_all": 0.05},
        )

    trainset = _df_to_trainset(train_df)
    val_targets = extract_relevant_targets(val_df, positive_threshold=positive_threshold)
    eval_users = sorted(val_targets.keys())[:max_val_users]
    eval_gt = {u: val_targets[u] for u in eval_users}
    all_items = set(int(i) for i in item_ids)

    best_svd_cfg = None
    best_svd_model = None
    best_svd_score = (-1.0, -1.0)
    svd_history: List[Dict[str, Any]] = []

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
        if score > best_svd_score:
            best_svd_score = score
            best_svd_cfg = dict(cfg)
            best_svd_model = svd

    pop_model = fit_popularity_baseline(trainset=trainset)
    best_alpha = 0.5
    best_hybrid_score = (-1.0, -1.0)
    alpha_history: List[Dict[str, Any]] = []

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
        if score > best_hybrid_score:
            best_hybrid_score = score
            best_alpha = float(alpha)

    return {
        "best_svd_params": best_svd_cfg,
        "best_alpha": best_alpha,
        "svd_tuning_history": svd_history,
        "alpha_tuning_history": alpha_history,
        "n_val_users_evaluated": len(eval_users),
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
) -> Dict[str, Any]:
    """Controlled cold-start evaluation with 0, 1, 3, and 5 observed interactions.

    Uses identical held-out test targets across every cold-start level and across
    all compared methods (Popularity, SVD, Content-Profile, Hybrid).
    """
    max_obs = max(k_levels)
    test_targets = extract_relevant_targets(test_df, positive_threshold=positive_threshold)

    ordered_train = train_df.sort_values(
        ["user_id", "timestamp", "item_id"], kind="mergesort"
    )
    user_train_groups = {
        int(uid): grp for uid, grp in ordered_train.groupby("user_id", sort=True)
    }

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

    results_by_level: Dict[int, Dict[str, Dict[str, float]]] = {}

    for k_obs in k_levels:
        if k_obs > 0:
            prefix_parts = [user_train_groups[u].iloc[:k_obs] for u in eval_users]
            level_train_df = pd.concat([background_df] + prefix_parts, ignore_index=True)
        else:
            level_train_df = background_df.copy()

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

        # Enforce zero overlap between observed prefix and held-out test targets
        for u in eval_users:
            obs_ids = {iid for iid, _ in observed_by_user[u]}
            assert obs_ids.isdisjoint(held_out_targets[u]), "Cold-start leakage detected"

        pop_recs: Dict[int, List[int]] = {}
        svd_recs: Dict[int, List[int]] = {}
        cb_recs: Dict[int, List[int]] = {}
        hyb_recs: Dict[int, List[int]] = {}

        raw_svd_preds = get_top_n_predictions(svd, level_trainset, n=k, user_ids=eval_users)

        for u in eval_users:
            obs_interactions = observed_by_user[u]
            obs_ids = {iid for iid, _ in obs_interactions}

            pop_recs[u] = [
                iid
                for iid, _ in get_popularity_recommendations(
                    pop_model, user_id=u, trainset=level_trainset, n=k
                )
            ]
            svd_recs[u] = [iid for iid, _ in raw_svd_preds[u]]
            cb_recs[u] = [
                iid
                for iid, _ in get_user_content_recommendations(
                    obs_interactions,
                    genre_matrix,
                    item_ids,
                    n=k,
                    positive_threshold=positive_threshold,
                    exclude_rated=True,
                )
            ]
            hyb_recs[u] = [
                iid
                for iid, _ in hybrid_recommendations(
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
                    n=k,
                )
            ]

            for method_recs in (pop_recs[u], svd_recs[u], cb_recs[u], hyb_recs[u]):
                assert obs_ids.isdisjoint(set(method_recs)), "Observed item recommended"

        results_by_level[int(k_obs)] = {
            "Popularity": evaluate_recommendations(held_out_targets, pop_recs, k=k, all_items=all_items),
            "SVD": evaluate_recommendations(held_out_targets, svd_recs, k=k, all_items=all_items),
            "Content-Profile": evaluate_recommendations(held_out_targets, cb_recs, k=k, all_items=all_items),
            "Hybrid": evaluate_recommendations(held_out_targets, hyb_recs, k=k, all_items=all_items),
        }

    return {
        "n_eval_users": len(eval_users),
        "eval_users": eval_users,
        "held_out_target_counts": {u: len(held_out_targets[u]) for u in eval_users},
        "k": k,
        "levels": results_by_level,
    }
