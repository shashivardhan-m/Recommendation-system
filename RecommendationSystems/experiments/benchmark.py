"""Reproducible offline MovieLens 100K benchmark (70/15/15 split + val tuning + cold-start)."""

import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from recommendation.benchmark_pipeline import (
    evaluate_controlled_cold_start,
    extract_relevant_targets,
    tune_hyperparameters_on_validation,
)
from recommendation.collaborative import get_top_n_predictions, train_svd_model
from recommendation.config import CONFIG, POSITIVE_RATING_THRESHOLD, validate_config
from recommendation.content_based import compute_content_features, get_user_content_recommendations
from recommendation.data_loader import get_dataset_info, load_ml100k
from recommendation.diversity import intra_list_diversity
from recommendation.evaluator import evaluate_recommendations
from recommendation.hybrid import hybrid_recommendations
from recommendation.popularity import fit_popularity_baseline, get_popularity_recommendations


def run_experiment(max_users: int = 100, k: int = 10):
    assert validate_config(), "Invalid configuration"
    info = get_dataset_info()

    loader = load_ml100k()
    trainset, _, _ = loader.split_train_val_test()
    genre_matrix, sim_matrix, item_ids, _, _ = compute_content_features()
    all_items = set(item_ids)

    print("MovieLens 100K Reproducible Benchmark (70/15/15 Chronological Split)")
    print(f"Dataset: {info['name']} | License: {info['license']}")
    print(
        f"Splits -> train={loader.split_stats['splits']['train']['n_ratings']}, "
        f"val={loader.split_stats['splits']['val']['n_ratings']}, "
        f"test={loader.split_stats['splits']['test']['n_ratings']}"
    )

    # 1. Tune hyperparameters exclusively on validation split
    tuning = tune_hyperparameters_on_validation(
        loader.train_df,
        loader.val_df,
        genre_matrix,
        sim_matrix,
        item_ids,
        k=k,
        max_val_users=max_users,
        positive_threshold=POSITIVE_RATING_THRESHOLD,
    )
    best_svd = tuning["best_svd_params"]
    best_alpha = tuning["best_alpha"]
    print(f"Validation-tuned SVD params: {best_svd}, hybrid alpha: {best_alpha}\n")

    # 2. Final isolated test evaluation (trained exclusively on train_df)
    svd, _ = train_svd_model(
        trainset=trainset,
        n_factors=best_svd["n_factors"],
        n_epochs=best_svd["n_epochs"],
        reg_all=best_svd["reg_all"],
        random_state=CONFIG["svd_random_state"],
    )
    pop_model = fit_popularity_baseline(trainset=trainset)

    test_gt = extract_relevant_targets(loader.test_df, positive_threshold=POSITIVE_RATING_THRESHOLD)
    eval_users = sorted(test_gt.keys())[:max_users]
    eval_gt = {u: test_gt[u] for u in eval_users}

    # Exclude both train and val observed items from test candidates
    seen_by_user = {}
    for df in (loader.train_df, loader.val_df):
        for row in df.itertuples():
            seen_by_user.setdefault(int(row.user_id), set()).add(int(row.item_id))

    pop_recs, svd_recs, cb_recs, hyb_recs, mmr_recs = {}, {}, {}, {}, {}
    for u in eval_users:
        cand_pool = [iid for iid in item_ids if iid not in seen_by_user.get(u, set())]
        pop_recs[u] = [
            iid
            for iid, _ in get_popularity_recommendations(
                pop_model, user_id=u, trainset=trainset, n=k, candidate_items=cand_pool
            )
        ]
        svd_recs[u] = [
            iid
            for iid, _ in get_top_n_predictions(
                svd, trainset, n=k, user_ids=[u], candidate_items=cand_pool
            )[u]
        ]
        hist = loader.get_user_interactions(u, trainset=trainset)
        cb_recs[u] = [
            iid
            for iid, _ in get_user_content_recommendations(
                hist,
                genre_matrix,
                item_ids,
                n=k,
                positive_threshold=POSITIVE_RATING_THRESHOLD,
                candidate_items=cand_pool,
            )
        ]
        hyb_recs[u] = [
            iid
            for iid, _ in hybrid_recommendations(
                user_id=u,
                svd=svd,
                trainset=trainset,
                genre_matrix=genre_matrix,
                sim_matrix=sim_matrix,
                item_ids=item_ids,
                popularity_model=pop_model,
                positive_threshold=POSITIVE_RATING_THRESHOLD,
                alpha=best_alpha,
                weighting="alpha",
                candidate_items=cand_pool,
                n=k,
            )
        ]
        mmr_recs[u] = [
            iid
            for iid, _ in hybrid_recommendations(
                user_id=u,
                svd=svd,
                trainset=trainset,
                genre_matrix=genre_matrix,
                sim_matrix=sim_matrix,
                item_ids=item_ids,
                popularity_model=pop_model,
                positive_threshold=POSITIVE_RATING_THRESHOLD,
                alpha=best_alpha,
                weighting="alpha",
                mmr_lambda=CONFIG["mmr_lambda"],
                candidate_items=cand_pool,
                n=k,
            )
        ]

    print(f"Final Isolated Test Evaluation (N={len(eval_users)} users, K={k}, relevance >= 4)")
    header = f"{'Model':<18} {'P@10':>8} {'R@10':>8} {'NDCG@10':>9} {'Cov(%)':>8} {'ILD':>8}"
    print(header)
    print("-" * len(header))
    for name, recs_map in (
        ("Popularity", pop_recs),
        ("SVD", svd_recs),
        ("Content-Profile", cb_recs),
        ("Hybrid", hyb_recs),
        ("Hybrid + MMR", mmr_recs),
    ):
        m = evaluate_recommendations(eval_gt, recs_map, k=k, all_items=all_items)
        avg_ild = sum(
            intra_list_diversity(recs_map[u], sim_matrix, item_ids) for u in eval_users
        ) / len(eval_users)
        print(
            f"{name:<18} {m['precision_at_k']:>8.4f} {m['recall_at_k']:>8.4f} "
            f"{m['ndcg_at_k']:>9.4f} {m['catalog_coverage']:>8.2f} {avg_ild:>8.4f}"
        )

    # 3. Controlled Cold-Start Evaluation (0, 1, 3, 5 observed interactions)
    cold_start = evaluate_controlled_cold_start(
        loader.train_df,
        loader.test_df,
        genre_matrix,
        sim_matrix,
        item_ids,
        svd_params=best_svd,
        hybrid_alpha=best_alpha,
        k_levels=(0, 1, 3, 5),
        k=k,
        max_eval_users=50,
    )
    print(f"\nControlled Cold-Start Evaluation (N={cold_start['n_eval_users']} identical users & targets)")
    for k_obs, methods in cold_start["levels"].items():
        print(f"  k_obs={k_obs}:")
        for mname, m in methods.items():
            print(
                f"    {mname:<16} P@10={m['precision_at_k']:.4f} "
                f"R@10={m['recall_at_k']:.4f} NDCG@10={m['ndcg_at_k']:.4f}"
            )

    meta_path = loader.save_split_metadata(
        extra_metadata={
            "validation_tuning": {
                "best_svd_params": best_svd,
                "best_alpha": best_alpha,
                "n_val_users_evaluated": tuning["n_val_users_evaluated"],
            },
            "cold_start_eval_users": cold_start["n_eval_users"],
        }
    )
    print(f"\nSaved split metadata & fingerprints to: {meta_path}")


if __name__ == "__main__":
    run_experiment()
