#!/usr/bin/env python3
"""
Reproducible Experimental Evaluation Framework CLI.

Compares six recommendation methods on MovieLens 100K (70/15/15 chronological split):
  M1: Popularity baseline
  M2: SVD collaborative filtering
  M3: Content-based filtering (19-genre positive user profile)
  M4: SVD + content-based hybrid
  M5: Hybrid + MMR reranking (on identical M4 candidate pool)
  M6: Hybrid + Gemini reranking (on identical M4 candidate pool; budget-capped)
"""

import argparse
from collections import defaultdict
import csv
import json
import logging
import os
import random
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# Ensure writable Matplotlib cache directory before importing matplotlib
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "mpl_recsys_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from recommendation.benchmark_pipeline import (
    _df_to_trainset,
    extract_relevant_targets,
)
from recommendation.collaborative import get_top_n_predictions, predict_rating, train_svd_model
from recommendation.config import CONFIG, POSITIVE_RATING_THRESHOLD
from recommendation.content_based import (
    compute_content_features,
    get_user_content_recommendations,
)
from recommendation.data_loader import build_safe_user_prompt_context, load_ml100k
from recommendation.diversity import intra_list_diversity, mmr_rerank
from recommendation.evaluator import (
    average_precision_at_k,
    catalog_coverage,
    evaluate_recommendations,
    hit_rate_at_k,
    mae_score,
    ndcg_at_k,
    novelty_at_k,
    popularity_bias_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
    rmse_score,
)
from recommendation.gemini_reranker import (
    GeminiTelemetryTracker,
    build_rerank_candidates,
    is_available as is_gemini_available,
    rerank_candidates,
)
from recommendation.hybrid import hybrid_recommendations
from recommendation.popularity import fit_popularity_baseline, get_popularity_recommendations
from recommendation.statistics import bootstrap_mean_ci, run_paired_comparisons

METHOD_LABELS = {
    "M1": "M1: Popularity",
    "M2": "M2: SVD",
    "M3": "M3: Content-Based",
    "M4": "M4: Hybrid",
    "M5": "M5: Hybrid+MMR",
    "M6": "M6: Hybrid+Gemini",
}


def _configure_logger(log_path: str) -> logging.Logger:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger = logging.getLogger("recsys_benchmark")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _tune_on_validation(
    train_df,
    val_df,
    genre_matrix,
    sim_matrix,
    item_ids: Sequence[int],
    candidate_pool_size: int,
    seed: int,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Tune SVD, hybrid alpha, and MMR lambda strictly on validation data."""
    trainset = _df_to_trainset(train_df)
    val_targets = extract_relevant_targets(val_df, POSITIVE_RATING_THRESHOLD)
    val_users = sorted(val_targets.keys())
    val_gt = {u: val_targets[u] for u in val_users}
    all_items = set(int(i) for i in item_ids)

    svd_grid = (
        {"n_factors": 20, "n_epochs": 15, "reg_all": 0.02},
        {"n_factors": 50, "n_epochs": 20, "reg_all": 0.02},
        {"n_factors": 50, "n_epochs": 20, "reg_all": 0.05},
    )
    best_svd_cfg = None
    best_svd = None
    best_svd_key = (-1.0, -1.0)
    svd_trials = []

    for cfg in svd_grid:
        svd, _ = train_svd_model(
            trainset=trainset,
            n_factors=cfg["n_factors"],
            n_epochs=cfg["n_epochs"],
            reg_all=cfg["reg_all"],
            random_state=seed,
        )
        preds = get_top_n_predictions(svd, trainset, n=10, user_ids=val_users)
        recs = {u: [iid for iid, _ in preds[u]] for u in val_users}
        m = evaluate_recommendations(val_gt, recs, k=10, all_items=all_items)
        svd_trials.append({"params": dict(cfg), "ndcg@10": m["ndcg_at_k"], "precision@10": m["precision_at_k"]})
        key = (m["ndcg_at_k"], m["precision_at_k"])
        if key > best_svd_key:
            best_svd_key = key
            best_svd_cfg = dict(cfg)
            best_svd = svd

    logger.info("Validation SVD tuning best params: %s (NDCG@10=%.4f)", best_svd_cfg, best_svd_key[0])

    pop_model = fit_popularity_baseline(trainset=trainset)
    alpha_grid = (0.0, 0.25, 0.5, 0.75, 1.0)
    best_alpha = 0.5
    best_alpha_key = (-1.0, -1.0)
    alpha_trials = []

    for alpha in alpha_grid:
        recs = {
            u: [
                iid
                for iid, _ in hybrid_recommendations(
                    user_id=u,
                    svd=best_svd,
                    trainset=trainset,
                    genre_matrix=genre_matrix,
                    sim_matrix=sim_matrix,
                    item_ids=item_ids,
                    popularity_model=pop_model,
                    positive_threshold=POSITIVE_RATING_THRESHOLD,
                    alpha=alpha,
                    weighting="alpha",
                    n=10,
                )
            ]
            for u in val_users
        }
        m = evaluate_recommendations(val_gt, recs, k=10, all_items=all_items)
        alpha_trials.append({"alpha": alpha, "ndcg@10": m["ndcg_at_k"], "precision@10": m["precision_at_k"]})
        key = (m["ndcg_at_k"], m["precision_at_k"])
        if key > best_alpha_key:
            best_alpha_key = key
            best_alpha = float(alpha)

    logger.info("Validation Hybrid alpha=%s (NDCG@10=%.4f)", best_alpha, best_alpha_key[0])

    # Precompute M4 validation pools and tune MMR lambda on identical validation pools
    val_pools = {
        u: hybrid_recommendations(
            user_id=u,
            svd=best_svd,
            trainset=trainset,
            genre_matrix=genre_matrix,
            sim_matrix=sim_matrix,
            item_ids=item_ids,
            popularity_model=pop_model,
            positive_threshold=POSITIVE_RATING_THRESHOLD,
            alpha=best_alpha,
            weighting="alpha",
            n=candidate_pool_size,
        )
        for u in val_users
    }

    mmr_grid = (0.3, 0.5, 0.7, 0.9)
    best_lambda = 0.5
    best_mmr_key = (-1.0, -1.0)
    mmr_trials = []
    for lam in mmr_grid:
        recs = {
            u: [
                iid
                for iid, _ in mmr_rerank(
                    val_pools[u],
                    sim_matrix=sim_matrix,
                    item_ids=item_ids,
                    n=10,
                    lambda_param=lam,
                )
            ]
            for u in val_users
        }
        m = evaluate_recommendations(
            val_gt, recs, k=10, all_items=all_items, sim_matrix=sim_matrix, item_ids=item_ids
        )
        mmr_trials.append({"mmr_lambda": lam, "ndcg@10": m["ndcg_at_k"], "ild@10": m["ild"]})
        key = (m["ndcg_at_k"], m["ild"])
        if key > best_mmr_key:
            best_mmr_key = key
            best_lambda = float(lam)

    logger.info(
        "Validation MMR lambda=%s (NDCG@10=%.4f, ILD@10=%.4f)",
        best_lambda,
        best_mmr_key[0],
        best_mmr_key[1],
    )

    return {
        "best_svd_params": best_svd_cfg,
        "best_hybrid_alpha": best_alpha,
        "best_mmr_lambda": best_lambda,
        "n_val_users": len(val_users),
        "svd_trials": svd_trials,
        "alpha_trials": alpha_trials,
        "mmr_trials": mmr_trials,
    }


def _collect_per_user_metrics(
    method_name: str,
    eval_users: Sequence[int],
    eval_gt: Dict[int, Set[int]],
    recs_map: Dict[int, List[int]],
    latencies: Dict[int, float],
    k_values: Sequence[int],
    sim_matrix,
    item_ids: Sequence[int],
    item_counts: Dict[int, int],
    total_train_interactions: int,
    catalog_size: int,
) -> Dict[int, Dict[str, float]]:
    """Compute per-user metrics across requested cutoffs."""
    per_user: Dict[int, Dict[str, float]] = {}
    for uid in eval_users:
        rel = eval_gt[uid]
        ranked = recs_map.get(uid, [])
        row: Dict[str, float] = {"latency_sec": latencies.get(uid, 0.0)}
        for k in k_values:
            row[f"precision@{k}"] = precision_at_k(rel, ranked, k)
            row[f"recall@{k}"] = recall_at_k(rel, ranked, k)
            row[f"ndcg@{k}"] = ndcg_at_k(rel, ranked, k)
            row[f"hit_rate@{k}"] = hit_rate_at_k(rel, ranked, k)
        k_main = 10 if 10 in k_values else max(k_values)
        row[f"map@{k_main}"] = average_precision_at_k(rel, ranked, k_main)
        row[f"mrr@{k_main}"] = reciprocal_rank_at_k(rel, ranked, k_main)
        row[f"ild@{k_main}"] = intra_list_diversity(ranked[:k_main], sim_matrix, item_ids)
        row[f"novelty@{k_main}"] = novelty_at_k(
            ranked, item_counts, total_train_interactions, catalog_size, k=k_main
        )
        row[f"popularity_bias@{k_main}"] = popularity_bias_at_k(ranked, item_counts, k=k_main)
        per_user[uid] = row
    return per_user


def _summarize_method(
    method_code: str,
    eval_users: Sequence[int],
    recs_map: Dict[int, List[int]],
    per_user: Dict[int, Dict[str, float]],
    k_values: Sequence[int],
    all_items: Set[int],
    seed: int,
    rating_metrics: Optional[Tuple[float, float]] = None,
    candidate_recall: Optional[float] = None,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, float]]]:
    """Aggregate summary stats and 95% bootstrap CIs for a method."""
    k_main = 10 if 10 in k_values else max(k_values)
    lat_arr = np.array([per_user[u]["latency_sec"] * 1000.0 for u in eval_users], dtype=np.float64)

    all_rec_items: List[int] = []
    for u in eval_users:
        all_rec_items.extend(recs_map.get(u, [])[:k_main])

    summary: Dict[str, Any] = {
        "method_code": method_code,
        "method_name": METHOD_LABELS.get(method_code, method_code),
        "n_users": len(eval_users),
    }

    metric_names = []
    for k in k_values:
        metric_names.extend([f"precision@{k}", f"recall@{k}", f"ndcg@{k}", f"hit_rate@{k}"])
    metric_names.extend([f"map@{k_main}", f"mrr@{k_main}", f"ild@{k_main}", f"novelty@{k_main}", f"popularity_bias@{k_main}"])

    cis: Dict[str, Dict[str, float]] = {}
    for m in metric_names:
        vals = [per_user[u][m] for u in eval_users]
        ci = bootstrap_mean_ci(vals, n_bootstrap=2000, seed=seed)
        summary[m] = ci["mean"]
        cis[m] = ci

    summary[f"catalog_coverage@{k_main}_pct"] = catalog_coverage(all_rec_items, all_items)
    summary["rmse"] = rating_metrics[0] if rating_metrics else None
    summary["mae"] = rating_metrics[1] if rating_metrics else None
    summary["candidate_recall"] = candidate_recall
    summary["latency_mean_ms"] = float(np.mean(lat_arr)) if lat_arr.size else 0.0
    summary["latency_median_ms"] = float(np.median(lat_arr)) if lat_arr.size else 0.0
    summary["latency_p95_ms"] = float(np.percentile(lat_arr, 95)) if lat_arr.size else 0.0

    return summary, cis


def _generate_charts(
    charts_dir: str,
    summary_rows: List[Dict[str, Any]],
    ci_map: Dict[str, Dict[str, Dict[str, float]]],
    cold_start_rows: List[Dict[str, Any]],
) -> List[str]:
    """Generate reproducible publication-ready PNG charts."""
    os.makedirs(charts_dir, exist_ok=True)
    generated: List[str] = []

    methods = [r["method_code"] for r in summary_rows]
    labels = [r["method_name"] for r in summary_rows]
    x = np.arange(len(methods))

    # 1. Accuracy comparison with 95% CIs
    fig, ax = plt.subplots(figsize=(9, 5))
    metrics_to_plot = ["precision@10", "recall@10", "ndcg@10", "map@10"]
    width = 0.19
    for idx, metric in enumerate(metrics_to_plot):
        means = [r[metric] for r in summary_rows]
        err_low = [max(0.0, r[metric] - ci_map[r["method_code"]][metric]["ci_low"]) for r in summary_rows]
        err_high = [max(0.0, ci_map[r["method_code"]][metric]["ci_high"] - r[metric]) for r in summary_rows]
        ax.bar(
            x + (idx - 1.5) * width,
            means,
            width,
            yerr=[err_low, err_high],
            capsize=3,
            label=metric.upper(),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Accuracy Metrics @10 (95% Bootstrap CI)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p1 = os.path.join(charts_dir, "accuracy_comparison.png")
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    generated.append(p1)

    # 2. Accuracy vs Diversity & Novelty tradeoff
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for r in summary_rows:
        ax1.scatter(r["ild@10"], r["ndcg@10"], s=90)
        ax1.annotate(r["method_code"], (r["ild@10"], r["ndcg@10"]), xytext=(4, 4), textcoords="offset points")
    ax1.set_xlabel("Intra-List Diversity (ILD@10)")
    ax1.set_ylabel("NDCG@10")
    ax1.set_title("Accuracy vs. Diversity Tradeoff")
    ax1.grid(alpha=0.3)

    for r in summary_rows:
        ax2.scatter(r["popularity_bias@10"], r["novelty@10"], s=90)
        ax2.annotate(r["method_code"], (r["popularity_bias@10"], r["novelty@10"]), xytext=(4, 4), textcoords="offset points")
    ax2.set_xlabel("Popularity Bias (Mean Train Count)")
    ax2.set_ylabel("Novelty (Mean Self-Information Bits)")
    ax2.set_title("Popularity Bias vs. Novelty")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    p2 = os.path.join(charts_dir, "diversity_novelty_tradeoff.png")
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    generated.append(p2)

    # 3. Cold-start curves (if available)
    if cold_start_rows:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        by_method: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
        for row in cold_start_rows:
            by_method[row["method"]].append((int(row["k_obs"]), float(row["ndcg@10"])))
        for mname, pts in sorted(by_method.items()):
            pts.sort(key=lambda t: t[0])
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=mname)
        ax.set_xticks(sorted({int(r["k_obs"]) for r in cold_start_rows}))
        ax.set_xlabel("Observed Training Interactions (k_obs)")
        ax.set_ylabel("NDCG@10")
        ax.set_title("Controlled Cold-Start Performance (Identical Targets)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p3 = os.path.join(charts_dir, "cold_start_curves.png")
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        generated.append(p3)

    # 4. Latency comparison
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    means_ms = [r["latency_mean_ms"] for r in summary_rows]
    p95_ms = [r["latency_p95_ms"] for r in summary_rows]
    ax.bar(x - 0.18, means_ms, 0.35, label="Mean Latency (ms)")
    ax.bar(x + 0.18, p95_ms, 0.35, label="P95 Latency (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Latency per User (ms)")
    ax.set_title("Inference Latency Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p4 = os.path.join(charts_dir, "latency_comparison.png")
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    generated.append(p4)

    return generated


def _write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MovieLens 100K Recommendation Evaluation CLI")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-users", type=int, default=None, help="Cap eligible test users (default: all)")
    parser.add_argument("--top-k", type=str, default="5,10", help="Comma-separated K cutoffs")
    parser.add_argument("--methods", type=str, default="M1,M2,M3,M4,M5,M6")
    parser.add_argument("--cold-start-users", type=int, default=100)
    parser.add_argument("--cold-start-levels", type=str, default="0,1,3,5")
    parser.add_argument("--candidate-pool-size", type=int, default=20)
    parser.add_argument("--output-dir", type=str, default="experiments/results/latest")
    parser.add_argument("--gemini-budget", type=int, default=0)
    parser.add_argument("--max-api-cost", type=float, default=0.50)
    parser.add_argument("--gemini-model", type=str, default=CONFIG["gemini_model"])
    parser.add_argument("--skip-cold-start", action="store_true")
    return parser.parse_args(argv)


def run_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    random.seed(args.seed)
    np.random.seed(args.seed)

    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)
    logger = _configure_logger(os.path.join(out_dir, "benchmark.log"))

    k_values = sorted({int(x.strip()) for x in args.top_k.split(",") if x.strip()})
    if 10 not in k_values:
        k_values.append(10)
        k_values.sort()
    k_main = max(k_values)

    requested_methods = [m.strip().upper() for m in args.methods.split(",") if m.strip()]
    if "ALL" in requested_methods:
        requested_methods = ["M1", "M2", "M3", "M4", "M5", "M6"]

    cold_levels = [int(x.strip()) for x in args.cold_start_levels.split(",") if x.strip()]

    logger.info("Starting reproducible benchmark | seed=%d | methods=%s | k=%s", args.seed, requested_methods, k_values)

    loader = load_ml100k()
    trainset, _, _ = loader.split_train_val_test()
    genre_matrix, sim_matrix, item_ids, _, _ = compute_content_features()
    all_items = set(int(i) for i in item_ids)

    # Identify all users in test_df vs eligible users (>= 1 relevant item with rating >= 4)
    all_test_users = sorted(int(u) for u in loader.test_df["user_id"].unique())
    test_targets = extract_relevant_targets(loader.test_df, POSITIVE_RATING_THRESHOLD)
    zero_relevant_users = [u for u in all_test_users if u not in test_targets or not test_targets[u]]
    eligible_users = [u for u in all_test_users if u in test_targets and test_targets[u]]

    if args.num_users is not None:
        eval_users = eligible_users[: args.num_users]
    else:
        eval_users = eligible_users
    eval_gt = {u: test_targets[u] for u in eval_users}

    logger.info(
        "Test cohort: total_test_users=%d, eligible_users=%d, zero_relevant_test_users=%d, evaluated_users=%d",
        len(all_test_users),
        len(eligible_users),
        len(zero_relevant_users),
        len(eval_users),
    )

    # Validation tuning ONLY (frozen before test)
    tuning = _tune_on_validation(
        loader.train_df,
        loader.val_df,
        genre_matrix,
        sim_matrix,
        item_ids,
        candidate_pool_size=args.candidate_pool_size,
        seed=args.seed,
        logger=logger,
    )
    best_svd_cfg = tuning["best_svd_params"]
    best_alpha = tuning["best_hybrid_alpha"]
    best_lambda = tuning["best_mmr_lambda"]

    # Train base models exclusively on train_df
    svd, _ = train_svd_model(
        trainset=trainset,
        n_factors=best_svd_cfg["n_factors"],
        n_epochs=best_svd_cfg["n_epochs"],
        reg_all=best_svd_cfg["reg_all"],
        random_state=args.seed,
    )
    pop_model = fit_popularity_baseline(trainset=trainset)
    item_counts = pop_model["item_counts"]
    total_train_interactions = int(len(loader.train_df))

    # Observed items per user across train + val (full-catalog candidate protocol)
    observed_by_user: Dict[int, Set[int]] = defaultdict(set)
    for df in (loader.train_df, loader.val_df):
        for row in df.itertuples():
            observed_by_user[int(row.user_id)].add(int(row.item_id))

    train_hist_by_user: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    for row in loader.train_df.itertuples():
        train_hist_by_user[int(row.user_id)].append((int(row.item_id), float(row.rating)))

    # Execute methods
    recs_by_method: Dict[str, Dict[int, List[int]]] = {}
    latencies_by_method: Dict[str, Dict[int, float]] = {}
    per_user_by_method: Dict[str, Dict[int, Dict[str, float]]] = {}
    candidate_pools_m4: Dict[int, List[Tuple[int, float]]] = {}

    if "M1" in requested_methods:
        recs, lats = {}, {}
        for u in eval_users:
            t0 = time.perf_counter()
            pool = [iid for iid in item_ids if iid not in observed_by_user[u]]
            res = get_popularity_recommendations(
                pop_model, user_id=u, trainset=trainset, n=k_main, candidate_items=pool
            )
            lats[u] = time.perf_counter() - t0
            recs[u] = [iid for iid, _ in res]
        recs_by_method["M1"], latencies_by_method["M1"] = recs, lats

    if "M2" in requested_methods:
        recs, lats = {}, {}
        for u in eval_users:
            t0 = time.perf_counter()
            pool = [iid for iid in item_ids if iid not in observed_by_user[u]]
            res = get_top_n_predictions(
                svd, trainset, n=k_main, user_ids=[u], candidate_items=pool, exclude_rated=False
            )[u]
            lats[u] = time.perf_counter() - t0
            recs[u] = [iid for iid, _ in res]
        recs_by_method["M2"], latencies_by_method["M2"] = recs, lats

    if "M3" in requested_methods:
        recs, lats = {}, {}
        for u in eval_users:
            t0 = time.perf_counter()
            pool = [iid for iid in item_ids if iid not in observed_by_user[u]]
            res = get_user_content_recommendations(
                train_hist_by_user[u],
                genre_matrix,
                item_ids,
                n=k_main,
                positive_threshold=POSITIVE_RATING_THRESHOLD,
                exclude_rated=False,
                candidate_items=pool,
            )
            lats[u] = time.perf_counter() - t0
            recs[u] = [iid for iid, _ in res]
        recs_by_method["M3"], latencies_by_method["M3"] = recs, lats

    need_m4_pool = any(m in requested_methods for m in ("M4", "M5", "M6"))
    if need_m4_pool:
        recs_m4, lats_m4 = {}, {}
        for u in eval_users:
            t0 = time.perf_counter()
            pool = [iid for iid in item_ids if iid not in observed_by_user[u]]
            res = hybrid_recommendations(
                user_id=u,
                svd=svd,
                trainset=trainset,
                genre_matrix=genre_matrix,
                sim_matrix=sim_matrix,
                item_ids=item_ids,
                user_interactions=train_hist_by_user[u],
                popularity_model=pop_model,
                positive_threshold=POSITIVE_RATING_THRESHOLD,
                alpha=best_alpha,
                weighting="alpha",
                exclude_rated=False,
                candidate_items=pool,
                n=max(k_main, args.candidate_pool_size),
            )
            lats_m4[u] = time.perf_counter() - t0
            candidate_pools_m4[u] = res[: args.candidate_pool_size]
            recs_m4[u] = [iid for iid, _ in res[:k_main]]
        if "M4" in requested_methods:
            recs_by_method["M4"], latencies_by_method["M4"] = recs_m4, lats_m4

    # Candidate Recall before reranking (on M4's top-C pool)
    candidate_recall_vals = [
        recall_at_k(eval_gt[u], [iid for iid, _ in candidate_pools_m4[u]], args.candidate_pool_size)
        for u in eval_users
    ] if candidate_pools_m4 else []
    mean_candidate_recall = float(np.mean(candidate_recall_vals)) if candidate_recall_vals else None
    if mean_candidate_recall is not None:
        logger.info("Candidate Recall@%d before reranking (M4 pool): %.4f", args.candidate_pool_size, mean_candidate_recall)

    if "M5" in requested_methods:
        recs, lats = {}, {}
        for u in eval_users:
            t0 = time.perf_counter()
            reranked = mmr_rerank(
                candidate_pools_m4[u],
                sim_matrix=sim_matrix,
                item_ids=item_ids,
                n=k_main,
                lambda_param=best_lambda,
                known_item_ids=all_items,
            )
            lats[u] = latencies_by_method.get("M4", {}).get(u, 0.0) + (time.perf_counter() - t0)
            recs[u] = [iid for iid, _ in reranked]
        recs_by_method["M5"], latencies_by_method["M5"] = recs, lats

    # M6: Gemini reranking (strictly gated on real credentials, budget > 0, and cost guard)
    gemini_telemetry = GeminiTelemetryTracker()
    gemini_status: Dict[str, Any] = {
        "requested": "M6" in requested_methods,
        "status": "not_requested" if "M6" not in requested_methods else "pending",
        "budget": args.gemini_budget,
        "max_api_cost_usd": args.max_api_cost,
        "model": args.gemini_model,
        "reason": None,
        "subset_size": 0,
        "successful_only_metrics": None,
        "end_to_end_metrics": None,
        "subset_traditional_comparison": None,
    }

    if "M6" in requested_methods:
        if not is_gemini_available():
            gemini_status["status"] = "pending"
            gemini_status["reason"] = "GOOGLE_API_KEY / GEMINI_API_KEY not configured"
            logger.warning("M6 (Gemini) marked PENDING: %s", gemini_status["reason"])
        elif args.gemini_budget <= 0:
            gemini_status["status"] = "pending"
            gemini_status["reason"] = "gemini_budget <= 0"
            logger.warning("M6 (Gemini) marked PENDING: %s", gemini_status["reason"])
        else:
            subset_users = eval_users[: args.gemini_budget]
            gemini_status["subset_size"] = len(subset_users)
            e2e_recs: Dict[int, List[int]] = {}
            succ_recs: Dict[int, List[int]] = {}
            m6_lats: Dict[int, float] = {}

            for u in subset_users:
                if gemini_telemetry.estimated_cost_usd >= args.max_api_cost:
                    logger.warning("Halting Gemini calls: max_api_cost %.4f reached", args.max_api_cost)
                    break
                t0 = time.perf_counter()
                cands = build_rerank_candidates(
                    candidate_pools_m4[u],
                    user_id=u,
                    svd=svd,
                    trainset=trainset,
                    genre_matrix=genre_matrix,
                    item_ids=item_ids,
                    item_details=loader.item_details,
                    user_interactions=train_hist_by_user[u],
                )
                prefs = build_safe_user_prompt_context(
                    u,
                    loader.train_df,
                    loader.item_details,
                    val_df=loader.val_df,
                    test_df=loader.test_df,
                )
                res = rerank_candidates(
                    candidates=cands,
                    user_preferences=prefs,
                    held_out_items=observed_by_user[u] | eval_gt[u],
                    model=args.gemini_model,
                    telemetry=gemini_telemetry,
                )
                m6_lats[u] = time.perf_counter() - t0
                e2e_recs[u] = res.reranked_ranking[:k_main]
                if res.success and not res.is_fallback and not res.is_mock:
                    succ_recs[u] = res.reranked_ranking[:k_main]

            gemini_status["status"] = "completed"
            subset_gt = {u: eval_gt[u] for u in e2e_recs}
            gemini_status["end_to_end_metrics"] = evaluate_recommendations(
                subset_gt, e2e_recs, k=10, all_items=all_items, sim_matrix=sim_matrix, item_ids=item_ids,
                item_counts=item_counts, total_train_interactions=total_train_interactions,
            )
            if succ_recs:
                succ_gt = {u: eval_gt[u] for u in succ_recs}
                gemini_status["successful_only_metrics"] = evaluate_recommendations(
                    succ_gt, succ_recs, k=10, all_items=all_items, sim_matrix=sim_matrix, item_ids=item_ids,
                    item_counts=item_counts, total_train_interactions=total_train_interactions,
                )
            gemini_status["subset_traditional_comparison"] = {
                mcode: evaluate_recommendations(
                    subset_gt,
                    {u: recs_by_method[mcode][u] for u in subset_gt},
                    k=10,
                    all_items=all_items,
                    sim_matrix=sim_matrix,
                    item_ids=item_ids,
                    item_counts=item_counts,
                    total_train_interactions=total_train_interactions,
                )
                for mcode in recs_by_method
            }

    # Explicit rating prediction RMSE / MAE for M2 (SVD) ONLY
    svd_rating_metrics: Optional[Tuple[float, float]] = None
    if "M2" in recs_by_method:
        eval_set = set(eval_users)
        test_sub = loader.test_df[loader.test_df["user_id"].isin(eval_set)]
        y_true = [float(r.rating) for r in test_sub.itertuples()]
        y_pred = [predict_rating(svd, int(r.user_id), int(r.item_id), trainset=trainset) for r in test_sub.itertuples()]
        svd_rating_metrics = (rmse_score(y_true, y_pred), mae_score(y_true, y_pred))
        logger.info("M2 SVD rating prediction on test_df: RMSE=%.4f, MAE=%.4f", *svd_rating_metrics)

    # Collect per-user metrics & summaries
    summary_rows: List[Dict[str, Any]] = []
    ci_map: Dict[str, Dict[str, Dict[str, float]]] = {}
    per_user_csv_rows: List[Dict[str, Any]] = []

    for mcode in ("M1", "M2", "M3", "M4", "M5"):
        if mcode not in recs_by_method:
            continue
        pu = _collect_per_user_metrics(
            mcode,
            eval_users,
            eval_gt,
            recs_by_method[mcode],
            latencies_by_method[mcode],
            k_values,
            sim_matrix,
            item_ids,
            item_counts,
            total_train_interactions,
            len(all_items),
        )
        per_user_by_method[mcode] = pu
        for u in eval_users:
            per_user_csv_rows.append({"method": mcode, "user_id": u, **pu[u]})

        r_met = svd_rating_metrics if mcode == "M2" else None
        cand_rec = mean_candidate_recall if mcode in ("M4", "M5") else None
        s_row, cis = _summarize_method(
            mcode,
            eval_users,
            recs_by_method[mcode],
            pu,
            k_values,
            all_items,
            seed=args.seed,
            rating_metrics=r_met,
            candidate_recall=cand_rec,
        )
        summary_rows.append(s_row)
        ci_map[mcode] = cis

    # Statistical paired tests with Holm-Bonferroni correction
    pairs_to_test = [
        ("M1", "M4"),
        ("M2", "M4"),
        ("M3", "M4"),
        ("M4", "M5"),
    ]
    stat_metrics = ["precision@10", "recall@10", "ndcg@10", "map@10", "mrr@10", "ild@10", "novelty@10"]
    stat_rows = run_paired_comparisons(
        per_user_by_method, pairs_to_test, stat_metrics, n_bootstrap=2000, seed=args.seed
    )

    # Controlled Cold-Start Evaluation (k_obs = 0, 1, 3, 5)
    cold_start_rows: List[Dict[str, Any]] = []
    if not args.skip_cold_start and args.cold_start_users > 0:
        logger.info("Running controlled cold-start evaluation (levels=%s, cap=%d users)", cold_levels, args.cold_start_users)
        ordered_train = loader.train_df.sort_values(["user_id", "timestamp", "item_id"], kind="mergesort")
        user_train_groups = {int(uid): grp for uid, grp in ordered_train.groupby("user_id", sort=True)}
        max_obs = max(cold_levels)
        cs_eligible = [
            u for u in eligible_users if u in user_train_groups and len(user_train_groups[u]) >= max_obs
        ]
        cs_users = cs_eligible[: args.cold_start_users]
        cs_targets = {u: test_targets[u] for u in cs_users}
        cs_user_set = set(cs_users)
        background_df = ordered_train[~ordered_train["user_id"].isin(cs_user_set)]

        import pandas as pd
        for k_obs in cold_levels:
            if k_obs > 0:
                parts = [user_train_groups[u].iloc[:k_obs] for u in cs_users]
                lvl_df = pd.concat([background_df] + parts, ignore_index=True)
            else:
                lvl_df = background_df.copy()

            lvl_ts = _df_to_trainset(lvl_df)
            lvl_svd, _ = train_svd_model(
                trainset=lvl_ts,
                n_factors=best_svd_cfg["n_factors"],
                n_epochs=best_svd_cfg["n_epochs"],
                reg_all=best_svd_cfg["reg_all"],
                random_state=args.seed,
            )
            lvl_pop = fit_popularity_baseline(trainset=lvl_ts)
            lvl_counts = lvl_pop["item_counts"]
            lvl_total = int(len(lvl_df))

            obs_by_u = {
                u: [(int(r.item_id), float(r.rating)) for r in user_train_groups[u].iloc[:k_obs].itertuples()]
                for u in cs_users
            }

            cs_recs: Dict[str, Dict[int, List[int]]] = {"M1": {}, "M2": {}, "M3": {}, "M4": {}, "M5": {}}
            raw_svd = get_top_n_predictions(lvl_svd, lvl_ts, n=10, user_ids=cs_users)
            for u in cs_users:
                cs_recs["M1"][u] = [iid for iid, _ in get_popularity_recommendations(lvl_pop, user_id=u, trainset=lvl_ts, n=10)]
                cs_recs["M2"][u] = [iid for iid, _ in raw_svd[u]]
                cs_recs["M3"][u] = [
                    iid for iid, _ in get_user_content_recommendations(
                        obs_by_u[u], genre_matrix, item_ids, n=10, positive_threshold=POSITIVE_RATING_THRESHOLD
                    )
                ]
                m4_pool = hybrid_recommendations(
                    user_id=u,
                    svd=lvl_svd,
                    trainset=lvl_ts,
                    genre_matrix=genre_matrix,
                    sim_matrix=sim_matrix,
                    item_ids=item_ids,
                    user_interactions=obs_by_u[u],
                    popularity_model=lvl_pop,
                    positive_threshold=POSITIVE_RATING_THRESHOLD,
                    alpha=best_alpha,
                    weighting="alpha",
                    n=args.candidate_pool_size,
                )
                cs_recs["M4"][u] = [iid for iid, _ in m4_pool[:10]]
                cs_recs["M5"][u] = [
                    iid for iid, _ in mmr_rerank(m4_pool, sim_matrix, item_ids, n=10, lambda_param=best_lambda)
                ]

            for mcode in ("M1", "M2", "M3", "M4", "M5"):
                ev = evaluate_recommendations(
                    cs_targets,
                    cs_recs[mcode],
                    k=10,
                    all_items=all_items,
                    sim_matrix=sim_matrix,
                    item_ids=item_ids,
                    item_counts=lvl_counts,
                    total_train_interactions=lvl_total,
                )
                cold_start_rows.append(
                    {
                        "k_obs": k_obs,
                        "method": METHOD_LABELS[mcode],
                        "n_users": ev["n_users"],
                        "precision@10": ev["precision_at_k"],
                        "recall@10": ev["recall_at_k"],
                        "ndcg@10": ev["ndcg_at_k"],
                        "hit_rate@10": ev["hit_rate_at_k"],
                        "map@10": ev["map_at_k"],
                        "mrr@10": ev["mrr_at_k"],
                        "ild@10": ev["ild"],
                        "coverage@10": ev["catalog_coverage"],
                    }
                )

    # Save artifacts
    _write_csv(os.path.join(out_dir, "per_user_metrics.csv"), per_user_csv_rows)
    _write_csv(os.path.join(out_dir, "summary_metrics.csv"), summary_rows)
    _write_csv(os.path.join(out_dir, "statistical_comparisons.csv"), stat_rows)
    _write_csv(os.path.join(out_dir, "cold_start_results.csv"), cold_start_rows)

    with open(os.path.join(out_dir, "confidence_intervals.json"), "w", encoding="utf-8") as f:
        json.dump(ci_map, f, indent=2)

    api_telemetry_payload = {
        "gemini_evaluation": gemini_status,
        "telemetry": gemini_telemetry.summary(),
    }
    with open(os.path.join(out_dir, "api_telemetry.json"), "w", encoding="utf-8") as f:
        json.dump(api_telemetry_payload, f, indent=2)

    config_payload = {
        "cli_args": vars(args),
        "k_values": k_values,
        "requested_methods": requested_methods,
        "frozen_hyperparameters": {
            "svd": best_svd_cfg,
            "hybrid_alpha": best_alpha,
            "hybrid_weighting": "alpha",
            "mmr_lambda": best_lambda,
            "candidate_pool_size": args.candidate_pool_size,
        },
        "validation_tuning": tuning,
        "cohort": {
            "total_test_users": len(all_test_users),
            "eligible_test_users": len(eligible_users),
            "zero_relevant_test_users": len(zero_relevant_users),
            "evaluated_users": len(eval_users),
        },
        "split_statistics": loader.split_stats,
    }
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2)

    chart_paths = _generate_charts(
        os.path.join(out_dir, "charts"), summary_rows, ci_map, cold_start_rows
    )
    logger.info("Saved all artifacts and %d charts to %s", len(chart_paths), out_dir)

    return {
        "output_dir": out_dir,
        "summary_rows": summary_rows,
        "stat_rows": stat_rows,
        "cold_start_rows": cold_start_rows,
        "gemini_status": gemini_status,
        "charts": chart_paths,
    }


if __name__ == "__main__":
    run_benchmark(parse_args())
