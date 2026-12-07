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

try:
    from dotenv import load_dotenv

    load_dotenv(os.path.join(_PROJECT_ROOT, "..", ".env"), override=False)
    load_dotenv(os.path.join(_PROJECT_ROOT, ".env"), override=False)
except ImportError:
    pass

from recommendation.benchmark_pipeline import (
    _df_to_trainset,
    evaluate_controlled_cold_start,
    extract_relevant_targets,
    sample_stratified_users,
    tune_adaptive_cold_start_on_validation,
)
from recommendation.collaborative import get_top_n_predictions, predict_rating, train_svd_model
from recommendation.config import (
    CONFIG,
    GEMINI_BILLING_TIER,
    GEMINI_MAX_OUTPUT_TOKENS,
    GEMINI_RPM_LIMIT,
    GEMINI_TPM_LIMIT,
    POSITIVE_RATING_THRESHOLD,
    get_model_pricing,
)
from recommendation.content_based import (
    compute_content_features,
    get_user_content_recommendations,
)
from recommendation.data_loader import (
    build_safe_user_prompt_context,
    compute_dataset_fingerprints,
    load_ml100k,
)
from recommendation.logging_utils import collect_runtime_provenance, configure_structured_logger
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
    QuotaAwareScheduler,
    SYSTEM_INSTRUCTION,
    _build_prompt,
    _estimate_cost_usd,
    _normalize_candidates,
    _validate_user_preferences_no_leakage,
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
    return configure_structured_logger(
        name="recsys_benchmark",
        level="INFO",
        log_file=log_path,
        json_format=False,
    )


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


def _run_validation_pool_sensitivity(
    train_df,
    val_df,
    svd,
    pop_model,
    best_alpha: float,
    default_lambda: float,
    genre_matrix,
    sim_matrix,
    item_ids: Sequence[int],
    item_details: Dict[int, Dict[str, Any]],
    pool_sizes: Sequence[int],
    seed: int,
    logger: logging.Logger,
    mmr_grid: Sequence[float] = (0.3, 0.5, 0.7, 0.9),
    max_prompt_sample_users: int = 25,
    gemini_model: Optional[str] = None,
    billing_tier: Optional[str] = None,
) -> Dict[str, Any]:
    """Run validation-only sensitivity analysis across candidate pool sizes C."""
    trainset = _df_to_trainset(train_df)
    val_targets = extract_relevant_targets(val_df, POSITIVE_RATING_THRESHOLD)
    val_users = sorted(val_targets.keys())
    val_gt = {u: val_targets[u] for u in val_users}
    all_items = set(int(i) for i in item_ids)

    item_counts = pop_model["item_counts"]
    total_train_interactions = int(len(train_df))
    sorted_sizes = sorted({int(c) for c in pool_sizes if int(c) >= 10})
    max_pool = max(sorted_sizes)

    train_hist_by_user: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    train_items_by_user: Dict[int, Set[int]] = defaultdict(set)
    for row in train_df.itertuples():
        uid = int(row.user_id)
        iid = int(row.item_id)
        train_hist_by_user[uid].append((iid, float(row.rating)))
        train_items_by_user[uid].add(iid)

    collab_scores_by_user: Dict[int, Dict[int, float]] = {}
    content_scores_by_user: Dict[int, Dict[int, float]] = {}
    max_pools: Dict[int, List[Tuple[int, float]]] = {}
    pool_extract_lats: Dict[int, float] = {}

    for u in val_users:
        cand_items = [iid for iid in item_ids if iid not in train_items_by_user[u]]
        t0 = time.perf_counter()
        max_pools[u] = hybrid_recommendations(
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
            candidate_items=cand_items,
            n=max_pool,
        )
        pool_extract_lats[u] = time.perf_counter() - t0

    # Sample validation users to measure exact LLM prompt character & token scaling (zero API calls)
    sample_users = val_users[:min(max_prompt_sample_users, len(val_users))]
    for u in sample_users:
        top_cands = [iid for iid, _ in max_pools[u]]
        collab_scores_by_user[u] = {
            iid: float(predict_rating(svd, u, iid, trainset=trainset)) for iid in top_cands
        }
        cont_pairs = get_user_content_recommendations(
            train_hist_by_user[u],
            genre_matrix,
            item_ids,
            n=len(top_cands),
            positive_threshold=POSITIVE_RATING_THRESHOLD,
            exclude_rated=False,
            candidate_items=top_cands,
        )
        content_scores_by_user[u] = {iid: float(sc) for iid, sc in cont_pairs}

    rows: List[Dict[str, Any]] = []
    sys_chars = len(SYSTEM_INSTRUCTION)
    pricing_info = get_model_pricing(
        model_name=gemini_model or str(CONFIG.get("gemini_model", "gemini-3.5-flash-lite")),
        billing_tier=billing_tier,
    )
    input_cost_1m = float(pricing_info["input_per_1m_usd"])
    output_cost_1m = float(pricing_info["output_per_1m_usd"])

    for pool_c in sorted_sizes:
        cand_recall_vals = [
            recall_at_k(val_gt[u], [iid for iid, _ in max_pools[u][:pool_c]], pool_c)
            for u in val_users
        ]
        cand_recall = float(np.mean(cand_recall_vals)) if cand_recall_vals else 0.0

        # Evaluate both fixed default_lambda and best validation lambda across mmr_grid
        grid_results: Dict[float, Dict[str, Any]] = {}
        for lam in mmr_grid:
            recs: Dict[int, List[int]] = {}
            lats_ms: List[float] = []
            for u in val_users:
                t0 = time.perf_counter()
                reranked = mmr_rerank(
                    max_pools[u][:pool_c],
                    sim_matrix=sim_matrix,
                    item_ids=item_ids,
                    n=10,
                    lambda_param=lam,
                    known_item_ids=all_items,
                )
                mmr_dt = time.perf_counter() - t0
                lats_ms.append((pool_extract_lats[u] + mmr_dt) * 1000.0)
                recs[u] = [iid for iid, _ in reranked]
            ev = evaluate_recommendations(
                val_gt,
                recs,
                k=10,
                all_items=all_items,
                sim_matrix=sim_matrix,
                item_ids=item_ids,
                item_counts=item_counts,
                total_train_interactions=total_train_interactions,
            )
            grid_results[float(lam)] = {
                "metrics": ev,
                "latency_mean_ms": float(np.mean(lats_ms)) if lats_ms else 0.0,
                "latency_p95_ms": float(np.percentile(lats_ms, 95)) if lats_ms else 0.0,
            }

        best_lam = max(
            grid_results.keys(),
            key=lambda lval: (
                grid_results[lval]["metrics"]["ndcg_at_k"],
                grid_results[lval]["metrics"]["ild"],
            ),
        )
        chosen_lam = float(default_lambda) if float(default_lambda) in grid_results else best_lam
        fixed_res = grid_results[chosen_lam]
        best_res = grid_results[best_lam]

        # Measure exact serialized prompt character length for candidate pool C (no held-out leakage)
        prompt_chars_list: List[int] = []
        for u in sample_users:
            pref_ctx = build_safe_user_prompt_context(
                user_id=u,
                train_df=train_df,
                item_details=item_details,
                val_df=val_df,
                positive_threshold=POSITIVE_RATING_THRESHOLD,
            )
            clean_prefs = _validate_user_preferences_no_leakage(pref_ctx)
            pool_slice = max_pools[u][:pool_c]
            cand_objs = []
            for iid, h_score in pool_slice:
                meta = item_details.get(iid, {})
                cand_objs.append(
                    {
                        "item_id": iid,
                        "title": meta.get("title", f"Movie {iid}"),
                        "genres": list(meta.get("genres", [])),
                        "collab_score": collab_scores_by_user[u].get(iid),
                        "content_score": content_scores_by_user[u].get(iid),
                        "hybrid_score": float(h_score),
                    }
                )
            validated_cands = _normalize_candidates(candidates=cand_objs, known_item_ids=all_items)
            prompt_str = _build_prompt(clean_prefs, validated_cands)
            prompt_chars_list.append(sys_chars + len(prompt_str))

        mean_prompt_chars = float(np.mean(prompt_chars_list)) if prompt_chars_list else 0.0
        # Conservative ~4.0 chars/token estimate plus output permutation JSON (~158 + 5*(C-20))
        est_prompt_tokens = mean_prompt_chars / 4.0
        est_completion_tokens = 158.0 + max(0, pool_c - 20) * 5.0
        est_cost_per_req = (
            (est_prompt_tokens / 1_000_000.0) * input_cost_1m
            + (est_completion_tokens / 1_000_000.0) * output_cost_1m
        )

        row = {
            "candidate_pool_size": pool_c,
            "n_val_users": len(val_users),
            "val_candidate_recall": cand_recall,
            "fixed_mmr_lambda": chosen_lam,
            "val_ndcg@10_fixed_lam": fixed_res["metrics"]["ndcg_at_k"],
            "val_precision@10_fixed_lam": fixed_res["metrics"]["precision_at_k"],
            "val_recall@10_fixed_lam": fixed_res["metrics"]["recall_at_k"],
            "val_ild@10_fixed_lam": fixed_res["metrics"]["ild"],
            "val_coverage@10_fixed_lam": fixed_res["metrics"]["catalog_coverage"],
            "latency_mean_ms_fixed_lam": fixed_res["latency_mean_ms"],
            "latency_p95_ms_fixed_lam": fixed_res["latency_p95_ms"],
            "best_val_mmr_lambda": best_lam,
            "val_ndcg@10_best_lam": best_res["metrics"]["ndcg_at_k"],
            "val_ild@10_best_lam": best_res["metrics"]["ild"],
            "mean_prompt_chars": round(mean_prompt_chars, 1),
            "est_prompt_tokens_per_req": round(est_prompt_tokens, 1),
            "est_completion_tokens_per_req": round(est_completion_tokens, 1),
            "est_total_tokens_per_req": round(est_prompt_tokens + est_completion_tokens, 1),
            "est_cost_100_users_usd": round(est_cost_per_req * 100.0, 6),
            "est_cost_887_users_usd": round(est_cost_per_req * 887.0, 6),
        }
        rows.append(row)
        logger.info(
            "Val sensitivity C=%d | CandRecall=%.4f | M5(lam=%.1f) NDCG@10=%.4f ILD@10=%.4f lat=%.2fms | ~%.0f tok/req ($%.4f / 887u)",
            pool_c,
            cand_recall,
            chosen_lam,
            row["val_ndcg@10_fixed_lam"],
            row["val_ild@10_fixed_lam"],
            row["latency_mean_ms_fixed_lam"],
            row["est_total_tokens_per_req"],
            row["est_cost_887_users_usd"],
        )

    # Validation-only selection rule: maximize (val_ndcg@10_best_lam, val_candidate_recall, -candidate_pool_size)
    # balancing downstream ranking accuracy while avoiding needless pool bloat when NDCG plateaus.
    best_row = max(
        rows,
        key=lambda r: (
            round(float(r["val_ndcg@10_best_lam"]), 6),
            round(float(r["val_candidate_recall"]), 6),
            -int(r["candidate_pool_size"]),
        ),
    )

    return {
        "selection_criterion": "maximize validation M5 NDCG@10 (tie-break: validation Candidate Recall@C, then smaller C)",
        "selected_candidate_pool_size": int(best_row["candidate_pool_size"]),
        "selected_mmr_lambda": float(best_row["best_val_mmr_lambda"]),
        "rows": rows,
        "mmr_grid": [float(x) for x in mmr_grid],
        "prompt_sample_users": len(sample_users),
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
    parser.add_argument(
        "--user-sampling",
        type=str,
        choices=["first_sorted", "random", "stratified_random"],
        default="first_sorted",
        help="Cohort sampling method when --num-users caps eligible test users",
    )
    parser.add_argument(
        "--sampling-strata",
        type=int,
        default=4,
        help="Number of observed training-history quantile strata for stratified_random sampling",
    )
    parser.add_argument("--top-k", type=str, default="5,10", help="Comma-separated K cutoffs")
    parser.add_argument("--methods", type=str, default="M1,M2,M3,M4,M5,M6")
    parser.add_argument("--cold-start-users", type=int, default=100)
    parser.add_argument("--cold-start-levels", type=str, default="0,1,3,5")
    parser.add_argument("--candidate-pool-size", type=int, default=20)
    parser.add_argument(
        "--candidate-pool-sizes",
        type=str,
        default=None,
        help="Optional comma-separated validation sensitivity pool sizes (e.g. 20,50,100,200)",
    )
    parser.add_argument(
        "--select-pool-on-validation",
        action="store_true",
        help="Freeze candidate_pool_size & mmr_lambda selected strictly from validation sensitivity",
    )
    parser.add_argument(
        "--split-protocol",
        type=str,
        choices=["per_user", "global_temporal"],
        default="per_user",
        help="Splitting protocol: per_user chronological or global_temporal wall-clock cutoff",
    )
    parser.add_argument("--output-dir", type=str, default="experiments/results/latest")
    parser.add_argument("--gemini-budget", type=int, default=0)
    parser.add_argument("--max-api-cost", type=float, default=0.50)
    parser.add_argument("--gemini-model", type=str, default=CONFIG["gemini_model"])
    parser.add_argument("--gemini-rpm", type=int, default=GEMINI_RPM_LIMIT)
    parser.add_argument("--gemini-tpm", type=int, default=GEMINI_TPM_LIMIT)
    parser.add_argument("--gemini-max-retries", type=int, default=3)
    parser.add_argument("--gemini-max-output-tokens", type=int, default=None)
    parser.add_argument(
        "--gemini-billing-tier",
        type=str,
        choices=["free_tier", "paid_standard", "custom"],
        default=GEMINI_BILLING_TIER,
    )
    parser.add_argument("--skip-cold-start", action="store_true")
    parser.add_argument(
        "--include-adaptive-cold-start",
        action="store_true",
        help="Tune Pop+Content, SVD-FoldIn & Adaptive-Hybrid on validation and include in cold-start eval",
    )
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

    split_protocol = getattr(args, "split_protocol", "per_user")
    logger.info(
        "Starting reproducible benchmark | seed=%d | split=%s | methods=%s | k=%s",
        args.seed,
        split_protocol,
        requested_methods,
        k_values,
    )

    loader = load_ml100k()
    if split_protocol == "global_temporal":
        trainset, _, _ = loader.split_global_temporal()
    else:
        trainset, _, _ = loader.split_train_val_test()
    genre_matrix, sim_matrix, item_ids, _, _ = compute_content_features()
    all_items = set(int(i) for i in item_ids)

    # Identify all users in test_df vs eligible users (>= 1 relevant item with rating >= 4)
    all_test_users = sorted(int(u) for u in loader.test_df["user_id"].unique())
    test_targets = extract_relevant_targets(loader.test_df, POSITIVE_RATING_THRESHOLD)
    zero_relevant_users = [u for u in all_test_users if u not in test_targets or not test_targets[u]]
    eligible_users = [u for u in all_test_users if u in test_targets and test_targets[u]]

    train_hist_counts: Dict[int, int] = (
        loader.train_df["user_id"].value_counts().to_dict()
        if not loader.train_df.empty
        else {}
    )
    eval_users, sampling_info = sample_stratified_users(
        eligible_users=eligible_users,
        train_hist_counts={int(k): int(v) for k, v in train_hist_counts.items()},
        n_users=args.num_users,
        seed=args.seed,
        n_strata=getattr(args, "sampling_strata", 4),
        method=getattr(args, "user_sampling", "first_sorted"),
    )
    eval_gt = {u: test_targets[u] for u in eval_users}

    logger.info(
        "Test cohort: total_test_users=%d, eligible_users=%d, zero_relevant_test_users=%d, evaluated_users=%d, sampling=%s",
        len(all_test_users),
        len(eligible_users),
        len(zero_relevant_users),
        len(eval_users),
        sampling_info.get("sampling_method"),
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

    # Optional validation-only sensitivity analysis across candidate pool sizes (e.g. 20,50,100,200)
    pool_sensitivity: Optional[Dict[str, Any]] = None
    sensitivity_arg = getattr(args, "candidate_pool_sizes", None)
    if sensitivity_arg:
        pool_sizes_list = [int(x.strip()) for x in sensitivity_arg.split(",") if x.strip()]
        if pool_sizes_list:
            pool_sensitivity = _run_validation_pool_sensitivity(
                train_df=loader.train_df,
                val_df=loader.val_df,
                svd=svd,
                pop_model=pop_model,
                best_alpha=best_alpha,
                default_lambda=best_lambda,
                genre_matrix=genre_matrix,
                sim_matrix=sim_matrix,
                item_ids=item_ids,
                item_details=loader.item_details,
                pool_sizes=pool_sizes_list,
                seed=args.seed,
                logger=logger,
                gemini_model=args.gemini_model,
                billing_tier=getattr(args, "gemini_billing_tier", None),
            )
            if getattr(args, "select_pool_on_validation", False):
                args.candidate_pool_size = pool_sensitivity["selected_candidate_pool_size"]
                best_lambda = pool_sensitivity["selected_mmr_lambda"]
                logger.info(
                    "Frozen on validation sensitivity prior to test: candidate_pool_size=%d, mmr_lambda=%.2f",
                    args.candidate_pool_size,
                    best_lambda,
                )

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

    # Strict held-out items (validation + test ONLY) so prompt guard blocks future leakage
    held_out_by_user: Dict[int, Set[int]] = defaultdict(set)
    for df in (loader.val_df, loader.test_df):
        for row in df.itertuples():
            held_out_by_user[int(row.user_id)].add(int(row.item_id))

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
    billing_tier = getattr(args, "gemini_billing_tier", GEMINI_BILLING_TIER)
    model_pricing = get_model_pricing(args.gemini_model, billing_tier=billing_tier)
    gemini_telemetry = GeminiTelemetryTracker(billing_tier=billing_tier)
    gemini_response_records: List[Dict[str, Any]] = []
    gemini_subset_summary_rows: List[Dict[str, Any]] = []
    gemini_subset_ci_map: Dict[str, Dict[str, Dict[str, float]]] = {}
    gemini_paired_rows: List[Dict[str, Any]] = []
    gemini_status: Dict[str, Any] = {
        "requested": "M6" in requested_methods,
        "status": "not_requested" if "M6" not in requested_methods else "pending",
        "budget": args.gemini_budget,
        "max_api_cost_usd": args.max_api_cost,
        "budget_halted": False,
        "model": args.gemini_model,
        "requested_model": args.gemini_model,
        "actual_models_used": {},
        "billing_tier": billing_tier,
        "pricing_metadata": model_pricing,
        "candidate_pool_size": args.candidate_pool_size,
        "sampling_method": sampling_info.get("sampling_method"),
        "reason": None,
        "subset_size": 0,
        "e2e_subset_size": 0,
        "successful_subset_size": 0,
        "fallback_count": 0,
        "fallback_rate": 0.0,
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
            succ_lats: Dict[int, float] = {}
            rpm_limit = int(getattr(args, "gemini_rpm", GEMINI_RPM_LIMIT))
            tpm_limit = int(getattr(args, "gemini_tpm", GEMINI_TPM_LIMIT))
            scheduler = (
                QuotaAwareScheduler(rpm_limit=rpm_limit, tpm_limit=tpm_limit)
                if (rpm_limit > 0 or tpm_limit > 0)
                else None
            )
            max_retries_arg = int(getattr(args, "gemini_max_retries", 3))
            max_out_arg = getattr(args, "gemini_max_output_tokens", None)
            max_out_tokens = int(max_out_arg) if max_out_arg is not None else GEMINI_MAX_OUTPUT_TOKENS

            for u in subset_users:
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
                clean_prefs_chk = _validate_user_preferences_no_leakage(prefs, held_out_items=held_out_by_user[u])
                prompt_preview = _build_prompt(clean_prefs_chk, cands)
                est_p_tok = int(round((len(SYSTEM_INSTRUCTION) + len(prompt_preview)) / 3.0))
                est_c_tok = 160 + max(0, len(cands) - 20) * 5
                proj_req_cost = _estimate_cost_usd(
                    est_p_tok,
                    est_c_tok,
                    model=args.gemini_model,
                    billing_tier=billing_tier,
                )
                if (
                    gemini_telemetry.estimated_cost_usd >= args.max_api_cost
                    or (gemini_telemetry.estimated_cost_usd + proj_req_cost) > args.max_api_cost
                ):
                    msg = (
                        f"Halted at explicit max_api_cost cap ${args.max_api_cost:.4f} after "
                        f"{len(e2e_recs)}/{len(subset_users)} users "
                        f"(accumulated_est=${gemini_telemetry.estimated_cost_usd:.6f}, "
                        f"next_projected=${proj_req_cost:.6f})"
                    )
                    logger.warning(msg)
                    gemini_status["budget_halted"] = True
                    gemini_status["reason"] = msg
                    break

                res = rerank_candidates(
                    candidates=cands,
                    user_preferences=prefs,
                    held_out_items=held_out_by_user[u],
                    model=args.gemini_model,
                    max_output_tokens=max_out_tokens,
                    max_retries=max_retries_arg,
                    telemetry=gemini_telemetry,
                    scheduler=scheduler,
                    billing_tier=billing_tier,
                )
                total_u_lat = latencies_by_method.get("M4", {}).get(u, 0.0) + res.execution_time
                m6_lats[u] = total_u_lat
                e2e_recs[u] = res.reranked_ranking[:k_main]
                is_live_or_cached_success = bool(res.success and not res.is_fallback and not res.is_mock)
                if is_live_or_cached_success:
                    succ_recs[u] = res.reranked_ranking[:k_main]
                    succ_lats[u] = total_u_lat

                gemini_response_records.append(
                    {
                        "user_id": u,
                        "success": res.success,
                        "source": res.source,
                        "is_fallback": res.is_fallback,
                        "is_mock": res.is_mock,
                        "cache_hit": res.cache_hit,
                        "requested_model": res.requested_model,
                        "actual_model": res.actual_model,
                        "billing_tier": res.billing_tier,
                        "cost_basis": res.cost_basis,
                        "input_cost_per_1m_usd": res.input_cost_per_1m_usd,
                        "output_cost_per_1m_usd": res.output_cost_per_1m_usd,
                        "actual_billed_cost_usd": res.actual_billed_cost_usd,
                        "error_type": res.error_type,
                        "attempts": res.attempts,
                        "scheduled_wait_sec": res.scheduled_wait_seconds,
                        "api_latency_sec": res.execution_time,
                        "total_latency_sec": round(total_u_lat, 6),
                        "prompt_tokens": res.prompt_tokens,
                        "completion_tokens": res.completion_tokens,
                        "thoughts_tokens": res.thoughts_tokens,
                        "total_tokens": res.total_tokens,
                        "estimated_cost_usd": res.estimated_cost_usd,
                        "original_ranking": res.original_ranking,
                        "reranked_ranking": res.reranked_ranking,
                        "explanation": res.explanation,
                    }
                )

            gemini_status["status"] = "halted_budget_cap" if gemini_status["budget_halted"] else "completed"
            gemini_status["actual_models_used"] = dict(gemini_telemetry.actual_models_used)
            e2e_users = sorted(e2e_recs.keys())
            succ_users = sorted(succ_recs.keys())
            fb_count = sum(1 for rec in gemini_response_records if rec["is_fallback"])
            gemini_status["e2e_subset_size"] = len(e2e_users)
            gemini_status["successful_subset_size"] = len(succ_users)
            gemini_status["fallback_count"] = fb_count
            gemini_status["fallback_rate"] = round(fb_count / len(e2e_users), 6) if e2e_users else 0.0

            subset_gt = {u: eval_gt[u] for u in e2e_users}
            if e2e_users:
                gemini_status["end_to_end_metrics"] = evaluate_recommendations(
                    subset_gt, e2e_recs, k=10, all_items=all_items, sim_matrix=sim_matrix, item_ids=item_ids,
                    item_counts=item_counts, total_train_interactions=total_train_interactions,
                )
            if succ_users:
                succ_gt = {u: eval_gt[u] for u in succ_users}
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

            if len(e2e_users) == len(eval_users):
                recs_by_method["M6"] = e2e_recs
                latencies_by_method["M6"] = m6_lats

            # Compute per-user subset metrics and paired confidence intervals across M4, M5, M6
            subset_pu: Dict[str, Dict[int, Dict[str, float]]] = {}
            for base_code in ("M4", "M5"):
                if base_code in recs_by_method and e2e_users:
                    sub_recs_b = {u: recs_by_method[base_code][u] for u in e2e_users}
                    sub_lats_b = {u: latencies_by_method[base_code][u] for u in e2e_users}
                    pu_b = _collect_per_user_metrics(
                        base_code, e2e_users, subset_gt, sub_recs_b, sub_lats_b, k_values,
                        sim_matrix, item_ids, item_counts, total_train_interactions, len(all_items),
                    )
                    subset_pu[base_code] = pu_b
                    s_row_b, cis_b = _summarize_method(
                        base_code, e2e_users, sub_recs_b, pu_b, k_values, all_items,
                        seed=args.seed, candidate_recall=mean_candidate_recall,
                    )
                    gemini_subset_summary_rows.append(s_row_b)
                    gemini_subset_ci_map[base_code] = cis_b

            if e2e_users:
                pu_e2e = _collect_per_user_metrics(
                    "M6_e2e", e2e_users, subset_gt, e2e_recs, m6_lats, k_values,
                    sim_matrix, item_ids, item_counts, total_train_interactions, len(all_items),
                )
                subset_pu["M6_e2e"] = pu_e2e
                s_row_e2e, cis_e2e = _summarize_method(
                    "M6_e2e", e2e_users, e2e_recs, pu_e2e, k_values, all_items,
                    seed=args.seed, candidate_recall=mean_candidate_recall,
                )
                s_row_e2e["method_name"] = "M6: Hybrid+Gemini (End-to-End)"
                gemini_subset_summary_rows.append(s_row_e2e)
                gemini_subset_ci_map["M6_e2e"] = cis_e2e

            if succ_users:
                succ_gt = {u: eval_gt[u] for u in succ_users}
                for base_code in ("M4", "M5"):
                    if base_code in recs_by_method:
                        sub_recs_s = {u: recs_by_method[base_code][u] for u in succ_users}
                        sub_lats_s = {u: latencies_by_method[base_code][u] for u in succ_users}
                        tag = f"{base_code}_succ"
                        pu_s = _collect_per_user_metrics(
                            tag, succ_users, succ_gt, sub_recs_s, sub_lats_s, k_values,
                            sim_matrix, item_ids, item_counts, total_train_interactions, len(all_items),
                        )
                        subset_pu[tag] = pu_s
                        s_row_s, cis_s = _summarize_method(
                            tag, succ_users, sub_recs_s, pu_s, k_values, all_items,
                            seed=args.seed, candidate_recall=mean_candidate_recall,
                        )
                        s_row_s["method_name"] = f"{METHOD_LABELS[base_code]} (Successful Subset)"
                        gemini_subset_summary_rows.append(s_row_s)
                        gemini_subset_ci_map[tag] = cis_s

                pu_succ = _collect_per_user_metrics(
                    "M6_succ", succ_users, succ_gt, succ_recs, succ_lats, k_values,
                    sim_matrix, item_ids, item_counts, total_train_interactions, len(all_items),
                )
                subset_pu["M6_succ"] = pu_succ
                s_row_succ, cis_succ = _summarize_method(
                    "M6_succ", succ_users, succ_recs, pu_succ, k_values, all_items,
                    seed=args.seed, candidate_recall=mean_candidate_recall,
                )
                s_row_succ["method_name"] = "M6: Hybrid+Gemini (Successful Only)"
                gemini_subset_summary_rows.append(s_row_succ)
                gemini_subset_ci_map["M6_succ"] = cis_succ

            paired_targets = [
                ("M4", "M5"),
                ("M4", "M6_e2e"),
                ("M5", "M6_e2e"),
                ("M4_succ", "M6_succ"),
                ("M5_succ", "M6_succ"),
            ]
            paired_metrics = [
                "precision@5", "recall@5", "ndcg@5",
                "precision@10", "recall@10", "ndcg@10", "hit_rate@10",
                "map@10", "mrr@10", "ild@10", "novelty@10",
            ]
            gemini_paired_rows = run_paired_comparisons(
                subset_pu, paired_targets, paired_metrics, n_bootstrap=2000, seed=args.seed
            )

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

    for mcode in ("M1", "M2", "M3", "M4", "M5", "M6"):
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
        cand_rec = mean_candidate_recall if mcode in ("M4", "M5", "M6") else None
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
        ("M4", "M6"),
        ("M5", "M6"),
    ]
    stat_metrics = ["precision@10", "recall@10", "ndcg@10", "map@10", "mrr@10", "ild@10", "novelty@10"]
    stat_rows = run_paired_comparisons(
        per_user_by_method, pairs_to_test, stat_metrics, n_bootstrap=2000, seed=args.seed
    )

    # Controlled Cold-Start Evaluation (k_obs = 0, 1, 3, 5) with val_df consistently excluded
    cold_start_rows: List[Dict[str, Any]] = []
    cold_start_cis: Dict[int, Any] = {}
    cold_start_comparisons: List[Dict[str, Any]] = []
    cold_start_isolation_audit: Dict[str, Any] = {}
    adaptive_tuning: Optional[Dict[str, Any]] = None
    if not args.skip_cold_start and args.cold_start_users > 0:
        if getattr(args, "include_adaptive_cold_start", False):
            logger.info("Tuning adaptive cold-start methods exclusively on validation split")
            adaptive_tuning = tune_adaptive_cold_start_on_validation(
                train_df=loader.train_df,
                val_df=loader.val_df,
                genre_matrix=genre_matrix,
                sim_matrix=sim_matrix,
                item_ids=item_ids,
                svd_params=best_svd_cfg,
                k_levels=cold_levels,
                k=10,
                max_val_users=args.cold_start_users,
                positive_threshold=POSITIVE_RATING_THRESHOLD,
                random_state=args.seed,
            )
            logger.info(
                "Frozen adaptive validation params | SVD-FoldIn reg=%s | Pop+Content=%s | Adaptive-Hybrid=%s",
                adaptive_tuning["svd_fold_in"].get("reg_fold"),
                adaptive_tuning["pop_content"],
                adaptive_tuning["adaptive_hybrid"],
            )

        logger.info(
            "Running controlled cold-start evaluation (levels=%s, cap=%d users, excluding val_df)",
            cold_levels,
            args.cold_start_users,
        )
        cs_result = evaluate_controlled_cold_start(
            train_df=loader.train_df,
            test_df=loader.test_df,
            genre_matrix=genre_matrix,
            sim_matrix=sim_matrix,
            item_ids=item_ids,
            svd_params=best_svd_cfg,
            hybrid_alpha=best_alpha,
            k_levels=cold_levels,
            k=10,
            max_eval_users=args.cold_start_users,
            positive_threshold=POSITIVE_RATING_THRESHOLD,
            random_state=args.seed,
            val_df=loader.val_df,
            mmr_lambda=best_lambda,
            candidate_pool_size=args.candidate_pool_size,
            item_details=loader.item_details,
            adaptive_config=adaptive_tuning,
        )
        cold_start_cis = cs_result.get("cis_by_level", {})
        cold_start_comparisons = cs_result.get("paired_comparisons", [])
        cold_start_isolation_audit = {
            "val_items_excluded": cs_result["val_items_excluded"],
            "n_eval_users": cs_result["n_eval_users"],
            "levels": cs_result["isolation_audit"],
        }
        cs_label_map = {
            "Popularity": METHOD_LABELS["M1"],
            "SVD": METHOD_LABELS["M2"],
            "Content-Profile": METHOD_LABELS["M3"],
            "Hybrid": METHOD_LABELS["M4"],
            "Hybrid+MMR": METHOD_LABELS["M5"],
            "Pop+Content": "A1: Pop+Content",
            "SVD-FoldIn": "A2: SVD-FoldIn",
            "Adaptive-Hybrid": "A3: Adaptive-Hybrid",
        }
        cs_order = (
            "Popularity",
            "SVD",
            "Content-Profile",
            "Hybrid",
            "Hybrid+MMR",
            "Pop+Content",
            "SVD-FoldIn",
            "Adaptive-Hybrid",
        )
        for k_obs in cold_levels:
            lvl_metrics = cs_result["levels"].get(int(k_obs), {})
            lvl_cis = cold_start_cis.get(int(k_obs), {})
            for cs_key in cs_order:
                if cs_key not in lvl_metrics:
                    continue
                ev = lvl_metrics[cs_key]
                ndcg_ci = lvl_cis.get(cs_key, {}).get("ndcg@10", {})
                ild_ci = lvl_cis.get(cs_key, {}).get("ild@10", {})
                cold_start_rows.append(
                    {
                        "k_obs": int(k_obs),
                        "method": cs_label_map[cs_key],
                        "n_users": ev["n_users"],
                        "precision@10": ev["precision_at_k"],
                        "recall@10": ev["recall_at_k"],
                        "ndcg@10": ev["ndcg_at_k"],
                        "ndcg@10_ci_low": ndcg_ci.get("ci_low"),
                        "ndcg@10_ci_high": ndcg_ci.get("ci_high"),
                        "hit_rate@10": ev["hit_rate_at_k"],
                        "map@10": ev["map_at_k"],
                        "mrr@10": ev["mrr_at_k"],
                        "ild@10": ev["ild"],
                        "ild@10_ci_low": ild_ci.get("ci_low"),
                        "ild@10_ci_high": ild_ci.get("ci_high"),
                        "coverage@10": ev["catalog_coverage"],
                    }
                )

    # Save artifacts
    _write_csv(os.path.join(out_dir, "per_user_metrics.csv"), per_user_csv_rows)
    _write_csv(os.path.join(out_dir, "summary_metrics.csv"), summary_rows)
    _write_csv(os.path.join(out_dir, "statistical_comparisons.csv"), stat_rows)
    _write_csv(os.path.join(out_dir, "cold_start_results.csv"), cold_start_rows)
    if cold_start_cis:
        with open(os.path.join(out_dir, "cold_start_cis.json"), "w", encoding="utf-8") as f:
            json.dump({str(k): v for k, v in cold_start_cis.items()}, f, indent=2)
    if cold_start_comparisons:
        _write_csv(os.path.join(out_dir, "cold_start_comparisons.csv"), cold_start_comparisons)
    if pool_sensitivity is not None:
        _write_csv(os.path.join(out_dir, "validation_pool_sensitivity.csv"), pool_sensitivity["rows"])
        with open(os.path.join(out_dir, "validation_pool_sensitivity.json"), "w", encoding="utf-8") as f:
            json.dump(pool_sensitivity, f, indent=2)
    if gemini_subset_summary_rows:
        _write_csv(os.path.join(out_dir, "gemini_subset_summary.csv"), gemini_subset_summary_rows)
        with open(os.path.join(out_dir, "gemini_subset_cis.json"), "w", encoding="utf-8") as f:
            json.dump(gemini_subset_ci_map, f, indent=2)
    if gemini_paired_rows:
        _write_csv(os.path.join(out_dir, "gemini_paired_comparisons.csv"), gemini_paired_rows)
    if gemini_response_records:
        with open(os.path.join(out_dir, "gemini_per_user_responses.json"), "w", encoding="utf-8") as f:
            json.dump(gemini_response_records, f, indent=2)

    with open(os.path.join(out_dir, "confidence_intervals.json"), "w", encoding="utf-8") as f:
        json.dump(ci_map, f, indent=2)

    api_telemetry_payload = {
        "gemini_evaluation": gemini_status,
        "telemetry": gemini_telemetry.summary(),
    }
    with open(os.path.join(out_dir, "api_telemetry.json"), "w", encoding="utf-8") as f:
        json.dump(api_telemetry_payload, f, indent=2)

    train_user_set = set(int(u) for u in loader.train_df["user_id"].unique())
    config_payload = {
        "cli_args": vars(args),
        "split_protocol": split_protocol,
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
        "validation_pool_sensitivity": pool_sensitivity,
        "adaptive_cold_start_tuning": adaptive_tuning,
        "cohort": {
            "total_test_users": len(all_test_users),
            "eligible_test_users": len(eligible_users),
            "zero_relevant_test_users": len(zero_relevant_users),
            "evaluated_users": len(eval_users),
            "evaluated_warm_users_in_train": sum(1 for u in eval_users if u in train_user_set),
            "evaluated_cold_users_not_in_train": sum(1 for u in eval_users if u not in train_user_set),
        },
        "sampling_procedure": sampling_info,
        "cold_start_isolation_audit": cold_start_isolation_audit,
        "split_statistics": loader.split_stats,
        "dataset_fingerprints": compute_dataset_fingerprints(),
        "provenance": collect_runtime_provenance(),
    }
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2)
    if sampling_info.get("sampling_method") != "full_population":
        with open(os.path.join(out_dir, "sampling_procedure.json"), "w", encoding="utf-8") as f:
            json.dump(sampling_info, f, indent=2)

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
