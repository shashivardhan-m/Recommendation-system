"""Reporting, CSV export, and chart generation helpers for benchmark runs."""

from collections import defaultdict
import csv
import os
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# Ensure writable Matplotlib cache directory before importing matplotlib
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "mpl_recsys_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from recommendation.diversity import intra_list_diversity
from recommendation.evaluator import (
    average_precision_at_k,
    catalog_coverage,
    hit_rate_at_k,
    ndcg_at_k,
    novelty_at_k,
    popularity_bias_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)
from recommendation.statistics import bootstrap_mean_ci

METHOD_LABELS = {
    "M1": "M1: Popularity",
    "M2": "M2: SVD",
    "M3": "M3: Content-Based",
    "M4": "M4: Hybrid",
    "M5": "M5: Hybrid+MMR",
    "M6": "M6: Hybrid+Gemini",
}


def collect_per_user_metrics(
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
    """Compute per-user ranking and beyond-accuracy metrics across requested cutoffs."""
    _ = method_name
    per_user: Dict[int, Dict[str, float]] = {}
    k_main = 10 if 10 in k_values else max(k_values)
    for uid in eval_users:
        rel = eval_gt[uid]
        ranked = recs_map.get(uid, [])
        row: Dict[str, float] = {"latency_sec": latencies.get(uid, 0.0)}
        for k in k_values:
            row[f"precision@{k}"] = precision_at_k(rel, ranked, k)
            row[f"recall@{k}"] = recall_at_k(rel, ranked, k)
            row[f"ndcg@{k}"] = ndcg_at_k(rel, ranked, k)
            row[f"hit_rate@{k}"] = hit_rate_at_k(rel, ranked, k)
        row[f"map@{k_main}"] = average_precision_at_k(rel, ranked, k_main)
        row[f"mrr@{k_main}"] = reciprocal_rank_at_k(rel, ranked, k_main)
        row[f"ild@{k_main}"] = intra_list_diversity(ranked[:k_main], sim_matrix, item_ids)
        row[f"novelty@{k_main}"] = novelty_at_k(
            ranked, item_counts, total_train_interactions, catalog_size, k=k_main
        )
        row[f"popularity_bias@{k_main}"] = popularity_bias_at_k(ranked, item_counts, k=k_main)
        per_user[uid] = row
    return per_user


def summarize_method(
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
    """Aggregate summary stats and 95% bootstrap CIs for a recommendation method."""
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
    metric_names.extend(
        [
            f"map@{k_main}",
            f"mrr@{k_main}",
            f"ild@{k_main}",
            f"novelty@{k_main}",
            f"popularity_bias@{k_main}",
        ]
    )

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


def generate_charts(
    charts_dir: str,
    summary_rows: List[Dict[str, Any]],
    ci_map: Dict[str, Dict[str, Dict[str, float]]],
    cold_start_rows: List[Dict[str, Any]],
) -> List[str]:
    """Generate reproducible PNG charts summarizing accuracy, diversity, cold-start, and latency."""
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
        ax2.annotate(
            r["method_code"],
            (r["popularity_bias@10"], r["novelty@10"]),
            xytext=(4, 4),
            textcoords="offset points",
        )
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


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    """Write a non-empty list of dictionaries to a UTF-8 CSV file."""
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
