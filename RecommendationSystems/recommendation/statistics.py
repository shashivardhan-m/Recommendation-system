"""
Statistical Evaluation Module for Recommender Systems.

Provides:
- Paired user-level bootstrap 95% confidence intervals
- Paired t-test and Wilcoxon signed-rank test
- Paired Cohen's d_z effect size
- Holm-Bonferroni multiple-comparison p-value correction
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy import stats


def bootstrap_mean_ci(
    values: Sequence[float],
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute sample mean and user-level bootstrap percentile confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}

    rng = np.random.default_rng(seed)
    n = arr.size
    if n == 1:
        val = float(arr[0])
        return {"mean": val, "std": 0.0, "ci_low": val, "ci_high": val, "n": 1}

    indices = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = arr[indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    ci_low, ci_high = np.quantile(boot_means, [alpha, 1.0 - alpha])

    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n": int(n),
    }


def paired_cohens_dz(diffs: Sequence[float]) -> float:
    """Compute paired Cohen's d_z = mean(diff) / std(diff, ddof=1)."""
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size < 2:
        return 0.0
    sd = float(np.std(arr, ddof=1))
    if sd == 0.0 or np.isclose(sd, 0.0):
        return 0.0
    return float(np.mean(arr) / sd)


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Apply Holm-Bonferroni step-down adjustment to a sequence of p-values."""
    m = len(p_values)
    if m == 0:
        return []

    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda pair: pair[1])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        factor = m - rank
        adj = min(1.0, p_val * factor)
        running_max = max(running_max, adj)
        adjusted[orig_idx] = float(running_max)
    return adjusted


def paired_comparison(
    values_a: Sequence[float],
    values_b: Sequence[float],
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare two methods on identical paired users (diff = B - A)."""
    arr_a = np.asarray(values_a, dtype=np.float64)
    arr_b = np.asarray(values_b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError("Paired arrays must have identical shape")
    if arr_a.size == 0:
        raise ValueError("Paired arrays must be non-empty")

    diffs = arr_b - arr_a
    ci_stats = bootstrap_mean_ci(
        diffs, n_bootstrap=n_bootstrap, confidence=confidence, seed=seed
    )
    dz = paired_cohens_dz(diffs)

    if arr_a.size < 2 or np.allclose(diffs, 0.0):
        t_stat, t_pval = 0.0, 1.0
        w_stat, w_pval = 0.0, 1.0
    else:
        t_res = stats.ttest_rel(arr_b, arr_a)
        t_stat = float(t_res.statistic) if not np.isnan(t_res.statistic) else 0.0
        t_pval = float(t_res.pvalue) if not np.isnan(t_res.pvalue) else 1.0

        non_zero = diffs[~np.isclose(diffs, 0.0)]
        if non_zero.size == 0:
            w_stat, w_pval = 0.0, 1.0
        else:
            w_res = stats.wilcoxon(non_zero, zero_method="wilcox")
            w_stat = float(w_res.statistic)
            w_pval = float(w_res.pvalue)

    return {
        "n_users": int(arr_a.size),
        "mean_a": float(np.mean(arr_a)),
        "mean_b": float(np.mean(arr_b)),
        "mean_diff": ci_stats["mean"],
        "ci_low": ci_stats["ci_low"],
        "ci_high": ci_stats["ci_high"],
        "cohens_dz": dz,
        "t_stat": t_stat,
        "t_pvalue": t_pval,
        "wilcoxon_stat": w_stat,
        "wilcoxon_pvalue": w_pval,
    }


def run_paired_comparisons(
    per_user_metrics: Dict[str, Dict[int, Dict[str, float]]],
    pairs: Sequence[Tuple[str, str]],
    metrics: Sequence[str],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Run paired comparisons across method pairs and metrics with Holm-Bonferroni correction."""
    rows: List[Dict[str, Any]] = []
    for metric in metrics:
        metric_rows: List[Dict[str, Any]] = []
        for method_a, method_b in pairs:
            if method_a not in per_user_metrics or method_b not in per_user_metrics:
                continue
            users_a = per_user_metrics[method_a]
            users_b = per_user_metrics[method_b]
            common_users = sorted(set(users_a.keys()) & set(users_b.keys()))
            if not common_users:
                continue

            vals_a = [users_a[u][metric] for u in common_users]
            vals_b = [users_b[u][metric] for u in common_users]
            res = paired_comparison(
                vals_a, vals_b, n_bootstrap=n_bootstrap, seed=seed
            )
            res["metric"] = metric
            res["method_a"] = method_a
            res["method_b"] = method_b
            metric_rows.append(res)

        if metric_rows:
            adj_t = holm_bonferroni_adjust([r["t_pvalue"] for r in metric_rows])
            adj_w = holm_bonferroni_adjust([r["wilcoxon_pvalue"] for r in metric_rows])
            for r, p_t, p_w in zip(metric_rows, adj_t, adj_w):
                r["t_pvalue_holm"] = p_t
                r["wilcoxon_pvalue_holm"] = p_w
            rows.extend(metric_rows)

    return rows
