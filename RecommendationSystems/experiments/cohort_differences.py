"""Paired nDCG@10 differences, resampling users within training-history groups."""
import numpy as np


def paired_cohorts(rows, train_users, seed):
    scores = {}
    for row in rows:
        if row["method"] not in {"M1", "M4", "M5"} or "ndcg@10" not in row:
            continue
        scores.setdefault(int(row["user_id"]), {})[row["method"]] = float(row["ndcg@10"])
    if not scores or any(len(s) != 3 for s in scores.values()):
        return None

    rng = np.random.default_rng(seed)
    report = {"metric": "ndcg@10", "seed": seed, "bootstrap_samples": 2000}
    for label, seen in (("new_to_training", False), ("returning", True)):
        group = [scores[u] for u in sorted(scores) if (u in train_users) == seen]
        result = {"users": len(group)}
        report[label] = result
        if not group:
            continue
        draws = rng.integers(len(group), size=(2000, len(group)))
        for baseline in ("M1", "M4"):
            delta = np.array([s["M5"] - s[baseline] for s in group])
            result["M5_minus_" + baseline] = {
                "mean": float(delta.mean()),
                "paired_95ci": np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist(),
            }
    return report
