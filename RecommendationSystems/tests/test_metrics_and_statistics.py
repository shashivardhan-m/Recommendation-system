"""Hand-calculated unit tests for every accuracy, beyond-accuracy, rating, and statistical metric."""

import math
import unittest

import numpy as np

from recommendation import evaluator, statistics


class TestHandCalculatedMetrics(unittest.TestCase):
    def test_precision_recall_hit_rate_map_mrr_ndcg(self):
        # Relevant set: {10, 20, 30} (size 3)
        # Ranked list (10 items): hits at ranks 2 (item 20) and 5 (item 10)
        relevant = {10, 20, 30}
        ranked = [1, 20, 2, 3, 10, 4, 5, 6, 7, 8]

        # At k=5: 2 hits ({20, 10})
        self.assertAlmostEqual(evaluator.precision_at_k(relevant, ranked, 5), 2.0 / 5.0)
        self.assertAlmostEqual(evaluator.recall_at_k(relevant, ranked, 5), 2.0 / 3.0)
        self.assertAlmostEqual(evaluator.hit_rate_at_k(relevant, ranked, 5), 1.0)

        # NDCG@5: DCG = 1/log2(3) + 1/log2(6); IDCG(3 hits) = 1/log2(2) + 1/log2(3) + 1/log2(4)
        dcg5 = (1.0 / math.log2(3)) + (1.0 / math.log2(6))
        idcg5 = (1.0 / math.log2(2)) + (1.0 / math.log2(3)) + (1.0 / math.log2(4))
        self.assertAlmostEqual(evaluator.ndcg_at_k(relevant, ranked, 5), dcg5 / idcg5, places=10)

        # At k=10: still 2 hits
        self.assertAlmostEqual(evaluator.precision_at_k(relevant, ranked, 10), 2.0 / 10.0)
        self.assertAlmostEqual(evaluator.recall_at_k(relevant, ranked, 10), 2.0 / 3.0)
        self.assertAlmostEqual(evaluator.hit_rate_at_k(relevant, ranked, 10), 1.0)
        self.assertAlmostEqual(evaluator.ndcg_at_k(relevant, ranked, 10), dcg5 / idcg5, places=10)

        # AP@10: hit1 at rank 2 (P@2 = 1/2), hit2 at rank 5 (P@5 = 2/5), denom = min(3, 10) = 3
        expected_ap10 = ((1.0 / 2.0) + (2.0 / 5.0)) / 3.0
        self.assertAlmostEqual(evaluator.average_precision_at_k(relevant, ranked, 10), expected_ap10, places=10)

        # RR@10: first hit at rank 2 => 1/2
        self.assertAlmostEqual(evaluator.reciprocal_rank_at_k(relevant, ranked, 10), 0.5, places=10)

        # Miss case at k=1
        self.assertAlmostEqual(evaluator.hit_rate_at_k(relevant, ranked, 1), 0.0)
        self.assertAlmostEqual(evaluator.reciprocal_rank_at_k(relevant, ranked, 1), 0.0)

    def test_map_mrr_zero_relevant_user_handling(self):
        gt = {
            1: {10, 20},  # AP@10: hits at 1 (1/1) & 3 (2/3) -> (1 + 2/3)/2 = 5/6; RR=1.0
            2: {50},      # miss -> AP=0.0, RR=0.0
            3: set(),     # zero relevant items -> excluded cleanly and counted
        }
        recs = {
            1: [10, 99, 20, 98],
            2: [1, 2, 3, 4],
            3: [1, 2, 3, 4],
        }
        self.assertAlmostEqual(evaluator.map_at_k(gt, recs, 10), ((5.0 / 6.0) + 0.0) / 2.0, places=10)
        self.assertAlmostEqual(evaluator.mrr_at_k(gt, recs, 10), 0.5, places=10)

        ev = evaluator.evaluate_recommendations(gt, recs, k=10, all_items={1, 2, 3, 4, 10, 20, 50, 98, 99, 100})
        self.assertEqual(ev["n_users"], 2)
        self.assertEqual(ev["n_zero_relevant_users"], 1)
        # Union of recs for evaluated users 1 & 2 = {10, 99, 20, 98, 1, 2, 3, 4} = 8 / 10 = 80%
        self.assertAlmostEqual(ev["catalog_coverage"], 80.0, places=8)

    def test_rmse_and_mae(self):
        y_true = [5.0, 3.0, 4.0, 2.0]
        y_pred = [4.0, 3.0, 5.0, 4.0]
        # Errors: [1, 0, -1, -2] -> sq: [1, 0, 1, 4], mean=1.5, sqrt(1.5); abs: [1, 0, 1, 2], mean=1.0
        self.assertAlmostEqual(evaluator.rmse_score(y_true, y_pred), math.sqrt(1.5), places=10)
        self.assertAlmostEqual(evaluator.mae_score(y_true, y_pred), 1.0, places=10)

    def test_novelty_popularity_bias_and_ild(self):
        # Catalog of 4 items, total_train_interactions = 10
        item_counts = {1: 5, 2: 3, 3: 1, 4: 1}
        ranked = [1, 3]
        # Popularity bias = mean(5, 1) = 3.0
        self.assertAlmostEqual(evaluator.popularity_bias_at_k(ranked, item_counts, k=2), 3.0)

        # Novelty (Laplace smoothed denom = 10 + 4 = 14):
        # p(1) = (5+1)/14 = 6/14, p(3) = (1+1)/14 = 2/14
        expected_nov = 0.5 * (-math.log2(6.0 / 14.0) - math.log2(2.0 / 14.0))
        self.assertAlmostEqual(
            evaluator.novelty_at_k(ranked, item_counts, total_train_interactions=10, catalog_size=4, k=2),
            expected_nov,
            places=10,
        )

        # Orthogonal items -> cosine sim = 0 -> ILD = 1.0; identical items -> ILD = 0.0
        sim = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
        item_ids = [1, 2, 3]
        self.assertAlmostEqual(evaluator.intra_list_diversity([1, 2], sim, item_ids), 1.0)
        self.assertAlmostEqual(evaluator.intra_list_diversity([1, 3], sim, item_ids), 0.0)


class TestStatisticsModule(unittest.TestCase):
    def test_bootstrap_ci_cohens_dz_and_holm_bonferroni(self):
        a = [0.1, 0.2, 0.1, 0.3, 0.2, 0.1]
        b = [0.3, 0.4, 0.3, 0.5, 0.4, 0.3]
        # Every paired difference is +0.2 -> mean_diff = 0.2, std = 0 -> ci = [0.2, 0.2], dz = 0.0
        comp = statistics.paired_comparison(a, b, n_bootstrap=500, seed=42)
        self.assertAlmostEqual(comp["mean_diff"], 0.2)
        self.assertAlmostEqual(comp["ci_low"], 0.2)
        self.assertAlmostEqual(comp["ci_high"], 0.2)
        self.assertAlmostEqual(comp["cohens_dz"], 0.0)

        # Paired differences with variance: diffs = [0.1, 0.3, 0.2, 0.4]
        a2 = [0.0, 0.0, 0.0, 0.0]
        b2 = [0.1, 0.3, 0.2, 0.4]
        diffs = np.array(b2) - np.array(a2)
        expected_dz = float(np.mean(diffs) / np.std(diffs, ddof=1))
        comp2 = statistics.paired_comparison(a2, b2, n_bootstrap=500, seed=42)
        self.assertAlmostEqual(comp2["cohens_dz"], expected_dz, places=10)
        self.assertLess(comp2["ci_low"], comp2["mean_diff"])
        self.assertGreater(comp2["ci_high"], comp2["mean_diff"])

        # Hand-calculated Holm-Bonferroni on [0.01, 0.04, 0.03] (sorted: 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotonic max=0.06)
        adj = statistics.holm_bonferroni_adjust([0.01, 0.04, 0.03])
        self.assertAlmostEqual(adj[0], 0.03, places=10)
        self.assertAlmostEqual(adj[1], 0.06, places=10)
        self.assertAlmostEqual(adj[2], 0.06, places=10)


if __name__ == "__main__":
    unittest.main()
