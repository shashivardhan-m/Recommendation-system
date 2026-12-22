"""Comprehensive unit tests for the core traditional recommendation engine."""

import inspect
import os
import tempfile
import unittest

import numpy as np

from recommendation import (
    collaborative,
    config,
    content_based,
    data_loader,
    diversity,
    evaluator,
    hybrid,
    popularity,
)


class TestConfigAndPaths(unittest.TestCase):
    def test_no_hardcoded_user_paths_in_core_modules(self):
        for mod in (config, data_loader, content_based, collaborative, hybrid):
            src = inspect.getsource(mod)
            self.assertNotIn("/Users/", src)

    def test_dataset_files_resolve_and_exist(self):
        for fname in ("u.data", "u.item", "u.genre"):
            resolved = config.resolve_ml100k_file(fname)
            self.assertTrue(os.path.isfile(resolved), f"Missing {fname} at {resolved}")

    def test_validate_config_logic(self):
        valid_cfg = dict(config.CONFIG)
        self.assertTrue(config.validate_config(valid_cfg))

        # Disabled Gemini with no key must be valid
        disabled_cfg = dict(config.CONFIG, gemini_enabled=False, gemini_api_key=None)
        self.assertTrue(config.validate_config(disabled_cfg))

        # Enabled Gemini without API key must be invalid (was inverted before)
        missing_key_cfg = dict(config.CONFIG, gemini_enabled=True, gemini_api_key=None)
        self.assertFalse(config.validate_config(missing_key_cfg))

        # Invalid hybrid alpha & weighting
        self.assertFalse(config.validate_config(dict(config.CONFIG, hybrid_alpha=1.5)))
        self.assertFalse(config.validate_config(dict(config.CONFIG, hybrid_weighting="bad")))
        self.assertFalse(config.validate_config(dict(config.CONFIG, mmr_lambda=-0.1)))


class TestDataLoader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loader = data_loader.load_ml100k()

    def test_dataset_dimensions_and_timestamps(self):
        self.assertEqual(self.loader.n_users, 943)
        self.assertEqual(self.loader.n_items, 1682)
        self.assertEqual(self.loader.n_ratings, 100000)
        self.assertIn("timestamp", self.loader.ratings_df.columns)

    def test_raw_vs_internal_user_interactions(self):
        for raw_uid in (1, 196, 943):
            expected = {
                int(row.item_id): float(row.rating)
                for row in self.loader.ratings_df[
                    self.loader.ratings_df["user_id"] == raw_uid
                ].itertuples()
            }
            actual = dict(self.loader.get_user_interactions(raw_uid))
            self.assertEqual(actual, expected)

        # Unknown and invalid users handled gracefully
        self.assertEqual(self.loader.get_user_interactions(999999), [])
        self.assertEqual(self.loader.get_user_interactions("not_an_id"), [])

    def test_temporal_split_prevents_leakage(self):
        trainset, testset = self.loader.split_data(test_size=0.2, temporal=True)
        self.assertGreater(trainset.n_ratings, 0)
        self.assertGreater(len(testset), 0)

        df = self.loader.ratings_df
        ts_lookup = {
            (int(r.user_id), int(r.item_id)): int(r.timestamp)
            for r in df.itertuples()
        }

        train_max_ts = {}
        for inner_uid, inner_iid, _ in trainset.all_ratings():
            uid = int(trainset.to_raw_uid(inner_uid))
            iid = int(trainset.to_raw_iid(inner_iid))
            t = ts_lookup[(uid, iid)]
            if uid not in train_max_ts or t > train_max_ts[uid]:
                train_max_ts[uid] = t

        for uid, iid, _ in testset:
            self.assertGreaterEqual(ts_lookup[(uid, iid)], train_max_ts[uid])


class TestCollaborativeFiltering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loader = data_loader.load_ml100k()
        cls.trainset, cls.testset = cls.loader.split_data(test_size=0.2, temporal=True)
        cls.svd, _ = collaborative.train_svd_model(
            trainset=cls.trainset, n_factors=20, n_epochs=10, random_state=42
        )

    def test_reproducible_training_and_prediction(self):
        svd_2, _ = collaborative.train_svd_model(
            trainset=self.trainset, n_factors=20, n_epochs=10, random_state=42
        )
        p1 = collaborative.predict_rating(self.svd, 1, 50, trainset=self.trainset)
        p2 = collaborative.predict_rating(svd_2, 1, 50, trainset=self.trainset)
        self.assertAlmostEqual(p1, p2, places=8)
        self.assertTrue(1.0 <= p1 <= 5.0)

    def test_unknown_user_and_unknown_item_prediction(self):
        p_unk_user = collaborative.predict_rating(self.svd, 999999, 1, self.trainset)
        p_unk_item = collaborative.predict_rating(self.svd, 1, 999999, self.trainset)
        p_both_unk = collaborative.predict_rating(self.svd, 999999, 888888, self.trainset)
        p_none = collaborative.predict_rating(None, 1, 1)
        for pred in (p_unk_user, p_unk_item, p_both_unk, p_none):
            self.assertIsInstance(pred, float)
            self.assertTrue(1.0 <= pred <= 5.0)

    def test_top_n_excludes_rated_and_duplicates(self):
        rated = {iid for iid, _ in self.loader.get_user_interactions(1, self.trainset)}
        preds = collaborative.get_top_n_predictions(
            self.svd, self.trainset, n=10, user_ids=[1, 999999]
        )
        self.assertEqual(len(preds[1]), 10)
        rec_ids_1 = [iid for iid, _ in preds[1]]
        self.assertEqual(len(rec_ids_1), len(set(rec_ids_1)))
        self.assertTrue(rated.isdisjoint(set(rec_ids_1)))

        # Unknown user still gets valid non-duplicate recommendations
        self.assertEqual(len(preds[999999]), 10)
        rec_ids_unk = [iid for iid, _ in preds[999999]]
        self.assertEqual(len(rec_ids_unk), len(set(rec_ids_unk)))

    def test_model_persistence_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "svd_test.pkl")
            saved_path = collaborative.save_svd_model(self.svd, self.trainset, model_path)
            self.assertTrue(os.path.isfile(saved_path))

            from recommendation.artifact_versioning import write_model_manifest
            with self.assertRaisesRegex(ValueError, "Missing manifest"):
                collaborative.load_svd_model(saved_path)
            write_model_manifest({"svd": saved_path}, {}, output_dir=tmpdir)
            loaded_svd, loaded_ts = collaborative.load_svd_model(saved_path)
            self.assertAlmostEqual(
                collaborative.predict_rating(self.svd, 10, 100, self.trainset),
                collaborative.predict_rating(loaded_svd, 10, 100, loaded_ts),
                places=8,
            )


class TestContentBasedFiltering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (
            cls.genre_matrix,
            cls.sim_matrix,
            cls.item_ids,
            cls.titles,
            cls.genre_names,
        ) = content_based.compute_content_features()

    def test_all_19_genres_parsed_correctly(self):
        self.assertEqual(len(self.genre_names), 19)
        self.assertEqual(self.genre_matrix.shape, (1682, 19))

        meta = content_based.load_item_metadata()
        # Item 1: Toy Story (1995) -> Animation, Children's, Comedy
        self.assertEqual(meta[1], "Animation Children's Comedy")
        # Item 2: GoldenEye (1995) -> Action, Adventure, Thriller
        self.assertEqual(meta[2], "Action Adventure Thriller")

    def test_item_similarity_and_self_exclusion(self):
        self.assertEqual(self.sim_matrix.shape, (1682, 1682))
        recs = content_based.get_content_based_recommendations(
            1, self.sim_matrix, self.item_ids, n=10
        )
        self.assertEqual(len(recs), 10)
        rec_ids = [iid for iid, _ in recs]
        self.assertNotIn(1, rec_ids)
        self.assertEqual(len(rec_ids), len(set(rec_ids)))

        # Unknown item returns empty list
        self.assertEqual(
            content_based.get_content_based_recommendations(
                999999, self.sim_matrix, self.item_ids, n=5
            ),
            [],
        )

    def test_user_preference_profile_positive_only(self):
        # User likes Toy Story (1: Animation/Children's/Comedy), dislikes GoldenEye (2: Action/Adventure/Thriller)
        interactions = [(1, 5.0), (2, 1.0)]
        profile = content_based.build_user_profile(
            interactions, self.genre_matrix, self.item_ids, positive_threshold=3.5
        )
        self.assertIsNotNone(profile)
        self.assertAlmostEqual(float(np.linalg.norm(profile)), 1.0, places=6)

        recs = content_based.get_user_content_recommendations(
            interactions, self.genre_matrix, self.item_ids, n=5, positive_threshold=3.5
        )
        self.assertEqual(len(recs), 5)
        rec_ids = [iid for iid, _ in recs]
        self.assertNotIn(1, rec_ids)
        self.assertNotIn(2, rec_ids)

        meta = content_based.load_item_metadata()
        # Top recommendation should share Animation / Children's / Comedy genres
        top_genres = set(meta[rec_ids[0]].split())
        self.assertTrue(bool(top_genres & {"Animation", "Children's", "Comedy"}))

        # All-negative interactions yield no profile and empty recs
        self.assertIsNone(
            content_based.build_user_profile(
                [(1, 2.0), (2, 1.0)], self.genre_matrix, self.item_ids, positive_threshold=3.5
            )
        )


class TestPopularityAndHybridAndMMR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loader = data_loader.load_ml100k()
        cls.trainset, cls.testset = cls.loader.split_data(test_size=0.2, temporal=True)
        cls.system = hybrid.train_hybrid_system(
            alpha=0.5,
            n_factors=20,
            n_epochs=10,
            random_state=42,
            trainset=cls.trainset,
        )

    def test_popularity_baseline(self):
        pop_model = self.system["popularity_model"]
        rated = {iid for iid, _ in self.loader.get_user_interactions(1, self.trainset)}
        recs = popularity.get_popularity_recommendations(
            pop_model, user_id=1, trainset=self.trainset, n=10
        )
        self.assertEqual(len(recs), 10)
        rec_ids = [iid for iid, _ in recs]
        self.assertEqual(len(rec_ids), len(set(rec_ids)))
        self.assertTrue(rated.isdisjoint(set(rec_ids)))

        # Unknown user gets top-10 popular items
        unk_recs = popularity.get_popularity_recommendations(
            pop_model, user_id=999999, trainset=self.trainset, n=10
        )
        self.assertEqual(len(unk_recs), 10)

    def test_hybrid_weight_validation(self):
        for bad_alpha in (-0.1, 1.1, True, float("nan")):
            with self.assertRaises(ValueError):
                hybrid.validate_hybrid_params(bad_alpha, "alpha")
        with self.assertRaises(ValueError):
            hybrid.validate_hybrid_params(0.5, "invalid_strategy")

    def test_hybrid_extremes_and_strategies(self):
        rated = {iid for iid, _ in self.loader.get_user_interactions(1, self.trainset)}

        # alpha=1.0 should match pure collaborative top-N
        collab_only = [
            iid
            for iid, _ in collaborative.get_top_n_predictions(
                self.system["svd"], self.trainset, n=10, user_ids=[1]
            )[1]
        ]
        hybrid_alpha1 = [
            iid
            for iid, _ in hybrid.hybrid_recommendations(
                user_id=1, hybrid_system=self.system, alpha=1.0, weighting="alpha", n=10
            )
        ]
        self.assertEqual(hybrid_alpha1, collab_only)

        # alpha=0.0 should match personalized content top-N
        user_hist = self.loader.get_user_interactions(1, self.trainset)
        content_only = [
            iid
            for iid, _ in content_based.get_user_content_recommendations(
                user_hist,
                self.system["genre_matrix"],
                self.system["item_ids"],
                n=10,
                candidate_items=[
                    int(self.trainset.to_raw_iid(i)) for i in self.trainset.all_items()
                ],
            )
        ]
        hybrid_alpha0 = [
            iid
            for iid, _ in hybrid.hybrid_recommendations(
                user_id=1, hybrid_system=self.system, alpha=0.0, weighting="alpha", n=10
            )
        ]
        self.assertEqual(hybrid_alpha0, content_only)

        # Blended, ce, and wrec all return unique unseen valid items
        catalog = set(self.system["item_ids"])
        for strat in ("alpha", "ce", "wrec"):
            recs = hybrid.hybrid_recommendations(
                user_id=1, hybrid_system=self.system, alpha=0.5, weighting=strat, n=10
            )
            rec_ids = [iid for iid, _ in recs]
            self.assertEqual(len(rec_ids), 10)
            self.assertEqual(len(rec_ids), len(set(rec_ids)))
            self.assertTrue(rated.isdisjoint(set(rec_ids)))
            self.assertTrue(set(rec_ids).issubset(catalog))

    def test_hybrid_unknown_user_and_invalid_candidates(self):
        recs = hybrid.hybrid_recommendations(
            user_id=999999,
            hybrid_system=self.system,
            alpha=0.5,
            n=5,
            candidate_items=[1, 2, 2, 999999, 50, 100],
        )
        rec_ids = [iid for iid, _ in recs]
        self.assertNotIn(999999, rec_ids)
        self.assertEqual(len(rec_ids), len(set(rec_ids)))
        self.assertLessEqual(len(rec_ids), 5)

    def test_mmr_diversity_reranking(self):
        sim_matrix = self.system["sim_matrix"]
        item_ids = self.system["item_ids"]

        # Candidates heavily clustered around Toy Story's genre + diverse movies
        rel_candidates = hybrid.hybrid_recommendations(
            user_id=1, hybrid_system=self.system, alpha=0.3, n=30
        )

        # lambda=1.0 preserves relevance ordering
        mmr_pure_rel = diversity.mmr_rerank(
            rel_candidates, sim_matrix, item_ids, n=10, lambda_param=1.0
        )
        self.assertEqual([i for i, _ in mmr_pure_rel], [i for i, _ in rel_candidates[:10]])

        # lambda=0.3 increases or maintains intra-list diversity without duplicates
        mmr_diverse = diversity.mmr_rerank(
            rel_candidates, sim_matrix, item_ids, n=10, lambda_param=0.3
        )
        diverse_ids = [i for i, _ in mmr_diverse]
        self.assertEqual(len(diverse_ids), 10)
        self.assertEqual(len(diverse_ids), len(set(diverse_ids)))

        ild_rel = diversity.intra_list_diversity(
            [i for i, _ in rel_candidates[:10]], sim_matrix, item_ids
        )
        ild_div = diversity.intra_list_diversity(diverse_ids, sim_matrix, item_ids)
        self.assertGreaterEqual(ild_div, ild_rel)

        with self.assertRaises(ValueError):
            diversity.mmr_rerank(rel_candidates, sim_matrix, item_ids, lambda_param=1.5)


class TestEvaluator(unittest.TestCase):
    def test_order_sensitivity_and_duplicate_safety(self):
        relevant = {1, 2}
        good_order = [1, 2, 90, 91]
        bad_order = [90, 91, 1, 2]

        self.assertAlmostEqual(evaluator.precision_at_k(relevant, good_order, k=2), 1.0)
        self.assertAlmostEqual(evaluator.precision_at_k(relevant, bad_order, k=2), 0.0)
        self.assertAlmostEqual(evaluator.recall_at_k(relevant, good_order, k=2), 1.0)
        self.assertAlmostEqual(evaluator.recall_at_k(relevant, bad_order, k=2), 0.0)

        # Duplicate relevant items must not inflate NDCG above 1.0
        dup_recs = [1, 1, 1, 1]
        self.assertLessEqual(evaluator.ndcg_at_k(relevant, dup_recs, k=4), 1.0)

        metrics = evaluator.evaluate_recommendations(
            {1: relevant, 2: {10}},
            {1: good_order},
            k=2,
            all_items=set(range(1, 101)),
        )
        self.assertEqual(metrics["n_users"], 1)
        self.assertEqual(metrics["n_recommendations"], 2)
        self.assertAlmostEqual(metrics["catalog_coverage"], 2.0)


if __name__ == "__main__":
    unittest.main()
