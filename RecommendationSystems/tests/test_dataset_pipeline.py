"""Automated dataset integrity, splitting, cold-start, and data-leakage tests."""

import json
import os
import tempfile
import unittest

import pandas as pd

from recommendation import (
    benchmark_pipeline,
    collaborative,
    content_based,
    data_loader,
    hybrid,
    popularity,
)


class TestDatasetIntegrityAndMetadata(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loader = data_loader.load_ml100k()

    def test_integrity_counts_ranges_and_duplicates(self):
        report = self.loader.integrity_report
        self.assertTrue(report["integrity_passed"])
        self.assertEqual(report["n_ratings"], 100000)
        self.assertEqual(report["n_users"], 943)
        self.assertEqual(report["n_items"], 1682)
        self.assertEqual(report["rating_min"], 1.0)
        self.assertEqual(report["rating_max"], 5.0)
        self.assertEqual(report["duplicate_exact_rows"], 0)
        self.assertEqual(report["duplicate_user_item_pairs"], 0)
        self.assertEqual(report["unmatched_item_count"], 0)
        self.assertEqual(report["positive_ratings_ge_4"], 55375)

    def test_license_and_citation_are_accurate(self):
        info = data_loader.get_dataset_info()
        self.assertNotIn("CC BY-SA", info["license"])
        self.assertIn("GroupLens", info["license"])
        self.assertIn("Harper", info["citation"])
        self.assertIn("2827872", info["citation"])
        self.assertEqual(info["positive_relevance_threshold"], 4.0)

    def test_item_details_parse_release_info_and_19_genres(self):
        details = self.loader.item_details
        self.assertEqual(len(details), 1682)

        toy_story = details[1]
        self.assertEqual(toy_story["title"], "Toy Story (1995)")
        self.assertEqual(toy_story["release_date"], "01-Jan-1995")
        self.assertEqual(toy_story["release_year"], 1995)
        self.assertEqual(toy_story["genres"], ["Animation", "Children's", "Comedy"])
        self.assertEqual(len(toy_story["genre_vector"]), 19)

        # Edge item 267 ("unknown") has empty release_date and IMDb URL
        unknown_item = details[267]
        self.assertEqual(unknown_item["title"], "unknown")
        self.assertEqual(unknown_item["release_date"], "")
        self.assertIsNone(unknown_item["release_year"])
        self.assertEqual(unknown_item["genres"], ["unknown"])

    def test_duplicate_dataset_copies_removed(self):
        repo_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..")
        )
        self.assertFalse(os.path.exists(os.path.join(repo_root, "experiments", "ml-100k")))
        self.assertFalse(
            os.path.exists(os.path.join(repo_root, "RecommendationSystems", "ml-100k.zip"))
        )
        self.assertFalse(
            os.path.exists(
                os.path.join(repo_root, "RecommendationSystems", "ml-100k", "ml-100k")
            )
        )
        self.assertTrue(
            os.path.isfile(
                os.path.join(repo_root, "RecommendationSystems", "ml-100k", "u.data")
            )
        )


class TestChronologicalThreeWaySplitAndLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loader = data_loader.load_ml100k()
        cls.loader.split_train_val_test()

    def test_deterministic_split_and_zero_overlap(self):
        loader2 = data_loader.load_ml100k()
        loader2.split_train_val_test()

        pd.testing.assert_frame_equal(self.loader.train_df, loader2.train_df)
        pd.testing.assert_frame_equal(self.loader.val_df, loader2.val_df)
        pd.testing.assert_frame_equal(self.loader.test_df, loader2.test_df)

        train_pairs = set(zip(self.loader.train_df["user_id"], self.loader.train_df["item_id"]))
        val_pairs = set(zip(self.loader.val_df["user_id"], self.loader.val_df["item_id"]))
        test_pairs = set(zip(self.loader.test_df["user_id"], self.loader.test_df["item_id"]))

        self.assertEqual(len(train_pairs & val_pairs), 0)
        self.assertEqual(len(train_pairs & test_pairs), 0)
        self.assertEqual(len(val_pairs & test_pairs), 0)
        self.assertEqual(
            len(self.loader.train_df) + len(self.loader.val_df) + len(self.loader.test_df),
            100000,
        )

    def test_within_user_chronological_ordering_no_future_leakage(self):
        train_max = self.loader.train_df.groupby("user_id")["timestamp"].max()
        val_min = self.loader.val_df.groupby("user_id")["timestamp"].min()
        val_max = self.loader.val_df.groupby("user_id")["timestamp"].max()
        test_min = self.loader.test_df.groupby("user_id")["timestamp"].min()

        for uid in train_max.index:
            self.assertLessEqual(train_max[uid], val_min[uid])
            self.assertLessEqual(val_max[uid], test_min[uid])

    def test_insufficient_history_users_handled_cleanly(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            u_data = os.path.join(tmpdir, "u.data")
            # User 1 has 3 ratings (< min_history=5), User 2 has 10 ratings (>= 5)
            rows = [
                (1, 10, 5, 100),
                (1, 11, 4, 200),
                (1, 12, 3, 300),
            ] + [(2, 20 + i, 4 if i % 2 == 0 else 2, 100 + i * 10) for i in range(10)]
            with open(u_data, "w", encoding="utf-8") as f:
                for uid, iid, r, ts in rows:
                    f.write(f"{uid}\t{iid}\t{r}\t{ts}\n")

            custom_loader = data_loader.load_ml100k(path=u_data, verify=True)
            custom_loader.split_train_val_test(min_history=5)
            self.assertEqual(custom_loader.split_stats["insufficient_history_users"], [1])
            self.assertEqual(len(custom_loader.train_df[custom_loader.train_df["user_id"] == 1]), 3)
            self.assertEqual(len(custom_loader.val_df[custom_loader.val_df["user_id"] == 1]), 0)
            self.assertEqual(len(custom_loader.test_df[custom_loader.test_df["user_id"] == 1]), 0)
            self.assertEqual(len(custom_loader.val_df[custom_loader.val_df["user_id"] == 2]), 2)
            self.assertEqual(len(custom_loader.test_df[custom_loader.test_df["user_id"] == 2]), 2)

    def test_prompt_guard_rejects_future_and_val_test_leakage(self):
        ctx = data_loader.build_safe_user_prompt_context(
            user_id=1,
            train_df=self.loader.train_df,
            item_details=self.loader.item_details,
            val_df=self.loader.val_df,
            test_df=self.loader.test_df,
        )
        val_test_items = set(
            self.loader.val_df[self.loader.val_df["user_id"] == 1]["item_id"]
        ) | set(
            self.loader.test_df[self.loader.test_df["user_id"] == 1]["item_id"]
        )
        prompt_items = {m["item_id"] for m in ctx["positive_history"]}
        self.assertTrue(prompt_items.isdisjoint(val_test_items))
        for item in ctx["positive_history"]:
            self.assertGreaterEqual(item["rating"], 4.0)

        # Injecting a test row into train_df must raise ValueError
        leaked_train = pd.concat(
            [self.loader.train_df, self.loader.test_df[self.loader.test_df["user_id"] == 1].head(1)],
            ignore_index=True,
        )
        with self.assertRaises(ValueError):
            data_loader.build_safe_user_prompt_context(
                user_id=1,
                train_df=leaked_train,
                item_details=self.loader.item_details,
                test_df=self.loader.test_df,
            )

        # Future max_timestamp violation must raise ValueError
        with self.assertRaises(ValueError):
            data_loader.build_safe_user_prompt_context(
                user_id=1,
                train_df=self.loader.train_df,
                item_details=self.loader.item_details,
                max_timestamp=1,
            )

    def test_movielens_vs_django_user_separation(self):
        known = self.loader.get_all_user_ids()
        self.assertEqual(data_loader.validate_movielens_user_id(1, known, "movielens"), 1)
        with self.assertRaises(ValueError):
            data_loader.validate_movielens_user_id(1, known, user_source="django_app")
        with self.assertRaises(ValueError):
            data_loader.validate_movielens_user_id(999999, known, user_source="movielens")

    def test_observed_items_excluded_and_metadata_persisted(self):
        genre_matrix, sim_matrix, item_ids, _, _ = content_based.compute_content_features()
        system = hybrid.train_hybrid_system(
            alpha=0.5,
            n_factors=20,
            n_epochs=10,
            random_state=42,
            trainset=self.loader.trainset,
        )
        observed = set(self.loader.train_df[self.loader.train_df["user_id"] == 1]["item_id"])
        recs = [
            iid
            for iid, _ in hybrid.hybrid_recommendations(
                user_id=1, hybrid_system=system, n=10
            )
        ]
        self.assertTrue(observed.isdisjoint(set(recs)))

        with tempfile.TemporaryDirectory() as tmpdir:
            meta_path = self.loader.save_split_metadata(
                filepath=os.path.join(tmpdir, "meta.json")
            )
            self.assertTrue(os.path.isfile(meta_path))
            with open(meta_path, encoding="utf-8") as f:
                payload = json.load(f)
            self.assertIn("u.data", payload["dataset"]["fingerprints"])
            self.assertEqual(
                payload["split_statistics"]["overlap_checks"],
                {"train_val_overlap": 0, "train_test_overlap": 0, "val_test_overlap": 0},
            )


class TestValidationTuningAndControlledColdStart(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loader = data_loader.load_ml100k()
        cls.loader.split_train_val_test()
        (
            cls.genre_matrix,
            cls.sim_matrix,
            cls.item_ids,
            _,
            _,
        ) = content_based.compute_content_features()

    def test_validation_tuning_only_uses_val_split(self):
        tuning = benchmark_pipeline.tune_hyperparameters_on_validation(
            self.loader.train_df,
            self.loader.val_df,
            self.genre_matrix,
            self.sim_matrix,
            self.item_ids,
            k=10,
            max_val_users=30,
            svd_grid=({"n_factors": 15, "n_epochs": 8, "reg_all": 0.02},),
            alpha_grid=(0.0, 0.5, 1.0),
        )
        self.assertEqual(tuning["n_val_users_evaluated"], 30)
        self.assertIn(tuning["best_alpha"], (0.0, 0.5, 1.0))

    def test_controlled_cold_start_identical_targets_across_levels(self):
        cs = benchmark_pipeline.evaluate_controlled_cold_start(
            self.loader.train_df,
            self.loader.test_df,
            self.genre_matrix,
            self.sim_matrix,
            self.item_ids,
            svd_params={"n_factors": 15, "n_epochs": 8, "reg_all": 0.02},
            hybrid_alpha=0.5,
            k_levels=(0, 1, 3, 5),
            k=10,
            max_eval_users=20,
            val_df=self.loader.val_df,
        )
        self.assertEqual(cs["n_eval_users"], 20)
        self.assertTrue(cs["val_items_excluded"])
        self.assertEqual(sorted(cs["levels"].keys()), [0, 1, 3, 5])
        for level in (0, 1, 3, 5):
            for method in ("Popularity", "SVD", "Content-Profile", "Hybrid"):
                self.assertEqual(cs["levels"][level][method]["n_users"], 20)
            self.assertTrue(cs["isolation_audit"][level]["val_items_excluded"])
            self.assertTrue(cs["isolation_audit"][level]["llm_prompt_leakage_checked"])
        # At k_obs=0, Content-Profile has 0 positive interactions so produces 0 recommendations
        self.assertEqual(cs["levels"][0]["Content-Profile"]["n_recommendations"], 0)
        # Hybrid falls back to popularity/SVD bias at k_obs=0
        self.assertEqual(cs["levels"][0]["Hybrid"]["n_recommendations"], 200)

    def test_global_temporal_split_strict_wall_clock_ordering(self):
        g_loader = data_loader.load_ml100k()
        g_loader.split_global_temporal()
        stats = g_loader.split_stats
        self.assertEqual(stats["protocol"], "global_chronological_70_15_15")
        self.assertTrue(stats["strict_timestamp_separation"])
        self.assertEqual(
            stats["overlap_checks"],
            {"train_val_overlap": 0, "train_test_overlap": 0, "val_test_overlap": 0},
        )
        self.assertEqual(
            len(g_loader.train_df) + len(g_loader.val_df) + len(g_loader.test_df),
            100000,
        )
        self.assertLess(g_loader.train_df["timestamp"].max(), g_loader.val_df["timestamp"].min())
        self.assertLess(g_loader.val_df["timestamp"].max(), g_loader.test_df["timestamp"].min())
        self.assertGreater(stats["cold_entities"]["cold_users_in_test_not_in_train"], 0)

    def test_hidden_cold_start_interactions_are_invariant_and_isolated(self):
        ordered = self.loader.train_df.sort_values(["user_id", "timestamp", "item_id"], kind="mergesort")
        target_uid = 1
        user_rows = ordered[ordered["user_id"] == target_uid]
        k_obs = 3

        # Build clean and adversarially flipped hidden train ratings (> k_obs)
        clean_lvl = pd.concat(
            [ordered[ordered["user_id"] != target_uid], user_rows.iloc[:k_obs]],
            ignore_index=True,
        )
        poisoned_train = self.loader.train_df.copy()
        mask_hidden = (poisoned_train["user_id"] == target_uid) & (
            poisoned_train["item_id"].isin(set(user_rows.iloc[k_obs:]["item_id"].tolist()))
        )
        poisoned_train.loc[mask_hidden, "rating"] = 5.0
        poisoned_ordered = poisoned_train.sort_values(["user_id", "timestamp", "item_id"], kind="mergesort")
        poisoned_lvl = pd.concat(
            [
                poisoned_ordered[poisoned_ordered["user_id"] != target_uid],
                poisoned_ordered[poisoned_ordered["user_id"] == target_uid].iloc[:k_obs],
            ],
            ignore_index=True,
        )

        pd.testing.assert_frame_equal(clean_lvl, poisoned_lvl)
        ts_clean = benchmark_pipeline._df_to_trainset(clean_lvl)
        pop_clean = popularity.fit_popularity_baseline(trainset=ts_clean)
        svd_clean, _ = collaborative.train_svd_model(
            trainset=ts_clean, n_factors=15, n_epochs=8, reg_all=0.02, random_state=42
        )
        obs = [(int(r.item_id), float(r.rating)) for r in user_rows.iloc[:k_obs].itertuples()]
        obs_ids = {i for i, _ in obs}
        val_ids = set(self.loader.val_df[self.loader.val_df["user_id"] == target_uid]["item_id"].astype(int))
        pool = [iid for iid in self.item_ids if iid not in (obs_ids | val_ids)]

        # At k=0, adaptive hybrid must match exact popularity ranking
        pop_k0 = popularity.get_popularity_recommendations(
            pop_clean, n=10, exclude_rated=False, candidate_items=pool
        )
        adap_k0 = hybrid.adaptive_hybrid_recommendations(
            user_id=target_uid,
            svd=svd_clean,
            trainset=ts_clean,
            genre_matrix=self.genre_matrix,
            item_ids=self.item_ids,
            user_interactions=[],
            popularity_model=pop_clean,
            exclude_rated=False,
            candidate_items=pool,
            n=10,
        )
        self.assertEqual([i for i, _ in adap_k0], [i for i, _ in pop_k0])

        # SVD fold-in + adaptive hybrid recommendations contain zero val or obs items
        adap_k3 = hybrid.adaptive_hybrid_recommendations(
            user_id=target_uid,
            svd=svd_clean,
            trainset=ts_clean,
            genre_matrix=self.genre_matrix,
            item_ids=self.item_ids,
            user_interactions=obs,
            popularity_model=pop_clean,
            exclude_rated=False,
            candidate_items=pool,
            n=10,
        )
        rec_ids = {i for i, _ in adap_k3}
        self.assertEqual(len(adap_k3), 10)
        self.assertTrue(rec_ids.isdisjoint(obs_ids | val_ids))

    def test_stratified_random_user_sampling_reproducibility_and_balance(self):
        test_targets = benchmark_pipeline.extract_relevant_targets(self.loader.test_df)
        eligible = sorted(test_targets.keys())
        train_counts = {
            int(k): int(v) for k, v in self.loader.train_df["user_id"].value_counts().to_dict().items()
        }

        s1, info1 = benchmark_pipeline.sample_stratified_users(
            eligible, train_counts, 100, seed=42, n_strata=4, method="stratified_random"
        )
        s2, info2 = benchmark_pipeline.sample_stratified_users(
            eligible, train_counts, 100, seed=42, n_strata=4, method="stratified_random"
        )
        s_other, _ = benchmark_pipeline.sample_stratified_users(
            eligible, train_counts, 100, seed=99, n_strata=4, method="stratified_random"
        )
        s_first, _ = benchmark_pipeline.sample_stratified_users(
            eligible, train_counts, 100, seed=42, method="first_sorted"
        )

        self.assertEqual(len(s1), 100)
        self.assertEqual(len(set(s1)), 100)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s_other)
        self.assertNotEqual(s1, s_first)
        self.assertEqual(info1["selected_user_ids"], s1)
        self.assertEqual(len(info1["strata"]), 4)
        self.assertEqual(sum(st["sample_count"] for st in info1["strata"]), 100)
        # Stratification prevents severe mean history skew relative to the 887-user population
        pop_mean = info1["population_history_stats"]["mean"]
        samp_mean = info1["sample_history_stats"]["mean"]
        self.assertLess(abs(samp_mean - pop_mean) / pop_mean, 0.15)


if __name__ == "__main__":
    unittest.main()
