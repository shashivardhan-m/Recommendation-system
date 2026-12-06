"""Tests for MLOps reproducibility, artifact versioning, dataset fingerprints, and secret-safe logging."""

import json
import logging
import os
import tempfile
import unittest

from recommendation.artifact_versioning import ARTIFACT_SCHEMA_VERSION, load_model_manifest
from recommendation.collaborative import load_svd_model, predict_rating
from recommendation.data_loader import compute_file_sha256
from recommendation.logging_utils import (
    SecretRedactingFilter,
    StructuredJsonFormatter,
    redact_secrets,
)
from experiments.run_benchmark import parse_args, run_benchmark
from scripts.setup_dataset import verify_and_setup_dataset
from scripts.train_models import train_and_persist_models


class TestSecretSafeStructuredLogging(unittest.TestCase):
    def test_redacts_api_keys_passwords_and_bearer_tokens(self):
        fake_key = "AIza" + "SyDummySecret1234567890"
        raw = f"GOOGLE_API_KEY={fake_key} Bearer secret_jwt_token_value password=MySecretPass123!"
        cleaned = redact_secrets(raw)
        self.assertNotIn(fake_key, cleaned)
        self.assertNotIn("secret_jwt_token_value", cleaned)
        self.assertNotIn("MySecretPass123!", cleaned)
        self.assertIn("[REDACTED", cleaned)

    def test_json_formatter_emits_valid_redacted_json(self):
        filt = SecretRedactingFilter()
        fmt = StructuredJsonFormatter()
        fake_key = "AIza" + "SyAnotherFakeKey9876543"
        record = logging.LogRecord(
            name="recsys.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=32,
            msg="Calling service with GOOGLE_API_KEY=%s",
            args=(fake_key,),
            exc_info=None,
        )
        self.assertTrue(filt.filter(record))
        output = fmt.format(record)
        self.assertNotIn(fake_key, output)
        parsed = json.loads(output)
        self.assertEqual(parsed["level"], "INFO")
        self.assertEqual(parsed["logger"], "recsys.test")
        self.assertIn("[REDACTED", parsed["message"])


class TestDatasetAndArtifactReproducibility(unittest.TestCase):
    def test_dataset_verification_and_fingerprints(self):
        summary = verify_and_setup_dataset(download=False, persist_metadata=False)
        self.assertEqual(summary["integrity_report"]["n_ratings"], 100000)
        self.assertEqual(summary["integrity_report"]["n_users"], 943)
        self.assertEqual(summary["integrity_report"]["n_items"], 1682)
        self.assertIn("u.data", summary["fingerprints"])
        self.assertEqual(len(summary["fingerprints"]["u.data"]["sha256"]), 64)

    def test_deterministic_model_training_and_versioned_manifest(self):
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            res1 = train_and_persist_models(
                output_dir=tmp1,
                seed=42,
                n_factors=20,
                n_epochs=5,
                version_tag="1.2.3-test",
            )
            res2 = train_and_persist_models(
                output_dir=tmp2,
                seed=42,
                n_factors=20,
                n_epochs=5,
                version_tag="1.2.3-test",
            )

            manifest = load_model_manifest(tmp1)
            self.assertIsNotNone(manifest)
            self.assertEqual(manifest["schema_version"], ARTIFACT_SCHEMA_VERSION)
            self.assertEqual(manifest["model_version"], "1.2.3-test")
            self.assertIn("svd", manifest["artifacts"])
            self.assertIn("popularity", manifest["artifacts"])
            self.assertEqual(
                manifest["artifacts"]["svd"]["sha256"],
                compute_file_sha256(res1["svd_path"]),
            )
            self.assertIn("u.data", manifest["dataset_fingerprints"])
            self.assertEqual(manifest["hyperparameters"]["svd_random_state"], 42)

            svd1, ts1 = load_svd_model(res1["svd_path"])
            svd2, ts2 = load_svd_model(res2["svd_path"])
            self.assertAlmostEqual(
                predict_rating(svd1, ts1, 1, 50),
                predict_rating(svd2, ts2, 1, 50),
                places=8,
            )

    def test_small_benchmark_tracks_config_and_fingerprints(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = parse_args(
                [
                    "--seed",
                    "42",
                    "--num-users",
                    "5",
                    "--methods",
                    "M1,M4",
                    "--skip-cold-start",
                    "--output-dir",
                    tmpdir,
                ]
            )
            run_benchmark(args)
            cfg_path = os.path.join(tmpdir, "config.json")
            self.assertTrue(os.path.isfile(cfg_path))
            with open(cfg_path, "r", encoding="utf-8") as handle:
                cfg = json.load(handle)
            self.assertIn("dataset_fingerprints", cfg)
            self.assertIn("u.data", cfg["dataset_fingerprints"])
            self.assertIn("provenance", cfg)
            self.assertIn("python_version", cfg["provenance"])
