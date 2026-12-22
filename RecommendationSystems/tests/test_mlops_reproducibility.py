"""Tests for MLOps reproducibility, artifact versioning, dataset fingerprints, and secret-safe logging."""

import json
import logging
import os
import tempfile
import unittest

from unittest.mock import patch

from recommendation.artifact_versioning import (
    ARTIFACT_SCHEMA_VERSION,
    load_model_manifest,
    verify_artifact_checksum,
)
from recommendation.collaborative import load_svd_model, predict_rating
from recommendation.config import resolve_ml100k_dir
from recommendation.data_loader import compute_file_sha256
from recommendation.logging_utils import (
    SecretRedactingFilter,
    StructuredJsonFormatter,
    redact_secrets,
)
from experiments.run_benchmark import parse_args, run_benchmark
from scripts.setup_dataset import verify_and_setup_dataset
from scripts.train_models import train_and_persist_models
from users.research_data import load_experiment_results


class TestSecretSafeStructuredLogging(unittest.TestCase):
    def test_redacts_api_keys_passwords_and_bearer_tokens(self):
        fake_key = "AIza" + "SyDummySecret1234567890"
        raw = f"GOOGLE_API_KEY={fake_key} Bearer secret_jwt_token_value password=MySecretPass123!"
        cleaned = redact_secrets(raw)
        self.assertNotIn(fake_key, cleaned)
        self.assertNotIn("secret_jwt_token_value", cleaned)
        self.assertNotIn("MySecretPass123!", cleaned)
        self.assertIn("[REDACTED", cleaned)

    def test_redacts_google_ai_studio_aq_keys(self):
        fake_aq_key = "AQ." + "FakeAIStudioToken_1234567890"
        raw = f"GOOGLE_API_KEY={fake_aq_key} header x-goog-api-key: {fake_aq_key}"
        cleaned = redact_secrets(raw)
        self.assertNotIn(fake_aq_key, cleaned)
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
                predict_rating(svd1, 1, 50, trainset=ts1),
                predict_rating(svd2, 1, 50, trainset=ts2),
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

    def test_resolve_ml100k_dir_supports_repo_root_relative_env(self):
        with patch.dict(os.environ, {"ML_100K_PATH": "RecommendationSystems/ml-100k"}):
            resolved = resolve_ml100k_dir()
        self.assertTrue(os.path.isdir(resolved), f"Resolved path does not exist: {resolved}")
        self.assertTrue(os.path.isfile(os.path.join(resolved, "u.data")))

    def test_research_data_loads_completed_gemini_100_run(self):
        payload = load_experiment_results("gemini_100")
        self.assertTrue(payload["available"])
        self.assertEqual(payload["run_name"], "gemini_100")
        self.assertFalse(payload["gemini_pending"])
        codes = {row["method_code"] for row in payload["summary_metrics"]}
        self.assertEqual(codes, {"M4", "M5", "M6"})
        telem = payload["api_telemetry"].get("telemetry", {})
        self.assertEqual(telem.get("live_successes"), 86)
        self.assertEqual(telem.get("fallbacks"), 14)

    def test_tampered_model_artifact_rejected_by_checksum_verifier(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            res = train_and_persist_models(
                output_dir=tmpdir,
                seed=42,
                n_factors=15,
                n_epochs=5,
                version_tag="1.0.0-sec",
            )
            self.assertTrue(verify_artifact_checksum(res["svd_path"], "svd", manifest_dir=tmpdir, require_manifest=True))
            # Corrupt one byte of persisted SVD model and verify load_svd_model rejects it
            with open(res["svd_path"], "r+b") as handle:
                data = bytearray(handle.read())
                data[-1] ^= 0xFF
                handle.seek(0)
                handle.write(data)
            with self.assertRaises(ValueError):
                load_svd_model(res["svd_path"])


def test_catalog_cutoff_applies_to_all_splits_and_features():
    import numpy as np
    import pandas as pd
    from unittest.mock import Mock
    from experiments.run_benchmark import freeze_catalog

    loader = Mock()
    loader.item_details = {
        3: {"release_date": "01-Jan-1970"},
        7: {"release_date": "02-Jan-1970"},
        8: {"release_date": ""},
    }
    frame = pd.DataFrame({"timestamp": [0, 0, 0], "item_id": [3, 7, 8]})
    loader.train_df = loader.val_df = loader.test_df = frame
    features, sim, ids, audit = freeze_catalog(loader, np.eye(3), np.eye(3), [3, 7, 8])
    assert ids == [3]
    assert features.shape == (1, 3) and sim.shape == (1, 1)
    assert audit["excluded_rows_val_df"] == 2
    assert loader.train_df.item_id.tolist() == loader.test_df.item_id.tolist() == [3]
    loader._populate_surprise_splits.assert_called_once()


def test_untrusted_archive_rejected(tmp_path):
    from pathlib import Path
    import pytest
    from scripts.setup_dataset import download_and_extract_ml100k

    with patch("urllib.request.urlretrieve", side_effect=lambda url, dest: Path(dest).write_bytes(b"invalid")):
        with pytest.raises(ValueError, match="checksum mismatch"):
            download_and_extract_ml100k(str(tmp_path))
    assert not list(tmp_path.iterdir())


def test_paired_cohorts_preserve_user_identity():
    from experiments.cohort_differences import paired_cohorts
    rows = [{"user_id": user, "method": method, "ndcg@10": score}
            for user in (1, 2) for method, score in [("M1", 0.5), ("M4", 0.0), ("M5", user - 1)]]
    assert paired_cohorts(rows[:-1], {2}, 42) is None
    result = paired_cohorts(rows, {2}, 42)
    assert result["new_to_training"]["M5_minus_M1"]["mean"] == -0.5
    assert result["returning"]["M5_minus_M4"]["paired_95ci"] == [1.0, 1.0]


def test_mirror_must_match_official_files_before_install(tmp_path):
    import ssl
    import urllib.error
    import zipfile
    from scripts import setup_dataset

    def simulate(url, dest):
        if url == setup_dataset.ML100K_DOWNLOAD_URL:
            raise urllib.error.URLError(ssl.SSLCertVerificationError())
        assert url == setup_dataset.MIRROR_URL
        with zipfile.ZipFile(dest, "w") as archive:
            archive.writestr(f"ml-100k-{setup_dataset.MIRROR_COMMIT}/u.data", b"changed")

    with patch("urllib.request.urlretrieve", side_effect=simulate):
        with unittest.TestCase().assertRaisesRegex(ValueError, "input checksum mismatch"):
            setup_dataset.download_and_extract_ml100k(str(tmp_path))
    assert not list(tmp_path.iterdir())
