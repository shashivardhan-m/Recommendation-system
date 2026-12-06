"""
Model artifact versioning and manifest helpers.

Computes SHA-256 digests for persisted recommender artifacts and writes a
reproducible model_manifest.json alongside trained model binaries.
"""

from datetime import datetime, timezone
import json
import os
from typing import Any, Dict, Optional

from .config import MODEL_SAVE_PATH
from .data_loader import compute_dataset_fingerprints, compute_file_sha256
from .logging_utils import collect_runtime_provenance

ARTIFACT_SCHEMA_VERSION = "1.0.0"


def build_artifact_record(filepath: str, artifact_type: str) -> Dict[str, Any]:
    """Build checksum and size metadata for a saved model artifact."""
    abs_path = os.path.abspath(filepath)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"Model artifact not found: {abs_path}")
    return {
        "filename": os.path.basename(abs_path),
        "artifact_type": artifact_type,
        "size_bytes": os.path.getsize(abs_path),
        "sha256": compute_file_sha256(abs_path),
    }


def write_model_manifest(
    artifacts: Dict[str, str],
    hyperparameters: Dict[str, Any],
    split_stats: Optional[Dict[str, Any]] = None,
    version_tag: str = ARTIFACT_SCHEMA_VERSION,
    output_dir: str = MODEL_SAVE_PATH,
    dataset_path: Optional[str] = None,
) -> str:
    """Persist a versioned model_manifest.json with artifact and dataset hashes."""
    os.makedirs(output_dir, exist_ok=True)
    artifact_records = {
        name: build_artifact_record(path, name)
        for name, path in artifacts.items()
    }
    manifest = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "model_version": version_tag,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifacts": artifact_records,
        "hyperparameters": hyperparameters,
        "dataset_fingerprints": compute_dataset_fingerprints(dataset_path),
        "split_stats": split_stats or {},
        "provenance": collect_runtime_provenance(),
    }
    manifest_path = os.path.join(output_dir, "model_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest_path


def load_model_manifest(output_dir: str = MODEL_SAVE_PATH) -> Optional[Dict[str, Any]]:
    """Read model_manifest.json if present; return None otherwise."""
    manifest_path = os.path.join(output_dir, "model_manifest.json")
    if not os.path.isfile(manifest_path):
        return None
    with open(manifest_path, "r", encoding="utf-8") as handle:
        return json.load(handle)
