"""
Structured logging with secret redaction and runtime provenance helpers.

Prevents accidental credential leakage in application and benchmark logs
and captures reproducible software/git metadata for model manifests and experiments.
"""

from datetime import datetime, timezone
import importlib.metadata as importlib_metadata
import json
import logging
import os
import re
import subprocess
import sys
from typing import Any, Dict, Optional

_SECRET_PATTERNS = (
    # Google / Gemini API key formats (AIza... and AQ...)
    (re.compile(r"AIza[0-9A-Za-z_-]{10,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"AQ\.[0-9A-Za-z_-]{15,}"), "[REDACTED_API_KEY]"),
    # Authorization headers
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1[REDACTED]"),
    # Sensitive key=value or key: value fragments
    (
        re.compile(
            r"(?i)\b(GOOGLE_API_KEY|GEMINI_API_KEY|DJANGO_SECRET_KEY|api_key|secret_key|password|passwd|token)\s*([=:])\s*([^\s,;\"']{3,})"
        ),
        r"\1\2[REDACTED]",
    ),
)


def redact_secrets(text: Any) -> str:
    """Redact potential secrets, API keys, and passwords from a log string."""
    s = str(text)
    for pattern, repl in _SECRET_PATTERNS:
        s = pattern.sub(repl, s)
    return s


class SecretRedactingFilter(logging.Filter):
    """Logging filter that redacts credentials from LogRecord message and args."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            redacted = redact_secrets(rendered)
            record.msg = redacted
            record.args = ()
        except Exception:
            record.msg = redact_secrets(record.msg)
            record.args = ()
        return True


class StructuredJsonFormatter(logging.Formatter):
    """Emit structured single-line JSON log records without secrets."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "module": record.module,
            "line": record.lineno,
            "message": redact_secrets(record.getMessage()),
        }
        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


def configure_structured_logger(
    name: str,
    level: Optional[str] = None,
    log_file: Optional[str] = None,
    json_format: bool = False,
) -> logging.Logger:
    """Configure a logger with secret redaction and optional JSON/file handlers."""
    logger = logging.getLogger(name)
    resolved_level = getattr(
        logging,
        (level or os.getenv("LOG_LEVEL", "INFO")).upper(),
        logging.INFO,
    )
    logger.setLevel(resolved_level)
    logger.handlers.clear()
    logger.filters.clear()
    logger.addFilter(SecretRedactingFilter())

    formatter: logging.Formatter
    if json_format:
        formatter = StructuredJsonFormatter()
    else:
        formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(SecretRedactingFilter())
    logger.addHandler(stream_handler)

    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.addFilter(SecretRedactingFilter())
        logger.addHandler(file_handler)

    return logger


def get_git_commit(repo_dir: Optional[str] = None) -> Optional[str]:
    """Return short HEAD git commit hash if running inside a git repo."""
    cwd = repo_dir or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
        return out.strip() or None
    except Exception:
        return None


def collect_runtime_provenance(repo_dir: Optional[str] = None) -> Dict[str, Any]:
    """Collect reproducible Python, package, and git commit metadata."""
    tracked_packages = (
        "Django",
        "numpy",
        "pandas",
        "scikit-learn",
        "scikit-surprise",
        "scipy",
        "pydantic",
        "google-genai",
    )
    versions: Dict[str, str] = {}
    for pkg in tracked_packages:
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"

    return {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "git_commit": get_git_commit(repo_dir),
        "packages": versions,
    }
