"""
Loader for saved offline experimental results under experiments/results/.

Reads real persisted CSV/JSON evaluation artifacts without ever fabricating
fallback numbers. Missing sections or unrun LLM stages are explicitly marked
as pending so templates render "Experiment pending." cleanly.
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from recommendation.data_loader import get_dataset_info

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_RESULTS_ROOT = _PROJECT_ROOT / "experiments" / "results"


def _parse_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "null"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _read_csv_rows(path: Path, numeric_exclude: Optional[set] = None) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    numeric_exclude = numeric_exclude or set()
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw_row in reader:
            parsed: Dict[str, Any] = {}
            for key, val in raw_row.items():
                if key in numeric_exclude:
                    parsed[key] = val
                else:
                    num = _parse_float(val)
                    parsed[key] = int(num) if (num is not None and num.is_integer() and key in {"n_users", "k_obs"}) else (
                        num if num is not None else val
                    )
            # Add template-friendly underscore aliases alongside raw keys containing '@'
            for key, val in list(parsed.items()):
                if "@" in key:
                    parsed[key.replace("@", "_")] = val
            rows.append(parsed)
    return rows


def _add_template_aliases(obj: Any) -> Any:
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            alias_v = _add_template_aliases(v)
            out[k] = alias_v
            if isinstance(k, str) and "@" in k:
                out[k.replace("@", "_")] = alias_v
        return out
    if isinstance(obj, list):
        return [_add_template_aliases(item) for item in obj]
    return obj


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
            return _add_template_aliases(data) if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def list_available_runs() -> List[str]:
    """Return sorted saved experiment directory names under experiments/results/."""
    if not _RESULTS_ROOT.is_dir():
        return []
    runs = [
        entry.name
        for entry in _RESULTS_ROOT.iterdir()
        if entry.is_dir() and not entry.name.startswith(".")
    ]
    # Prefer full_non_llm or runs containing 'full' first, then alphabetical
    return sorted(runs, key=lambda name: (0 if "full" in name else 1, name))


def load_experiment_results(run_name: Optional[str] = None) -> Dict[str, Any]:
    """Load real saved evaluation artifacts for the requested experiment run."""
    available_runs = list_available_runs()
    dataset_info = get_dataset_info()

    if not available_runs:
        return {
            "available": False,
            "run_name": None,
            "available_runs": [],
            "config": {},
            "summary_metrics": [],
            "confidence_intervals": {},
            "cold_start": [],
            "statistical_comparisons": [],
            "api_telemetry": {},
            "gemini_pending": True,
            "gemini_reason": "No saved experimental runs found.",
            "dataset_info": dataset_info,
        }

    # Restrict strictly to discovered directory names (prevent path traversal)
    selected_run = run_name if run_name in available_runs else available_runs[0]
    run_dir = _RESULTS_ROOT / selected_run

    config = _read_json(run_dir / "config.json")
    summary_metrics = _read_csv_rows(
        run_dir / "summary_metrics.csv",
        numeric_exclude={"method_code", "method_name"},
    )
    confidence_intervals = _read_json(run_dir / "confidence_intervals.json")
    cold_start = _read_csv_rows(
        run_dir / "cold_start_results.csv",
        numeric_exclude={"method"},
    )
    statistical_comparisons = _read_csv_rows(
        run_dir / "statistical_comparisons.csv",
        numeric_exclude={"metric", "method_a", "method_b"},
    )
    api_telemetry = _read_json(run_dir / "api_telemetry.json")

    method_codes = {row.get("method_code") for row in summary_metrics}
    gem_eval = api_telemetry.get("gemini_evaluation", {}) if api_telemetry else {}
    telemetry_stats = api_telemetry.get("telemetry", {}) if api_telemetry else {}

    gemini_pending = (
        ("M6" not in method_codes)
        or (gem_eval.get("status") == "pending")
        or not gem_eval
    )
    gemini_reason = gem_eval.get("reason") or (
        "M6 Gemini evaluation results are not present in saved results." if gemini_pending else ""
    )

    available = bool(summary_metrics or config)

    # Pre-shape chart payload safely for JSON script rendering in templates
    chart_payload = {
        "run_name": selected_run,
        "available": available,
        "gemini_pending": gemini_pending,
        "gemini_reason": gemini_reason,
        "summary_metrics": summary_metrics,
        "confidence_intervals": confidence_intervals,
        "cold_start": cold_start,
        "api_telemetry": {
            "gemini_evaluation": gem_eval,
            "telemetry": telemetry_stats,
        },
    }

    return {
        "available": available,
        "run_name": selected_run,
        "available_runs": available_runs,
        "config": config,
        "summary_metrics": summary_metrics,
        "confidence_intervals": confidence_intervals,
        "cold_start": cold_start,
        "statistical_comparisons": statistical_comparisons,
        "api_telemetry": api_telemetry,
        "gemini_pending": gemini_pending,
        "gemini_reason": gemini_reason,
        "dataset_info": dataset_info,
        "chart_payload": chart_payload,
    }
