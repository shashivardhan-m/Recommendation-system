#!/usr/bin/env python3
"""Legacy compatibility wrapper delegating to RecommendationSystems/experiments/run_benchmark.py."""

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_RS_DIR = os.path.join(_REPO_ROOT, "RecommendationSystems")
if _RS_DIR not in sys.path:
    sys.path.insert(0, _RS_DIR)

from experiments.run_benchmark import main as run_canonical_benchmark  # noqa: F401


def main() -> None:
    """Invoke the canonical MovieLens 100K benchmark CLI."""
    from experiments.run_benchmark import parse_args, run_benchmark

    run_benchmark(parse_args())


if __name__ == "__main__":
    main()
