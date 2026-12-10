"""Reproduce a frozen benchmark release's baseline table.

Thin wrapper around :mod:`cdi.eval.benchmark` so the evaluator can be run from
a checkout without installing the console script:

    uv run python evals/benchmark/evaluate.py
    uv run benchmark
"""

from __future__ import annotations

import sys

from cdi.eval.benchmark import evaluate_main

if __name__ == "__main__":
    sys.exit(evaluate_main())
