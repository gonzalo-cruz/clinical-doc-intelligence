"""Rebuild a frozen benchmark release from local split and prediction runs.

Developer tool: it needs the gitignored ``data/splits`` tree and the prediction
runs the release was cut from. The evaluator only needs the committed release.

    uv run python evals/benchmark/build.py --force
"""

from __future__ import annotations

import sys

from cdi.eval.benchmark import build_main

if __name__ == "__main__":
    sys.exit(build_main())
