"""Build the B1–B3 baseline table from local prediction runs (F3-06).

The table logic lives in :mod:`cdi.eval.baseline_table`; this script is the
command-line wrapper the docs quote. A calibration run and a frozen calibration
artifact are interchangeable: the artifact skips the 600-document calibration
split, which is what a benchmark release ships.

Usage:
    uv run python scripts/baseline_table.py \
        --b1-run data/runs/b1-dev-deepseek-flash-v1 \
        --b2-run data/runs/llm-dev-deepseek-flash-v1-replay \
        --calibration-run data/runs/llm-calibration-deepseek-flash-v1 \
        --out data/reports/baselines-dev
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from cdi.conformal import MondrianCalibration
from cdi.eval.baseline_table import ALPHA, RESAMPLES, SEED, build_table, render_markdown


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line and validate the calibration source."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=Path("data/splits/dev"))
    parser.add_argument("--b1-run", type=Path, required=True)
    parser.add_argument("--b2-run", type=Path, required=True)
    parser.add_argument(
        "--calibration-split-dir",
        type=Path,
        default=None,
        help="Calibration split; ignored when --calibration-artifact is given.",
    )
    parser.add_argument(
        "--calibration-run",
        type=Path,
        default=None,
        help="Calibration prediction run; ignored with --calibration-artifact.",
    )
    parser.add_argument(
        "--calibration-artifact",
        type=Path,
        default=None,
        help="Fitted MondrianCalibration JSON, instead of a calibration run.",
    )
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    required = [args.split_dir, args.b1_run, args.b2_run]
    if args.calibration_artifact is not None:
        required.append(args.calibration_artifact)
        if args.calibration_run is not None:
            parser.error(
                "--calibration-artifact and --calibration-run are alternatives"
            )
    else:
        if args.calibration_run is None:
            parser.error(
                "pass --calibration-run (with --calibration-split-dir) or "
                "--calibration-artifact"
            )
        required.append(args.calibration_run)
        if args.calibration_split_dir is None:
            args.calibration_split_dir = Path("data/splits/calibration")
        required.append(args.calibration_split_dir)
    for path in required:
        if not path.exists():
            parser.error(f"{path} does not exist")
    if not 0.0 < args.alpha < 1.0:
        parser.error("--alpha must be within (0, 1)")
    if args.resamples <= 0:
        parser.error("--resamples must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Build the table, print the Markdown and optionally write it."""
    args = _parse_args(argv)
    artifact = None
    if args.calibration_artifact is not None:
        try:
            artifact = MondrianCalibration.model_validate_json(
                args.calibration_artifact.read_text(encoding="utf-8")
            )
        except (OSError, ValidationError) as exc:
            raise SystemExit(
                f"{args.calibration_artifact} is not a calibration: {exc}"
            ) from exc

    try:
        table = build_table(
            args.split_dir,
            args.b1_run,
            args.b2_run,
            args.calibration_split_dir,
            args.calibration_run,
            calibration_artifact=artifact,
            alpha=args.alpha,
            resamples=args.resamples,
            seed=args.seed,
        )
    except ValueError as exc:
        raise SystemExit(f"baseline table: {exc}") from exc
    markdown = render_markdown(table)
    print(markdown)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "table.json").write_text(
            json.dumps(table, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (args.out / "table.md").write_text(markdown, encoding="utf-8")
        print(f"wrote {args.out / 'table.json'} and {args.out / 'table.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
