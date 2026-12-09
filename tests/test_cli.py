"""Tests for the ``eval`` command-line entry point."""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cdi import __version__
from cdi.conformal import DEFAULT_ALPHAS
from cdi.eval.cli import _parse_alphas, _warn_if_golden_split, build_parser, main
from cdi.validate import DEFAULT_MAX_RETRIES


def test_main_loads_a_local_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A gitignored ``.env`` is loaded before any client checks for a key."""
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "MISTRAL_API_KEY=local-test-value\n", encoding="utf-8"
    )

    assert main([]) == 0

    assert os.environ["MISTRAL_API_KEY"] == "local-test-value"


def test_extract_defaults_to_two_retries() -> None:
    """The self-correction loop is on, with the documented default cap."""
    args = build_parser().parse_args(["extract"])

    assert DEFAULT_MAX_RETRIES == 2
    assert args.max_retries == DEFAULT_MAX_RETRIES


def test_extract_accepts_a_disabled_loop() -> None:
    """``--max-retries 0`` reproduces the single-call extraction."""
    args = build_parser().parse_args(["extract", "--max-retries", "0"])

    assert args.max_retries == 0


def test_extract_uses_the_replay_cache_by_default() -> None:
    """A repeat run should replay unless the operator opts out."""
    args = build_parser().parse_args(["extract"])

    assert args.no_cache is False
    assert args.cache_dir is None


def test_extract_can_disable_the_cache_for_a_sampling_run() -> None:
    """FE-10's uncached study needs one flag, and a custom cache dir."""
    args = build_parser().parse_args(
        ["extract", "--no-cache", "--cache-dir", "/tmp/cdi-cache"]
    )

    assert args.no_cache is True
    assert args.cache_dir == Path("/tmp/cdi-cache")


def test_help_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    """``eval --help`` prints usage and exits cleanly."""
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])

    assert excinfo.value.code == 0
    assert "usage: eval" in capsys.readouterr().out


def test_version_reports_package_version(capsys: pytest.CaptureFixture[str]) -> None:
    """``eval --version`` prints the installed package version."""
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])

    assert excinfo.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_no_arguments_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    """Running ``eval`` with no arguments prints help instead of failing."""
    assert main([]) == 0
    assert "usage: eval" in capsys.readouterr().out


def test_coding_warns_on_the_golden_split(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Golden is read-only but reported once; an accidental read is noisy."""
    with caplog.at_level(logging.WARNING, logger="cdi.eval"):
        _warn_if_golden_split(Path("data/splits/golden"))
    assert "golden split" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="cdi.eval"):
        _warn_if_golden_split(Path("data/splits/dev"))
    assert caplog.text == ""


def test_module_entry_point_help() -> None:
    """``python -m cdi.eval --help`` works on the installed package."""
    result = subprocess.run(
        [sys.executable, "-m", "cdi.eval", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "usage: eval" in result.stdout


def test_conformal_parser_defaults_match_the_contract() -> None:
    """The conformal command defaults to the documented alpha and seed."""
    args = build_parser().parse_args(
        [
            "conformal",
            "--predictions",
            "data/runs/b0-dev",
            "--calibration-predictions",
            "data/runs/b0-calibration",
        ]
    )

    assert args.alpha == 0.1
    assert args.non_critical_alpha is None
    assert args.resamples == 1000
    assert args.confidence == 0.95
    assert args.seed == 20260101
    assert str(args.split_dir) == "data/splits/dev"
    assert str(args.calibration_split_dir) == "data/splits/calibration"


def test_pareto_parser_defaults_match_the_contract() -> None:
    """The curve defaults to the degraded variant, 2 % target and alpha 0.10."""
    args = build_parser().parse_args(
        [
            "pareto",
            "--predictions",
            "data/runs/b0-dev",
            "--calibration-predictions",
            "data/runs/b0-calibration",
        ]
    )

    assert args.variant == "degraded"
    assert args.target_critical_miss == 0.02
    assert args.threshold_step == 0.01
    assert args.alphas == DEFAULT_ALPHAS
    assert args.non_critical_alpha == 0.1
    assert args.figure is None
    assert str(args.split_dir) == "data/splits/dev"
    assert str(args.calibration_split_dir) == "data/splits/calibration"


def test_decoupled_alpha_flags_parse_on_both_commands() -> None:
    """Both commands expose the optional non-critical budget."""
    conformal = build_parser().parse_args(
        [
            "conformal",
            "--predictions",
            "data/runs/b0-dev",
            "--calibration-predictions",
            "data/runs/b0-calibration",
            "--alpha",
            "0.0075",
            "--non-critical-alpha",
            "0.1",
        ]
    )
    pareto = build_parser().parse_args(
        [
            "pareto",
            "--predictions",
            "data/runs/b0-dev",
            "--calibration-predictions",
            "data/runs/b0-calibration",
            "--non-critical-alpha",
            "0.2",
        ]
    )

    assert conformal.alpha == 0.0075
    assert conformal.non_critical_alpha == 0.1
    assert pareto.non_critical_alpha == 0.2


def test_pareto_alpha_grid_is_sorted_and_deduplicated() -> None:
    """A hand-typed grid cannot make the sweep order-dependent."""
    assert _parse_alphas("0.1, 0.05,0.1") == (0.05, 0.1)
    with pytest.raises(argparse.ArgumentTypeError):
        _parse_alphas(",  ")


def test_ablation_parser_defaults_match_the_contract() -> None:
    """The ablation uses the deployed alpha, target and patient-grouped folds."""
    args = build_parser().parse_args(
        [
            "ablation",
            "--predictions",
            "data/runs/b0-dev",
            "--calibration-predictions",
            "data/runs/b0-calibration",
        ]
    )

    assert args.alpha == 0.1
    assert args.target_critical_miss == 0.02
    assert args.folds == 5
    assert args.fold_seed == 20260101
    assert str(args.split_dir) == "data/splits/dev"
    assert str(args.calibration_split_dir) == "data/splits/calibration"


def test_conformal_reports_a_calibration_error_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A malformed calibration prediction is a clean CLI error, not a crash."""
    import argparse
    from types import SimpleNamespace

    from cdi.conformal import ConformalError
    from cdi.eval import cli
    from cdi.eval.splits import SplitName

    cal_gt = SimpleNamespace(manifest=SimpleNamespace(split=SplitName.CALIBRATION))
    eval_gt = SimpleNamespace(manifest=SimpleNamespace(split=SplitName.DEV))
    # Calibration and evaluation must load different splits.
    loads = iter([(cal_gt, object(), {}), (eval_gt, object(), {})])
    monkeypatch.setattr(cli, "load_run", lambda *_: next(loads))
    monkeypatch.setattr(
        cli,
        "fit_calibration",
        lambda *_, **__: (_ for _ in ()).throw(ConformalError("bad span")),
    )
    args = argparse.Namespace(
        split_dir=Path("dev"),
        predictions=Path("run-dev"),
        calibration_split_dir=Path("calibration"),
        calibration_predictions=Path("run-calibration"),
        alpha=0.1,
        resamples=10,
        confidence=0.95,
        seed=1,
        out=None,
        log_level="ERROR",
    )

    with caplog.at_level(logging.ERROR):
        code = cli._run_conformal(args)

    assert code == 1
    assert "bad span" in caplog.text
