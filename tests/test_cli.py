"""Tests for the ``eval`` command-line entry point."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cdi import __version__
from cdi.eval.cli import _warn_if_golden_split, build_parser, main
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
