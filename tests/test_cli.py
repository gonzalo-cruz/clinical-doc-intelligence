"""Tests for the ``eval`` command-line entry point."""

from __future__ import annotations

import subprocess
import sys

import pytest

from cdi import __version__
from cdi.eval.cli import main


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
