"""Tests for the production eval gate (FO-06).

The gate is the merge contract: it replays the committed benchmark release and
refuses a regressed run before the workflow can publish an image. These tests
drive the real release and the real conformal policy (no mocks) because the
acceptance criterion is about the bytes CI scores, not a paraphrase of them.
The expensive measurement is shared at module scope; the fault-injection case
and the working-directory cases are the extra scoring passes.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cdi.eval.ci_gate import (
    DEFAULT_BASELINE,
    DEFAULT_RELEASE_DIR,
    DEFAULT_REPLAY_LOCK,
    DEFAULT_REPO_ROOT,
    DEFAULT_THRESHOLDS,
    REPLAY_INPUTS,
    GateBaseline,
    GateError,
    GateResult,
    compute_replay_fingerprint,
    load_baseline,
    load_mlflow_baseline,
    load_replay_lock,
    load_thresholds,
    log_gate_to_mlflow,
    measure_gate,
    render_markdown,
    run_gate,
    write_baseline,
)
from cdi.eval.cli import main


@pytest.fixture(scope="module")
def green() -> GateResult:
    """Score the committed release once for every read-only assertion."""
    return measure_gate(DEFAULT_RELEASE_DIR)


@pytest.fixture(scope="module")
def red() -> GateResult:
    """Score the same release with nine degraded predictions removed."""
    return measure_gate(DEFAULT_RELEASE_DIR, regression_drop=9)


def test_gate_is_green_on_the_committed_release(green: GateResult) -> None:
    """The shipped benchmark clears all three production checks."""
    assert green.passed
    assert green.release == "0.1"
    assert green.run_id == "benchmark-0.1-b2"
    assert green.alpha == pytest.approx(0.1)
    assert (
        green.replay_fingerprint
        == load_replay_lock(DEFAULT_REPLAY_LOCK).fingerprint_sha256
    )
    assert green.metrics.schema_valid == pytest.approx(75 / 80)
    assert green.metrics.min_stratum_coverage == pytest.approx(0.8740849194729137)
    assert green.metrics.harm_weighted_miss_degraded == pytest.approx(
        0.11980033277870217
    )
    assert [check.name for check in green.checks] == [
        "schema_valid",
        "stratum_coverage",
        "harm_weighted_miss",
    ]
    assert all(check.passed for check in green.checks)


def test_deliberate_regression_turns_every_check_red(red: GateResult) -> None:
    """Dropping nine degraded predictions fails schema, coverage and miss."""
    assert not red.passed
    assert red.metrics.schema_valid == pytest.approx(66 / 80)
    assert red.metrics.schema_valid < 0.9
    assert red.metrics.min_stratum_coverage < 0.85
    assert red.metrics.harm_weighted_miss_degraded > 0.15
    assert not any(check.passed for check in red.checks)


def test_identical_replay_produces_identical_bytes(tmp_path: Path) -> None:
    """The report has no timestamp, so a rerun is byte-identical."""
    first = run_gate(DEFAULT_RELEASE_DIR, out_dir=tmp_path / "one")
    second = run_gate(DEFAULT_RELEASE_DIR, out_dir=tmp_path / "two")
    assert first.model_dump() == second.model_dump()
    assert (tmp_path / "one" / "gate.json").read_bytes() == (
        tmp_path / "two" / "gate.json"
    ).read_bytes()
    assert render_markdown(first) == render_markdown(second)


def test_thresholds_must_match_the_conformal_tolerance(tmp_path: Path) -> None:
    """A second, different Gate 3 slack cannot silently be claimed."""
    payload = json.loads(DEFAULT_THRESHOLDS.read_text(encoding="utf-8"))
    payload["coverage_slack"] = 0.2
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(GateError, match="conformal evaluation applies"):
        load_thresholds(path)


def test_baseline_from_another_release_is_rejected(green: GateResult) -> None:
    """A snapshot from another benchmark release cannot be compared."""
    baseline = GateBaseline(release="9.9", source="elsewhere", metrics=green.metrics)
    with pytest.raises(GateError, match="baseline is for release"):
        measure_gate(DEFAULT_RELEASE_DIR, baseline=baseline)


def test_baseline_snapshot_round_trips(green: GateResult, tmp_path: Path) -> None:
    """--write-baseline produces the file the gate later reads."""
    path = write_baseline(green, tmp_path / "baseline.json", source="test")
    loaded = load_baseline(path)
    assert loaded.release == green.release
    assert loaded.metrics == green.metrics
    assert loaded.source == "test"


def test_mlflow_round_trip_provides_the_baseline(
    green: GateResult, tmp_path: Path
) -> None:
    """A gate logged to MLflow can be read back as the next baseline."""
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    run_id = log_gate_to_mlflow(
        green, tracking_uri=tracking_uri, experiment="gate-test"
    )
    loaded = load_mlflow_baseline(tracking_uri=tracking_uri, run_id=run_id)
    assert loaded.release == green.release
    assert loaded.mlflow_run_id == run_id
    assert loaded.metrics.schema_valid == pytest.approx(green.metrics.schema_valid)
    assert loaded.metrics.harm_weighted_miss_degraded == pytest.approx(
        green.metrics.harm_weighted_miss_degraded
    )


def test_cli_exits_non_zero_on_the_regression(tmp_path: Path) -> None:
    """The workflow's proven-red step depends on this exit code."""
    code = main(
        [
            "gate",
            "--regress-drop",
            "9",
            "--out",
            str(tmp_path / "gate-red"),
        ]
    )
    assert code == 1
    report = json.loads((tmp_path / "gate-red" / "gate.json").read_text())
    assert report["passed"] is False
    assert all(check["passed"] is False for check in report["checks"])


def test_cli_exits_zero_on_the_green_release(tmp_path: Path) -> None:
    """A green gate is the only state that lets the publish job start."""
    summary = tmp_path / "summary.md"
    code = main(
        [
            "gate",
            "--out",
            str(tmp_path / "gate-green"),
            "--step-summary",
            str(summary),
        ]
    )
    assert code == 0
    report = json.loads((tmp_path / "gate-green" / "gate.json").read_text())
    assert report["passed"] is True
    assert "**Verdict: PASS**" in summary.read_text(encoding="utf-8")


def test_committed_baseline_matches_the_release(green: GateResult) -> None:
    """The snapshot CI uses describes the release it gates."""
    baseline = load_baseline(DEFAULT_BASELINE)
    assert baseline.release == green.release
    assert baseline.metrics == green.metrics


def test_replay_lock_pins_the_prediction_path() -> None:
    """The committed lock describes the code the frozen predictions came from."""
    lock = load_replay_lock(DEFAULT_REPLAY_LOCK)
    assert lock.benchmark == "0.1"
    assert lock.inputs == REPLAY_INPUTS
    assert compute_replay_fingerprint(Path.cwd()) == lock.fingerprint_sha256


def test_stale_replay_lock_is_rejected() -> None:
    """A code change without a new release cannot pass the gate."""
    stale = load_replay_lock(DEFAULT_REPLAY_LOCK).model_copy(
        update={"fingerprint_sha256": "0" * 64}
    )
    with pytest.raises(GateError, match="replay is stale"):
        measure_gate(DEFAULT_RELEASE_DIR, replay_lock=stale)


def test_repo_root_is_the_checkout_not_the_working_directory() -> None:
    """The committed config is resolved against the checkout."""
    assert (DEFAULT_REPO_ROOT / "src" / "cdi").is_dir()
    assert DEFAULT_RELEASE_DIR.is_absolute()
    assert DEFAULT_RELEASE_DIR.is_dir()


def test_gate_scores_the_same_from_another_directory(
    green: GateResult, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fingerprint follows the checkout, not the caller's cwd.

    Running the gate from a subdirectory used to fingerprint that directory,
    so a correct release failed as "stale" and a stale replay could be
    compared against the wrong tree.
    """
    monkeypatch.chdir(tmp_path)
    from_elsewhere = measure_gate(DEFAULT_RELEASE_DIR)
    assert from_elsewhere.passed
    assert from_elsewhere.replay_fingerprint == green.replay_fingerprint


def test_bootstrap_from_another_directory_verifies_the_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seeding a missing baseline still refuses to trust a wrong tree."""
    monkeypatch.chdir(tmp_path)
    missing = tmp_path / "missing-baseline.json"
    result = run_gate(
        DEFAULT_RELEASE_DIR,
        baseline_path=missing,
        write_baseline_to=tmp_path / "baseline.json",
        out_dir=tmp_path / "gate",
    )
    assert result.passed
    seeded = load_baseline(tmp_path / "baseline.json")
    assert seeded.metrics == result.metrics
    assert seeded.metrics == load_baseline(DEFAULT_BASELINE).metrics


def test_bootstrap_still_refuses_a_stale_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The freshness check is not skipped on the bootstrap path."""
    monkeypatch.chdir(tmp_path)
    stale = load_replay_lock(DEFAULT_REPLAY_LOCK).model_copy(
        update={"fingerprint_sha256": "0" * 64}
    )
    lock_path = tmp_path / "stale.lock"
    lock_path.write_text(json.dumps(stale.model_dump(mode="json")), encoding="utf-8")
    with pytest.raises(GateError, match="replay is stale"):
        run_gate(
            DEFAULT_RELEASE_DIR,
            baseline_path=tmp_path / "missing-baseline.json",
            replay_lock_path=lock_path,
            write_baseline_to=tmp_path / "baseline.json",
            out_dir=tmp_path / "gate",
        )
    assert not (tmp_path / "baseline.json").exists()


def test_fingerprint_changes_with_input_bytes(tmp_path: Path) -> None:
    """The fingerprint is content-addressed, not a file count."""
    inputs = ("inputs",)
    source = tmp_path / "inputs" / "pipeline.py"
    source.parent.mkdir()
    source.write_text("PROMPT = 'v1'\n", encoding="utf-8")
    first = compute_replay_fingerprint(tmp_path, inputs)
    source.write_text("PROMPT = 'v2'\n", encoding="utf-8")
    assert compute_replay_fingerprint(tmp_path, inputs) != first


def test_cli_config_error_exits_two(tmp_path: Path) -> None:
    """A broken gate is not a proven-red gate; the workflow must see 2."""
    code = main(
        [
            "gate",
            "--baseline",
            str(tmp_path / "missing.json"),
            "--out",
            str(tmp_path / "gate"),
        ]
    )
    assert code == 2
