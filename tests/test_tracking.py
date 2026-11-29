"""Tests for MLflow tracking of eval runs (FO-01).

The acceptance criterion is offline: two reports logged to a local SQLite store
must be comparable — the same parameter and metric keys, complete lineage —
with no server and no network. These tests drive the real MLflow client against
a temporary store instead of a mock, because a mock would not prove that the
store accepts the payload.

The split and prediction fixtures come from ``test_eval_harness``: building a
scorable split from the hand-written record is the expensive part, and both
suites must score the same shape of report.
"""

from __future__ import annotations

import json
import posixpath
import re
import socket
from pathlib import Path

import pytest
from mlflow import MlflowClient
from test_eval_harness import perfect_run

from cdi.eval.cli import main
from cdi.eval.harness import evaluate
from cdi.eval.report import write_report
from cdi.eval.tracking import (
    DEFAULT_EXPERIMENT,
    GitInfo,
    TrackingError,
    TrackingTarget,
    build_metrics,
    build_params,
    build_tags,
    read_git_info,
    resolve_target,
    safe_key,
    track_report,
)

ALLOWED_KEY = re.compile(r"[/\w.\- :]+")


def target_for(tmp_path: Path, experiment: str = DEFAULT_EXPERIMENT) -> TrackingTarget:
    """Return a local tracking target inside the test's temporary directory."""
    store = tmp_path / "store"
    return TrackingTarget(
        tracking_uri=f"sqlite:///{store / 'mlflow.db'}",
        experiment=experiment,
        artifact_location=store / "artifacts",
    )


def add_predictor_metadata(run_dir: Path) -> None:
    """Declare the model and prompt hash an LLM predictor would record."""
    path = run_dir / "manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["metadata"] = {
        "model": "gemini-2.5-flash",
        "prompt_hash": "abc123",
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def search_runs(client: MlflowClient, experiment: str) -> list:
    """Return the runs of one experiment, oldest first."""
    found = client.get_experiment_by_name(experiment)
    assert found is not None
    return client.search_runs([found.experiment_id], order_by=["attributes.start_time"])


def test_two_reports_log_comparable_runs(tmp_path: Path) -> None:
    """Two baseline runs land in one experiment with the same keys and lineage."""
    target = target_for(tmp_path)
    run_ids = []
    for index in ("one", "two"):
        _, split_dir, run_dir = perfect_run(tmp_path / index)
        add_predictor_metadata(run_dir)
        report = evaluate(split_dir, run_dir)
        artifacts = write_report(report, tmp_path / index / "reports")
        run_ids.append(track_report(report, artifacts, target=target))

    client = MlflowClient(tracking_uri=target.tracking_uri)
    runs = search_runs(client, target.experiment)

    assert len(runs) == 2
    assert {run.info.run_id for run in runs} == set(run_ids)
    first, second = runs
    assert first.info.run_name == "test-run"
    assert first.data.params.keys() == second.data.params.keys()
    assert first.data.metrics.keys() == second.data.metrics.keys()

    params = first.data.params
    assert params["corpus_sha256"] == "a" * 64
    assert params["regime"] == "replay"
    assert params["predictor"] == "test"
    assert params["split"] == "dev"
    assert params["run.model"] == "gemini-2.5-flash"
    assert params["run.prompt_hash"] == "abc123"
    assert params["git_sha"] != ""

    metrics = first.data.metrics
    assert metrics["clean.documents.expected"] == 4.0
    assert metrics["clean.macro.f1"] == 1.0
    assert metrics["degraded.macro.f1"] == 1.0
    assert metrics["clean.language.es.macro.f1"] == 1.0
    assert metrics["delta.macro_f1"] == 0.0

    tags = first.data.tags
    assert tags["cdi.run_id"] == "test-run"
    assert tags["cdi.split"] == "dev"
    assert tags["cdi.regime"] == "replay"
    assert tags["cdi.corpus_sha256"] == "a" * 64

    stored = {item.path for item in client.list_artifacts(first.info.run_id, "report")}
    assert stored == {"report/report.json", "report/report.md"}


def test_local_store_needs_no_server_or_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The acceptance criterion: a local store logs the run with no socket."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    report = evaluate(split_dir, run_dir)
    artifacts = write_report(report, tmp_path / "reports")
    target = target_for(tmp_path)

    def blocked(*args: object, **kwargs: object) -> None:
        raise AssertionError("tracking attempted network access")

    monkeypatch.setattr(socket, "socket", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)

    run_id = track_report(report, artifacts, target=target)

    client = MlflowClient(tracking_uri=target.tracking_uri)
    runs = search_runs(client, target.experiment)
    assert [run.info.run_id for run in runs] == [run_id]
    assert runs[0].info.status == "FINISHED"


def test_tracking_restores_the_global_uri(tmp_path: Path) -> None:
    """Logging one report must not leak the store into the next run."""
    import mlflow

    _, split_dir, run_dir = perfect_run(tmp_path)
    report = evaluate(split_dir, run_dir)
    artifacts = write_report(report, tmp_path / "reports")
    before = mlflow.get_tracking_uri()

    track_report(report, artifacts, target=target_for(tmp_path))

    assert mlflow.get_tracking_uri() == before


def test_cli_tracks_the_score_run(tmp_path: Path) -> None:
    """``eval score`` logs its report to the requested experiment."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    target = target_for(tmp_path, experiment="ci-eval")

    code = main(
        [
            "score",
            "--split-dir",
            str(split_dir),
            "--predictions",
            str(run_dir),
            "--out",
            str(tmp_path / "reports"),
            "--tracking-uri",
            target.tracking_uri,
            "--experiment",
            target.experiment,
            "--log-level",
            "ERROR",
        ]
    )

    assert code == 0
    client = MlflowClient(tracking_uri=target.tracking_uri)
    runs = search_runs(client, target.experiment)
    assert len(runs) == 1
    assert runs[0].data.tags["cdi.run_id"] == "test-run"
    assert runs[0].data.params["regime"] == "replay"


@pytest.mark.parametrize("position", ["before", "after"])
def test_no_track_writes_no_run(tmp_path: Path, position: str) -> None:
    """``--no-track`` skips the store wherever the flag sits on the command line."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    target = target_for(tmp_path)
    command = [
        "score",
        "--split-dir",
        str(split_dir),
        "--predictions",
        str(run_dir),
        "--out",
        str(tmp_path / "reports"),
        "--tracking-uri",
        target.tracking_uri,
        "--log-level",
        "ERROR",
    ]
    flag = ["--no-track"]
    argv = [*flag, *command] if position == "before" else [*command, *flag]

    assert main(argv) == 0
    assert not (tmp_path / "store" / "mlflow.db").exists()
    assert (tmp_path / "reports" / "report.json").exists()


def test_tracking_failure_keeps_the_eval_green(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dead store is logged, not turned into a failed eval."""
    _, split_dir, run_dir = perfect_run(tmp_path)

    def broken(*args: object, **kwargs: object) -> str:
        raise TrackingError("store unavailable")

    monkeypatch.setattr("cdi.eval.cli.track_report", broken)

    code = main(
        [
            "score",
            "--split-dir",
            str(split_dir),
            "--predictions",
            str(run_dir),
            "--out",
            str(tmp_path / "reports"),
            "--log-level",
            "ERROR",
        ]
    )

    assert code == 0
    assert (tmp_path / "reports" / "report.md").exists()


def test_default_target_is_a_local_sqlite_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With nothing configured, tracking writes under ``data/mlflow``."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    store = tmp_path / "store"

    target = resolve_target(store_dir=store)

    assert target.tracking_uri == f"sqlite:///{store.resolve() / 'mlflow.db'}"
    assert target.artifact_location == store.resolve() / "artifacts"
    assert target.experiment == DEFAULT_EXPERIMENT


def test_environment_uri_wins_over_the_local_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``MLFLOW_TRACKING_URI`` selects a server; the flag overrides the env."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.internal:5000")
    store = tmp_path / "store"

    from_env = resolve_target(store_dir=store)
    assert from_env.tracking_uri == "http://mlflow.internal:5000"
    assert from_env.artifact_location is None

    explicit = resolve_target(
        tracking_uri="http://elsewhere:5000",
        experiment="ablation",
        store_dir=store,
    )
    assert explicit.tracking_uri == "http://elsewhere:5000"
    assert explicit.experiment == "ablation"


def test_sqlite_target_keeps_artifacts_beside_the_database(tmp_path: Path) -> None:
    """An explicit local store must not write artifacts into the working tree."""
    store = tmp_path / "elsewhere"

    target = resolve_target(tracking_uri=f"sqlite:///{store / 'runs.db'}")

    assert target.artifact_location == store / "artifacts"


def test_git_state_is_a_parameter_and_a_tag(tmp_path: Path) -> None:
    """The commit, branch and dirty flag are recorded from the checkout."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    report = evaluate(split_dir, run_dir)
    git = GitInfo(sha="b" * 40, branch="main", dirty=True)

    params = build_params(report, git)
    tags = build_tags(report, git)

    assert params["git_sha"] == "b" * 40
    assert params["git_branch"] == "main"
    assert params["git_dirty"] == "true"
    assert tags["cdi.git_sha"] == "b" * 40
    assert tags["cdi.git_dirty"] == "true"


def test_missing_git_is_recorded_as_unknown(tmp_path: Path) -> None:
    """Outside a checkout the run says so instead of claiming a commit."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    report = evaluate(split_dir, run_dir)

    params = build_params(report, GitInfo(sha=None, branch=None, dirty=None))

    assert params["git_sha"] == "unknown"
    assert params["git_dirty"] == "unknown"


def test_read_git_info_outside_a_repository_is_unknown(tmp_path: Path) -> None:
    """A directory with no repository yields no commit identity."""
    directory = tmp_path / "not-a-repo"
    directory.mkdir()

    info = read_git_info(directory)

    assert info == GitInfo(sha=None, branch=None, dirty=None)


def test_reported_keys_are_mlflow_safe(tmp_path: Path) -> None:
    """Every generated name survives MLflow's validation and path normalisation."""
    _, split_dir, run_dir = perfect_run(tmp_path)
    report = evaluate(split_dir, run_dir)

    for key in build_metrics(report):
        assert ALLOWED_KEY.fullmatch(key), key
        assert posixpath.normpath(key) == key, key
    for key in build_params(report, GitInfo(None, None, None)):
        assert ALLOWED_KEY.fullmatch(key), key
        assert posixpath.normpath(key) == key, key


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("macro_f1:es", "macro_f1.es"),
        ("prompt | v1\nretry", "prompt _ v1_retry"),
        ("model/id", "model/id"),
        ("../escape", "escape"),
        ("a//b", "a/b"),
        ("..", "_"),
        ("", "_"),
    ],
)
def test_safe_key_covers_free_text(raw: str, expected: str) -> None:
    """Metadata keys are free text; the stored key stays valid and non-empty."""
    assert safe_key(raw) == expected
