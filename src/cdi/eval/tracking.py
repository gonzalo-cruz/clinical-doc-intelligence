"""MLflow experiment tracking for one scored eval report (FO-01).

A report is reproducible from its inputs, but a number is only comparable when
the run that produced it carries those inputs. This module logs exactly one
MLflow run per report with:

- the git commit and whether the tree was dirty;
- the corpus digest and the split/render/degradation seeds;
- the non-determinism regime (``replay`` or ``sampling``) and the predictor;
- the predictor's own parameters, i.e. model id and prompt hash when the run
  manifest declares them;
- every harness metric as reported, including per-language, per-field and
  clean → degraded deltas;
- the two report artifacts, so the markdown travels with the numbers.

Two rules shape the implementation:

- **Offline by default.** The default target is a SQLite store under
  ``data/mlflow``, so tracking needs no server; ``MLFLOW_TRACKING_URI`` or
  ``--tracking-uri`` point at a shared server when one exists.
- **The report is the source of truth.** Params and metrics are derived from
  the typed ``EvalReport``, never recomputed, so a tracked run and its JSON
  cannot disagree. MLflow is imported lazily, so ``--no-track`` never pays its
  import cost.

Tracking failure is not an eval failure: the report is already written and the
score stands, so the CLI logs the error and keeps the eval's exit status.
"""

from __future__ import annotations

import logging
import math
import os
import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from cdi.eval.copy_code import CopyCodeCheck
from cdi.eval.gate import GateCheck
from cdi.eval.report import (
    EvalReport,
    FieldScore,
    LanguageScore,
    MacroScore,
    ScoreSummary,
)

if TYPE_CHECKING:
    from mlflow import MlflowClient

logger = logging.getLogger("cdi.eval.tracking")

DEFAULT_EXPERIMENT = "cdi-eval"
DEFAULT_STORE_DIR = Path("data/mlflow")
TRACKING_URI_ENV = "MLFLOW_TRACKING_URI"
ARTIFACT_PATH = "report"

_SUMMARY_METRIC_KEYS = (
    "correct",
    "missed",
    "fabricated",
    "f1",
    "critical_miss",
    "critical_missed",
)
_UNSAFE_KEY = re.compile(r"[^A-Za-z0-9_.\-/ ]+")


class TrackingError(RuntimeError):
    """The report cannot be logged to the configured MLflow target."""


@dataclass(frozen=True, slots=True)
class GitInfo:
    """Commit identity recorded on a tracked run.

    Every field is ``None`` when the eval runs outside a git checkout, so the
    run says "unknown" instead of pretending to a commit it cannot name.
    """

    sha: str | None
    branch: str | None
    dirty: bool | None


@dataclass(frozen=True, slots=True)
class TrackingTarget:
    """Where a run is logged: store, experiment and artifact location."""

    tracking_uri: str
    experiment: str = DEFAULT_EXPERIMENT
    artifact_location: Path | None = None


def read_git_info(root: Path | None = None) -> GitInfo:
    """Read the current commit, branch and dirty state.

    Args:
        root: Repository directory. Defaults to the process working directory,
            which is the repository root when ``uv run eval`` is invoked there.

    Returns:
        The commit identity; all fields are ``None`` when git is missing, the
        directory is not a repository, or git fails.
    """
    sha = _git("rev-parse", "HEAD", root=root)
    if sha is None:
        return GitInfo(sha=None, branch=None, dirty=None)
    branch = _git("rev-parse", "--abbrev-ref", "HEAD", root=root)
    status = _git("status", "--porcelain", root=root)
    return GitInfo(sha=sha, branch=branch, dirty=bool(status))


def _git(*args: str, root: Path | None) -> str | None:
    """Run one read-only git command and return its stripped stdout."""
    command = ["git", *args]
    try:
        result = subprocess.run(
            command,
            cwd=None if root is None else str(root),
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def resolve_target(
    *,
    tracking_uri: str | None = None,
    experiment: str | None = None,
    store_dir: Path = DEFAULT_STORE_DIR,
) -> TrackingTarget:
    """Resolve the tracking target from the flag, the environment and defaults.

    Precedence is the explicit ``--tracking-uri``, then ``MLFLOW_TRACKING_URI``,
    then a SQLite store under ``store_dir`` whose artifacts sit beside the
    database. The fallback needs no server and no network.

    Args:
        tracking_uri: Value of ``--tracking-uri``, if given.
        experiment: Value of ``--experiment``, if given.
        store_dir: Directory of the local store used when no URI is configured.

    Returns:
        The resolved target.
    """
    chosen = tracking_uri or os.environ.get(TRACKING_URI_ENV)
    name = experiment or DEFAULT_EXPERIMENT
    if chosen:
        return TrackingTarget(
            tracking_uri=chosen,
            experiment=name,
            artifact_location=_artifact_location(chosen),
        )

    directory = store_dir.resolve()
    return TrackingTarget(
        tracking_uri=f"sqlite:///{directory / 'mlflow.db'}",
        experiment=name,
        artifact_location=directory / "artifacts",
    )


def _artifact_location(tracking_uri: str) -> Path | None:
    """Return the artifact root for a local SQLite store.

    MLflow's default artifact root is ``./mlruns`` relative to the working
    directory, which would scatter run artifacts into the repository. A local
    SQLite store keeps its artifacts beside the database instead; a server URI
    is left alone because the server owns artifact placement.
    """
    prefix = "sqlite:///"
    if not tracking_uri.startswith(prefix):
        return None
    database = Path(tracking_uri[len(prefix) :])
    if not database.is_absolute():
        database = Path.cwd() / database
    return database.parent / "artifacts"


def build_params(report: EvalReport, git: GitInfo) -> dict[str, str]:
    """Build the run parameters: lineage first, predictor parameters last.

    Args:
        report: The scored report.
        git: Commit identity read for this run.

    Returns:
        MLflow parameter values, all as strings because MLflow stores params
        that way. A missing value is recorded as ``unknown`` rather than
        dropped: an absent commit or corpus digest is information.
    """
    provenance = report.provenance
    params = {
        "git_sha": git.sha or "unknown",
        "git_branch": git.branch or "unknown",
        "git_dirty": _flag(git.dirty),
        "run_id": report.run_id,
        "split": report.split.value,
        "regime": report.regime.value,
        "predictor": report.predictor,
        "package_version": report.package_version,
        "document_type": provenance.document_type,
        "generator": provenance.generator,
        "generator_version": provenance.generator_version,
        "corpus_sha256": provenance.corpus_sha256 or "unknown",
        "corpus_seed": str(provenance.seed),
        "split_seed": str(provenance.split_seed),
        "render_seed": str(provenance.render_seed),
        "degradation_seed": str(provenance.degradation_seed),
        "languages": ",".join(language.value for language in provenance.languages),
        "variants": ",".join(row.variant.value for row in report.variants),
    }
    for key, value in sorted(report.run_metadata.items()):
        params[f"run.{safe_key(key)}"] = value
    return params


def build_metrics(report: EvalReport) -> dict[str, float]:
    """Flatten every harness metric into MLflow's flat metric namespace.

    Naming is stable and hierarchical: ``<variant>.<metric>``,
    ``<variant>.language.<lang>.<metric>``, ``<variant>.field.<resource>.
    <field>.<metric>`` and ``delta.<metric>``. The per-field rows are the
    useful subset (correct, missed, fabricated, critical missed, F1); the full
    per-field summary stays in the report.

    Args:
        report: The scored report.

    Returns:
        Metric name to value, with undefined (``None``) metrics omitted.
    """
    metrics: dict[str, float] = {}
    for variant in report.variants:
        prefix = variant.variant.value
        metrics[f"{prefix}.documents.expected"] = float(variant.documents_expected)
        metrics[f"{prefix}.documents.scored"] = float(variant.documents_scored)
        metrics[f"{prefix}.documents.missing"] = float(len(variant.documents_missing))
        metrics.update(_summary_metrics(prefix, variant.summary))
        metrics.update(_macro_metrics(f"{prefix}.macro", variant.macro))
        for language in variant.languages:
            prefix_language = f"{prefix}.language.{language.language.value}"
            metrics.update(_language_metrics(prefix_language, language))
        for field in variant.fields:
            prefix_field = (
                f"{prefix}.field.{field.resource_type.value}."
                f"{safe_key(field.field_path)}"
            )
            metrics.update(_field_metrics(prefix_field, field))
    for delta in report.deltas:
        _add(metrics, f"delta.{safe_key(delta.metric)}", delta.delta)
    if report.copy_code is not None:
        metrics.update(_copy_code_metrics(report.copy_code))
    if report.gate is not None:
        metrics.update(_gate_metrics(report.gate))
    return metrics


def build_tags(report: EvalReport, git: GitInfo) -> dict[str, str]:
    """Build the tags that make a run findable in the MLflow UI.

    Args:
        report: The scored report.
        git: Commit identity read for this run.

    Returns:
        Tags, all namespaced under ``cdi.`` so they cannot collide with
        MLflow's own ``mlflow.*`` tags.
    """
    tags = {
        "cdi.run_id": report.run_id,
        "cdi.split": report.split.value,
        "cdi.regime": report.regime.value,
        "cdi.predictor": report.predictor,
        "cdi.package_version": report.package_version,
        "cdi.git_sha": git.sha or "unknown",
        "cdi.git_branch": git.branch or "unknown",
        "cdi.git_dirty": _flag(git.dirty),
        "cdi.corpus_sha256": report.provenance.corpus_sha256 or "unknown",
        "cdi.languages": ",".join(
            language.value for language in report.provenance.languages
        ),
        "cdi.variants": ",".join(row.variant.value for row in report.variants),
    }
    if report.copy_code is not None:
        tags["cdi.copy_code_passed"] = _flag(report.copy_code.passed)
    if report.gate is not None:
        tags["cdi.gate_passed"] = _flag(report.gate.passed)
    return tags


def track_report(
    report: EvalReport,
    artifacts: Sequence[Path],
    *,
    target: TrackingTarget | None = None,
    git: GitInfo | None = None,
) -> str:
    """Log one scored report as a single MLflow run.

    Args:
        report: The scored report.
        artifacts: Files to store with the run, normally ``report.json`` and
            ``report.md``; each is copied, so later edits do not alter the run.
        target: Tracking target; defaults to :func:`resolve_target`.
        git: Commit identity; defaults to :func:`read_git_info`.

    Returns:
        The MLflow run id.

    Raises:
        TrackingError: If MLflow is not installed or the store rejects the run.
    """
    resolved = target if target is not None else resolve_target()
    commit = git if git is not None else read_git_info()
    # MLflow 3 prints an assistant hint on import; `uv run eval` output should
    # carry the score and the run id, not a tooling advertisement.
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    try:
        import mlflow
        from mlflow.exceptions import MlflowException
    except ImportError as exc:  # pragma: no cover - mlflow is a dependency
        raise TrackingError(
            "MLflow is not installed; install the project dependencies or "
            "score with --no-track"
        ) from exc

    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(resolved.tracking_uri)
    try:
        client = mlflow.MlflowClient()
        experiment_id = _ensure_experiment(client, resolved)
        with mlflow.start_run(
            experiment_id=experiment_id, run_name=report.run_id
        ) as run:
            mlflow.log_params(build_params(report, commit))
            mlflow.log_metrics(build_metrics(report))
            mlflow.set_tags(build_tags(report, commit))
            for path in artifacts:
                mlflow.log_artifact(str(path), artifact_path=ARTIFACT_PATH)
        return run.info.run_id
    except MlflowException as exc:
        raise TrackingError(
            f"could not log run {report.run_id!r} to {resolved.tracking_uri}: {exc}"
        ) from exc
    finally:
        mlflow.set_tracking_uri(previous)


def _ensure_experiment(client: MlflowClient, target: TrackingTarget) -> str:
    """Return the experiment id, creating the experiment when missing."""
    existing = client.get_experiment_by_name(target.experiment)
    if existing is not None:
        return existing.experiment_id
    location = (
        str(target.artifact_location) if target.artifact_location is not None else None
    )
    logger.info("creating MLflow experiment %s", target.experiment)
    return client.create_experiment(target.experiment, artifact_location=location)


def _summary_metrics(prefix: str, summary: ScoreSummary) -> dict[str, float]:
    """Flatten one ``ScoreSummary``, expanding the weighted-miss schemes."""
    metrics: dict[str, float] = {}
    for key, value in summary.model_dump().items():
        if key == "weighted_miss":
            continue
        _add(metrics, f"{prefix}.{key}", value)
    for scheme, value in summary.weighted_miss.items():
        _add(metrics, f"{prefix}.weighted_miss.{scheme.value}", value)
    return metrics


def _macro_metrics(prefix: str, macro: MacroScore) -> dict[str, float]:
    """Flatten one ``MacroScore``, dropping undefined averages."""
    metrics: dict[str, float] = {}
    for key, value in macro.model_dump().items():
        _add(metrics, f"{prefix}.{key}", value)
    return metrics


def _language_metrics(prefix: str, row: LanguageScore) -> dict[str, float]:
    """Flatten one language row's summary and macro scores under ``prefix``."""
    metrics = _summary_metrics(prefix, row.summary)
    metrics.update(_macro_metrics(f"{prefix}.macro", row.macro))
    return metrics


def _field_metrics(prefix: str, field: FieldScore) -> dict[str, float]:
    """Flatten the per-field subset worth comparing across runs."""
    metrics: dict[str, float] = {}
    for key in _SUMMARY_METRIC_KEYS:
        _add(metrics, f"{prefix}.{key}", getattr(field.summary, key))
    return metrics


def _copy_code_metrics(check: CopyCodeCheck) -> dict[str, float]:
    """Flatten the copy-the-code shortcut counters."""
    metrics = {
        "copy_code.documents": float(check.documents),
        "copy_code.instances": float(check.instances),
        "copy_code.codes_in_text": float(check.codes_in_text),
        "copy_code.correct": float(check.correct),
        "copy_code.copied_correct": float(check.copied_correct),
    }
    _add(metrics, "copy_code.copy_share", check.copy_share)
    return metrics


def _gate_metrics(check: GateCheck) -> dict[str, float]:
    """Flatten the Gate 1 numbers and its two conditions."""
    return {
        "gate.threshold_pp": float(check.threshold_pp),
        "gate.delta_pp": float(check.delta_pp),
        "gate.ci_low_pp": float(check.ci_low_pp),
        "gate.ci_high_pp": float(check.ci_high_pp),
        "gate.documents": float(check.documents),
        "gate.passed": 1.0 if check.passed else 0.0,
    }


def _add(metrics: dict[str, float], key: str, value: object) -> None:
    """Add a numeric metric, skipping undefined and non-finite values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return
    if not math.isfinite(value):
        return
    metrics[key] = float(value)


def _flag(value: bool | None) -> str:
    """Render a tri-state flag as a param/tag string."""
    if value is None:
        return "unknown"
    return "true" if value else "false"


def safe_key(text: str) -> str:
    """Return an MLflow-safe key fragment.

    MLflow accepts alphanumerics, underscores, dashes, periods, spaces and
    slashes, and rejects keys that a path normalisation would rewrite. Colons
    are avoided because the local store must also open on Windows.

    Args:
        text: Free-form key fragment, e.g. a report metadata key or a metric
            name with a ``language`` suffix.

    Returns:
        A non-empty safe fragment of at most 200 characters.
    """
    cleaned = _UNSAFE_KEY.sub("_", text.replace(":", ".")).strip()
    cleaned = re.sub(r"/{2,}", "/", cleaned)
    cleaned = cleaned.lstrip("./").rstrip("/")
    if not cleaned or not cleaned.strip("."):
        return "_"
    return cleaned[:200]


__all__ = [
    "DEFAULT_EXPERIMENT",
    "DEFAULT_STORE_DIR",
    "GitInfo",
    "TrackingError",
    "TrackingTarget",
    "build_metrics",
    "build_params",
    "build_tags",
    "read_git_info",
    "resolve_target",
    "safe_key",
    "track_report",
]
