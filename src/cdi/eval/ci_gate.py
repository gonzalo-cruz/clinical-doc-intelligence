"""The production eval gate CI runs on every pull request (FO-06).

The gate replays the frozen benchmark release (``evals/benchmark/v0.1``) and
checks the three numbers the serving contract promises:

- **schema validity** — the share of expected document variants the run
  produced a valid extraction for, at least 90 % (Gate 2);
- **per-stratum coverage** — every Mondrian stratum at or above
  ``1 - alpha - 0.05`` on the evaluated slice (Gate 3);
- **harm-weighted miss** — the degraded variant's clinical-weighted miss after
  the review policy, inside the production budget.

The replay is the committed benchmark release, not a live provider call: the
CI runner has no keys, and a gate that changes with provider noise cannot
block a merge. ``evals/benchmark/v0.1`` carries the frozen B2 predictions, the
labels and the calibration fitted on the full calibration split, so the score
is byte-for-byte reproducible.

The budget for the weighted miss has two parts. The absolute ceiling is
``harm_weighted_miss_max`` in ``evals/gate/thresholds.json``; the relative part
allows ``harm_miss_regression_pp`` above the baseline snapshot exported from
the ``@production`` run. Both are checked, and the tighter one wins: a slice
with no headroom cannot regress even if the absolute ceiling still passes.

``--regress-drop`` is deliberate fault injection, not a scoring mode. It
deletes the first N degraded predictions from a temporary copy of the run, so
the workflow can prove the gate turns red on a regression and that image
publishing waits for a green gate.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cdi.conformal import (
    DEFAULT_CONFIDENCE,
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    MondrianCalibration,
    collect_outcomes,
    decision_for,
    evaluate_conformal,
    load_run,
)
from cdi.conformal.calibration import Decision
from cdi.conformal.evaluation import GATE_TOLERANCE
from cdi.conformal.report import ConformalReport
from cdi.eval.benchmark import BenchmarkError, Release, load_release
from cdi.eval.harness import (
    HarnessError,
    SplitGroundTruth,
    evaluate,
    expected_fields,
)
from cdi.eval.predictions import PredictionError, Variant
from cdi.eval.report import EvalReport
from cdi.eval.scoring import ExpectedField, FieldInstance
from cdi.extract import HarmTier, Presence, WeightScheme, tier_for, weight_for

logger = logging.getLogger("cdi.eval.ci_gate")


def _find_repo_root() -> Path:
    """Locate the checkout that holds the gate config, from this file.

    The fingerprint is taken over the repository tree, so the root has to be
    the checkout, not whatever directory the caller happened to be in. Walking
    up from the installed module makes ``uv run eval gate`` behave the same
    from the repository root and from ``src/``; CI runs from the root, but a
    developer switching directories used to be scored against a fingerprint of
    the wrong tree. Falls back to the working directory when the package is
    installed without the checkout (the gate then fails on the missing config,
    which is the honest outcome).
    """
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "evals/gate").is_dir() and (candidate / "src/cdi").is_dir():
            return candidate
    return Path.cwd()


# The committed inputs and the code they describe both live in the checkout, so
# they are resolved against it once. Output keeps following the working
# directory: reports go where the caller asked for them.
DEFAULT_REPO_ROOT = _find_repo_root()
DEFAULT_RELEASE_DIR = DEFAULT_REPO_ROOT / "evals/benchmark/v0.1"
DEFAULT_THRESHOLDS = DEFAULT_REPO_ROOT / "evals/gate/thresholds.json"
DEFAULT_BASELINE = DEFAULT_REPO_ROOT / "evals/gate/baseline.json"
DEFAULT_REPLAY_LOCK = DEFAULT_REPO_ROOT / "evals/gate/replay.lock"
DEFAULT_OUT_DIR = Path("data/reports/gate")
JSON_REPORT = "gate.json"
MARKDOWN_REPORT = "gate.md"

# Everything that can change what the frozen predictions would be if the
# benchmark were regenerated: the degradation, rendering, ingestion, extraction
# and validation paths, plus the dependency lock that pins LiteLLM and the
# provider stack. A change here means the committed replay no longer describes
# this code, so the gate refuses to score until a new release is cut.
REPLAY_INPUTS: tuple[str, ...] = (
    "packages/clinical-degradations",
    "src/cdi/degrade",
    "src/cdi/extract",
    "src/cdi/ingest",
    "src/cdi/render",
    "src/cdi/validate",
    "pyproject.toml",
    "uv.lock",
)

# Generated caches, virtualenvs and test trees do not change what a prediction
# would be; including them would make the lock drift when a tool runs.
_EXCLUDED_PARTS = {
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "tests",
}


def _is_replay_source(path: Path, root: Path) -> bool:
    """Return whether a file under a replay input belongs in the fingerprint."""
    if path.suffix in {".pyc", ".pyo"} or path.name.startswith("."):
        return False
    parts = path.relative_to(root).parts
    if any(part in _EXCLUDED_PARTS for part in parts):
        return False
    return not any(part.endswith(".egg-info") for part in parts)


class GateError(RuntimeError):
    """The gate cannot measure the release, or its config is inconsistent."""


class GateThresholds(BaseModel):
    """The production contract the gate enforces.

    ``coverage_slack`` is the Gate 3 tolerance. It is repeated here so the
    report can name the budget it applied, but it must match
    :data:`cdi.conformal.evaluation.GATE_TOLERANCE`: the conformal evaluation
    owns the per-stratum floor, and a second, different value would make this
    module claim a check it does not run.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_valid_min: float = Field(gt=0.0, le=1.0)
    coverage_slack: float = Field(gt=0.0, lt=1.0)
    harm_weighted_miss_max: float = Field(gt=0.0, le=1.0)
    harm_miss_regression_pp: float = Field(ge=0.0)


class GateMetrics(BaseModel):
    """The five numbers the gate and its diff summary report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_valid: float = Field(ge=0.0, le=1.0)
    min_stratum_coverage: float = Field(ge=0.0, le=1.0)
    harm_weighted_miss_degraded: float = Field(ge=0.0, le=1.0)
    macro_f1_degraded: float | None = None
    critical_miss_degraded: float | None = None


class GateBaseline(BaseModel):
    """A metric snapshot of the ``@production`` run the gate compares against."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    release: str = Field(min_length=1)
    source: str = Field(min_length=1)
    mlflow_run_id: str | None = None
    metrics: GateMetrics


class ReplayLock(BaseModel):
    """Fingerprint of the code the frozen predictions were produced with.

    The lock is committed beside the thresholds and is not written by
    ``--write-baseline``. When a prediction-path file changes, the gate goes
    red with a "cut a new release" message instead of silently publishing an
    image whose extraction code the replay never measured.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    benchmark: str = Field(min_length=1)
    fingerprint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    inputs: tuple[str, ...] = Field(min_length=1)


class GateCheck(BaseModel):
    """One contract check and the numbers behind it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    value: float
    threshold: float
    passed: bool
    detail: str = Field(min_length=1)


class MetricDelta(BaseModel):
    """One metric's current value against the baseline."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: str = Field(min_length=1)
    baseline: float | None
    current: float | None
    delta_pp: float | None
    higher_is_better: bool
    improved: bool | None


class GateResult(BaseModel):
    """The complete, deterministic verdict of one gate run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    release: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    alpha: float = Field(gt=0.0, lt=1.0)
    replay_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    baseline_source: str = Field(min_length=1)
    metrics: GateMetrics
    checks: tuple[GateCheck, ...] = Field(min_length=1)
    deltas: tuple[MetricDelta, ...] = Field(min_length=1)
    passed: bool


def load_thresholds(path: Path = DEFAULT_THRESHOLDS) -> GateThresholds:
    """Read and validate the production thresholds.

    Args:
        path: JSON file with the gate contract.

    Returns:
        The validated thresholds.

    Raises:
        GateError: If the file is missing, malformed, or disagrees with the
            conformal tolerance the per-stratum check actually applies.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise GateError(f"thresholds not found: {path}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GateError(f"{path} is not valid JSON: {exc}") from exc
    try:
        thresholds = GateThresholds.model_validate(payload)
    except ValidationError as exc:
        raise GateError(f"{path} is not a valid gate contract: {exc}") from exc
    if not math.isclose(thresholds.coverage_slack, GATE_TOLERANCE):
        raise GateError(
            f"{path} sets coverage_slack {thresholds.coverage_slack}, but the "
            f"conformal evaluation applies {GATE_TOLERANCE}"
        )
    return thresholds


def load_baseline(path: Path = DEFAULT_BASELINE) -> GateBaseline:
    """Read the baseline metric snapshot.

    Args:
        path: JSON file written by ``eval gate --write-baseline``.

    Returns:
        The validated baseline.

    Raises:
        GateError: If the file is missing or malformed.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise GateError(f"baseline not found: {path}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GateError(f"{path} is not valid JSON: {exc}") from exc
    try:
        return GateBaseline.model_validate(payload)
    except ValidationError as exc:
        raise GateError(f"{path} is not a valid baseline: {exc}") from exc


def compute_replay_fingerprint(
    root: Path,
    inputs: tuple[str, ...] = REPLAY_INPUTS,
) -> str:
    """Return a SHA-256 over the prediction-path files the replay depends on.

    Files are hashed in sorted relative-path order, with the path and a NUL
    separator included, so a rename or a move changes the digest even when the
    bytes do not. Bytecode caches are ignored.
    """
    digest = hashlib.sha256()
    for relative in inputs:
        path = root / relative
        if not path.exists():
            raise GateError(f"replay input is missing: {relative}")
        files = (
            [path]
            if path.is_file()
            else sorted(
                candidate
                for candidate in path.rglob("*")
                if candidate.is_file() and _is_replay_source(candidate, root)
            )
        )
        for file in files:
            name = file.relative_to(root).as_posix().encode("utf-8")
            digest.update(name)
            digest.update(b"\0")
            digest.update(file.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()


def load_replay_lock(path: Path = DEFAULT_REPLAY_LOCK) -> ReplayLock:
    """Read the committed replay lock."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise GateError(f"replay lock not found: {path}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GateError(f"{path} is not valid JSON: {exc}") from exc
    try:
        return ReplayLock.model_validate(payload)
    except ValidationError as exc:
        raise GateError(f"{path} is not a valid replay lock: {exc}") from exc


def _verify_replay(
    lock: ReplayLock,
    release: Release,
    root: Path,
) -> str:
    """Return the observed fingerprint or raise a stale-replay error."""
    if tuple(lock.inputs) != REPLAY_INPUTS:
        raise GateError(
            "evals/gate/replay.lock lists different inputs than the gate; "
            "update the lock with the same change that alters the input set"
        )
    if lock.benchmark != release.manifest.benchmark:
        raise GateError(
            f"replay lock is for benchmark {lock.benchmark!r}, but the "
            f"release is {release.manifest.benchmark!r}"
        )
    observed = compute_replay_fingerprint(root)
    if observed != lock.fingerprint_sha256:
        raise GateError(
            "the committed replay is stale: the prediction-path fingerprint "
            f"is {observed[:12]}… but evals/gate/replay.lock pins "
            f"{lock.fingerprint_sha256[:12]}…. The frozen predictions no "
            "longer describe this code; cut a new benchmark release and update "
            "the lock."
        )
    return observed


def write_replay_lock(
    release_dir: Path = DEFAULT_RELEASE_DIR,
    path: Path = DEFAULT_REPLAY_LOCK,
    *,
    root: Path | None = None,
) -> ReplayLock:
    """Write a replay lock for the current code and release.

    This is the explicit "I cut a new release and the frozen predictions
    describe this code" assertion. It does not verify anything on purpose:
    it is the step that makes a fresh release gateable.
    """
    try:
        release = load_release(release_dir)
    except BenchmarkError as exc:
        raise GateError(str(exc)) from exc
    lock = ReplayLock(
        benchmark=release.manifest.benchmark,
        fingerprint_sha256=compute_replay_fingerprint(root or DEFAULT_REPO_ROOT),
        inputs=REPLAY_INPUTS,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(lock.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return lock


GATE_METRIC_KEYS = {
    "schema_valid": "gate/schema_valid",
    "min_stratum_coverage": "gate/min_stratum_coverage",
    "harm_weighted_miss_degraded": "gate/harm_weighted_miss_degraded",
    "macro_f1_degraded": "gate/macro_f1_degraded",
    "critical_miss_degraded": "gate/critical_miss_degraded",
}


def load_mlflow_baseline(*, tracking_uri: str, run_id: str) -> GateBaseline:
    """Read a baseline snapshot from one MLflow run's metrics.

    The committed ``evals/gate/baseline.json`` is an export of the
    ``@production`` run so CI needs no server. When a tracking URI is
    available, this reads the same numbers from the registry run directly.
    """
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    try:
        run = client.get_run(run_id)
    except MlflowException as exc:
        raise GateError(f"cannot read MLflow run {run_id}: {exc}") from exc
    metrics = run.data.metrics
    required = (
        GATE_METRIC_KEYS["schema_valid"],
        GATE_METRIC_KEYS["min_stratum_coverage"],
        GATE_METRIC_KEYS["harm_weighted_miss_degraded"],
    )
    missing = [key for key in required if key not in metrics]
    if missing:
        raise GateError(
            f"MLflow run {run_id} is missing gate metrics: {', '.join(missing)}"
        )
    return GateBaseline(
        release=run.data.params.get("gate/release", "unknown"),
        source=run.data.tags.get("gate/source", f"MLflow run {run_id}"),
        mlflow_run_id=run_id,
        metrics=GateMetrics(
            schema_valid=metrics[GATE_METRIC_KEYS["schema_valid"]],
            min_stratum_coverage=metrics[GATE_METRIC_KEYS["min_stratum_coverage"]],
            harm_weighted_miss_degraded=metrics[
                GATE_METRIC_KEYS["harm_weighted_miss_degraded"]
            ],
            macro_f1_degraded=metrics.get(GATE_METRIC_KEYS["macro_f1_degraded"]),
            critical_miss_degraded=metrics.get(
                GATE_METRIC_KEYS["critical_miss_degraded"]
            ),
        ),
    )


def log_gate_to_mlflow(
    result: GateResult,
    *,
    tracking_uri: str,
    experiment: str = "cdi-gate",
) -> str:
    """Log one gate result to MLflow and return its run id.

    The run carries exactly the keys :func:`load_mlflow_baseline` reads, so a
    green gate can become the next baseline without a second export format.
    """
    from mlflow.entities import Metric, Param
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    now_ms = int(time.time() * 1000)
    try:
        found = client.get_experiment_by_name(experiment)
        experiment_id = (
            found.experiment_id
            if found is not None
            else client.create_experiment(experiment)
        )
        run = client.create_run(
            experiment_id,
            run_name=f"gate-{result.release}-{result.run_id}",
            tags={
                "gate/passed": str(result.passed).lower(),
                "gate/source": result.baseline_source,
            },
        )
        client.log_batch(
            run.info.run_id,
            metrics=[
                Metric(key=key, value=value, timestamp=now_ms, step=0)
                for key, value in _metric_payload(result.metrics).items()
            ],
            params=[
                Param(key="gate/release", value=result.release),
                Param(key="gate/run_id", value=result.run_id),
            ],
        )
        client.set_terminated(run.info.run_id, status="FINISHED")
    except MlflowException as exc:
        raise GateError(f"cannot log the gate to {tracking_uri}: {exc}") from exc
    return run.info.run_id


def _metric_payload(metrics: GateMetrics) -> dict[str, float]:
    """Map gate metrics onto the stable MLflow key names."""
    values = {
        "schema_valid": metrics.schema_valid,
        "min_stratum_coverage": metrics.min_stratum_coverage,
        "harm_weighted_miss_degraded": metrics.harm_weighted_miss_degraded,
        "macro_f1_degraded": metrics.macro_f1_degraded,
        "critical_miss_degraded": metrics.critical_miss_degraded,
    }
    return {
        GATE_METRIC_KEYS[name]: value
        for name, value in values.items()
        if value is not None
    }


class MissCounts(NamedTuple):
    """Weighted and critical misses that survive the review policy."""

    weighted_missed: int
    weighted_stated: int
    critical_missed: int
    critical_stated: int


def _miss_after_policy(
    ground_truth: SplitGroundTruth,
    predictions: dict[str, Any],
    variant: Variant,
    calibration: MondrianCalibration,
) -> MissCounts:
    """Count weighted and critical misses after the review policy.

    The population matches the harness's ``weighted_miss``: stated labels only
    (an absent label is not a miss), clinical harm weights, and a fabricated
    claim does not enter the miss denominator. An escalated wrong field is
    resolved by review, because that is the policy's promise; an escalated
    correct field was never a miss. Critical counts use the same resolution
    rule, so the diff's critical miss is the production (B3) number, not B2.
    """
    labels: dict[str, dict[FieldInstance, ExpectedField]] = {}
    for entry in ground_truth.manifest.documents:
        expected = expected_fields(
            ground_truth.documents[entry.document_id],
            ground_truth.labels[entry.document_id][variant],
            language=entry.language,
        )
        labels[entry.document_id] = {
            label.instance: label for label in expected if not label.unreadable
        }

    weighted_missed = weighted_stated = critical_missed = critical_stated = 0
    for outcome in collect_outcomes(ground_truth, predictions, variant, calibration):
        label = labels[outcome.document_id].get(outcome.instance)
        if label is None or label.presence is Presence.ABSENT:
            continue
        weight = weight_for(
            outcome.instance.resource_type,
            outcome.instance.field_path,
            WeightScheme.CLINICAL,
        )
        weighted_stated += weight
        critical = (
            tier_for(outcome.instance.resource_type, outcome.instance.field_path)
            is HarmTier.CRITICAL
        )
        if critical:
            critical_stated += 1
        resolved = (
            decision_for(calibration, outcome.stratum, outcome.score) is Decision.REVIEW
        )
        if not outcome.correct and not resolved:
            weighted_missed += weight
            if critical:
                critical_missed += 1
    return MissCounts(
        weighted_missed=weighted_missed,
        weighted_stated=weighted_stated,
        critical_missed=critical_missed,
        critical_stated=critical_stated,
    )


def _schema_valid(
    predictions: dict[Variant, dict[str, Any]],
    expected_documents: int,
    expected_variants: int,
) -> float:
    """Return valid prediction files over the declared document variants."""
    expected = expected_documents * expected_variants
    if expected == 0:
        raise GateError("the run declares no variants to score")
    return sum(len(documents) for documents in predictions.values()) / expected


def _variant(report: EvalReport, variant: Variant) -> Any:
    """Return one variant row of a harness report."""
    for row in report.variants:
        if row.variant is variant:
            return row
    raise GateError(f"the run holds no {variant.value} variant")


@contextmanager
def _scored_run_dir(run_dir: Path, drop: int) -> Iterator[Path]:
    """Yield a run directory, optionally with N degraded files removed."""
    if drop <= 0:
        yield run_dir
        return

    with tempfile.TemporaryDirectory(prefix="cdi-gate-") as temporary:
        target = Path(temporary) / "run"
        shutil.copytree(run_dir, target)
        candidates = sorted((target / Variant.DEGRADED.value).glob("*.json"))
        if drop > len(candidates):
            raise GateError(
                f"cannot drop {drop} degraded predictions: the run holds "
                f"{len(candidates)}"
            )
        for path in candidates[:drop]:
            path.unlink()
        logger.warning(
            "fault injection: dropped %d degraded predictions for this gate run",
            drop,
        )
        yield target


def _coverage_detail(conformal: ConformalReport) -> str:
    """Render each stratum's coverage and floor for the check detail."""
    rows = []
    for row in conformal.strata:
        coverage = "n/a" if row.coverage is None else f"{row.coverage * 100:.2f}%"
        rows.append(f"`{row.label}` {coverage} >= {row.threshold_margin * 100:.2f}%")
    return "; ".join(rows)


def _measure(
    release: Release,
    *,
    regression_drop: int,
) -> tuple[GateMetrics, EvalReport, ConformalReport]:
    """Score one replay and return its metrics, harness report and strata."""
    with _scored_run_dir(release.b2_run, regression_drop) as run_dir:
        try:
            ground_truth, run, predictions = load_run(release.split_dir, run_dir)
            report = evaluate(release.split_dir, run_dir)
            conformal = evaluate_conformal(
                release.calibration(),
                ground_truth,
                run,
                predictions,
                resamples=DEFAULT_RESAMPLES,
                confidence=DEFAULT_CONFIDENCE,
                seed=DEFAULT_SEED,
            )
        except (HarnessError, PredictionError, ValueError) as exc:
            raise GateError(f"the release cannot be scored: {exc}") from exc

    degraded = _variant(report, Variant.DEGRADED)
    counts = _miss_after_policy(
        ground_truth,
        predictions[Variant.DEGRADED],
        Variant.DEGRADED,
        release.calibration(),
    )
    if counts.weighted_stated == 0:
        raise GateError("the degraded variant states no weighted field")

    coverages = [row.coverage for row in conformal.strata]
    minimum = (
        0.0
        if any(value is None for value in coverages)
        else min(value for value in coverages if value is not None)
    )
    metrics = GateMetrics(
        schema_valid=_schema_valid(
            predictions,
            len(ground_truth.manifest.documents),
            len(run.variants),
        ),
        min_stratum_coverage=minimum,
        harm_weighted_miss_degraded=(counts.weighted_missed / counts.weighted_stated),
        macro_f1_degraded=degraded.macro.f1,
        critical_miss_degraded=(
            None
            if counts.critical_stated == 0
            else counts.critical_missed / counts.critical_stated
        ),
    )
    return metrics, report, conformal


def _checks(
    metrics: GateMetrics,
    conformal: ConformalReport,
    baseline: GateBaseline,
    thresholds: GateThresholds,
) -> tuple[GateCheck, ...]:
    """Build the three production checks."""
    budget = min(
        thresholds.harm_weighted_miss_max,
        baseline.metrics.harm_weighted_miss_degraded
        + thresholds.harm_miss_regression_pp / 100.0,
    )
    floor = min(row.threshold_margin for row in conformal.strata)
    conformal_ok = conformal.all_strata_meet_threshold is True
    return (
        GateCheck(
            name="schema_valid",
            value=metrics.schema_valid,
            threshold=thresholds.schema_valid_min,
            passed=metrics.schema_valid >= thresholds.schema_valid_min,
            detail=(
                "valid predictions over expected document variants; "
                f"floor {thresholds.schema_valid_min * 100:.0f}%"
            ),
        ),
        GateCheck(
            name="stratum_coverage",
            value=metrics.min_stratum_coverage,
            threshold=floor,
            passed=conformal_ok,
            detail=(
                "worst stratum coverage; floor is 1 - alpha - "
                f"{thresholds.coverage_slack:.2f} per stratum "
                f"({_coverage_detail(conformal)})"
            ),
        ),
        GateCheck(
            name="harm_weighted_miss",
            value=metrics.harm_weighted_miss_degraded,
            threshold=budget,
            passed=metrics.harm_weighted_miss_degraded <= budget,
            detail=(
                "degraded clinical-weighted miss after review; budget is the "
                f"tighter of {thresholds.harm_weighted_miss_max * 100:.2f}% "
                "absolute and the baseline "
                f"{baseline.metrics.harm_weighted_miss_degraded * 100:.2f}% "
                f"+ {thresholds.harm_miss_regression_pp:.2f} pp"
            ),
        ),
    )


def _deltas(metrics: GateMetrics, baseline: GateMetrics) -> tuple[MetricDelta, ...]:
    """Compare the current metrics with the baseline snapshot."""
    pairs = (
        ("schema_valid", baseline.schema_valid, metrics.schema_valid, True),
        (
            "min_stratum_coverage",
            baseline.min_stratum_coverage,
            metrics.min_stratum_coverage,
            True,
        ),
        (
            "harm_weighted_miss",
            baseline.harm_weighted_miss_degraded,
            metrics.harm_weighted_miss_degraded,
            False,
        ),
        ("macro_f1", baseline.macro_f1_degraded, metrics.macro_f1_degraded, True),
        (
            "critical_miss",
            baseline.critical_miss_degraded,
            metrics.critical_miss_degraded,
            False,
        ),
    )
    deltas = []
    for name, before, current, higher_is_better in pairs:
        if before is None or current is None:
            delta_pp = None
            improved = None
        else:
            delta_pp = (current - before) * 100.0
            # Treat float noise and sub-display changes as "no change" so the
            # diff does not mark an identical replay as a regression.
            improved = (
                None
                if abs(delta_pp) < 0.005
                else (delta_pp > 0 if higher_is_better else delta_pp < 0)
            )
        deltas.append(
            MetricDelta(
                metric=name,
                baseline=before,
                current=current,
                delta_pp=delta_pp,
                higher_is_better=higher_is_better,
                improved=improved,
            )
        )
    return tuple(deltas)


def measure_gate(
    release_dir: Path = DEFAULT_RELEASE_DIR,
    *,
    thresholds: GateThresholds | None = None,
    baseline: GateBaseline | None = None,
    replay_lock: ReplayLock | None = None,
    repo_root: Path | None = None,
    regression_drop: int = 0,
) -> GateResult:
    """Run the production gate over one frozen benchmark release.

    Args:
        release_dir: Benchmark release directory.
        thresholds: Gate contract; loaded from the default file when omitted.
        baseline: Metric snapshot to diff against; loaded when omitted.
        replay_lock: Expected prediction-path fingerprint; loaded when omitted.
        repo_root: Checkout the fingerprint is taken over. Defaults to the
            repository this module is installed from, so the gate does not
            depend on the caller's working directory.
        regression_drop: Fault injection for the proven-red job. Positive
            values delete that many degraded predictions from a temporary
            copy of the run before scoring.

    Returns:
        The verdict and the numbers behind it.

    Raises:
        GateError: If the release, config, baseline or replay lock cannot be
            used, or the replay is stale.
    """
    if regression_drop < 0:
        raise GateError("--regress-drop must be zero or positive")
    thresholds = thresholds or load_thresholds()
    baseline = baseline or load_baseline()
    replay_lock = replay_lock or load_replay_lock()
    try:
        release = load_release(release_dir)
    except BenchmarkError as exc:
        raise GateError(str(exc)) from exc
    if baseline.release != release.manifest.benchmark:
        raise GateError(
            f"baseline is for release {baseline.release!r}, but "
            f"{release_dir} is {release.manifest.benchmark!r}"
        )
    fingerprint = _verify_replay(replay_lock, release, repo_root or DEFAULT_REPO_ROOT)

    metrics, report, conformal = _measure(release, regression_drop=regression_drop)
    checks = _checks(metrics, conformal, baseline, thresholds)
    return GateResult(
        release=release.manifest.benchmark,
        run_id=report.run_id,
        alpha=conformal.alpha,
        replay_fingerprint=fingerprint,
        baseline_source=baseline.source,
        metrics=metrics,
        checks=checks,
        deltas=_deltas(metrics, baseline.metrics),
        passed=all(check.passed for check in checks),
    )


def _format_rate(value: float | None) -> str:
    """Render a 0–1 rate for the markdown report."""
    return "n/a" if value is None else f"{value * 100:.2f}%"


def _format_delta(delta: MetricDelta) -> str:
    """Render one signed percentage-point delta."""
    if delta.delta_pp is None:
        return "n/a"
    return f"{delta.delta_pp:+.2f} pp"


def render_markdown(result: GateResult) -> str:
    """Render the gate verdict and its metric diff as Markdown."""
    verdict = "PASS" if result.passed else "FAIL"
    lines = [
        f"# CI eval gate — benchmark {result.release} (dev replay)",
        "",
        f"**Verdict: {verdict}** · run `{result.run_id}` · alpha "
        f"{result.alpha:.2f} · replay `{result.replay_fingerprint[:12]}` · "
        f"baseline: {result.baseline_source}",
        "",
        "| Check | Value | Budget | Result |",
        "|---|---:|---:|---|",
    ]
    for check in result.checks:
        lines.append(
            f"| `{check.name}` | {_format_rate(check.value)} | "
            f"{_format_rate(check.threshold)} | "
            f"{'PASS' if check.passed else 'FAIL'} |"
        )
    lines += [
        "",
        "## Metric diff vs the @production baseline",
        "",
        "| Metric | Baseline | Current | Δ | Direction |",
        "|---|---:|---:|---:|---|",
    ]
    for delta in result.deltas:
        direction = "higher is better" if delta.higher_is_better else "lower is better"
        marker = "" if delta.improved is None else (" ✓" if delta.improved else " ✗")
        lines.append(
            f"| `{delta.metric}` | {_format_rate(delta.baseline)} | "
            f"{_format_rate(delta.current)} | {_format_delta(delta)}{marker} | "
            f"{direction} |"
        )
    lines += ["", "## Why", ""]
    for check in result.checks:
        lines.append(f"- **{check.name}** — {check.detail}")
    return "\n".join(lines) + "\n"


def write_gate_report(result: GateResult, out_dir: Path) -> tuple[Path, Path]:
    """Write ``gate.json`` and ``gate.md`` into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / JSON_REPORT
    markdown_path = out_dir / MARKDOWN_REPORT
    json_path.write_text(
        json.dumps(result.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(result), encoding="utf-8")
    return json_path, markdown_path


def write_baseline(
    result: GateResult,
    path: Path = DEFAULT_BASELINE,
    *,
    source: str,
    mlflow_run_id: str | None = None,
) -> Path:
    """Export a gate run's metrics as the next baseline snapshot."""
    baseline = GateBaseline(
        release=result.release,
        source=source,
        mlflow_run_id=mlflow_run_id,
        metrics=result.metrics,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(baseline.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def bootstrap_baseline(
    release_dir: Path = DEFAULT_RELEASE_DIR,
    path: Path = DEFAULT_BASELINE,
    *,
    source: str,
) -> GateBaseline:
    """Measure a release and write the first baseline snapshot."""
    try:
        release = load_release(release_dir)
    except BenchmarkError as exc:
        raise GateError(str(exc)) from exc
    metrics, _, _ = _measure(release, regression_drop=0)
    baseline = GateBaseline(
        release=release.manifest.benchmark, source=source, metrics=metrics
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(baseline.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return baseline


def append_summary(result: GateResult, path: Path) -> None:
    """Append the markdown verdict to a GitHub Actions step summary."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(render_markdown(result))


def run_gate(
    release_dir: Path = DEFAULT_RELEASE_DIR,
    *,
    thresholds_path: Path = DEFAULT_THRESHOLDS,
    baseline_path: Path = DEFAULT_BASELINE,
    replay_lock_path: Path = DEFAULT_REPLAY_LOCK,
    write_replay_lock_to: Path | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    step_summary: Path | None = None,
    regression_drop: int = 0,
    write_baseline_to: Path | None = None,
    baseline_source: str | None = None,
    tracking_uri: str | None = None,
    mlflow_run_id: str | None = None,
    track: bool = False,
    experiment: str = "cdi-gate",
    repo_root: Path | None = None,
) -> GateResult:
    """Run, write and log the gate; return its verdict.

    ``mlflow_run_id`` reads the baseline metrics from that run; otherwise the
    committed snapshot is used. ``track`` logs this result back to MLflow.
    ``repo_root`` pins the checkout the fingerprint is taken over; every path
    that verifies the replay uses it, so a bootstrap run from another directory
    cannot assert freshness against the wrong tree.
    """
    root = repo_root or DEFAULT_REPO_ROOT
    thresholds = load_thresholds(thresholds_path)
    tracking_uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI")
    if write_replay_lock_to is not None:
        logger.warning(
            "writing %s asserts the frozen predictions describe the current "
            "code; do it only after cutting a new benchmark release",
            write_replay_lock_to,
        )
    replay_lock = (
        write_replay_lock(release_dir, write_replay_lock_to, root=root)
        if write_replay_lock_to is not None
        else load_replay_lock(replay_lock_path)
    )
    if mlflow_run_id is not None:
        if not tracking_uri:
            raise GateError("--mlflow-run needs --tracking-uri or MLFLOW_TRACKING_URI")
        baseline = load_mlflow_baseline(tracking_uri=tracking_uri, run_id=mlflow_run_id)
    else:
        try:
            baseline = load_baseline(baseline_path)
        except GateError:
            if write_baseline_to is None:
                raise
            # Never seed a baseline from a stale replay.
            try:
                release = load_release(release_dir)
            except BenchmarkError as exc:
                raise GateError(str(exc)) from exc
            _verify_replay(replay_lock, release, root)
            baseline = bootstrap_baseline(
                release_dir,
                write_baseline_to,
                source=baseline_source or f"bootstrap of benchmark {release_dir.name}",
            )
            logger.info("wrote the first baseline snapshot to %s", write_baseline_to)
    result = measure_gate(
        release_dir,
        thresholds=thresholds,
        baseline=baseline,
        replay_lock=replay_lock,
        repo_root=root,
        regression_drop=regression_drop,
    )
    json_path, markdown_path = write_gate_report(result, out_dir)
    logger.info(
        "gate %s: schema %.2f%%, worst stratum %.2f%%, weighted miss %.2f%%",
        "PASS" if result.passed else "FAIL",
        result.metrics.schema_valid * 100,
        result.metrics.min_stratum_coverage * 100,
        result.metrics.harm_weighted_miss_degraded * 100,
    )
    for check in result.checks:
        logger.info(
            "  %-20s %8.2f%% vs %8.2f%% -> %s",
            check.name,
            check.value * 100,
            check.threshold * 100,
            "PASS" if check.passed else "FAIL",
        )
    logger.info("wrote %s and %s", json_path, markdown_path)
    if step_summary is not None:
        append_summary(result, step_summary)
        logger.info("appended the verdict to %s", step_summary)
    mlflow_id = None
    if track:
        if not tracking_uri:
            raise GateError("--track needs --tracking-uri or MLFLOW_TRACKING_URI")
        mlflow_id = log_gate_to_mlflow(
            result, tracking_uri=tracking_uri, experiment=experiment
        )
        logger.info("logged the gate to MLflow run %s", mlflow_id)
    if write_baseline_to is not None:
        write_baseline(
            result,
            write_baseline_to,
            source=baseline_source or f"benchmark {result.release} dev replay",
            mlflow_run_id=mlflow_id,
        )
        logger.info("wrote baseline snapshot to %s", write_baseline_to)
    return result


__all__ = [
    "DEFAULT_BASELINE",
    "DEFAULT_RELEASE_DIR",
    "DEFAULT_REPLAY_LOCK",
    "DEFAULT_REPO_ROOT",
    "DEFAULT_THRESHOLDS",
    "REPLAY_INPUTS",
    "GateBaseline",
    "GateCheck",
    "GateError",
    "GateMetrics",
    "GateResult",
    "GateThresholds",
    "MetricDelta",
    "ReplayLock",
    "bootstrap_baseline",
    "compute_replay_fingerprint",
    "load_baseline",
    "load_mlflow_baseline",
    "load_replay_lock",
    "load_thresholds",
    "log_gate_to_mlflow",
    "measure_gate",
    "render_markdown",
    "run_gate",
    "write_baseline",
    "write_gate_report",
    "write_replay_lock",
]
