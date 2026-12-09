"""Tests for the review-cost / critical-miss Pareto curve (F3-07).

The arithmetic is pure, so the cases are built from hand-written outcomes and
calibration samples. The two definitions that would silently drift are pinned
explicitly: a critical miss counts **stated** critical labels only, and a
reviewed wrong field is resolved. The figure is pinned as deterministic text.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from cdi.conformal.calibrated import CALIBRATED_SCORE_VERSION
from cdi.conformal.calibration import CalibrationSample, calibrate
from cdi.conformal.errors import ConformalError
from cdi.conformal.evaluation import FieldOutcome
from cdi.conformal.pareto import (
    DEFAULT_ALPHAS,
    DEFAULT_NON_CRITICAL_ALPHA,
    DEFAULT_TARGET,
    CurvePoint,
    ParetoReport,
    build_pareto,
    heuristic_curve,
    mark_frontier,
    measure_point,
    mondrian_curve,
    render_markdown,
    render_svg,
    threshold_grid,
    write_pareto_report,
)
from cdi.conformal.quality import QualityBucket
from cdi.conformal.scores import MondrianStratum
from cdi.eval.predictions import Variant
from cdi.eval.scoring import ExpectedField, FieldInstance
from cdi.eval.splits import SplitName
from cdi.extract import (
    CriticalityStratum,
    Presence,
    ResourceType,
)

HIGH_CRITICAL = MondrianStratum(QualityBucket.HIGH, CriticalityStratum.CRITICAL)
HIGH_NON = MondrianStratum(QualityBucket.HIGH, CriticalityStratum.NON_CRITICAL)
LOW_CRITICAL = MondrianStratum(QualityBucket.LOW, CriticalityStratum.CRITICAL)
LOW_NON = MondrianStratum(QualityBucket.LOW, CriticalityStratum.NON_CRITICAL)
ALL_STRATA = (HIGH_CRITICAL, HIGH_NON, LOW_CRITICAL, LOW_NON)


def _instance(index: int) -> FieldInstance:
    """Return one synthetic field instance."""
    return FieldInstance(ResourceType.PATIENT, "name", index)


def _label(index: int, presence: Presence = Presence.PRESENT) -> ExpectedField:
    """Return one label for the synthetic instance."""
    return ExpectedField(
        instance=_instance(index),
        presence=presence,
        value="Ana" if presence is Presence.PRESENT else None,
        expected_form="Ana" if presence is Presence.PRESENT else None,
    )


def _outcome(
    index: int,
    stratum: MondrianStratum,
    score: float,
    *,
    correct: bool,
    document_id: str = "doc-1",
) -> FieldOutcome:
    """Build one scored outcome."""
    return FieldOutcome(
        document_id=document_id,
        stratum=stratum,
        score=score,
        correct=correct,
        instance=_instance(index),
        variant="degraded",
    )


def _labels(*pairs: tuple[int, Presence]) -> dict[str, dict]:
    """Index labels by document, as the harness does."""
    return {
        "doc-1": {
            _instance(index): _label(index, presence) for index, presence in pairs
        }
    }


def _samples() -> dict[MondrianStratum, list[CalibrationSample]]:
    """Ten fields per stratum, the highest-scoring one wrong."""
    return {
        stratum: [
            CalibrationSample(score=index / 10, correct=index != 9)
            for index in range(10)
        ]
        for stratum in ALL_STRATA
    }


def _base_calibration(alpha: float = 0.1):
    """Fit the metadata-carrying base artifact the curve refits from."""
    return calibrate(
        _samples(),
        alpha=alpha,
        quality_threshold=0.5,
        calibration_split="calibration",
        calibration_run="synthetic-calibration",
        calibration_documents=10,
        quality_proxy="test-proxy",
        score_version="test-score",
    )


def _outcomes() -> list[FieldOutcome]:
    """Ten outcomes per stratum, the highest-scoring one wrong."""
    outcomes: list[FieldOutcome] = []
    for stratum in ALL_STRATA:
        for index in range(10):
            outcomes.append(
                _outcome(
                    index,
                    stratum,
                    index / 10,
                    correct=index != 9,
                )
            )
    return outcomes


def _point(parameter: float, review: float, miss: float) -> CurvePoint:
    """Build one curve point with counts consistent with its rates."""
    return CurvePoint(
        parameter=parameter,
        fields=100,
        reviewed_fields=round(review * 100),
        review_volume=review,
        critical_stated=100,
        critical_missed=round(miss * 100),
        critical_miss=miss,
    )


def test_measure_point_counts_stated_critical_misses_after_review() -> None:
    """An absent critical label is not a miss; a reviewed error is resolved."""
    outcomes = [
        _outcome(0, HIGH_CRITICAL, 0.1, correct=True),
        _outcome(1, HIGH_CRITICAL, 0.1, correct=False),
        _outcome(2, HIGH_CRITICAL, 0.5, correct=False),
        _outcome(3, HIGH_NON, 0.1, correct=False),
        _outcome(4, HIGH_CRITICAL, 0.1, correct=False),
    ]
    labels = _labels(
        (0, Presence.PRESENT),
        (1, Presence.PRESENT),
        (2, Presence.PRESENT),
        (3, Presence.PRESENT),
        (4, Presence.ABSENT),
    )

    point = measure_point(
        outcomes,
        labels,
        reviewed=lambda outcome: outcome.score > 0.2,
        parameter=0.2,
    )

    assert point.fields == 5
    assert point.reviewed_fields == 1
    assert point.review_volume == pytest.approx(0.2)
    assert point.critical_stated == 3
    assert point.critical_missed == 1
    assert point.critical_miss == pytest.approx(1 / 3)
    assert point.parameter == 0.2


def test_measure_point_with_no_review_keeps_every_wrong_critical_field() -> None:
    """At zero review the miss is the raw critical error rate."""
    outcomes = [
        _outcome(0, HIGH_CRITICAL, 0.1, correct=True),
        _outcome(1, HIGH_CRITICAL, 0.1, correct=False),
        _outcome(2, HIGH_NON, 0.1, correct=False),
    ]
    labels = _labels(
        (0, Presence.PRESENT),
        (1, Presence.PRESENT),
        (2, Presence.PRESENT),
    )

    point = measure_point(
        outcomes, labels, reviewed=lambda outcome: False, parameter=1.0
    )

    assert point.review_volume == 0.0
    assert point.critical_miss == 0.5
    assert point.critical_missed == 1
    assert point.critical_stated == 2


def test_threshold_grid_spans_the_review_everything_endpoint() -> None:
    """The grid starts below the score domain and ends at full acceptance."""
    grid = threshold_grid(0.01)

    assert grid[0] == -0.01
    assert grid[1] == 0.0
    assert grid[-1] == 1.0
    assert len(grid) == 102

    coarse = threshold_grid(0.3)
    assert coarse == (-0.3, 0.0, 0.3, 0.6, 0.9, 1.0)


@pytest.mark.parametrize("step", [0.0, -0.1, 1.1])
def test_threshold_grid_rejects_invalid_steps(step: float) -> None:
    """A grid outside (0, 1] would silently drop an endpoint."""
    with pytest.raises(ValueError):
        threshold_grid(step)


def test_mark_frontier_drops_points_that_cost_more_and_miss_more() -> None:
    """A point is dominated when another needs no more review and misses less."""
    points = [
        _point(0.0, 0.1, 0.3),
        _point(0.1, 0.2, 0.3),
        _point(0.2, 0.3, 0.1),
        _point(0.3, 0.4, 0.2),
        _point(0.4, 0.5, 0.05),
    ]

    marked = mark_frontier(points)

    assert [point.frontier for point in marked] == [
        True,
        False,
        True,
        False,
        True,
    ]


def test_heuristic_curve_finds_the_least_review_meeting_the_target() -> None:
    """The target point is the first one at or below the miss budget."""
    outcomes = [
        _outcome(0, HIGH_CRITICAL, 0.1, correct=True),
        _outcome(1, HIGH_CRITICAL, 0.9, correct=False),
        _outcome(2, HIGH_NON, 0.0, correct=True),
        _outcome(3, HIGH_NON, 0.0, correct=True),
    ]
    labels = _labels(
        (0, Presence.PRESENT),
        (1, Presence.PRESENT),
        (2, Presence.PRESENT),
        (3, Presence.PRESENT),
    )

    curve = heuristic_curve(outcomes, labels, step=0.5, target=0.3)

    first = curve.points[0]
    last = curve.points[-1]
    assert first.parameter == -0.5
    assert first.review_volume == 1.0
    assert first.critical_miss == 0.0
    assert last.parameter == 1.0
    assert last.review_volume == 0.0
    assert last.critical_miss == 0.5

    target = curve.at_target
    assert target is not None
    assert target.parameter == 0.5
    assert target.review_volume == 0.25
    assert target.critical_miss == 0.0


def test_mondrian_curve_refits_and_keeps_the_operating_point() -> None:
    """A tight alpha reviews everything; a loose one returns the raw miss."""
    outcomes = _outcomes()
    labels = _labels(*[(index, Presence.PRESENT) for index in range(10)])

    curve = mondrian_curve(
        outcomes,
        labels,
        _samples(),
        _base_calibration(),
        alphas=(0.0001, 0.1, 0.5),
        target=DEFAULT_TARGET,
        operating_alpha=0.1,
    )

    by_alpha = {point.parameter: point for point in curve.points}
    assert by_alpha[0.0001].review_volume == 1.0
    assert by_alpha[0.0001].critical_miss == 0.0
    assert by_alpha[0.5].review_volume == 0.0
    assert by_alpha[0.5].critical_miss == pytest.approx(0.1)
    assert by_alpha[0.1].review_volume == pytest.approx(0.1)
    assert by_alpha[0.1].critical_miss == 0.0
    assert curve.operating is not None
    assert curve.operating.parameter == 0.1


def test_operating_point_survives_a_deduplicated_alpha() -> None:
    """A named reference cannot vanish because its counts repeat the last one."""
    curve = mondrian_curve(
        _outcomes(),
        _labels(*[(index, Presence.PRESENT) for index in range(10)]),
        _samples(),
        _base_calibration(),
        alphas=(0.1, 0.125),
        operating_alpha=0.125,
    )

    assert curve.operating is not None
    assert curve.operating.parameter == 0.125
    assert all(point.parameter != 0.125 for point in curve.points)


def test_mondrian_curve_can_hold_the_non_critical_budget_fixed() -> None:
    """A tight critical alpha does not drag the non-critical strata with it."""
    outcomes = _outcomes()
    labels = _labels(*[(index, Presence.PRESENT) for index in range(10)])
    samples = _samples()
    base = _base_calibration()

    uniform = mondrian_curve(
        outcomes,
        labels,
        samples,
        base,
        alphas=(0.0001,),
        operating_alpha=0.1,
    )
    decoupled = mondrian_curve(
        outcomes,
        labels,
        samples,
        base,
        alphas=(0.0001,),
        operating_alpha=0.1,
        non_critical_alpha=0.5,
        policy="decoupled-calibrated-mondrian-crc",
        label="calibrated Mondrian CRC (decoupled)",
    )

    # At alpha 0.0001 neither critical stratum can certify a threshold, so all
    # 20 critical fields are reviewed. The looser non-critical budget accepts
    # all 20 of theirs, halving the workload of the uniform curve.
    assert uniform.points[0].review_volume == 1.0
    assert decoupled.points[0].review_volume == 0.5
    assert decoupled.points[0].critical_miss == 0.0
    assert decoupled.policy == "decoupled-calibrated-mondrian-crc"


def test_mondrian_curve_without_the_operating_alpha_reports_none() -> None:
    """A custom grid that omits alpha leaves the operating reading empty."""
    curve = mondrian_curve(
        _outcomes(),
        _labels(*[(index, Presence.PRESENT) for index in range(10)]),
        _samples(),
        _base_calibration(),
        alphas=(0.0001, 0.5),
        operating_alpha=0.1,
    )

    assert curve.operating is None


def test_build_pareto_refuses_to_calibrate_on_the_evaluated_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dev labels in the thresholds would invalidate the whole curve."""
    from types import SimpleNamespace

    from cdi.conformal import pareto as pareto_module

    ground_truth = SimpleNamespace(manifest=SimpleNamespace(split=SplitName.DEV))
    monkeypatch.setattr(
        pareto_module,
        "load_run",
        lambda *_args: (ground_truth, SimpleNamespace(), {}),
    )

    with pytest.raises(ConformalError):
        build_pareto(
            Path("dev"),
            Path("run-dev"),
            Path("dev"),
            Path("run-dev"),
        )


def test_build_pareto_reports_a_missing_variant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A clean-only run cannot answer a degraded-variant request."""
    from types import SimpleNamespace

    from cdi.conformal import pareto as pareto_module

    eval_gt = SimpleNamespace(
        manifest=SimpleNamespace(split=SplitName.DEV, document_count=1)
    )
    cal_gt = SimpleNamespace(
        manifest=SimpleNamespace(split=SplitName.CALIBRATION, document_count=1)
    )
    loads = iter(
        [
            (eval_gt, SimpleNamespace(run_id="dev-run"), {Variant.CLEAN: {}}),
            (cal_gt, SimpleNamespace(run_id="cal-run"), {Variant.CLEAN: {}}),
        ]
    )
    monkeypatch.setattr(pareto_module, "load_run", lambda *_args: next(loads))

    with pytest.raises(ConformalError, match="no 'degraded' predictions"):
        build_pareto(
            Path("dev"),
            Path("run-dev"),
            Path("calibration"),
            Path("run-calibration"),
            variant=Variant.DEGRADED,
        )


@pytest.mark.parametrize(
    ("target", "alphas"),
    [
        (1.5, DEFAULT_ALPHAS),
        (0.02, (0.0, 0.1)),
        (0.02, ()),
    ],
)
def test_build_pareto_rejects_invalid_sweep_parameters(
    target: float,
    alphas: tuple[float, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A target or grid outside its domain fails before loading a run."""
    from types import SimpleNamespace

    from cdi.conformal import pareto as pareto_module

    ground_truth = SimpleNamespace(manifest=SimpleNamespace(split=SplitName.DEV))
    monkeypatch.setattr(
        pareto_module,
        "load_run",
        lambda *_args: (ground_truth, SimpleNamespace(), {}),
    )

    with pytest.raises(ValueError):
        build_pareto(
            Path("dev"),
            Path("run-dev"),
            Path("calibration"),
            Path("run-calibration"),
            target=target,
            alphas=alphas,
        )


@pytest.mark.parametrize("non_critical_alpha", [0.0, 1.0, -0.1, 1.5])
def test_build_pareto_rejects_an_invalid_non_critical_alpha(
    non_critical_alpha: float,
) -> None:
    """A decoupled non-critical budget outside (0, 1) fails before loading."""
    with pytest.raises(ValueError, match="non-critical alpha"):
        build_pareto(
            Path("dev"),
            Path("run-dev"),
            Path("calibration"),
            Path("run-calibration"),
            non_critical_alpha=non_critical_alpha,
        )


def _report() -> ParetoReport:
    """Build a small report the figure renderer can draw."""
    outcomes = _outcomes()
    labels = _labels(*[(index, Presence.PRESENT) for index in range(10)])
    base = _base_calibration()
    return ParetoReport(
        split="dev",
        variant="degraded",
        documents=1,
        fields=len(outcomes),
        evaluation_run="synthetic-run",
        calibration_split="calibration",
        calibration_run="synthetic-calibration",
        calibration_fields=40,
        quality_threshold=base.quality_threshold,
        quality_proxy=base.quality_proxy,
        score_version=base.score_version,
        target_critical_miss=0.02,
        operating_alpha=0.1,
        non_critical_alpha=0.1,
        curves=(
            heuristic_curve(outcomes, labels, step=0.1, target=0.02),
            mondrian_curve(
                outcomes,
                labels,
                _samples(),
                base,
                alphas=DEFAULT_ALPHAS,
                target=0.02,
                operating_alpha=0.1,
            ),
            mondrian_curve(
                outcomes,
                labels,
                _samples(),
                base,
                alphas=DEFAULT_ALPHAS,
                target=0.02,
                operating_alpha=0.1,
                policy="calibrated-mondrian-crc",
                label="calibrated Mondrian CRC",
                score_version=CALIBRATED_SCORE_VERSION,
            ),
            mondrian_curve(
                outcomes,
                labels,
                _samples(),
                base,
                alphas=DEFAULT_ALPHAS,
                target=0.02,
                operating_alpha=0.1,
                non_critical_alpha=DEFAULT_NON_CRITICAL_ALPHA,
                policy="decoupled-calibrated-mondrian-crc",
                label="calibrated Mondrian CRC (decoupled)",
                score_version=CALIBRATED_SCORE_VERSION,
            ),
        ),
    )


def test_render_svg_is_deterministic_and_carries_the_reading() -> None:
    """The committed figure replays byte for byte and names both policies."""
    report = _report()

    first = render_svg(report)
    second = render_svg(report)

    assert first == second
    assert first.startswith("<svg")
    assert "Mondrian CRC" in first
    assert "calibrated Mondrian" in first
    assert "decoupled calibrated" in first
    assert "heuristic-v1" in first
    assert "#4a7c59" in first
    assert "#8a6d2f" in first
    assert "2% critical-miss target" in first
    assert "alpha 0.10" in first
    assert "NaN" not in first
    assert "None" not in first


def test_render_markdown_reports_every_curve_and_the_target() -> None:
    """The markdown keeps the full Mondrian grid and the selected heuristic."""
    report = _report()
    markdown = render_markdown(report)

    assert "## At the target" in markdown
    assert "## Mondrian CRC sweep" in markdown
    assert "## Calibrated Mondrian CRC sweep" in markdown
    assert "## Decoupled calibrated Mondrian CRC sweep" in markdown
    assert "## Heuristic-v1 threshold sweep (selected)" in markdown
    assert "Mondrian CRC" in markdown
    assert "calibrated Mondrian CRC" in markdown
    assert "out-of-fold" in markdown
    assert "alpha_non_critical" in markdown
    assert "| 0.1 |" in markdown
    assert "## Operating point (alpha 0.10)" in markdown
    assert "The calibrated Mondrian policy at alpha 0.10" in markdown


def test_mondrian_curve_policy_override_keeps_the_same_arithmetic() -> None:
    """The calibrated line reuses the refit without pretending to be heuristic."""
    outcomes = _outcomes()
    labels = _labels(*[(index, Presence.PRESENT) for index in range(10)])
    base = _base_calibration()

    curve = mondrian_curve(
        outcomes,
        labels,
        _samples(),
        base,
        alphas=(0.01, 0.1),
        operating_alpha=0.1,
        policy="calibrated-mondrian-crc",
        label="calibrated Mondrian CRC",
        score_version=CALIBRATED_SCORE_VERSION,
    )

    assert curve.policy == "calibrated-mondrian-crc"
    assert curve.label == "calibrated Mondrian CRC"
    assert curve.points[0].fields == len(outcomes)


def test_write_pareto_report_writes_stable_artifacts(tmp_path: Path) -> None:
    """The JSON, markdown and figure land with identical bytes on a rerun."""
    report = _report()
    out = tmp_path / "report"
    figure = tmp_path / "figures" / "pareto.svg"

    json_path, markdown_path, figure_path = write_pareto_report(
        report, out, figure=figure
    )

    assert json_path == out / "pareto.json"
    assert markdown_path == out / "pareto.md"
    assert figure_path == figure
    payload = json_path.read_text(encoding="utf-8")
    markdown = markdown_path.read_text(encoding="utf-8")
    svg = figure.read_text(encoding="utf-8")
    assert '"frontier": true' in payload
    assert '"non_critical_alpha": 0.1' in payload
    assert "Decoupled calibrated Mondrian CRC sweep" in markdown
    assert svg == render_svg(report)

    write_pareto_report(report, out, figure=figure)

    assert json_path.read_text(encoding="utf-8") == payload
    assert markdown_path.read_text(encoding="utf-8") == markdown
    assert figure.read_text(encoding="utf-8") == svg
