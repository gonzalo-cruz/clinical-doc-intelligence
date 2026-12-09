"""Tests for the online ACI loop fed by review labels (F3-05).

The arithmetic is pure, so the cases are synthetic streams. Three behaviours
matter: the update tightens on a loss above target and loosens below it, the
loop only moves when an audit actually labels an auto-accepted field, and the
long-run coverage recovers after a shift without the controller seeing the
labels it was not shown. The stored-report test pins the JSON and markdown
surface.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from cdi.conformal.aci import (
    DEFAULT_AUDIT_RATE,
    DEFAULT_GAMMA,
    DEFAULT_WINDOW_DOCUMENTS,
    MAX_ALPHA,
    MIN_ALPHA,
    ACIReport,
    StreamDocument,
    StreamField,
    aci_update,
    render_markdown,
    run_aci,
    thresholds_for,
    write_aci_report,
)
from cdi.conformal.calibration import CalibrationSample
from cdi.conformal.quality import QualityBucket
from cdi.conformal.scores import MondrianStratum
from cdi.extract import CriticalityStratum

ALL_STRATA = tuple(
    MondrianStratum(quality=quality, criticality=criticality)
    for quality in QualityBucket
    for criticality in CriticalityStratum
)


def _samples(
    *,
    wrong_from: int = 85,
    fields: int = 100,
) -> dict[MondrianStratum, list[CalibrationSample]]:
    """One hundred scores per stratum, wrong from ``wrong_from`` upward."""
    return {
        stratum: [
            CalibrationSample(score=index / fields, correct=index < wrong_from)
            for index in range(fields)
        ]
        for stratum in ALL_STRATA
    }


def _documents(
    *,
    score: float,
    correct: bool,
    count: int = 200,
    fields: int = 10,
) -> list[StreamDocument]:
    """A stream of identical notes with four-stratum fields."""
    return [
        StreamDocument(
            document_id=f"doc-{index:03d}",
            fields=tuple(
                StreamField(
                    stratum=ALL_STRATA[offset % len(ALL_STRATA)],
                    score=score,
                    correct=correct,
                )
                for offset in range(fields)
            ),
        )
        for index in range(count)
    ]


def _mixed_documents(count: int = 200) -> list[StreamDocument]:
    """A stream that follows the calibration distribution."""
    return [
        StreamDocument(
            document_id=f"doc-{index:03d}",
            fields=tuple(
                StreamField(
                    stratum=ALL_STRATA[offset % len(ALL_STRATA)],
                    score=((index * 10 + offset) % 100) / 100,
                    correct=(index * 10 + offset) % 100 < 85,
                )
                for offset in range(10)
            ),
        )
        for index in range(count)
    ]


def test_aci_update_tightens_above_target_and_loosens_below_it() -> None:
    """High loss lowers alpha; low loss spends the budget."""
    tight = aci_update(0.10, 0.30, target_alpha=0.10, gamma=0.02)
    loose = aci_update(0.10, 0.00, target_alpha=0.10, gamma=0.02)
    assert tight == pytest.approx(0.096)
    assert loose == pytest.approx(0.102)


def test_aci_update_clips_to_the_budget_domain() -> None:
    """The next budget never reaches zero or one."""
    assert aci_update(0.01, 1.0, target_alpha=0.1, gamma=0.5) == MIN_ALPHA
    assert aci_update(0.99, 0.0, target_alpha=0.1, gamma=0.1) == MAX_ALPHA


@pytest.mark.parametrize(
    ("alpha", "loss", "target", "gamma"),
    [
        (0.0, 0.1, 0.1, 0.02),
        (0.1, -0.1, 0.1, 0.02),
        (0.1, 1.1, 0.1, 0.02),
        (0.1, 0.1, 0.0, 0.02),
        (0.1, 0.1, 0.1, 0.0),
    ],
)
def test_aci_update_rejects_out_of_domain_inputs(
    alpha: float,
    loss: float,
    target: float,
    gamma: float,
) -> None:
    """A rate outside its domain is an error, not a silent clip."""
    with pytest.raises(ValueError):
        aci_update(alpha, loss, target_alpha=target, gamma=gamma)


def test_aci_update_rejects_clip_bounds_outside_the_budget_domain() -> None:
    """A clip at zero or one has no certified threshold on either side."""
    with pytest.raises(ValueError):
        aci_update(0.1, 0.0, target_alpha=0.1, gamma=0.02, min_alpha=0.0)
    with pytest.raises(ValueError):
        aci_update(0.1, 0.0, target_alpha=0.1, gamma=0.02, max_alpha=1.0)


def test_thresholds_tighten_as_the_budget_falls() -> None:
    """A smaller alpha can only accept fewer calibration fields."""
    samples = _samples()
    loose = thresholds_for(samples, alpha=0.10)
    tight = thresholds_for(samples, alpha=0.02)
    for stratum in ALL_STRATA:
        assert tight[stratum] is None or tight[stratum] <= loose[stratum]


def test_a_missing_stratum_escalates_every_field_and_is_covered() -> None:
    """An uncalibrated stratum cannot accept anything; review covers it."""
    samples = {
        stratum: [
            CalibrationSample(score=index / 10, correct=True) for index in range(3)
        ]
        for stratum in ALL_STRATA
    }
    report = run_aci(
        _documents(score=0.0, correct=False),
        samples,
        audit_rate=1.0,
        window_documents=20,
    )
    assert report.cumulative_coverage == 1.0
    assert all(row.accepted == 0 for row in report.strata)
    assert all(row.escalated == row.fields for row in report.strata)
    assert all(step.observed_loss is None for step in report.steps)
    assert report.final_alpha == 0.1


def test_a_blind_loop_never_moves_alpha() -> None:
    """Without an audit the accepted errors are unobservable and alpha holds."""
    report = run_aci(
        _documents(score=0.80, correct=False),
        _samples(),
        alpha=0.1,
        audit_rate=0.0,
        window_documents=20,
    )
    assert all(step.observed_loss is None for step in report.steps)
    assert all(step.alpha_after == step.alpha_before for step in report.steps)
    assert report.final_alpha == 0.1
    # The blind policy accepts the wrong fields and never notices.
    assert report.cumulative_coverage == 0.0
    assert report.meets_target is False


def test_long_run_coverage_recovers_after_a_shift() -> None:
    """A stream above the target loss tightens until the tail holds."""
    report = run_aci(
        _documents(score=0.80, correct=False),
        _samples(),
        alpha=0.1,
        gamma=0.02,
        audit_rate=1.0,
        window_documents=20,
        epochs=5,
    )
    assert report.final_alpha < 0.1
    # The early windows pay the adaptation cost; the post-warm-up tail holds.
    assert report.cumulative_coverage < report.target_coverage
    assert report.long_run_coverage >= report.target_coverage
    assert report.minimum_window_coverage >= report.target_coverage
    assert report.meets_target is True


def test_a_stable_stream_holds_the_target_without_drift() -> None:
    """A stream that matches calibration keeps the long-run window on target."""
    report = run_aci(
        _mixed_documents(),
        _samples(),
        alpha=0.1,
        audit_rate=1.0,
        window_documents=20,
    )
    assert report.long_run_coverage >= report.target_coverage
    assert report.minimum_window_coverage >= report.target_coverage
    assert report.meets_target is True
    assert abs(report.final_alpha - 0.1) < 0.05


def test_replay_is_deterministic() -> None:
    """The same seed replays the same trace byte for byte."""
    kwargs = {
        "alpha": 0.1,
        "audit_rate": 0.2,
        "window_documents": 10,
        "epochs": 2,
        "seed": 7,
    }
    first = run_aci(_mixed_documents(40), _samples(), **kwargs)
    second = run_aci(_mixed_documents(40), _samples(), **kwargs)
    assert first.model_dump(mode="json") == second.model_dump(mode="json")


def test_epochs_replay_the_stream_and_count_every_field() -> None:
    """One epoch scores each document once; more epochs multiply the fields."""
    once = run_aci(_mixed_documents(40), _samples(), window_documents=10)
    twice = run_aci(_mixed_documents(40), _samples(), window_documents=10, epochs=2)
    assert twice.documents == once.documents == 40
    assert twice.fields == 2 * once.fields


def test_an_empty_stream_has_no_coverage_verdict() -> None:
    """Nothing scored is ``None``, never 0 % or a crash."""
    report = run_aci([], _samples())
    assert report.fields == 0
    assert report.steps == ()
    assert report.cumulative_coverage is None
    assert report.long_run_coverage is None
    assert report.meets_target is None
    assert all(row.fields == 0 for row in report.strata)


def test_a_score_outside_the_unit_interval_is_rejected() -> None:
    """A malformed stream cannot silently enter a coverage count."""
    documents = _documents(score=1.5, correct=True, count=1)
    with pytest.raises(ValueError, match="outside"):
        run_aci(documents, _samples())


def _report() -> ACIReport:
    """A small report used by the rendering and persistence tests."""
    return run_aci(
        _mixed_documents(40),
        _samples(),
        alpha=0.1,
        gamma=0.02,
        audit_rate=DEFAULT_AUDIT_RATE,
        window_documents=10,
        epochs=2,
        seed=11,
        variant="both",
        calibration_split="calibration",
        calibration_run="cal-run",
        evaluation_split="dev",
        evaluation_run="eval-run",
        quality_threshold=0.5,
        quality_proxy="test-proxy",
        score_version="test-score",
    )


def test_write_report_persists_stable_json_and_markdown(tmp_path: Path) -> None:
    """The artifact is one JSON and one markdown file, neither timestamped."""
    report = _report()
    json_path, markdown_path = write_aci_report(report, tmp_path)
    assert json_path == tmp_path / "aci.json"
    assert markdown_path == tmp_path / "aci.md"

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["target_coverage"] == pytest.approx(0.9)
    assert payload["variant"] == "both"
    assert payload["evaluation_run"] == "eval-run"
    assert len(payload["strata"]) == 4
    assert len(payload["steps"]) == len(report.steps)
    assert payload["meets_target"] == report.meets_target

    text = markdown_path.read_text(encoding="utf-8")
    assert text.startswith("# Adaptive conformal inference from review labels")
    assert "## Long-run coverage" in text
    assert "| high/critical |" in text
    assert "The reviewer is simulated as perfect" in text
    assert text == render_markdown(report)


def test_report_carries_the_four_strata_once() -> None:
    """The report is a Mondrian artifact, not a partial readout."""
    report = _report()
    labels = [row.label for row in report.strata]
    assert len(labels) == len(set(labels)) == 4
    assert math.isclose(report.target_coverage, 1.0 - report.target_alpha)


def test_cli_parser_defaults_match_the_contract() -> None:
    """The ACI command defaults to the documented loop parameters."""
    from cdi.eval.cli import build_parser

    args = build_parser().parse_args(
        [
            "aci",
            "--predictions",
            "data/runs/llm-dev-deepseek-flash-v1-replay",
            "--calibration-predictions",
            "data/runs/llm-calibration-deepseek-flash-v1",
        ]
    )
    assert args.variant == "degraded"
    assert args.alpha == 0.1
    assert args.gamma == DEFAULT_GAMMA
    assert args.audit_rate == DEFAULT_AUDIT_RATE
    assert args.window == DEFAULT_WINDOW_DOCUMENTS
    assert args.epochs == 1
    assert args.seed == 20260101
    assert str(args.split_dir) == "data/splits/dev"
