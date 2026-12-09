"""Tests for the three-policy score ablation (F3-08).

The arithmetic is pure: an escalated field is covered, an accepted wrong field
is not, and the four strata must sum to the pooled row. The report is pinned as
text so a docs table cannot drift from the model.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from cdi.conformal.ablation import (
    AblationReport,
    AblationRow,
    AblationStratumRow,
    build_ablation,
    render_markdown,
    summarize_outcomes,
)
from cdi.conformal.errors import ConformalError
from cdi.conformal.evaluation import FieldOutcome
from cdi.conformal.quality import QualityBucket
from cdi.conformal.scores import MondrianStratum
from cdi.eval.scoring import FieldInstance
from cdi.eval.splits import SplitName
from cdi.extract import CriticalityStratum, ResourceType

HIGH_CRITICAL = MondrianStratum(QualityBucket.HIGH, CriticalityStratum.CRITICAL)
HIGH_NON = MondrianStratum(QualityBucket.HIGH, CriticalityStratum.NON_CRITICAL)


def _outcome(
    stratum: MondrianStratum, *, correct: bool, document_id: str = "doc-1"
) -> FieldOutcome:
    """Return one hand-built outcome."""
    return FieldOutcome(
        document_id=document_id,
        stratum=stratum,
        score=0.1,
        correct=correct,
        instance=FieldInstance(ResourceType.CONDITION, "code", 0),
        variant="degraded",
    )


def _stratum(
    quality: str, criticality: str, *, fields: int, wrong: int, reviewed: int
) -> AblationStratumRow:
    """Return one stratum row with consistent counts."""
    accepted_errors = wrong - sum(1 for index in range(reviewed) if index < wrong)
    accepted_errors = max(0, accepted_errors)
    return AblationStratumRow(
        quality=quality,
        criticality=criticality,
        fields=fields,
        reviewed=reviewed,
        wrong=wrong,
        accepted_errors=accepted_errors,
        review_volume=reviewed / fields if fields else 0.0,
        coverage=1.0 - accepted_errors / fields if fields else 0.0,
    )


def _row(policy: str, label: str) -> AblationRow:
    """Return one policy row whose four strata sum to its totals."""
    strata = (
        _stratum("high", "critical", fields=10, wrong=1, reviewed=0),
        _stratum("high", "non_critical", fields=10, wrong=1, reviewed=0),
        _stratum("low", "critical", fields=10, wrong=3, reviewed=5),
        _stratum("low", "non_critical", fields=10, wrong=2, reviewed=2),
    )
    return AblationRow(
        policy=policy,
        label=label,
        parameter=0.1,
        fields=sum(row.fields for row in strata),
        reviewed_fields=sum(row.reviewed for row in strata),
        accepted_errors=sum(row.accepted_errors for row in strata),
        review_volume=0.175,
        coverage=0.975,
        strata=strata,
    )


def _report() -> AblationReport:
    """Return a three-row report for rendering and validation tests."""
    return AblationReport(
        split="dev",
        variants=("clean", "degraded"),
        documents=10,
        fields=40,
        evaluation_run="run-dev",
        calibration_split="calibration",
        calibration_run="run-calibration",
        quality_threshold=0.84,
        alpha=0.1,
        target_critical_miss=0.02,
        rows=(
            _row("heuristic-v1-mondrian", "heuristic-v1 + Mondrian CRC"),
            _row("calibrated-global", "calibrated score + one global threshold"),
            _row("calibrated-mondrian", "calibrated score + Mondrian CRC"),
        ),
    )


def test_review_resolves_wrong_fields_and_coverage_uses_all_fields() -> None:
    """An escalated wrong field is covered; an accepted wrong field is not."""
    outcomes = [
        _outcome(HIGH_CRITICAL, correct=True),
        _outcome(HIGH_CRITICAL, correct=False),
        _outcome(HIGH_NON, correct=False),
        _outcome(HIGH_NON, correct=True),
    ]

    counts = summarize_outcomes(
        outcomes,
        lambda outcome: outcome.stratum is HIGH_NON,
    )

    assert counts.fields == 4
    assert counts.reviewed == 2
    assert counts.wrong == 2
    assert counts.accepted_errors == 1
    assert counts.coverage == 0.75
    assert counts.review_volume == 0.5


def test_the_four_strata_must_sum_to_the_pooled_row() -> None:
    """A pooled rate that disagrees with its strata is a report bug."""
    row = _row("heuristic-v1-mondrian", "heuristic-v1 + Mondrian CRC")
    with pytest.raises(ValueError, match="sum to the pooled"):
        AblationRow(
            policy=row.policy,
            label=row.label,
            parameter=row.parameter,
            fields=row.fields + 1,
            reviewed_fields=row.reviewed_fields,
            accepted_errors=row.accepted_errors,
            review_volume=row.review_volume,
            coverage=row.coverage,
            strata=row.strata,
        )


def test_markdown_names_all_three_policies_and_the_oracle() -> None:
    """The table exposes the score effect and the label-aware reference."""
    markdown = render_markdown(_report())

    assert "heuristic-v1 + Mondrian CRC" in markdown
    assert "calibrated score + one global threshold" in markdown
    assert "calibrated score + Mondrian CRC" in markdown
    assert "oracle floor" in markdown
    assert "20.0 %" in markdown
    assert markdown.count("\n|") >= 4


def test_build_ablation_refuses_to_calibrate_on_the_evaluated_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dev labels in the score or the thresholds would invalidate the ablation."""
    from cdi.conformal import ablation as ablation_module

    ground_truth = SimpleNamespace(manifest=SimpleNamespace(split=SplitName.DEV))
    monkeypatch.setattr(
        ablation_module,
        "load_run",
        lambda *_args: (ground_truth, SimpleNamespace(), {}),
    )

    with pytest.raises(ConformalError):
        build_ablation(
            Path("dev"),
            Path("run-dev"),
            Path("dev"),
            Path("run-dev"),
        )
