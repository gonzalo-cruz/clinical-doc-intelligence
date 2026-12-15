"""Tests for the V2-10 head-to-head report helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cdi.conformal.quality import QualityBucket
from cdi.conformal.scores import MondrianStratum
from cdi.eval.cli import build_parser
from cdi.eval.head_to_head import (
    DEFAULT_RESAMPLES,
    MentionScoreRow,
    _paired_auc_brier,
    _v1_benchmark_rows,
    summarize_run_cost,
)
from cdi.extract import CriticalityStratum


def _row(
    document_id: str,
    *,
    score: float,
    correct: bool,
) -> MentionScoreRow:
    """Build one scored mention on the critical Mondrian stratum."""
    return MentionScoreRow(
        document_id=document_id,
        mention_id=f"{document_id}:0",
        stratum=MondrianStratum(
            quality=QualityBucket.HIGH,
            criticality=CriticalityStratum.CRITICAL,
        ),
        score=score,
        correct_exact=correct,
        correct_ancestor=correct,
        correct_block3=correct,
    )


def test_paired_auc_brier_reports_a_positive_auc_delta() -> None:
    """A better-ranking V2 score has a positive paired AUC delta."""
    baseline = [
        _row("d1", score=0.1, correct=False),
        _row("d2", score=0.2, correct=False),
        _row("d3", score=0.8, correct=True),
        _row("d4", score=0.9, correct=True),
    ]
    v2 = [
        _row("d1", score=0.9, correct=False),
        _row("d2", score=0.8, correct=False),
        _row("d3", score=0.2, correct=True),
        _row("d4", score=0.1, correct=True),
    ]
    result = _paired_auc_brier(
        baseline,
        v2,
        mode="exact",
        metric="auc",
        resamples=200,
        seed=20260101,
        confidence=0.95,
    )
    assert result.metric == "auc_exact"
    assert result.direction == "higher_is_better"
    assert result.delta > 0.0
    assert result.ci_low <= result.delta <= result.ci_high


def test_v1_benchmark_rows_reads_b3_and_falls_back_to_b2_macro(
    tmp_path: Path,
) -> None:
    """B3 has no macro F1 of its own, so the B2 extraction value is reused."""
    payload = {
        "documents": 400,
        "rows": [
            {
                "name": "B2",
                "variants": {
                    "clean": {"macro_f1": {"estimate": 0.99}},
                    "degraded": {"macro_f1": {"estimate": 0.80}},
                },
            },
            {
                "name": "B3",
                "missing": {"clean": 0, "degraded": 43},
                "variants": {
                    "clean": {
                        "coverage": {"estimate": 0.998},
                        "critical_miss": {"estimate": 0.0},
                        "macro_f1": None,
                        "review_volume": {"estimate": 0.016},
                    },
                    "degraded": {
                        "coverage": {"estimate": 0.881},
                        "critical_miss": {"estimate": 0.16},
                        "macro_f1": None,
                        "review_volume": {"estimate": 0.336},
                    },
                },
            },
        ],
    }
    path = tmp_path / "head-to-head-table.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    rows = _v1_benchmark_rows(path)
    clean = next(row for row in rows if row.variant == "clean")
    degraded = next(row for row in rows if row.variant == "degraded")
    assert clean.macro_f1 == pytest.approx(0.99)
    assert degraded.macro_f1 == pytest.approx(0.80)
    assert degraded.documents == 357
    assert degraded.critical_miss == pytest.approx(0.16)


def test_cache_only_run_reports_zero_cost(tmp_path: Path) -> None:
    """A fully replayed run records EUR 0.0000 instead of an unknown cost."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "costs.json").write_text(
        json.dumps(
            {
                "calls": [
                    {"cache_hit": True, "milliseconds": 0.0},
                    {"cache_hit": True, "milliseconds": 0.0},
                ],
                "totals": {
                    "calls": 2,
                    "live_calls": 0,
                    "cache_hit_calls": 2,
                    "cost_eur": None,
                },
            }
        ),
        encoding="utf-8",
    )
    summary = summarize_run_cost(run_dir, run_id="replay", documents=2)
    assert summary.cost_eur == 0.0
    assert summary.cost_eur_per_document == 0.0
    assert summary.mean_call_ms == 0.0


def test_cli_exposes_head_to_head_with_replay_defaults() -> None:
    """The head-to-head subcommand parses with the documented defaults."""
    args = build_parser().parse_args(["head-to-head", "--replay-only"])
    assert args.command == "head-to-head"
    assert args.replay_only is True
    assert args.resamples == DEFAULT_RESAMPLES
    assert args.split == "dev"


def test_paired_auc_brier_preserves_model_label() -> None:
    """Optional model label is stored on BootstrapComparison for markdown tables."""
    baseline = [
        _row("d1", score=0.2, correct=False),
        _row("d2", score=0.8, correct=True),
    ]
    v2 = [
        _row("d1", score=0.8, correct=False),
        _row("d2", score=0.2, correct=True),
    ]
    result = _paired_auc_brier(
        baseline,
        v2,
        mode="exact",
        metric="auc",
        resamples=100,
        seed=20260101,
        confidence=0.95,
        label="V2-04 recalibrated",
    )
    assert result.label == "V2-04 recalibrated"
