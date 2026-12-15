"""V2 vs V1 head-to-head benchmark on synthetic and real Spanish documents.

The comparison keeps the document population fixed and resamples documents,
never mentions, so the paired bootstrap interval respects within-document
correlation. V1 numbers are reproduced from the frozen FR-14 run
(``codiesp-dev-deepseek-flash-v1-replay``); V2 numbers come from the V2-02
partial-grounding extraction, the V2-01 hybrid/crosswalk/LLM reranker and the
V2-03/V2-04 domain-agnostic coder scorer calibrated on disjoint CodiEsp train
notes.

The module is deliberately I/O-heavy but provider-free when ``replay_only`` is
set: every artifact it reads is either committed or a replay-cache output, and
the generated report carries the exact paths, row counts and CIs that produced
each number.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any, Final

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from cdi.code.crosswalk import Crosswalk
from cdi.code.dense import DenseIndex
from cdi.code.hybrid import HybridIndex
from cdi.code.rerank import CodeReranker
from cdi.code.retrieval import CodeIndex
from cdi.conformal.aci import (
    ACIReport,
    StreamDocument,
    StreamField,
    run_aci,
)
from cdi.conformal.calibrated import (
    CALIBRATED_SCORE_VERSION,
    CalibratedScore,
    ScoreRow,
    _auc,
    _brier,
    fit_calibrated_from_run,
)
from cdi.conformal.calibrated import (
    observable_features as calibrated_observable_features,
)
from cdi.conformal.calibration import (
    CalibrationSample,
    MondrianCalibration,
    calibrate,
)
from cdi.conformal.coder import (
    CoderScoreRow,
    coder_features,
)
from cdi.conformal.evaluation import DEFAULT_ALPHA, ScoredField
from cdi.conformal.fit import calibration_and_samples, load_run
from cdi.conformal.quality import (
    quality_bucket,
    quality_signals,
)
from cdi.conformal.scores import MondrianStratum, nonconformity_score
from cdi.eval.coder_scorer import (
    DEFAULT_POOL_SIZE,
    collect_synthetic_rows,
    mention_signals,
)
from cdi.eval.codiesp import CodiEspCase, CodiEspCorpus
from cdi.eval.codiesp_extract import load_diagnosis_run
from cdi.eval.codiesp_llm import (
    CodedMention,
    CodingBenchmarkResult,
    evaluate_codiesp_end_to_end_coding,
)
from cdi.eval.codiesp_llm_rerank import RERANK_FILE, LLMRerankArtifact
from cdi.eval.codiesp_recalibration import (
    DEFAULT_TRAIN_NOTES,
    DEFAULT_TRAIN_SEED,
    CodiEspCoverageSummary,
    CodiEspParetoCurve,
    ScorerMetrics,
    StratifiedCoderRow,
    TrainSelection,
    _metric_summary,
    build_codiesp_pareto,
    coverage_summary,
    fit_recalibrated_coder,
    samples_from_scored_rows,
    select_train_cases,
)
from cdi.eval.hybrid_coding import (
    CrosswalkRecovery,
    _bootstrap_indices,
    _document_rows,
    _paired_row,
    crosswalk_recovery,
)
from cdi.eval.predictions import Variant
from cdi.eval.scoring import FieldInstance
from cdi.extract import (
    CriticalityStratum,
    DocumentExtraction,
    Language,
    ResourceType,
)
from cdi.ingest import GroundTruthDocument
from cdi.render import RenderStyle, render_document

logger = logging.getLogger("cdi.eval.head_to_head")

JSON_REPORT: Final = "head-to-head.json"
MARKDOWN_REPORT: Final = "head-to-head.md"
DEFAULT_RESAMPLES: Final = 2000
DEFAULT_SEED: Final = 20260101
DEFAULT_CONFIDENCE: Final = 0.95
DEFAULT_TARGET_CRITICAL_MISS: Final = 0.02
DEFAULT_REVIEWER_ERROR_RATES: Final = (0.0, 0.02, 0.05)

DEFAULT_V1_RUN: Final = Path("data/runs/codiesp-dev-deepseek-flash-v1-replay")
DEFAULT_V1_COST_RUN: Final = Path("data/runs/codiesp-dev-deepseek-flash-v1")
DEFAULT_V2_RUN: Final = Path("data/runs/codiesp-dev-deepseek-flash-v2")
DEFAULT_V2_RERANK_RUN: Final = Path("data/runs/codiesp-rerank-dev-deepseek-flash-v2")
DEFAULT_TRAIN_RUN: Final = Path("data/runs/codiesp-train150-deepseek-flash-v2")
DEFAULT_TRAIN_RERANK_RUN: Final = Path(
    "data/runs/codiesp-rerank-train150-deepseek-flash-v2"
)
DEFAULT_SYNTHETIC_SPLIT: Final = Path("data/splits/dev")
DEFAULT_SYNTHETIC_PROSE_SPLIT: Final = Path("data/splits/dev-prose")
DEFAULT_SYNTHETIC_V1_RUN: Final = Path("data/runs/llm-dev-deepseek-flash-v1-replay")
DEFAULT_SYNTHETIC_V1_COST_RUN: Final = Path("data/runs/llm-dev-deepseek-flash-v1")
DEFAULT_SYNTHETIC_V1_BENCHMARK: Final = Path("evals/benchmark/v1.0/table.json")


class HeadToHeadError(RuntimeError):
    """The benchmark cannot be assembled from the supplied artifacts."""


class BootstrapComparison(BaseModel):
    """One paired document-bootstrap comparison of two rates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: str = Field(min_length=1)
    label: str = ""
    direction: str = Field(pattern=r"^(higher|lower)_is_better$")
    baseline: float
    v2: float
    delta: float
    ci_low: float
    ci_high: float
    p_delta_le_zero: float = Field(ge=0.0, le=1.0)
    resamples: int = Field(ge=1)
    confidence: float = Field(gt=0.0, lt=1.0)
    seed: int


class CodingComparisonRow(BaseModel):
    """Document-level coding comparison against the FR-14 V1 baseline."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gold_scope: str
    match_mode: str
    baseline_micro_f1: float = Field(ge=0.0, le=1.0)
    v2_micro_f1: float = Field(ge=0.0, le=1.0)
    delta_micro_f1: float
    delta_micro_f1_ci_low: float
    delta_micro_f1_ci_high: float
    baseline_macro_f1: float = Field(ge=0.0, le=1.0)
    v2_macro_f1: float = Field(ge=0.0, le=1.0)
    delta_macro_f1: float
    delta_macro_f1_ci_low: float
    delta_macro_f1_ci_high: float
    p_delta_le_zero: float = Field(ge=0.0, le=1.0)


class CodingSection(BaseModel):
    """V1 and V2 end-to-end coding readout on the same CodiEsp documents."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    v1_run_id: str
    v2_run_id: str
    v1_documents: int = Field(ge=0)
    v2_documents: int = Field(ge=0)
    v1_present_mentions: int = Field(ge=0)
    v2_present_mentions: int = Field(ge=0)
    v1_mention_top1: float = Field(ge=0.0, le=1.0)
    v2_mention_top1: float = Field(ge=0.0, le=1.0)
    v1_result: CodingBenchmarkResult
    v2_result: CodingBenchmarkResult
    rows: tuple[CodingComparisonRow, ...]
    llm_rerank_run_id: str


class RunCostSummary(BaseModel):
    """Cost and latency of one extraction or rerank run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    source: str = Field(min_length=1)
    model: str | None = None
    documents: int = Field(ge=0)
    calls: int = Field(ge=0)
    live_calls: int = Field(ge=0)
    cache_hit_calls: int = Field(ge=0)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cost_eur: float | None = None
    mean_call_ms: float | None = None
    p50_call_ms: float | None = None
    p95_call_ms: float | None = None
    cost_eur_per_document: float | None = None
    calls_per_document: float | None = None
    latency_ms_per_document: float | None = None


class CostSection(BaseModel):
    """V1 and V2 extraction + rerank cost/latency."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    v1_extraction: RunCostSummary
    v1_rerank: RunCostSummary | None = None
    v2_extraction: RunCostSummary
    v2_rerank: RunCostSummary | None = None


class ScorerComparison(BaseModel):
    """V1 collapse vs V2 zero-shot and CodiEsp-train recalibrated scorers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    v1_name: str
    v2_zero_shot_name: str
    v2_recalibrated_name: str
    v1: ScorerMetrics
    v2_zero_shot: ScorerMetrics
    v2_recalibrated: ScorerMetrics
    v2_train_oof: ScorerMetrics
    v2_coded_mentions: int = Field(default=0, ge=0)
    v2_abstained_mentions: int = Field(default=0, ge=0)
    v2_zero_shot_coded_only: ScorerMetrics | None = None
    v2_recalibrated_coded_only: ScorerMetrics | None = None
    comparisons: tuple[BootstrapComparison, ...]


class CoveragePoint(BaseModel):
    """One policy operating point on CodiEsp dev."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    policy: str
    alpha: float | None = None
    reviewer_error_rate: float = Field(default=0.0, ge=0.0, lt=1.0)
    fields: int = Field(ge=0)
    review_volume: float = Field(ge=0.0, le=1.0)
    accepted_errors: int = Field(ge=0)
    critical_miss: float = Field(ge=0.0, le=1.0)
    coverage: float = Field(ge=0.0, le=1.0)
    threshold_source: str


class CoverageSection(BaseModel):
    """V1 static/fail-safe vs V2 selective automation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    v1_static: CoveragePoint
    v1_fail_safe: CoveragePoint
    v2_alpha_0_10: CoveragePoint
    v2_at_target: CoveragePoint
    v2_coded_only_deployed_alpha_0_10: CoveragePoint | None = None
    v2_coded_only_alpha_0_10: CoveragePoint | None = None
    v2_coded_only_at_target: CoveragePoint | None = None
    v2_reviewer_error_sensitivity: tuple[CoveragePoint, ...] = ()
    v2_coverage: CodiEspCoverageSummary
    v2_pareto: CodiEspParetoCurve
    v2_pareto_sensitivity: tuple[CodiEspParetoCurve, ...] = ()


class ACIStratumSummary(BaseModel):
    """Long-run ACI reading for one Mondrian stratum."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    fields: int = Field(ge=0)
    review_volume: float | None = Field(default=None, ge=0.0, le=1.0)
    coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    final_alpha: float | None = None
    meets_target: bool | None = None


class ACIRowSummary(BaseModel):
    """One ACI replay configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    correctness_mode: str
    epochs: int = Field(ge=1)
    final_alpha: float
    cumulative_coverage: float | None = None
    long_run_coverage: float | None = None
    minimum_window_coverage: float | None = None
    review_volume: float | None = Field(default=None, ge=0.0, le=1.0)
    meets_target: bool | None = None
    strata: tuple[ACIStratumSummary, ...] = ()


class ACISection(BaseModel):
    """V1 single-budget ACI vs V2 per-stratum ACI."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    v1: tuple[ACIRowSummary, ...]
    v2: tuple[ACIRowSummary, ...]
    v1_report: tuple[ACIReport, ...] = ()
    v2_report: tuple[ACIReport, ...] = ()


class CodiEspSection(BaseModel):
    """All CodiEsp dev comparisons."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    split: str
    documents: int = Field(ge=0)
    corpus_digest: str
    coding: CodingSection
    scorer: ScorerComparison
    coverage: CoverageSection
    aci: ACISection
    cost: CostSection
    crosswalk_recovery: CrosswalkRecovery
    train_selection: TrainSelection


class SyntheticVariantRow(BaseModel):
    """One synthetic document variant, V1 or V2."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str
    variant: str
    documents: int = Field(ge=0)
    fields: int = Field(ge=0)
    macro_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    micro_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    critical_miss: float | None = Field(default=None, ge=0.0, le=1.0)
    review_volume: float | None = Field(default=None, ge=0.0, le=1.0)
    coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    strata: tuple[ACIStratumSummary, ...] = ()


class SyntheticSection(BaseModel):
    """Synthetic dev V1 template vs V2 template/prose."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    split: str
    prose_split: str | None = None
    prose_style: str = "prose"
    v1: tuple[SyntheticVariantRow, ...]
    v2: tuple[SyntheticVariantRow, ...]
    cost: tuple[RunCostSummary, ...]


class HeadToHeadReport(BaseModel):
    """The complete V2-10 report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = "V2-10"
    created: str
    resamples: int = Field(ge=1)
    seed: int
    confidence: float = Field(gt=0.0, lt=1.0)
    target_critical_miss: float = Field(ge=0.0, le=1.0)
    codiesp: CodiEspSection
    synthetic: SyntheticSection


@dataclass(frozen=True, slots=True)
class MentionScoreRow:
    """One coded mention with its scalar score and per-mode correctness."""

    document_id: str
    mention_id: str
    stratum: MondrianStratum
    score: float
    correct_exact: bool
    correct_ancestor: bool
    correct_block3: bool

    def correct(self, mode: str) -> bool:
        """Return correctness for one document-level match mode."""
        if mode == "hierarchy_ancestor":
            return self.correct_ancestor
        if mode == "hierarchy_block3":
            return self.correct_block3
        return self.correct_exact


def _safe_ratio(numerator: float, denominator: float) -> float:
    """Return the ratio, or 0 when the denominator is empty."""
    return numerator / denominator if denominator else 0.0


def _percentile(values: Sequence[float], q: float) -> float | None:
    """Return a linearly interpolated quantile, or None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(ordered[lower] + (ordered[upper] - ordered[lower]) * fraction)


def _latency_summary(
    payload: Mapping[str, Any],
) -> tuple[float | None, float | None, float | None]:
    """Return mean/p50/p95 milliseconds from a costs payload."""
    calls = payload.get("calls") or []
    values = [
        float(call["milliseconds"])
        for call in calls
        if isinstance(call, Mapping) and call.get("milliseconds") is not None
    ]
    if not values:
        return (None, None, None)
    return (
        statistics.fmean(values),
        _percentile(values, 0.50),
        _percentile(values, 0.95),
    )


def summarize_run_cost(
    run_dir: Path,
    *,
    run_id: str,
    documents: int,
    model: str | None = None,
) -> RunCostSummary:
    """Summarise extraction or rerank cost/latency from a run directory."""
    costs_path = run_dir / "costs.json"
    if not costs_path.is_file():
        return RunCostSummary(
            run_id=run_id,
            source=str(run_dir),
            model=model,
            documents=documents,
            calls=0,
            live_calls=0,
            cache_hit_calls=0,
        )
    payload = json.loads(costs_path.read_text(encoding="utf-8"))
    totals = payload.get("totals", {})
    mean_ms, p50_ms, p95_ms = _latency_summary(payload)
    calls = int(totals.get("calls") or 0)
    cost_eur = totals.get("cost_eur")
    if cost_eur is None and calls and int(totals.get("cache_hit_calls") or 0) == calls:
        cost_eur = 0.0
    return RunCostSummary(
        run_id=run_id,
        source=str(run_dir),
        model=model,
        documents=documents,
        calls=calls,
        live_calls=int(totals.get("live_calls") or 0),
        cache_hit_calls=int(totals.get("cache_hit_calls") or 0),
        prompt_tokens=totals.get("prompt_tokens"),
        completion_tokens=totals.get("completion_tokens"),
        total_tokens=totals.get("total_tokens"),
        cost_eur=cost_eur,
        mean_call_ms=mean_ms,
        p50_call_ms=p50_ms,
        p95_call_ms=p95_ms,
        cost_eur_per_document=(
            cost_eur / documents if cost_eur is not None and documents else None
        ),
        calls_per_document=(calls / documents if documents else None),
        latency_ms_per_document=(
            mean_ms * calls / documents if mean_ms is not None and documents else None
        ),
    )


def _load_rerank_artifact(run_dir: Path) -> LLMRerankArtifact:
    """Load and validate a batched rerank artifact."""
    path = run_dir / RERANK_FILE
    if not path.is_file():
        raise HeadToHeadError(f"missing rerank artifact: {path}")
    return LLMRerankArtifact.model_validate(
        json.loads(path.read_text(encoding="utf-8"))
    )


def _rerank_lookup(
    artifact: LLMRerankArtifact,
) -> tuple[dict[tuple[str, int], Any], dict[tuple[str, int], tuple[str, ...]]]:
    """Index rerank selections and candidate codes by document/occurrence."""
    selections: dict[tuple[str, int], Any] = {}
    candidates: dict[tuple[str, int], tuple[str, ...]] = {}
    for document in artifact.documents:
        for selection in document.selections:
            key = (document.document_id, selection.occurrence_index)
            selections[key] = selection
            candidates[key] = selection.candidate_codes
    return selections, candidates


def _v2_coded_mentions(
    cases: Sequence[CodiEspCase],
    extractions: Mapping[str, DocumentExtraction],
    index: CodeIndex,
    crosswalk: Crosswalk,
    artifact: LLMRerankArtifact,
    hybrid: HybridIndex,
) -> tuple[CodingBenchmarkResult, list[CodedMention]]:
    """Score V2 end to end with the frozen LLM candidate selections."""
    selection_records, candidate_codes = _rerank_lookup(artifact)
    selections = {
        key: record.selected_code for key, record in selection_records.items()
    }

    def _candidate_lookup(
        document_id: str,
        occurrence_index: int,
        mention: str,
        context: str,
    ) -> list[Any]:
        from cdi.code.retrieval import Candidate

        codes = candidate_codes.get((document_id, occurrence_index), ())
        return [
            Candidate(
                code=code,
                description=index.terminology.require(code).description,
                score=0.0,
            )
            for code in codes
        ]

    return evaluate_codiesp_end_to_end_coding(
        cases,
        extractions,
        index,
        pool_size=DEFAULT_POOL_SIZE,
        retriever=hybrid,
        crosswalk=crosswalk,
        candidate_lookup=_candidate_lookup,
        selection_overrides=selections,
    )


def _v1_scorer_rows(
    cases: Sequence[CodiEspCase],
    coded_mentions: Sequence[CodedMention],
    *,
    calibration_split_dir: Path,
    calibration_predictions: Path,
) -> tuple[
    list[MentionScoreRow],
    list[StratifiedCoderRow],
    CalibratedScore,
    MondrianCalibration,
    dict[str, list[CalibrationSample]],
    float,
    str,
]:
    """Reproduce the frozen FR-14 calibrated-lr-v1 scores per mention."""
    cal_gt, cal_run, cal_preds = load_run(
        calibration_split_dir, calibration_predictions
    )
    base, _heuristic_samples = calibration_and_samples(
        cal_gt, cal_run, cal_preds, alpha=DEFAULT_ALPHA
    )
    cal_score, cal_samples = fit_calibrated_from_run(
        cal_gt,
        cal_preds,
        quality_threshold=base.quality_threshold,
    )
    case_by_id = {case.article_id: case for case in cases}
    signals_by_doc = {
        case.article_id: quality_signals(case.text, Language.ES) for case in cases
    }
    score_rows: list[ScoreRow] = []
    strata: list[MondrianStratum] = []
    for item in coded_mentions:
        case = case_by_id[item.document_id]
        signals = signals_by_doc[item.document_id]
        stratum = MondrianStratum(
            quality=quality_bucket(signals.score, base.quality_threshold),
            criticality=CriticalityStratum.CRITICAL,
        )
        heuristic = nonconformity_score(item.field, quality=signals.score)
        scored = ScoredField(
            document_id=item.document_id,
            patient_id=item.document_id,
            document_language=Language.ES,
            variant=Variant.DEGRADED,
            stratum=stratum,
            signals=signals,
            text=case.text,
            score=heuristic,
            label=None,
            claim=item.field,
            failed=False,
        )
        score_rows.append(
            ScoreRow(
                patient_id=item.document_id,
                document_id=item.document_id,
                instance=FieldInstance(
                    ResourceType.CONDITION, "code", item.occurrence_index
                ),
                variant="codiesp",
                stratum=stratum,
                correct=item.exact_correct,
                features=calibrated_observable_features(scored),
                score=heuristic,
            )
        )
        strata.append(stratum)
    scores = cal_score.score(score_rows)
    v1_calibration = calibrate(
        cal_samples,
        alpha=DEFAULT_ALPHA,
        quality_threshold=base.quality_threshold,
        calibration_split=base.calibration_split,
        calibration_run=base.calibration_run,
        calibration_documents=base.calibration_documents,
        quality_proxy=base.quality_proxy,
        score_version=CALIBRATED_SCORE_VERSION,
    )
    mention_rows = [
        MentionScoreRow(
            document_id=item.document_id,
            mention_id=f"{item.document_id}:{item.occurrence_index}",
            stratum=strata[index],
            score=float(scores[index]),
            correct_exact=item.exact_correct,
            correct_ancestor=item.ancestor_correct,
            correct_block3=item.block3_correct,
        )
        for index, item in enumerate(coded_mentions)
    ]
    stratified_rows = [
        StratifiedCoderRow(
            row=CoderScoreRow(
                patient_id=row.document_id,
                document_id=row.document_id,
                mention_id=f"{row.document_id}:{row.instance.occurrence_index}",
                variant="codiesp",
                correct=row.correct,
                features={},
            ),
            stratum=row.stratum,
            quality_score=0.0,
        )
        for row in score_rows
    ]
    return (
        mention_rows,
        stratified_rows,
        cal_score,
        v1_calibration,
        cal_samples,
        base.quality_threshold,
        base.quality_proxy,
    )


def _v2_stratified_rows(
    cases: Sequence[CodiEspCase],
    extractions: Mapping[str, DocumentExtraction],
    coded_mentions: Sequence[CodedMention],
    artifact: LLMRerankArtifact,
    *,
    retriever: Any,
    reranker: CodeReranker,
    dense: DenseIndex | None,
    quality_threshold: float,
    pool_size: int = DEFAULT_POOL_SIZE,
) -> list[StratifiedCoderRow]:
    """Build V2 coder-scorer rows from LLM-extracted, LLM-reranked mentions."""
    selections, candidate_codes = _rerank_lookup(artifact)
    signals_by_doc = {
        case.article_id: quality_signals(case.text, Language.ES) for case in cases
    }
    mentions = [item.mention for item in coded_mentions]
    if dense is not None and hasattr(dense, "prepare_queries"):
        unique = list(dict.fromkeys(mentions))
        try:
            dense.prepare_queries(unique)
        except Exception as exc:  # noqa: BLE001 - optional dense model
            logger.warning("dense query preparation failed: %s", exc)
    cache: dict[tuple[str, int], Any] = {}
    rows: list[StratifiedCoderRow] = []
    for item in coded_mentions:
        key = (item.document_id, item.occurrence_index)
        selection = selections.get(key)
        if key not in cache:
            cache[key] = mention_signals(
                item.mention,
                retriever=retriever,
                reranker=reranker,
                dense=dense,
                pool_size=pool_size,
                llm_selection=selection,
                candidate_codes=candidate_codes.get(key),
            )
        signals = cache[key]
        selected = signals.llm_selected
        gold = set(
            next(case.codes for case in cases if case.article_id == item.document_id)
        )
        correct = selected is not None and selected in gold
        quality = signals_by_doc[item.document_id].score
        rows.append(
            StratifiedCoderRow(
                row=CoderScoreRow(
                    patient_id=item.document_id,
                    document_id=item.document_id,
                    mention_id=f"{item.document_id}:{item.occurrence_index}",
                    variant="codiesp-v2",
                    correct=correct,
                    features=coder_features(
                        signals.llm_signals or signals.offline_signals
                    ),
                ),
                stratum=MondrianStratum(
                    quality=quality_bucket(quality, quality_threshold),
                    criticality=CriticalityStratum.CRITICAL,
                ),
                quality_score=quality,
            )
        )
    return rows


def _mention_score_rows_from_stratified(
    rows: Sequence[StratifiedCoderRow],
    scores: Sequence[float],
    coded_mentions: Sequence[CodedMention],
) -> list[MentionScoreRow]:
    """Attach per-mode correctness to recalibrated V2 mention scores."""
    by_key = {
        (item.document_id, item.occurrence_index): item for item in coded_mentions
    }
    result: list[MentionScoreRow] = []
    for row, score in zip(rows, scores, strict=True):
        item = by_key[(row.row.document_id, int(row.row.mention_id.split(":")[-1]))]
        result.append(
            MentionScoreRow(
                document_id=row.row.document_id,
                mention_id=row.row.mention_id,
                stratum=row.stratum,
                score=float(score),
                correct_exact=item.exact_correct,
                correct_ancestor=item.ancestor_correct,
                correct_block3=item.block3_correct,
            )
        )
    return result


def _paired_auc_brier(
    baseline: Sequence[MentionScoreRow],
    v2: Sequence[MentionScoreRow],
    *,
    mode: str,
    metric: str,
    resamples: int,
    seed: int,
    confidence: float,
    label: str = "",
) -> BootstrapComparison:
    """Paired document bootstrap for AUC or Brier across two row populations."""
    by_doc_base: dict[str, list[MentionScoreRow]] = defaultdict(list)
    by_doc_v2: dict[str, list[MentionScoreRow]] = defaultdict(list)
    for row in baseline:
        by_doc_base[row.document_id].append(row)
    for row in v2:
        by_doc_v2[row.document_id].append(row)
    documents = sorted(set(by_doc_base) | set(by_doc_v2))
    if not documents:
        raise HeadToHeadError("no documents to bootstrap")
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(documents), size=(resamples, len(documents)))
    base_scores = [row.score for row in baseline]
    base_labels = [row.correct(mode) for row in baseline]
    v2_scores = [row.score for row in v2]
    v2_labels = [row.correct(mode) for row in v2]
    fn = _auc if metric == "auc" else _brier
    baseline_point = fn(base_scores, base_labels)
    v2_point = fn(v2_scores, v2_labels)
    deltas: list[float] = []
    for sample in samples:
        chosen = [documents[index] for index in sample]
        base_rows = [row for doc in chosen for row in by_doc_base.get(doc, ())]
        v2_rows = [row for doc in chosen for row in by_doc_v2.get(doc, ())]
        if not base_rows or not v2_rows:
            continue
        base_value = fn(
            [row.score for row in base_rows],
            [row.correct(mode) for row in base_rows],
        )
        v2_value = fn(
            [row.score for row in v2_rows],
            [row.correct(mode) for row in v2_rows],
        )
        deltas.append(v2_value - base_value)
    if not deltas:
        raise HeadToHeadError(f"bootstrap for {metric} produced no samples")
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(deltas, [tail, 1.0 - tail])
    direction = "higher_is_better" if metric == "auc" else "lower_is_better"
    delta = v2_point - baseline_point
    if direction == "lower_is_better":
        p_le = float(np.mean(np.asarray(deltas) >= 0.0))
    else:
        p_le = float(np.mean(np.asarray(deltas) <= 0.0))
    return BootstrapComparison(
        metric=f"{metric}_{mode}",
        label=label,
        direction=direction,
        baseline=float(baseline_point),
        v2=float(v2_point),
        delta=float(delta),
        ci_low=float(low),
        ci_high=float(high),
        p_delta_le_zero=p_le,
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )


def _coding_rows(
    baseline_mentions: Sequence[CodedMention],
    v2_mentions: Sequence[CodedMention],
    cases: Sequence[CodiEspCase],
    index: CodeIndex,
    crosswalk: Crosswalk,
    *,
    resamples: int,
    seed: int,
    confidence: float,
) -> tuple[CodingComparisonRow, ...]:
    """Paired document-bootstrap coding rows for exact/ancestor/block3."""
    samples = _bootstrap_indices(len(cases), resamples, seed)
    rows: list[CodingComparisonRow] = []
    for gold_scope, match_mode in (
        ("all", "exact"),
        ("all", "hierarchy_ancestor"),
        ("all", "hierarchy_block3"),
    ):
        base_credit, base_preds, base_golds = _document_rows(
            cases,
            baseline_mentions,
            index,
            gold_scope=gold_scope,
            match_mode=match_mode,
            crosswalk=None,
        )
        v2_credit, v2_preds, v2_golds = _document_rows(
            cases,
            v2_mentions,
            index,
            gold_scope=gold_scope,
            match_mode=match_mode,
            crosswalk=crosswalk,
        )
        base_arrays = {
            "credit": base_credit,
            "preds": base_preds,
            "golds": base_golds,
        }
        v2_arrays = {
            "credit": v2_credit,
            "preds": v2_preds,
            "golds": v2_golds,
        }
        row = _paired_row(
            "v2",
            gold_scope,
            match_mode,
            base_arrays,
            v2_arrays,
            samples,
            confidence=confidence,
        )
        rows.append(
            CodingComparisonRow(
                gold_scope=gold_scope,
                match_mode=match_mode,
                baseline_micro_f1=row.baseline_micro_f1,
                v2_micro_f1=row.stage_micro_f1,
                delta_micro_f1=row.delta_micro_f1,
                delta_micro_f1_ci_low=row.delta_micro_f1_ci_low,
                delta_micro_f1_ci_high=row.delta_micro_f1_ci_high,
                baseline_macro_f1=row.baseline_macro_f1,
                v2_macro_f1=row.stage_macro_f1,
                delta_macro_f1=row.delta_macro_f1,
                delta_macro_f1_ci_low=row.delta_macro_f1_ci_low,
                delta_macro_f1_ci_high=row.delta_macro_f1_ci_high,
                p_delta_le_zero=row.p_delta_le_zero,
            )
        )
    return tuple(rows)


def _coverage_point(
    rows: Sequence[StratifiedCoderRow],
    scores: Sequence[float],
    calibration: MondrianCalibration,
    *,
    policy: str,
    threshold_source: str,
) -> CoveragePoint:
    """Summarise one policy's pooled CodiEsp coverage and miss."""
    summary = coverage_summary(
        rows,
        scores,
        calibration,
        reviewer_error_rate=calibration.reviewer_error_rate,
    )
    fields = summary.fields
    review = summary.review_volume or 0.0
    accepted_errors = summary.accepted_errors
    reviewer_errors = summary.reviewer_errors
    miss = _safe_ratio(accepted_errors + reviewer_errors, fields)
    return CoveragePoint(
        policy=policy,
        alpha=summary.alpha,
        reviewer_error_rate=calibration.reviewer_error_rate,
        fields=fields,
        review_volume=review,
        accepted_errors=accepted_errors,
        critical_miss=miss,
        coverage=1.0 - miss,
        threshold_source=threshold_source,
    )


def _stream_documents(
    cases: Sequence[CodiEspCase],
    rows: Sequence[MentionScoreRow],
    mode: str,
) -> list[StreamDocument]:
    """Group mention rows into per-document ACI stream entries."""
    by_doc: dict[str, list[StreamField]] = defaultdict(list)
    for row in rows:
        by_doc[row.document_id].append(
            StreamField(
                stratum=row.stratum,
                score=row.score,
                correct=row.correct(mode),
            )
        )
    return [
        StreamDocument(
            document_id=case.article_id,
            fields=tuple(by_doc.get(case.article_id, ())),
        )
        for case in cases
    ]


def _aci_rows(
    report: ACIReport,
    *,
    correctness_mode: str,
) -> ACIRowSummary:
    """Reduce one ACI report to the table row the head-to-head report quotes."""
    total_fields = sum(row.fields for row in report.strata)
    escalated = sum(row.escalated for row in report.strata)
    strata = tuple(
        ACIStratumSummary(
            label=row.label,
            fields=row.fields,
            review_volume=(row.escalated / row.fields if row.fields else None),
            coverage=row.coverage,
            final_alpha=row.final_alpha,
            meets_target=row.meets_target,
        )
        for row in report.strata
    )
    return ACIRowSummary(
        correctness_mode=correctness_mode,
        epochs=report.epochs,
        final_alpha=report.final_alpha,
        cumulative_coverage=report.cumulative_coverage,
        long_run_coverage=report.long_run_coverage,
        minimum_window_coverage=report.minimum_window_coverage,
        review_volume=(escalated / total_fields if total_fields else None),
        meets_target=report.meets_target,
        strata=strata,
    )


def _run_aci_set(
    cases: Sequence[CodiEspCase],
    rows: Sequence[MentionScoreRow],
    samples: Mapping[MondrianStratum, Sequence[CalibrationSample]],
    *,
    calibration: MondrianCalibration,
    evaluation_run: str,
    per_stratum: bool,
    epochs: int,
) -> tuple[tuple[ACIRowSummary, ...], tuple[ACIReport, ...]]:
    """Run one ACI family (V1 single-budget or V2 per-stratum)."""
    summaries: list[ACIRowSummary] = []
    reports: list[ACIReport] = []
    for mode in ("exact", "hierarchy_ancestor", "hierarchy_block3"):
        for epoch_count in (1, epochs):
            docs = _stream_documents(cases, rows, mode)
            report = run_aci(
                docs,
                samples,
                alpha=DEFAULT_ALPHA,
                epochs=epoch_count,
                variant=f"codiesp-{mode}",
                calibration_split=calibration.calibration_split,
                calibration_run=calibration.calibration_run,
                evaluation_split="codiesp-dev",
                evaluation_run=evaluation_run,
                quality_threshold=calibration.quality_threshold,
                quality_proxy=calibration.quality_proxy,
                score_version=calibration.score_version,
                per_stratum=per_stratum,
            )
            summaries.append(_aci_rows(report, correctness_mode=mode))
            reports.append(report)
            if epoch_count == epochs:
                break
    return tuple(summaries), tuple(reports)


def _calibrate_at(
    samples: Mapping[MondrianStratum, Sequence[CalibrationSample]],
    *,
    alpha: float,
    quality_threshold: float,
    quality_proxy: str,
    calibration_run: str,
    calibration_documents: int,
    reviewer_error_rate: float = 0.0,
) -> MondrianCalibration:
    """Calibrate V2 Mondrian thresholds at one alpha and reviewer error rate."""
    return calibrate(
        samples,
        alpha=alpha,
        reviewer_error_rate=reviewer_error_rate,
        quality_threshold=quality_threshold,
        calibration_split="codiesp-train",
        calibration_run=calibration_run,
        calibration_documents=calibration_documents,
        quality_proxy=quality_proxy,
        score_version="codiesp-coder-v2",
    )


def run_codiesp_head_to_head(
    *,
    corpus: CodiEspCorpus,
    split: str,
    index: CodeIndex,
    hybrid: HybridIndex,
    dense: DenseIndex | None,
    crosswalk: Crosswalk,
    v1_run: Path,
    v1_cost_run: Path,
    v2_run: Path,
    v2_rerank_run: Path,
    train_run: Path,
    train_rerank_run: Path,
    calibration_split_dir: Path,
    calibration_predictions: Path,
    train_notes: int = DEFAULT_TRAIN_NOTES,
    train_seed: int = DEFAULT_TRAIN_SEED,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
    target_critical_miss: float = DEFAULT_TARGET_CRITICAL_MISS,
) -> CodiEspSection:
    """Assemble every CodiEsp dev comparison from cached artifacts."""
    cases = list(corpus.for_split(split))
    v1_extractions, _v1_grounding, _v1_costs = load_diagnosis_run(v1_run, cases)
    v2_extractions, _v2_grounding, _v2_costs = load_diagnosis_run(v2_run, cases)
    v2_artifact = _load_rerank_artifact(v2_rerank_run)

    v1_result, v1_mentions = evaluate_codiesp_end_to_end_coding(
        cases,
        v1_extractions,
        index,
        pool_size=DEFAULT_POOL_SIZE,
    )
    v2_result, v2_mentions = _v2_coded_mentions(
        cases, v2_extractions, index, crosswalk, v2_artifact, hybrid
    )
    coding_rows = _coding_rows(
        v1_mentions,
        v2_mentions,
        cases,
        index,
        crosswalk,
        resamples=resamples,
        seed=seed,
        confidence=confidence,
    )
    coding = CodingSection(
        v1_run_id=v1_run.name,
        v2_run_id=v2_run.name,
        v1_documents=len(v1_extractions),
        v2_documents=len(v2_extractions),
        v1_present_mentions=len(v1_mentions),
        v2_present_mentions=len(v2_mentions),
        v1_mention_top1=v1_result.mention_rerank_top1_exact,
        v2_mention_top1=v2_result.mention_rerank_top1_exact,
        v1_result=v1_result,
        v2_result=v2_result,
        rows=coding_rows,
        llm_rerank_run_id=v2_artifact.run_id,
    )

    (
        v1_score_rows,
        v1_stratified_rows,
        _v1_score,
        v1_calibration,
        _v1_samples,
        quality_threshold,
        quality_proxy,
    ) = _v1_scorer_rows(
        cases,
        v1_mentions,
        calibration_split_dir=calibration_split_dir,
        calibration_predictions=calibration_predictions,
    )

    train_cases = list(select_train_cases(corpus, count=train_notes, seed=train_seed))
    train_extractions, _train_grounding, _train_costs = load_diagnosis_run(
        train_run, train_cases
    )
    train_artifact = _load_rerank_artifact(train_rerank_run)
    train_result, train_mentions = _v2_coded_mentions(
        train_cases, train_extractions, index, crosswalk, train_artifact, hybrid
    )
    train_rows = _v2_stratified_rows(
        train_cases,
        train_extractions,
        train_mentions,
        train_artifact,
        retriever=hybrid,
        reranker=CodeReranker(index),
        dense=dense,
        quality_threshold=quality_threshold,
    )
    (
        weights,
        v2_calibration,
        train_oof,
        _artifact,
        train_samples,
        _oof_scores,
    ) = fit_recalibrated_coder(
        train_rows,
        quality_threshold=quality_threshold,
        alpha=DEFAULT_ALPHA,
        calibration_run=f"codiesp-train-{len(train_cases)}-notes-v2",
    )

    v2_rows = _v2_stratified_rows(
        cases,
        v2_extractions,
        v2_mentions,
        v2_artifact,
        retriever=hybrid,
        reranker=CodeReranker(index),
        dense=dense,
        quality_threshold=quality_threshold,
    )
    v2_scores = list(weights.score_rows([row.row for row in v2_rows]))
    v2_mention_rows = _mention_score_rows_from_stratified(
        v2_rows, v2_scores, v2_mentions
    )

    # V2-03 zero-shot scorer: synthetic calibration only, no real labels.
    synthetic_rows = collect_synthetic_rows(
        split_dir=calibration_split_dir,
        predictions_dir=calibration_predictions,
        retriever=hybrid,
        reranker=CodeReranker(index),
        dense=dense,
        pool_size=DEFAULT_POOL_SIZE,
    )
    from cdi.conformal.coder import fit_coder_score

    zero_shot_model, _zero_shot_oof = fit_coder_score(synthetic_rows, seed=seed)
    zero_shot_scores = list(zero_shot_model.score([row.row for row in v2_rows]))

    comparisons: list[BootstrapComparison] = []
    for mode in ("exact", "hierarchy_ancestor", "hierarchy_block3"):
        zero_rows = [
            MentionScoreRow(
                document_id=row.document_id,
                mention_id=row.mention_id,
                stratum=row.stratum,
                score=zero_shot_scores[index],
                correct_exact=row.correct_exact,
                correct_ancestor=row.correct_ancestor,
                correct_block3=row.correct_block3,
            )
            for index, row in enumerate(v2_mention_rows)
        ]
        for metric in ("auc", "brier"):
            comparisons.append(
                _paired_auc_brier(
                    v1_score_rows,
                    zero_rows,
                    mode=mode,
                    metric=metric,
                    resamples=resamples,
                    seed=seed,
                    confidence=confidence,
                    label="V2-03 zero-shot",
                )
            )
        for metric in ("auc", "brier"):
            comparisons.append(
                _paired_auc_brier(
                    v1_score_rows,
                    v2_mention_rows,
                    mode=mode,
                    metric=metric,
                    resamples=resamples,
                    seed=seed,
                    confidence=confidence,
                    label="V2-04 recalibrated",
                )
            )

    v2_selections, _ = _rerank_lookup(v2_artifact)
    coded_indices = [
        index
        for index, item in enumerate(v2_mentions)
        if (selection := v2_selections.get((item.document_id, item.occurrence_index)))
        is not None
        and selection.selected_code is not None
    ]
    abstained_count = len(v2_mentions) - len(coded_indices)
    coded_rows = [v2_rows[index] for index in coded_indices]
    coded_v2_scores = [v2_scores[index] for index in coded_indices]
    coded_zero_scores = [zero_shot_scores[index] for index in coded_indices]

    zero_metrics = _metric_summary(zero_shot_scores, [row.correct for row in v2_rows])
    v2_metrics = _metric_summary(v2_scores, [row.correct for row in v2_rows])
    v1_metrics = _metric_summary(
        [row.score for row in v1_score_rows],
        [row.correct_exact for row in v1_score_rows],
    )
    zero_coded_metrics = (
        _metric_summary(coded_zero_scores, [row.correct for row in coded_rows])
        if coded_rows
        else None
    )
    v2_coded_metrics = (
        _metric_summary(coded_v2_scores, [row.correct for row in coded_rows])
        if coded_rows
        else None
    )
    scorer = ScorerComparison(
        v1_name="calibrated-lr-v1 (FR-14, zero-shot)",
        v2_zero_shot_name="coder-v2 (V2-03, synthetic OOF, zero-shot)",
        v2_recalibrated_name="coder-v2 (V2-04, CodiEsp train OOF)",
        v1=v1_metrics,
        v2_zero_shot=zero_metrics,
        v2_recalibrated=v2_metrics,
        v2_train_oof=train_oof,
        v2_coded_mentions=len(coded_rows),
        v2_abstained_mentions=abstained_count,
        v2_zero_shot_coded_only=zero_coded_metrics,
        v2_recalibrated_coded_only=v2_coded_metrics,
        comparisons=tuple(comparisons),
    )

    v1_static = _coverage_point(
        v1_stratified_rows,
        [row.score for row in v1_score_rows],
        v1_calibration,
        policy="V1 static calibrated-lr-v1 (alpha=0.10, synthetic thresholds)",
        threshold_source=v1_calibration.calibration_run,
    )
    v1_fail_safe = CoveragePoint(
        policy="V1 fail-safe (no CodiEsp-calibrated threshold)",
        alpha=None,
        fields=len(v1_score_rows),
        review_volume=1.0,
        accepted_errors=0,
        critical_miss=0.0,
        coverage=1.0,
        threshold_source="review every mention",
    )
    v2_alpha = _coverage_point(
        v2_rows,
        v2_scores,
        v2_calibration,
        policy="V2 recalibrated coder + Mondrian CRC (alpha=0.10)",
        threshold_source=v2_calibration.calibration_run,
    )
    pareto = build_codiesp_pareto(
        v2_rows,
        v2_scores,
        train_samples,
        quality_threshold=quality_threshold,
        calibration_run=v2_calibration.calibration_run,
        calibration_documents=len(train_cases),
        operating_alpha=DEFAULT_ALPHA,
        target_critical_miss=target_critical_miss,
    )
    at_target = pareto.at_target
    if at_target is None:
        raise HeadToHeadError("V2 Pareto curve never reaches the miss target")
    v2_at_target = CoveragePoint(
        policy="V2 least-review point at <=2% critical miss",
        alpha=at_target.alpha,
        fields=at_target.fields,
        review_volume=at_target.review_volume,
        accepted_errors=at_target.accepted_errors,
        critical_miss=at_target.critical_miss,
        coverage=at_target.coverage,
        threshold_source=v2_calibration.calibration_run,
    )
    sensitivity: list[CoveragePoint] = []
    pareto_sensitivity: list[Any] = []
    for reviewer_rate in DEFAULT_REVIEWER_ERROR_RATES[1:]:
        calibration = _calibrate_at(
            train_samples,
            alpha=DEFAULT_ALPHA,
            quality_threshold=quality_threshold,
            quality_proxy=quality_proxy,
            calibration_run=v2_calibration.calibration_run,
            calibration_documents=len(train_cases),
            reviewer_error_rate=reviewer_rate,
        )
        point = _coverage_point(
            v2_rows,
            v2_scores,
            calibration,
            policy=f"V2 alpha=0.10, e_r={reviewer_rate:.2f}",
            threshold_source=v2_calibration.calibration_run,
        )
        sensitivity.append(point)
        pareto_sensitivity.append(
            build_codiesp_pareto(
                v2_rows,
                v2_scores,
                train_samples,
                quality_threshold=quality_threshold,
                calibration_run=v2_calibration.calibration_run,
                calibration_documents=len(train_cases),
                operating_alpha=DEFAULT_ALPHA,
                reviewer_error_rate=reviewer_rate,
                target_critical_miss=target_critical_miss,
            )
        )
    train_selections, _ = _rerank_lookup(train_artifact)
    coded_train_indices = [
        index
        for index, item in enumerate(train_mentions)
        if (
            selection := train_selections.get((item.document_id, item.occurrence_index))
        )
        is not None
        and selection.selected_code is not None
    ]
    v2_coded_deployed_alpha: CoveragePoint | None = None
    v2_coded_alpha: CoveragePoint | None = None
    v2_coded_at_target: CoveragePoint | None = None
    if coded_rows and coded_train_indices:
        coded_train_rows = [train_rows[index] for index in coded_train_indices]
        coded_train_oof = [_oof_scores[index] for index in coded_train_indices]
        coded_train_samples = samples_from_scored_rows(
            coded_train_rows, coded_train_oof
        )
        v2_coded_deployed_alpha = _coverage_point(
            coded_rows,
            coded_v2_scores,
            v2_calibration,
            policy="V2 deployed policy on coded mentions only (all-mention thresholds)",
            threshold_source=v2_calibration.calibration_run,
        )
        coded_calibration = _calibrate_at(
            coded_train_samples,
            alpha=DEFAULT_ALPHA,
            quality_threshold=quality_threshold,
            quality_proxy=quality_proxy,
            calibration_run=f"{v2_calibration.calibration_run}-coded-only",
            calibration_documents=len(train_cases),
            reviewer_error_rate=0.0,
        )
        v2_coded_alpha = _coverage_point(
            coded_rows,
            coded_v2_scores,
            coded_calibration,
            policy="V2 coded-only Mondrian CRC (alpha=0.10, abstentions routed separately)",
            threshold_source=coded_calibration.calibration_run,
        )
        coded_pareto = build_codiesp_pareto(
            coded_rows,
            coded_v2_scores,
            coded_train_samples,
            quality_threshold=quality_threshold,
            calibration_run=coded_calibration.calibration_run,
            calibration_documents=len(train_cases),
            operating_alpha=DEFAULT_ALPHA,
            target_critical_miss=target_critical_miss,
        )
        if coded_pareto.at_target is not None:
            coded_target = coded_pareto.at_target
            v2_coded_at_target = CoveragePoint(
                policy="V2 coded-only least-review point at <=2% critical miss",
                alpha=coded_target.alpha,
                fields=coded_target.fields,
                review_volume=coded_target.review_volume,
                accepted_errors=coded_target.accepted_errors,
                critical_miss=coded_target.critical_miss,
                coverage=coded_target.coverage,
                threshold_source=coded_calibration.calibration_run,
            )

    coverage = CoverageSection(
        v1_static=v1_static,
        v1_fail_safe=v1_fail_safe,
        v2_alpha_0_10=v2_alpha,
        v2_at_target=v2_at_target,
        v2_coded_only_deployed_alpha_0_10=v2_coded_deployed_alpha,
        v2_coded_only_alpha_0_10=v2_coded_alpha,
        v2_coded_only_at_target=v2_coded_at_target,
        v2_reviewer_error_sensitivity=tuple(sensitivity),
        v2_coverage=coverage_summary(
            v2_rows,
            v2_scores,
            v2_calibration,
            reviewer_error_rate=v2_calibration.reviewer_error_rate,
        ),
        v2_pareto=pareto,
        v2_pareto_sensitivity=tuple(pareto_sensitivity),
    )

    v1_aci, v1_aci_reports = _run_aci_set(
        cases,
        v1_score_rows,
        _v1_samples,
        calibration=v1_calibration,
        evaluation_run=v1_run.name,
        per_stratum=False,
        epochs=5,
    )
    v2_aci, v2_aci_reports = _run_aci_set(
        cases,
        v2_mention_rows,
        train_samples,
        calibration=v2_calibration,
        evaluation_run=v2_run.name,
        per_stratum=True,
        epochs=5,
    )
    aci = ACISection(
        v1=v1_aci,
        v2=v2_aci,
        v1_report=v1_aci_reports,
        v2_report=v2_aci_reports,
    )

    v1_extraction_cost = summarize_run_cost(
        v1_cost_run if (v1_cost_run / "costs.json").is_file() else v1_run,
        run_id=v1_run.name,
        documents=len(cases),
        model="deepseek/deepseek-flash",
    )
    v2_extraction_cost = summarize_run_cost(
        v2_run,
        run_id=v2_run.name,
        documents=len(cases),
        model="deepseek/deepseek-flash",
    )
    v1_rerank_run = Path("data/runs/codiesp-rerank-dev-deepseek-flash-v1")
    v2_rerank_cost = summarize_run_cost(
        v2_rerank_run,
        run_id=v2_artifact.run_id,
        documents=len(cases),
    )
    v1_rerank_cost = (
        summarize_run_cost(
            v1_rerank_run,
            run_id="codiesp-rerank-dev-deepseek-flash-v1",
            documents=len(cases),
        )
        if (v1_rerank_run / "costs.json").is_file()
        else None
    )
    cost = CostSection(
        v1_extraction=v1_extraction_cost,
        v1_rerank=v1_rerank_cost,
        v2_extraction=v2_extraction_cost,
        v2_rerank=v2_rerank_cost,
    )

    from cdi.eval.codiesp_recalibration import TrainSelection

    train_ids = tuple(case.article_id for case in train_cases)
    train_selection = TrainSelection(
        split="train",
        notes=len(train_cases),
        article_ids=train_ids,
        ids_sha256=hashlib.sha256("\n".join(train_ids).encode()).hexdigest(),
        seed=train_seed,
    )
    return CodiEspSection(
        split=split,
        documents=len(cases),
        corpus_digest=corpus.digest(),
        coding=coding,
        scorer=scorer,
        coverage=coverage,
        aci=aci,
        cost=cost,
        crosswalk_recovery=crosswalk_recovery(cases, index, crosswalk),
        train_selection=train_selection,
    )


class _ProseBuilderError(RuntimeError):
    """A prose mirror split could not be built."""


def build_prose_mirror_split(
    source_split_dir: Path,
    out_dir: Path,
    *,
    style: RenderStyle | str = RenderStyle.PROSE,
    force: bool = False,
) -> Path:
    """Render a V2-08 prose mirror of an existing split, preserving labels.

    The V2-08 renderer is a declared variant, not a replacement for the
    template split. This function reads the split's embedded ground truth,
    re-renders it with ``style`` and re-applies the same degradation config, so
    the mirror is paired with the original document ids and can be scored by
    the same harness.
    """
    from cdi.degrade import degrade

    manifest_path = source_split_dir / "manifest.json"
    if not manifest_path.is_file():
        raise _ProseBuilderError(f"missing split manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    documents_dir = out_dir / "documents"
    if out_dir.exists() and any(out_dir.iterdir()) and not force:
        raise _ProseBuilderError(f"{out_dir} is not empty; pass force=True")
    documents_dir.mkdir(parents=True, exist_ok=True)
    degradation = manifest["degradation"]
    from cdi.degrade import DegradationConfig

    config = DegradationConfig.model_validate(degradation)
    index_rows: list[dict[str, Any]] = []
    for artifact in sorted((source_split_dir / "documents").glob("*.json")):
        payload = json.loads(artifact.read_text(encoding="utf-8"))
        ground_truth = GroundTruthDocument.model_validate(payload["ground_truth"])
        language = Language(payload["language"])
        seed = int(payload.get("render_seed", manifest["render_seed"]))
        clean = render_document(ground_truth, language, seed=seed, style=style)
        degraded = degrade(clean, config)
        clean_fields = [
            {
                "resource_type": field.resource_type.value,
                "field_path": field.field_path,
                "occurrence_index": field.occurrence_index,
                "presence": "present",
                "span": field.span.model_dump(mode="json"),
                "uncertain": False,
                "conflict_present": False,
                "unreadable": False,
            }
            for field in clean.fields
        ]
        degraded_fields = [field.model_dump(mode="json") for field in degraded.fields]
        document = {
            "document_id": clean.document_id,
            "patient_id": payload["patient_id"],
            "language": language.value,
            "document_type": payload.get("document_type", manifest["document_type"]),
            "render_seed": seed,
            "clean_text": clean.text,
            "degraded_text": degraded.text,
            "clean_fields": clean_fields,
            "degraded_fields": degraded_fields,
            "ground_truth": ground_truth.model_dump(mode="json"),
            "degradation": degraded.manifest.model_dump(mode="json"),
        }
        target = documents_dir / f"{clean.document_id}.json"
        target.write_text(
            json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        from cdi.eval.splits import canonical_digest, field_log_digest, sha256_text

        index_rows.append(
            {
                "document_id": clean.document_id,
                "patient_id": payload["patient_id"],
                "language": language.value,
                "document_type": document["document_type"],
                "render_seed": seed,
                "clean_sha256": sha256_text(clean.text),
                "degraded_sha256": sha256_text(degraded.text),
                "ground_truth_sha256": canonical_digest(
                    ground_truth.model_dump(mode="json")
                ),
                "clean_fields_sha256": field_log_digest(clean_fields),
                "degraded_fields_sha256": field_log_digest(degraded_fields),
                "artifact": f"documents/{clean.document_id}.json",
                "transforms": [
                    transform.model_dump(mode="json")
                    for transform in degraded.manifest.transforms
                ],
            }
        )
    manifest = dict(manifest)
    manifest["documents"] = index_rows
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out_dir / "manifest.json"


def _v1_benchmark_rows(path: Path) -> tuple[SyntheticVariantRow, ...]:
    """Read the committed Benchmark v1.0 B3 rows as the V1 policy reference."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows: list[SyntheticVariantRow] = []
    documents = int(payload.get("documents", 400))
    b2_macro: dict[str, float] = {}
    for row in payload.get("rows", []):
        if str(row.get("name")) == "B2":
            b2_macro = {
                variant: values["macro_f1"]["estimate"]
                for variant, values in row.get("variants", {}).items()
            }
    for row in payload.get("rows", []):
        if str(row.get("name")) != "B3":
            continue
        for variant, values in row.get("variants", {}).items():
            macro_values = values.get("macro_f1") or {}
            macro = macro_values.get("estimate")
            rows.append(
                SyntheticVariantRow(
                    source="V1 Benchmark 1.0 B3 (Mondrian review)",
                    variant=variant,
                    documents=documents - int(row.get("missing", {}).get(variant, 0)),
                    fields=0,
                    macro_f1=macro if macro is not None else b2_macro.get(variant),
                    critical_miss=values["critical_miss"]["estimate"],
                    review_volume=values["review_volume"]["estimate"],
                    coverage=values["coverage"]["estimate"],
                )
            )
    if not rows:
        raise HeadToHeadError(f"{path} has no Benchmark v1.0 B3 row")
    return tuple(rows)


def _synthetic_policy_row(
    *,
    report: Any,
    ground_truth: Any,
    predictions: Mapping[Variant, Mapping[str, DocumentExtraction]],
    variant: Variant,
    calibration: MondrianCalibration,
    source: str,
    resamples: int,
    confidence: float,
    seed: int,
) -> SyntheticVariantRow:
    """Measure the frozen V2 decoupled policy on one synthetic variant."""
    from cdi.conformal.calibration import Decision, decision_for
    from cdi.conformal.evaluation import (
        collect_outcomes,
        evaluate_strata,
        summarize_policy,
    )
    from cdi.conformal.pareto import _labels_by_instance, measure_point

    item = next(row for row in report.variants if row.variant is variant)
    outcomes = collect_outcomes(
        ground_truth, predictions[variant], variant, calibration
    )
    labels = _labels_by_instance(ground_truth, variant)

    def _reviewed(outcome: Any) -> bool:
        return (
            decision_for(calibration, outcome.stratum, outcome.score) is Decision.REVIEW
        )

    point = measure_point(
        outcomes,
        labels,
        reviewed=_reviewed,
        parameter=calibration.alpha,
    )
    policy = summarize_policy(outcomes, calibration)
    strata = evaluate_strata(
        outcomes,
        calibration,
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )
    return SyntheticVariantRow(
        source=source,
        variant=variant.value,
        documents=item.documents_scored,
        fields=point.fields,
        macro_f1=item.macro.f1,
        micro_f1=item.summary.f1,
        critical_miss=point.critical_miss,
        review_volume=point.review_volume,
        coverage=policy.coverage,
        strata=tuple(
            ACIStratumSummary(
                label=row.label,
                fields=row.fields,
                review_volume=(row.reviewed / row.fields if row.fields else None),
                coverage=row.coverage,
                final_alpha=None,
                meets_target=row.meets_threshold,
            )
            for row in strata
        ),
    )


def run_synthetic_head_to_head(
    *,
    synthetic_split_dir: Path,
    synthetic_prose_split_dir: Path | None,
    v1_run: Path,
    v1_cost_run: Path,
    prose_run: Path | None,
    calibration_split_dir: Path,
    calibration_predictions: Path,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> SyntheticSection:
    """Assemble the synthetic dev V1/V2 extraction and prose comparison."""
    from cdi.conformal.calibrated import fit_calibrated_from_run
    from cdi.conformal.fit import load_run
    from cdi.eval.harness import (
        evaluate,
        load_split_ground_truth,
        load_variant_predictions,
    )
    from cdi.eval.predictions import load_prediction_run

    ground_truth = load_split_ground_truth(synthetic_split_dir)
    v1_report = evaluate(synthetic_split_dir, v1_run)
    v1_manifest = load_prediction_run(v1_run)
    v1_predictions = {
        variant: load_variant_predictions(v1_run, ground_truth, v1_manifest, variant)
        for variant in (Variant.CLEAN, Variant.DEGRADED)
    }
    cal_gt, cal_run, cal_predictions = load_run(
        calibration_split_dir, calibration_predictions
    )
    base, _samples = calibration_and_samples(
        cal_gt, cal_run, cal_predictions, alpha=DEFAULT_ALPHA
    )
    _score, cal_samples = fit_calibrated_from_run(
        cal_gt,
        cal_predictions,
        quality_threshold=base.quality_threshold,
        fold_seed=seed,
    )
    calibration = calibrate(
        cal_samples,
        alpha=0.0075,
        non_critical_alpha=0.10,
        quality_threshold=base.quality_threshold,
        calibration_split=base.calibration_split,
        calibration_run=base.calibration_run,
        calibration_documents=base.calibration_documents,
        quality_proxy=base.quality_proxy,
        score_version=CALIBRATED_SCORE_VERSION,
    )
    v1_rows = _v1_benchmark_rows(DEFAULT_SYNTHETIC_V1_BENCHMARK)
    v2_rows = [
        _synthetic_policy_row(
            report=v1_report,
            ground_truth=ground_truth,
            predictions=v1_predictions,
            variant=variant,
            calibration=calibration,
            source="V2 current policy (template replay)",
            resamples=resamples,
            confidence=confidence,
            seed=seed,
        )
        for variant in (Variant.CLEAN, Variant.DEGRADED)
    ]
    costs = [
        summarize_run_cost(
            v1_cost_run if (v1_cost_run / "costs.json").is_file() else v1_run,
            run_id=v1_run.name,
            documents=ground_truth.manifest.document_count,
        ),
        summarize_run_cost(
            v1_run,
            run_id=v1_run.name,
            documents=ground_truth.manifest.document_count,
        ),
    ]
    if prose_run is not None and synthetic_prose_split_dir is not None:
        prose_gt = load_split_ground_truth(synthetic_prose_split_dir)
        prose_report = evaluate(synthetic_prose_split_dir, prose_run)
        prose_manifest = load_prediction_run(prose_run)
        prose_predictions = {
            Variant.CLEAN: load_variant_predictions(
                prose_run, prose_gt, prose_manifest, Variant.CLEAN
            )
        }
        v2_rows.append(
            _synthetic_policy_row(
                report=prose_report,
                ground_truth=prose_gt,
                predictions=prose_predictions,
                variant=Variant.CLEAN,
                calibration=calibration,
                source="V2-08 prose renderer (V2 policy)",
                resamples=resamples,
                confidence=confidence,
                seed=seed,
            )
        )
        costs.append(
            summarize_run_cost(
                prose_run,
                run_id=prose_run.name,
                documents=prose_gt.manifest.document_count,
            )
        )
    return SyntheticSection(
        split=synthetic_split_dir.name,
        prose_split=(
            synthetic_prose_split_dir.name if synthetic_prose_split_dir else None
        ),
        v1=tuple(v1_rows),
        v2=tuple(v2_rows),
        cost=tuple(costs),
    )


def write_head_to_head_report(
    report: HeadToHeadReport,
    out_dir: Path,
    *,
    markdown_path: Path | None = None,
) -> tuple[Path, Path]:
    """Write the JSON and Markdown report deterministically."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / JSON_REPORT
    md_path = out_dir / MARKDOWN_REPORT
    json_path.write_text(
        json.dumps(
            report.model_dump(mode="json"),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    markdown = render_head_to_head_markdown(report)
    md_path.write_text(markdown, encoding="utf-8")
    if markdown_path is not None:
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(markdown, encoding="utf-8")
    return json_path, md_path


def _pct(value: float | None, decimals: int = 1) -> str:
    """Format a fraction as a percentage, or an em dash."""
    if value is None:
        return "—"
    return f"{value * 100:.{decimals}f} %"


def _pp(value: float) -> str:
    """Format a signed fraction difference in percentage points."""
    return f"{value * 100:+.2f} pp"


def _ci(low: float, high: float) -> str:
    """Format a percentage-point interval."""
    return f"[{low * 100:+.2f}, {high * 100:+.2f}]"


def render_head_to_head_markdown(report: HeadToHeadReport) -> str:
    """Render the V2-10 report as a reproducible Markdown document."""
    c = report.codiesp
    coding = c.coding
    lines = [
        "# V2 vs V1 head-to-head benchmark",
        "",
        f"- Created: {report.created}",
        f"- CodiEsp split: `{c.split}` ({c.documents} case reports)",
        f"- Paired document bootstrap: {report.resamples} resamples, "
        f"seed {report.seed}, {report.confidence * 100:.0f}% percentile interval",
        f"- Corpus digest: `{c.corpus_digest}`",
        "",
        "## 1. CodiEsp dev end-to-end CIE-10-ES coding",
        "",
        f"V1 is the frozen FR-14 run `{coding.v1_run_id}`; V2 is "
        f"`{coding.v2_run_id}` with the batched LLM reranker "
        f"`{coding.llm_rerank_run_id}`. V1 extracted {coding.v1_present_mentions} "
        f"present mentions from {coding.v1_documents}/250 valid documents; V2 "
        f"extracted {coding.v2_present_mentions} from {coding.v2_documents}/250.",
        "",
        "| Gold scope | Match | V1 micro F1 | V2 micro F1 | Δ micro (95% CI) | p(Δ≤0) | V1 macro F1 | V2 macro F1 | Δ macro (95% CI) |",
        "|---|---|---:|---:|---|---:|---:|---:|---|",
    ]
    for row in coding.rows:
        lines.append(
            f"| {row.gold_scope} | {row.match_mode} | "
            f"{_pct(row.baseline_micro_f1)} | {_pct(row.v2_micro_f1)} | "
            f"{_pp(row.delta_micro_f1)} {_ci(row.delta_micro_f1_ci_low, row.delta_micro_f1_ci_high)} | "
            f"{row.p_delta_le_zero:.4f} | {_pct(row.baseline_macro_f1)} | "
            f"{_pct(row.v2_macro_f1)} | "
            f"{_pp(row.delta_macro_f1)} {_ci(row.delta_macro_f1_ci_low, row.delta_macro_f1_ci_high)} |"
        )
    lines.extend(
        [
            "",
            f"Mention top-1: V1 {_pct(coding.v1_mention_top1)} → V2 "
            f"{_pct(coding.v2_mention_top1)}.",
            "",
            "## 2. CodiEsp OOD scorer",
            "",
            "| Population | Rows | Wrong | AUC | Brier | Log loss |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    scorer_rows: list[tuple[str, ScorerMetrics]] = [
        (c.scorer.v1_name, c.scorer.v1),
        (c.scorer.v2_zero_shot_name, c.scorer.v2_zero_shot),
        (c.scorer.v2_recalibrated_name, c.scorer.v2_recalibrated),
        ("V2-04 CodiEsp-train OOF", c.scorer.v2_train_oof),
    ]
    if c.scorer.v2_zero_shot_coded_only is not None:
        scorer_rows.append(
            (
                "coder-v2 (V2-03, coded mentions only — non-abstained)",
                c.scorer.v2_zero_shot_coded_only,
            )
        )
    if c.scorer.v2_recalibrated_coded_only is not None:
        scorer_rows.append(
            (
                "coder-v2 (V2-04, coded mentions only — non-abstained)",
                c.scorer.v2_recalibrated_coded_only,
            )
        )
    for label, metrics in scorer_rows:
        lines.append(
            f"| {label} | {metrics.rows} | {_pct(metrics.wrong_rate)} | "
            f"{metrics.auc:.3f} | {metrics.brier:.3f} | {metrics.log_loss:.3f} |"
        )
    if c.scorer.v2_coded_mentions or c.scorer.v2_abstained_mentions:
        total_v2 = c.scorer.v2_coded_mentions + c.scorer.v2_abstained_mentions
        abstain_share = _safe_ratio(c.scorer.v2_abstained_mentions, total_v2)
        lines.extend(
            [
                "",
                f"Abstention split on V2 dev mentions: {c.scorer.v2_coded_mentions} "
                f"coded ({_pct(1.0 - abstain_share)}) vs "
                f"{c.scorer.v2_abstained_mentions} abstained ({_pct(abstain_share)}). "
                "The coded-only rows exclude reranker abstentions (`selected_code=None`) "
                "so AUC/Brier measure discrimination on emitted codes without the "
                "deterministic abstention signal.",
            ]
        )
    lines.extend(
        [
            "",
            "Paired document-bootstrap deltas (exact, ancestor, and 3-char "
            "correctness; a positive AUC delta is better, a negative Brier delta "
            "is better):",
            "",
            "| Model | Metric | V1 | V2 | Δ | 95% CI | p(Δ≤0) |",
            "|---|---|---:|---:|---:|---|---:|",
        ]
    )
    for item in c.scorer.comparisons:
        model_label = item.label or "V2"
        lines.append(
            f"| {model_label} | {item.metric} | {item.baseline:.3f} | "
            f"{item.v2:.3f} | {item.delta:+.3f} | "
            f"[{item.ci_low:+.3f}, {item.ci_high:+.3f}] | "
            f"{item.p_delta_le_zero:.4f} |"
        )
    cov = c.coverage
    lines.extend(
        [
            "",
            "## 3. CodiEsp dev review policy and Pareto curve",
            "",
            "| Policy | Fields | Review volume | Accepted errors | Critical miss | Coverage |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for point in (
        cov.v1_fail_safe,
        cov.v1_static,
        cov.v2_alpha_0_10,
        cov.v2_at_target,
        *cov.v2_reviewer_error_sensitivity,
    ):
        alpha = "" if point.alpha is None else f" (alpha={point.alpha:g})"
        lines.append(
            f"| {point.policy}{alpha} | {point.fields} | "
            f"{_pct(point.review_volume)} | {point.accepted_errors} | "
            f"{_pct(point.critical_miss, 2)} | {_pct(point.coverage, 2)} |"
        )
    coded_points = [
        point
        for point in (
            cov.v2_coded_only_deployed_alpha_0_10,
            cov.v2_coded_only_alpha_0_10,
            cov.v2_coded_only_at_target,
        )
        if point is not None
    ]
    if coded_points:
        lines.extend(
            [
                "",
                "Coded-only decomposition (non-abstained V2 mentions; abstentions "
                "routed separately):",
                "",
                "| Policy | Fields | Review volume | Accepted errors | Critical miss | Coverage |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for point in coded_points:
            alpha = "" if point.alpha is None else f" (alpha={point.alpha:g})"
            lines.append(
                f"| {point.policy}{alpha} | {point.fields} | "
                f"{_pct(point.review_volume)} | {point.accepted_errors} | "
                f"{_pct(point.critical_miss, 2)} | {_pct(point.coverage, 2)} |"
            )
    lines.extend(
        [
            "",
            f"V2 per-stratum coverage at alpha=0.10 (reviewer error rate "
            f"{cov.v2_coverage.reviewer_error_rate:.3f}):",
            "",
            "| Stratum | Fields | Review volume | Coverage | Target |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for row in cov.v2_coverage.strata:
        verdict = (
            "—"
            if row.meets_target is None
            else ("pass" if row.meets_target else "FAIL")
        )
        lines.append(
            f"| {row.label} | {row.fields} | {_pct(row.review_volume)} | "
            f"{_pct(row.coverage)} | {verdict} |"
        )
    lines.extend(
        [
            "",
            "## 4. Online ACI: V1 single budget vs V2 per-stratum",
            "",
            "| Version | Correctness | Epochs | Final alpha | Long-run cov. | Review vol. | Target |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for label, rows in (("V1", c.aci.v1), ("V2", c.aci.v2)):
        for row in rows:
            lines.append(
                f"| {label} | {row.correctness_mode} | {row.epochs} | "
                f"{row.final_alpha:.4f} | {_pct(row.long_run_coverage)} | "
                f"{_pct(row.review_volume)} | "
                f"{'n/a' if row.meets_target is None else ('pass' if row.meets_target else 'FAIL')} |"
            )
    lines.extend(
        [
            "",
            "V2 per-stratum ACI at one epoch (exact):",
            "",
            "| Stratum | Fields | Review volume | Coverage | Final alpha | Target |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in c.aci.v2[0].strata if c.aci.v2 else ():
        lines.append(
            f"| {row.label} | {row.fields} | {_pct(row.review_volume)} | "
            f"{_pct(row.coverage)} | "
            f"{'n/a' if row.final_alpha is None else f'{row.final_alpha:.4f}'} | "
            f"{'n/a' if row.meets_target is None else ('pass' if row.meets_target else 'FAIL')} |"
        )
    lines.extend(
        [
            "",
            "## 5. Cost and latency per document (CodiEsp dev)",
            "",
            "| Run | Documents | Calls (live/cache) | Cost EUR | EUR/doc | Mean call ms | ms/doc |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for run in (
        c.cost.v1_extraction,
        c.cost.v1_rerank,
        c.cost.v2_extraction,
        c.cost.v2_rerank,
    ):
        if run is None:
            continue
        lines.append(
            f"| {run.run_id} | {run.documents} | "
            f"{run.calls} ({run.live_calls}/{run.cache_hit_calls}) | "
            f"{'—' if run.cost_eur is None else f'{run.cost_eur:.4f}'} | "
            f"{'—' if run.cost_eur_per_document is None else f'{run.cost_eur_per_document:.5f}'} | "
            f"{'—' if run.mean_call_ms is None else f'{run.mean_call_ms:.0f}'} | "
            f"{'—' if run.latency_ms_per_document is None else f'{run.latency_ms_per_document:.0f}'} |"
        )
    s = report.synthetic
    lines.extend(
        [
            "",
            "## 6. Synthetic dev (V1 template vs V2 template/prose)",
            "",
            "| Version | Variant | Documents | Macro F1 | Critical miss | Review volume | Coverage |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in (*s.v1, *s.v2):
        lines.append(
            f"| {row.source} | {row.variant} | {row.documents} | "
            f"{_pct(row.macro_f1)} | {_pct(row.critical_miss)} | "
            f"{_pct(row.review_volume)} | {_pct(row.coverage)} |"
        )
    lines.extend(
        [
            "",
            "V2 synthetic per-stratum coverage (deployed decoupled policy):",
            "",
            "| Variant | Stratum | Fields | Review volume | Coverage | Target |",
            "|---|---|---:|---:|---:|---|",
        ]
    )
    for synthetic_row in s.v2:
        surface = "prose" if "prose" in synthetic_row.source.casefold() else "template"
        variant_label = f"{surface} {synthetic_row.variant}"
        for stratum in synthetic_row.strata:
            verdict = (
                "—"
                if stratum.meets_target is None
                else ("pass" if stratum.meets_target else "FAIL")
            )
            lines.append(
                f"| {variant_label} | {stratum.label} | "
                f"{stratum.fields} | {_pct(stratum.review_volume)} | "
                f"{_pct(stratum.coverage)} | {verdict} |"
            )
    lines.extend(
        [
            "",
            "Synthetic cost/latency per document:",
            "",
            "| Run | Documents | Calls (live/cache) | Cost EUR | EUR/doc | Mean call ms | ms/doc |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for run in s.cost:
        lines.append(
            f"| {run.run_id} | {run.documents} | "
            f"{run.calls} ({run.live_calls}/{run.cache_hit_calls}) | "
            f"{'—' if run.cost_eur is None else f'{run.cost_eur:.4f}'} | "
            f"{'—' if run.cost_eur_per_document is None else f'{run.cost_eur_per_document:.5f}'} | "
            f"{'—' if run.mean_call_ms is None else f'{run.mean_call_ms:.0f}'} | "
            f"{'—' if run.latency_ms_per_document is None else f'{run.latency_ms_per_document:.0f}'} |"
        )
    lines.extend(
        [
            "",
            "## Method notes",
            "",
            "- CodiEsp V2 uses the V2-02 250/250 extraction run, so the 27 FR-14 "
            "failed documents enter the comparison instead of being scored as empty.",
            "- The V2-04 scorer and Mondrian thresholds are fitted only on the 150 "
            "sampled CodiEsp train notes; dev/test labels never enter the fit.",
            "- The paired bootstrap resamples documents, never mentions. V1 and V2 "
            "draw the same document on each resample.",
            "- The reviewer-error sensitivity rows calibrate the same V2 score at "
            "`e_r = 0.02` and `0.05`; review volume itself becomes error exposure.",
            "- Synthetic clean/degraded predictions are the frozen V1 run replayed "
            "byte-for-byte: the extraction prompt did not change in V2. The prose "
            "row is the V2-08 declared renderer variant.",
            "- Coded-only rows condition on mentions where the V2-01 LLM reranker "
            "emitted a code (`selected_code is not None`), separating reranker "
            "abstentions from coded-mention risk control.",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def render_codesp_pareto_svg(section: CodiEspSection) -> str:
    """Render the CodiEsp V1/V2 review-cost curve as a dependency-free SVG."""
    curve = section.coverage.v2_pareto
    points = list(curve.points)
    width, height = 980, 650
    left, top, right, bottom = 84.0, 120.0, 756.0, 512.0
    target = curve.target_critical_miss

    def x_of(value: float) -> float:
        return left + value * (right - left)

    def y_of(value: float) -> float:
        return bottom - value * (bottom - top)

    ink = "#23211d"
    muted = "#6b675f"
    grid = "#e4dfd3"
    paper = "#fbfaf7"
    panel = "#fdfdfb"
    v2_color = "#1d4e6f"
    v1_color = "#b5532c"
    font = "ui-sans-serif, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}"'
        f' height="{height}" viewBox="0 0 {width} {height}"',
        ' role="img" aria-labelledby="cue-title cue-desc">',
        '<title id="cue-title">CodiEsp dev: V1 vs V2 review cost</title>',
        '<desc id="cue-desc">Critical-field miss after review against fields'
        " sent to review. V1 is the frozen FR-14 static policy; V2 is the"
        " CodiEsp-train recalibrated coder with Mondrian risk control.</desc>",
        f'<rect width="{width}" height="{height}" fill="{paper}"/>',
        f'<rect x="{left:.1f}" y="{top:.1f}" width="{right - left:.1f}"'
        f' height="{bottom - top:.1f}" fill="{panel}"/>',
        f'<text x="48" y="50" font-family="{font}" font-size="21"'
        f' font-weight="600" fill="{ink}">CodiEsp dev: V1 vs V2 review cost</text>',
        f'<text x="48" y="76" font-family="{font}" font-size="12.5"'
        f' fill="{muted}">{section.documents} real Spanish case reports ·'
        " paired document bootstrap · target"
        f" {target * 100:.0f}% critical miss</text>",
    ]
    for tick in range(0, 101, 10):
        y = y_of(tick / 100.0)
        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{right:.1f}"'
            f' y2="{y:.1f}" stroke="{grid}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 10:.1f}" y="{y + 3.5:.1f}" text-anchor="end"'
            f' font-family="{font}" font-size="11" fill="{muted}">'
            f"{tick}%</text>"
        )
        x = x_of(tick / 100.0)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top:.1f}" x2="{x:.1f}"'
            f' y2="{bottom:.1f}" stroke="{grid}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{bottom + 20:.1f}" text-anchor="middle"'
            f' font-family="{font}" font-size="11" fill="{muted}">'
            f"{tick}%</text>"
        )
    parts.extend(
        [
            f'<line x1="{left:.1f}" y1="{bottom:.1f}" x2="{right:.1f}"'
            f' y2="{bottom:.1f}" stroke="{ink}" stroke-width="1.2"/>',
            f'<line x1="{left:.1f}" y1="{top:.1f}" x2="{left:.1f}"'
            f' y2="{bottom:.1f}" stroke="{ink}" stroke-width="1.2"/>',
            f'<text x="{(left + right) / 2:.1f}" y="{bottom + 44:.1f}"'
            f' text-anchor="middle" font-family="{font}" font-size="12"'
            f' fill="{ink}">Fields sent to review</text>',
            f'<text x="28" y="{(top + bottom) / 2:.1f}" text-anchor="middle"'
            f' font-family="{font}" font-size="12" fill="{ink}"'
            f' transform="rotate(-90 28 {(top + bottom) / 2:.1f})">'
            "Critical-field miss after review</text>",
            f'<line x1="{left:.1f}" y1="{y_of(target):.1f}" x2="{right:.1f}"'
            f' y2="{y_of(target):.1f}" stroke="{muted}" stroke-width="1.2"'
            ' stroke-dasharray="6 4"/>',
            f'<text x="{left + 8:.1f}" y="{y_of(target) - 7:.1f}"'
            f' font-family="{font}" font-size="10.5" fill="{muted}">'
            f"{target * 100:.0f}% target</text>",
        ]
    )
    if points:
        path = " ".join(
            f"{'M' if index == 0 else 'L'} {x_of(point.review_volume):.1f}"
            f" {y_of(point.critical_miss):.1f}"
            for index, point in enumerate(points)
        )
        parts.append(
            f'<path d="{path}" fill="none" stroke="{v2_color}"'
            ' stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>'
        )
        for point in points:
            if point.frontier:
                parts.append(
                    f'<circle cx="{x_of(point.review_volume):.1f}"'
                    f' cy="{y_of(point.critical_miss):.1f}" r="2.6"'
                    f' fill="{v2_color}"/>'
                )
    v1_static = section.coverage.v1_static
    v1_fail = section.coverage.v1_fail_safe
    v2_alpha = section.coverage.v2_alpha_0_10
    v2_target = section.coverage.v2_at_target
    for point, color, label in (
        (v1_static, v1_color, "V1 static"),
        (v1_fail, v1_color, "V1 fail-safe"),
        (v2_alpha, v2_color, "V2 alpha 0.10"),
        (v2_target, v2_color, "V2 at target"),
    ):
        x = x_of(point.review_volume)
        y = y_of(point.critical_miss)
        parts.extend(
            [
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.2" fill="{paper}"'
                f' stroke="{color}" stroke-width="2"/>',
                f'<text x="{x + 9:.1f}" y="{y - 8:.1f}"'
                f' font-family="{font}" font-size="11" fill="{ink}">'
                f"{escape(label)}: {point.review_volume * 100:.1f}% review,"
                f" {point.critical_miss * 100:.2f}% miss</text>",
            ]
        )
    parts.extend(
        [
            f'<line x1="788" y1="170" x2="818" y2="170" stroke="{v2_color}"'
            ' stroke-width="2.4"/>',
            f'<text x="828" y="174" font-family="{font}" font-size="12"'
            f' fill="{ink}">V2 recalibrated Mondrian</text>',
            f'<line x1="788" y1="198" x2="818" y2="198" stroke="{v1_color}"'
            ' stroke-width="2.4"/>',
            f'<text x="828" y="202" font-family="{font}" font-size="12"'
            f' fill="{ink}">V1 FR-14 static / fail-safe</text>',
            f'<text x="48" y="596" font-family="{font}" font-size="10.5"'
            f' fill="{muted}">V2 thresholds are fitted only on the 150 sampled'
            " CodiEsp train notes; dev labels never enter a weight or a"
            " threshold. Review is modelled as perfect.</text>",
            f'<text x="48" y="612" font-family="{font}" font-size="10.5"'
            f' fill="{muted}">Full sweep, paired document-bootstrap CIs and the'
            " per-stratum ACI readout are in the head-to-head report"
            " (data/reports/head-to-head-dev/head-to-head.json).</text>",
            "</svg>",
        ]
    )
    return "\n".join(parts) + "\n"


__all__ = [
    "ACIRowSummary",
    "ACISection",
    "BootstrapComparison",
    "CodiEspSection",
    "CodingComparisonRow",
    "CodingSection",
    "CostSection",
    "CoveragePoint",
    "CoverageSection",
    "DEFAULT_CONFIDENCE",
    "DEFAULT_RESAMPLES",
    "DEFAULT_SEED",
    "HeadToHeadError",
    "HeadToHeadReport",
    "JSON_REPORT",
    "MARKDOWN_REPORT",
    "RunCostSummary",
    "ScorerComparison",
    "SyntheticSection",
    "SyntheticVariantRow",
    "build_prose_mirror_split",
    "render_codesp_pareto_svg",
    "render_head_to_head_markdown",
    "run_codiesp_head_to_head",
    "run_synthetic_head_to_head",
    "summarize_run_cost",
    "write_head_to_head_report",
]
