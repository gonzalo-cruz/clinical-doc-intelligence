"""End-to-end LLM + CIE-10-ES coding + OOD Mondrian CRC + ACI on CodiEsp (FR-14).

Joins the four stages on real Spanish clinical prose without refitting any
synthetic calibration artifact on CodiEsp:

1. Diagnosis-only LLM extraction with mandatory verbatim evidence spans.
2. End-to-end CIE-10-ES coding of extracted present mentions (BM25 + reranker,
   no oracle localiser) with document-level micro/macro P/R/F1 (exact and
   hierarchy-aware) on all gold codes and ES2026-covered gold codes, side by
   side with FR-02's oracle-mention bound.
3. Zero-shot OOD transfer of ``ocr-noise-perplexity-v2``, the F3-08 logistic
   nonconformity scorer (``calibrated-lr-v1``), and frozen synthetic Mondrian
   CRC thresholds at ``alpha = 0.10`` and decoupled ``alpha_crit = 0.0075``
   (F3-14), alongside covariate KS/PSI drift against ``drift_reference.json``.
4. Online ACI (F3-05, 10% audit rate) across the 250-case CodiEsp stream to
   measure whether ``alpha_t`` detects the OOD error shift and adapts.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field

from cdi.code.context_rerank import sentence_context
from cdi.code.crosswalk import Crosswalk
from cdi.code.rerank import RERANK_POOL, CodeReranker
from cdi.code.retrieval import CodeIndex
from cdi.conformal.aci import (
    DEFAULT_AUDIT_RATE,
    DEFAULT_GAMMA,
    DEFAULT_WINDOW_DOCUMENTS,
    ACIReport,
    StreamDocument,
    StreamField,
    run_aci,
)
from cdi.conformal.calibrated import (
    CALIBRATED_SCORE_VERSION,
    DEFAULT_FOLD_SEED,
    DEFAULT_FOLDS,
    CalibratedScoreArtifact,
    ScoreRow,
    _auc,
    _brier,
    fit_calibrated_from_run,
)
from cdi.conformal.calibrated import (
    observable_features as calibrated_observable_features,
)
from cdi.conformal.calibration import (
    Decision,
    MondrianCalibration,
    calibrate,
    decision_for,
)
from cdi.conformal.evaluation import DEFAULT_ALPHA, DEFAULT_SEED, ScoredField
from cdi.conformal.fit import calibration_and_samples, load_run
from cdi.conformal.quality import (
    QUALITY_PROXY_VERSION,
    QualityBucket,
    QualitySignals,
    quality_bucket,
    quality_signals,
)
from cdi.conformal.scores import SCORE_VERSION, MondrianStratum, nonconformity_score
from cdi.eval.codesp_coding import RealCodingResult, evaluate_codesp_coding
from cdi.eval.codiesp import CodiEspCase, CodiEspCorpus
from cdi.eval.codiesp_extract import GroundingSummary
from cdi.eval.coding import hierarchy_credit
from cdi.eval.predictions import Variant
from cdi.eval.scoring import FieldInstance
from cdi.extract import (
    CriticalityStratum,
    DocumentExtraction,
    ExtractedField,
    Language,
    Presence,
    ResourceType,
)
from cdi.observe.drift import (
    FEATURES as DRIFT_FEATURES,
)
from cdi.observe.drift import (
    DriftReference,
    kolmogorov_smirnov,
    load_drift_reference,
    observable_features,
    population_stability_index,
)

JSON_REPORT: Final = "codiesp-llm.json"
MARKDOWN_REPORT: Final = "codiesp-llm.md"
DEFAULT_DECOUPLED_ALPHA: Final = 0.0075
DRIFT_ALERT_KS_THRESHOLD: Final = 0.25


def _percentile(values: Sequence[float], q: float) -> float | None:
    """Return linearly interpolated quantile in [0, 1], or ``None`` if empty."""
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return float(ordered[low])
    frac = pos - low
    return float(ordered[low] + (ordered[high] - ordered[low]) * frac)


def _ratio(numerator: float, denominator: float) -> float:
    """Return ``numerator / denominator`` or ``0.0`` on an empty denominator."""
    return numerator / denominator if denominator else 0.0


def _code_block3(code: str) -> str:
    """Return the 3-character ICD-10 category block (prefix before '.')."""
    return code.split(".", maxsplit=1)[0][:3]


def _block3_credit(gold: str, predicted: str | None) -> float:
    """Return 1.0 exact, 0.5 same 3-character ICD-10 block, 0.0 otherwise."""
    if predicted is None:
        return 0.0
    if predicted == gold:
        return 1.0
    if _code_block3(predicted) == _code_block3(gold):
        return 0.5
    return 0.0


def _maximum_matching(
    preds: Sequence[str],
    golds: Sequence[str],
    edge_fn: Any,
) -> tuple[int, list[str], list[str]]:
    """Return maximum-cardinality bipartite matching size and unmatched sides."""
    if not preds or not golds:
        return 0, list(preds), list(golds)
    adj: list[list[int]] = []
    for pred in preds:
        adj.append([j for j, gold in enumerate(golds) if edge_fn(gold, pred)])
    match_gold: list[int] = [-1] * len(golds)

    def _dfs(u: int, visited: list[bool]) -> bool:
        for v in adj[u]:
            if visited[v]:
                continue
            visited[v] = True
            if match_gold[v] == -1 or _dfs(match_gold[v], visited):
                match_gold[v] = u
                return True
        return False

    matched = 0
    for u in range(len(preds)):
        if adj[u] and _dfs(u, [False] * len(golds)):
            matched += 1
    matched_preds = {pred_index for pred_index in match_gold if pred_index != -1}
    matched_golds = {
        gold_index
        for gold_index, pred_index in enumerate(match_gold)
        if pred_index != -1
    }
    rem_preds = [pred for index, pred in enumerate(preds) if index not in matched_preds]
    rem_golds = [gold for index, gold in enumerate(golds) if index not in matched_golds]
    return matched, rem_preds, rem_golds


def _max_half_credit_matching(
    preds: Sequence[str],
    golds: Sequence[str],
    credit_fn: Any,
    *,
    equivalents: Any | None = None,
) -> float:
    """Return optimal 1-to-1 matching credit for {1.0, 0.5, 0.0} code pairs.

    Exact matches (weight 1.0) are paired first because 1.0 >= 0.5 + 0.5, so
    committing an exact pair can never lower the total matching weight. The
    remaining unmatched predictions and gold codes are matched via maximum-
    cardinality bipartite matching over 0.5-credit edges. When a crosswalk is
    supplied, a prediction in a retired gold code's active equivalents counts
    as an exact match.
    """
    if not preds or not golds:
        return 0.0

    def _is_exact(gold: str, pred: str) -> bool:
        if equivalents is not None:
            return pred in equivalents(gold)
        return pred == gold

    exact_matched, rem_preds, rem_golds = _maximum_matching(preds, golds, _is_exact)
    total = float(exact_matched)
    if not rem_preds or not rem_golds:
        return total
    half_matched, _, _ = _maximum_matching(
        rem_preds,
        rem_golds,
        lambda gold, pred: _is_exact(gold, pred) or credit_fn(gold, pred) >= 0.5,
    )
    return total + 0.5 * half_matched


@dataclass(frozen=True, slots=True)
class CodedMention:
    """One extracted present diagnosis mention and its CIE-10-ES coding."""

    document_id: str
    occurrence_index: int
    field: ExtractedField
    mention: str
    retrieval_top1: str | None
    rerank_top1: str | None
    top5_codes: tuple[str, ...]
    exact_correct: bool
    ancestor_correct: bool
    block3_correct: bool


class CodingMetricBlock(BaseModel):
    """Document-level micro/macro P/R/F1 for one gold scope and match rule."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gold_scope: str
    match_mode: str
    documents: int = Field(ge=0)
    documents_with_gold: int = Field(ge=0)
    total_predicted_codes: int = Field(ge=0)
    total_gold_codes: int = Field(ge=0)
    total_matched_credit: float = Field(ge=0.0)
    micro_precision: float = Field(ge=0.0, le=1.0)
    micro_recall: float = Field(ge=0.0, le=1.0)
    micro_f1: float = Field(ge=0.0, le=1.0)
    macro_precision: float = Field(ge=0.0, le=1.0)
    macro_recall: float = Field(ge=0.0, le=1.0)
    macro_f1: float = Field(ge=0.0, le=1.0)


class OracleComparison(BaseModel):
    """Side-by-side reference to FR-02's oracle-mention coding bound."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    annotated_instances: int = Field(ge=0)
    covered_instances: int = Field(ge=0)
    evidenced_instances: int = Field(ge=0)
    oracle_rerank_top1_of_evidenced: float = Field(ge=0.0, le=1.0)
    oracle_end_to_end_recall: float = Field(ge=0.0, le=1.0)


class CodingBenchmarkResult(BaseModel):
    """Complete end-to-end coding results on CodiEsp."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    present_mentions_coded: int = Field(ge=0)
    unique_predicted_codes: int = Field(ge=0)
    predicted_codes_per_doc: float = Field(ge=0.0)
    gold_codes_per_doc: float = Field(ge=0.0)
    covered_gold_codes_per_doc: float = Field(ge=0.0)
    mention_retrieval_top1_exact: float = Field(ge=0.0, le=1.0)
    mention_rerank_top1_exact: float = Field(ge=0.0, le=1.0)
    mention_rerank_top5_exact: float = Field(ge=0.0, le=1.0)
    mention_rerank_top1_ancestor: float = Field(ge=0.0, le=1.0)
    mention_rerank_top1_block3: float = Field(ge=0.0, le=1.0)
    metrics: tuple[CodingMetricBlock, ...]
    oracle_reference: OracleComparison | None = None


def _score_document_set(
    cases: Sequence[CodiEspCase],
    pred_sets: Mapping[str, tuple[str, ...]],
    gold_sets: Mapping[str, tuple[str, ...]],
    *,
    gold_scope: str,
    match_mode: str,
    credit_fn: Any,
    crosswalk: Crosswalk | None = None,
) -> CodingMetricBlock:
    """Compute micro and macro document-level P/R/F1 for one scope and mode."""
    total_credit = 0.0
    total_preds = 0
    total_golds = 0
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    docs_with_gold = 0
    equivalents = crosswalk.equivalents if crosswalk is not None else None

    for case in cases:
        preds = pred_sets.get(case.article_id, ())
        golds = gold_sets.get(case.article_id, ())
        if golds:
            docs_with_gold += 1
        if match_mode == "exact" and crosswalk is None:
            credit = float(len(set(preds) & set(golds)))
        elif match_mode == "exact":
            credit = _max_half_credit_matching(
                preds,
                golds,
                lambda _gold, _pred: 0.0,
                equivalents=equivalents,
            )
        else:
            credit = _max_half_credit_matching(
                preds,
                golds,
                credit_fn,
                equivalents=equivalents,
            )
        total_credit += credit
        total_preds += len(preds)
        total_golds += len(golds)
        p_d = _ratio(credit, len(preds))
        r_d = _ratio(credit, len(golds))
        f1_d = _ratio(2.0 * p_d * r_d, p_d + r_d)
        precisions.append(p_d)
        recalls.append(r_d)
        f1s.append(f1_d)

    micro_p = _ratio(total_credit, total_preds)
    micro_r = _ratio(total_credit, total_golds)
    micro_f1 = _ratio(2.0 * micro_p * micro_r, micro_p + micro_r)
    n_docs = len(cases)
    return CodingMetricBlock(
        gold_scope=gold_scope,
        match_mode=match_mode,
        documents=n_docs,
        documents_with_gold=docs_with_gold,
        total_predicted_codes=total_preds,
        total_gold_codes=total_golds,
        total_matched_credit=round(total_credit, 4),
        micro_precision=micro_p,
        micro_recall=micro_r,
        micro_f1=micro_f1,
        macro_precision=(sum(precisions) / n_docs if n_docs else 0.0),
        macro_recall=(sum(recalls) / n_docs if n_docs else 0.0),
        macro_f1=(sum(f1s) / n_docs if n_docs else 0.0),
    )


def evaluate_codiesp_end_to_end_coding(
    cases: Sequence[CodiEspCase],
    extractions: Mapping[str, DocumentExtraction],
    index: CodeIndex,
    *,
    pool_size: int = RERANK_POOL,
    oracle_result: RealCodingResult | None = None,
    retriever: Any | None = None,
    reranker: Any | None = None,
    crosswalk: Crosswalk | None = None,
    candidate_lookup: Any | None = None,
    selection_overrides: Mapping[tuple[str, int], str | None] | None = None,
) -> tuple[CodingBenchmarkResult, list[CodedMention]]:
    """Code every extracted present diagnosis mention and score document-level P/R/F1."""
    if pool_size <= 0:
        raise ValueError("pool_size must be positive")
    retrieval = retriever if retriever is not None else index
    active_reranker = reranker if reranker is not None else CodeReranker(index)
    coded_mentions: list[CodedMention] = []
    pred_sets: dict[str, tuple[str, ...]] = {}
    gold_all_sets: dict[str, tuple[str, ...]] = {}
    gold_covered_sets: dict[str, tuple[str, ...]] = {}

    ret_top1_hits = 0
    rerank_top1_hits = 0
    rerank_top5_hits = 0
    ancestor_hits = 0
    block3_hits = 0

    for case in cases:
        gold_all = tuple(sorted(set(case.codes)))
        gold_set = set(gold_all)
        gold_all_sets[case.article_id] = gold_all
        gold_covered_sets[case.article_id] = tuple(
            code for code in gold_all if code in index.terminology
        )

        extraction = extractions.get(case.article_id)
        doc_codes: list[str] = []
        if extraction is not None:
            present_fields = sorted(
                (
                    field
                    for field in extraction.fields
                    if field.resource_type is ResourceType.CONDITION
                    and field.field_path == "code"
                    and field.presence is Presence.PRESENT
                    and field.value
                ),
                key=lambda field: field.occurrence_index,
            )
            for field in present_fields:
                mention = field.value or ""
                if field.evidence is not None:
                    context = sentence_context(
                        case.text,
                        field.evidence.start,
                        field.evidence.end,
                    )
                else:
                    context = sentence_context(case.text, None, None)
                if candidate_lookup is not None:
                    candidates = list(
                        candidate_lookup(
                            case.article_id,
                            field.occurrence_index,
                            mention,
                            context,
                        )
                    )
                else:
                    candidates = retrieval.retrieve(mention, k=pool_size)
                ret_top1 = candidates[0].code if candidates else None
                if selection_overrides is not None:
                    rerank_top1 = selection_overrides.get(
                        (case.article_id, field.occurrence_index)
                    )
                    top5 = (rerank_top1,) if rerank_top1 is not None else ()
                else:
                    reranked = active_reranker.rerank(
                        mention, candidates, context=context
                    )
                    rerank_top1 = reranked[0].code if reranked else None
                    top5 = tuple(item.code for item in reranked[:5])
                if rerank_top1 is not None:
                    doc_codes.append(rerank_top1)

                exact_ok = rerank_top1 is not None and rerank_top1 in gold_set
                ancestor_ok = rerank_top1 is not None and any(
                    hierarchy_credit(gold, rerank_top1) >= 0.5 for gold in gold_all
                )
                block3_ok = rerank_top1 is not None and any(
                    _block3_credit(gold, rerank_top1) >= 0.5 for gold in gold_all
                )
                if ret_top1 is not None and ret_top1 in gold_set:
                    ret_top1_hits += 1
                if exact_ok:
                    rerank_top1_hits += 1
                if any(code in gold_set for code in top5):
                    rerank_top5_hits += 1
                if ancestor_ok:
                    ancestor_hits += 1
                if block3_ok:
                    block3_hits += 1

                coded_mentions.append(
                    CodedMention(
                        document_id=case.article_id,
                        occurrence_index=field.occurrence_index,
                        field=field,
                        mention=mention,
                        retrieval_top1=ret_top1,
                        rerank_top1=rerank_top1,
                        top5_codes=top5,
                        exact_correct=exact_ok,
                        ancestor_correct=ancestor_ok,
                        block3_correct=block3_ok,
                    )
                )
        pred_sets[case.article_id] = tuple(dict.fromkeys(doc_codes))

    total_mentions = len(coded_mentions)
    total_preds = sum(len(codes) for codes in pred_sets.values())
    total_gold_all = sum(len(codes) for codes in gold_all_sets.values())
    total_gold_cov = sum(len(codes) for codes in gold_covered_sets.values())
    n_docs = len(cases)

    metrics = (
        _score_document_set(
            cases,
            pred_sets,
            gold_all_sets,
            gold_scope="all",
            match_mode="exact",
            credit_fn=hierarchy_credit,
            crosswalk=crosswalk,
        ),
        _score_document_set(
            cases,
            pred_sets,
            gold_all_sets,
            gold_scope="all",
            match_mode="hierarchy_ancestor",
            credit_fn=hierarchy_credit,
            crosswalk=crosswalk,
        ),
        _score_document_set(
            cases,
            pred_sets,
            gold_all_sets,
            gold_scope="all",
            match_mode="hierarchy_block3",
            credit_fn=_block3_credit,
            crosswalk=crosswalk,
        ),
        _score_document_set(
            cases,
            pred_sets,
            gold_covered_sets,
            gold_scope="es2026_covered",
            match_mode="exact",
            credit_fn=hierarchy_credit,
            crosswalk=crosswalk,
        ),
        _score_document_set(
            cases,
            pred_sets,
            gold_covered_sets,
            gold_scope="es2026_covered",
            match_mode="hierarchy_ancestor",
            credit_fn=hierarchy_credit,
            crosswalk=crosswalk,
        ),
        _score_document_set(
            cases,
            pred_sets,
            gold_covered_sets,
            gold_scope="es2026_covered",
            match_mode="hierarchy_block3",
            credit_fn=_block3_credit,
            crosswalk=crosswalk,
        ),
    )

    oracle_ref = (
        OracleComparison(
            annotated_instances=oracle_result.annotated,
            covered_instances=oracle_result.covered,
            evidenced_instances=oracle_result.evidenced,
            oracle_rerank_top1_of_evidenced=oracle_result.rerank.top1_share,
            oracle_end_to_end_recall=oracle_result.end_to_end,
        )
        if oracle_result is not None
        else None
    )

    summary = CodingBenchmarkResult(
        present_mentions_coded=total_mentions,
        unique_predicted_codes=total_preds,
        predicted_codes_per_doc=(total_preds / n_docs if n_docs else 0.0),
        gold_codes_per_doc=(total_gold_all / n_docs if n_docs else 0.0),
        covered_gold_codes_per_doc=(total_gold_cov / n_docs if n_docs else 0.0),
        mention_retrieval_top1_exact=_ratio(ret_top1_hits, total_mentions),
        mention_rerank_top1_exact=_ratio(rerank_top1_hits, total_mentions),
        mention_rerank_top5_exact=_ratio(rerank_top5_hits, total_mentions),
        mention_rerank_top1_ancestor=_ratio(ancestor_hits, total_mentions),
        mention_rerank_top1_block3=_ratio(block3_hits, total_mentions),
        metrics=metrics,
        oracle_reference=oracle_ref,
    )
    return summary, coded_mentions


class FeatureDriftRow(BaseModel):
    """KS and PSI covariate drift for one observable feature."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    feature: str
    reference_mean: float
    observed_mean: float
    ks: float = Field(ge=0.0, le=1.0)
    psi: float = Field(ge=0.0)
    alert_triggered: bool


class QualityDriftSummary(BaseModel):
    """Quality-proxy distribution and covariate drift against calibration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    quality_proxy: str
    quality_threshold: float
    documents: int = Field(ge=0)
    high_bucket_docs: int = Field(ge=0)
    low_bucket_docs: int = Field(ge=0)
    low_bucket_share: float = Field(ge=0.0, le=1.0)
    quality_score_min: float
    quality_score_median: float
    quality_score_max: float
    mean_ocr_noise: float
    mean_character_noise: float
    mean_perplexity: float
    synthetic_reference_split: str
    synthetic_reference_docs: int = Field(ge=0)
    synthetic_low_bucket_share: float = Field(ge=0.0, le=1.0)
    ks_alert_threshold: float
    features: tuple[FeatureDriftRow, ...]


class OODStratumPolicyRow(BaseModel):
    """Zero-shot Mondrian CRC metrics for one stratum (or pooled)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stratum: str
    threshold: float | None
    fields: int = Field(ge=0)
    raw_correct: int = Field(ge=0)
    raw_accuracy: float | None = None
    accepted: int = Field(ge=0)
    reviewed: int = Field(ge=0)
    review_volume: float | None = None
    accepted_correct: int = Field(ge=0)
    accepted_wrong: int = Field(ge=0)
    coverage: float | None = None
    accepted_error_risk: float | None = None
    accepted_error_loss: float | None = None


class OODPolicyEvaluation(BaseModel):
    """Zero-shot transfer of one frozen synthetic Mondrian policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    policy: str
    score_version: str
    alpha_critical: float = Field(gt=0.0, lt=1.0)
    alpha_non_critical: float = Field(gt=0.0, lt=1.0)
    correctness_mode: str
    thresholds: dict[str, float | None]
    pooled: OODStratumPolicyRow
    strata: tuple[OODStratumPolicyRow, ...]


class ScorerDiagnostics(BaseModel):
    """Zero-shot F3-08 logistic scorer behavior on CodiEsp vs synthetic OOF."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    synthetic_oof: CalibratedScoreArtifact
    ood_mentions: int = Field(ge=0)
    ood_score_min: float | None = None
    ood_score_median: float | None = None
    ood_score_mean: float | None = None
    ood_score_max: float | None = None
    ood_auc_exact: float | None = None
    ood_brier_exact: float | None = None
    ood_auc_ancestor: float | None = None
    ood_brier_ancestor: float | None = None
    ood_auc_block3: float | None = None


class OODConformalResult(BaseModel):
    """All zero-shot OOD Mondrian CRC and drift measurements."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    drift: QualityDriftSummary
    scorer: ScorerDiagnostics
    policies: tuple[OODPolicyEvaluation, ...]


def _measure_quality_drift(
    cases: Sequence[CodiEspCase],
    *,
    quality_threshold: float,
    reference: DriftReference,
) -> tuple[QualityDriftSummary, dict[str, QualitySignals]]:
    """Measure template-free quality buckets and KS/PSI drift vs calibration."""
    signals_by_doc: dict[str, QualitySignals] = {}
    observed: dict[str, list[float]] = {name: [] for name in DRIFT_FEATURES}

    for case in cases:
        sig = quality_signals(case.text, Language.ES)
        signals_by_doc[case.article_id] = sig
        vec = observable_features(
            text=case.text,
            language=Language.ES.value,
            quality_score=sig.score,
            ocr_noise=sig.ocr_noise,
            character_noise=sig.character_noise,
            perplexity=sig.perplexity,
            quality_threshold=quality_threshold,
        ).values()
        for name in DRIFT_FEATURES:
            observed[name].append(vec[name])

    drift_rows: list[FeatureDriftRow] = []
    for name in DRIFT_FEATURES:
        ref_samples = reference.samples(name)
        obs_samples = observed[name]
        ks = kolmogorov_smirnov(ref_samples, obs_samples)
        psi = population_stability_index(ref_samples, obs_samples)
        drift_rows.append(
            FeatureDriftRow(
                feature=name,
                reference_mean=sum(ref_samples) / len(ref_samples),
                observed_mean=(
                    sum(obs_samples) / len(obs_samples) if obs_samples else 0.0
                ),
                ks=ks,
                psi=psi,
                alert_triggered=ks > DRIFT_ALERT_KS_THRESHOLD,
            )
        )

    scores = [sig.score for sig in signals_by_doc.values()]
    low_docs = sum(
        1
        for sig in signals_by_doc.values()
        if quality_bucket(sig.score, quality_threshold) is QualityBucket.LOW
    )
    n_docs = len(cases)
    ref_low = reference.samples("low_bucket")
    summary = QualityDriftSummary(
        quality_proxy=QUALITY_PROXY_VERSION,
        quality_threshold=quality_threshold,
        documents=n_docs,
        high_bucket_docs=n_docs - low_docs,
        low_bucket_docs=low_docs,
        low_bucket_share=_ratio(low_docs, n_docs),
        quality_score_min=min(scores) if scores else 0.0,
        quality_score_median=statistics.median(scores) if scores else 0.0,
        quality_score_max=max(scores) if scores else 0.0,
        mean_ocr_noise=(
            sum(sig.ocr_noise for sig in signals_by_doc.values()) / n_docs
            if n_docs
            else 0.0
        ),
        mean_character_noise=(
            sum(sig.character_noise for sig in signals_by_doc.values()) / n_docs
            if n_docs
            else 0.0
        ),
        mean_perplexity=(
            sum(sig.perplexity for sig in signals_by_doc.values()) / n_docs
            if n_docs
            else 0.0
        ),
        synthetic_reference_split=f"{reference.source_split}/{reference.variant}",
        synthetic_reference_docs=reference.documents,
        synthetic_low_bucket_share=sum(ref_low) / len(ref_low),
        ks_alert_threshold=DRIFT_ALERT_KS_THRESHOLD,
        features=tuple(drift_rows),
    )
    return summary, signals_by_doc


def _summarize_ood_group(
    label: str,
    items: Sequence[tuple[MondrianStratum, float, bool]],
    calibration: MondrianCalibration,
    *,
    threshold: float | None,
) -> OODStratumPolicyRow:
    """Count OOD coverage, review volume and accepted-error risk."""
    fields = len(items)
    raw_correct = sum(1 for _, _, ok in items if ok)
    accepted = 0
    accepted_correct = 0
    for stratum, score, ok in items:
        if decision_for(calibration, stratum, score) is Decision.ACCEPT:
            accepted += 1
            if ok:
                accepted_correct += 1
    reviewed = fields - accepted
    accepted_wrong = accepted - accepted_correct
    return OODStratumPolicyRow(
        stratum=label,
        threshold=threshold,
        fields=fields,
        raw_correct=raw_correct,
        raw_accuracy=_ratio(raw_correct, fields) if fields else None,
        accepted=accepted,
        reviewed=reviewed,
        review_volume=_ratio(reviewed, fields) if fields else None,
        accepted_correct=accepted_correct,
        accepted_wrong=accepted_wrong,
        coverage=_ratio(accepted_correct + reviewed, fields) if fields else None,
        accepted_error_risk=_ratio(accepted_wrong, accepted) if accepted else None,
        accepted_error_loss=_ratio(accepted_wrong, fields) if fields else None,
    )


def _evaluate_policy(
    policy: str,
    calibration: MondrianCalibration,
    items_by_mode: Mapping[str, Sequence[tuple[MondrianStratum, float, bool]]],
    *,
    correctness_mode: str,
) -> OODPolicyEvaluation:
    """Evaluate one frozen synthetic MondrianCalibration on OOD CodiEsp items."""
    items = items_by_mode[correctness_mode]
    thresholds = {row.label: row.threshold for row in calibration.strata}
    strata_rows: list[OODStratumPolicyRow] = []
    for quality in QualityBucket:
        stratum = MondrianStratum(
            quality=quality, criticality=CriticalityStratum.CRITICAL
        )
        group = [item for item in items if item[0] == stratum]
        strata_rows.append(
            _summarize_ood_group(
                stratum.label,
                group,
                calibration,
                threshold=thresholds[stratum.label],
            )
        )
    return OODPolicyEvaluation(
        policy=policy,
        score_version=calibration.score_version,
        alpha_critical=calibration.alpha,
        alpha_non_critical=(
            calibration.non_critical_alpha
            if calibration.non_critical_alpha is not None
            else calibration.alpha
        ),
        correctness_mode=correctness_mode,
        thresholds=thresholds,
        pooled=_summarize_ood_group(
            "pooled (Condition.code)",
            items,
            calibration,
            threshold=None,
        ),
        strata=tuple(strata_rows),
    )


def evaluate_codiesp_ood_conformal(
    cases: Sequence[CodiEspCase],
    coded_mentions: Sequence[CodedMention],
    *,
    calibration_split_dir: Path,
    calibration_predictions: Path,
    alpha: float = DEFAULT_ALPHA,
    decoupled_alpha: float = DEFAULT_DECOUPLED_ALPHA,
    folds: int = DEFAULT_FOLDS,
    fold_seed: int = DEFAULT_FOLD_SEED,
    drift_reference: DriftReference | None = None,
) -> tuple[
    OODConformalResult,
    dict[str, list[StreamDocument]],
    dict[MondrianStratum, list[Any]],
    MondrianCalibration,
]:
    """Fit frozen synthetic calibration & logistic scorer and apply zero-shot to CodiEsp."""
    cal_gt, cal_run, cal_preds = load_run(
        calibration_split_dir, calibration_predictions
    )
    base_cal, heuristic_samples = calibration_and_samples(
        cal_gt, cal_run, cal_preds, alpha=alpha
    )
    cal_score, calibrated_samples = fit_calibrated_from_run(
        cal_gt,
        cal_preds,
        quality_threshold=base_cal.quality_threshold,
        folds=folds,
        fold_seed=fold_seed,
    )

    reference = (
        drift_reference if drift_reference is not None else load_drift_reference()
    )
    drift, signals_by_doc = _measure_quality_drift(
        cases,
        quality_threshold=base_cal.quality_threshold,
        reference=reference,
    )

    case_by_id = {case.article_id: case for case in cases}
    score_rows: list[ScoreRow] = []
    heur_scores: list[float] = []
    strata_list: list[MondrianStratum] = []
    for item in coded_mentions:
        case = case_by_id[item.document_id]
        sig = signals_by_doc[item.document_id]
        bucket = quality_bucket(sig.score, base_cal.quality_threshold)
        stratum = MondrianStratum(
            quality=bucket, criticality=CriticalityStratum.CRITICAL
        )
        heur = nonconformity_score(item.field, quality=sig.score)
        sf = ScoredField(
            document_id=item.document_id,
            patient_id=item.document_id,
            document_language=Language.ES,
            variant=Variant.DEGRADED,
            stratum=stratum,
            signals=sig,
            text=case.text,
            score=heur,
            label=None,
            claim=item.field,
            failed=False,
        )
        obs = calibrated_observable_features(sf)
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
                features=obs,
                score=heur,
            )
        )
        heur_scores.append(heur)
        strata_list.append(stratum)

    lr_scores = cal_score.score(score_rows)
    exact_labels = [item.exact_correct for item in coded_mentions]
    ancestor_labels = [item.ancestor_correct for item in coded_mentions]
    block3_labels = [item.block3_correct for item in coded_mentions]

    scorer_diag = ScorerDiagnostics(
        synthetic_oof=cal_score.artifact,
        ood_mentions=len(coded_mentions),
        ood_score_min=min(lr_scores) if lr_scores else None,
        ood_score_median=statistics.median(lr_scores) if lr_scores else None,
        ood_score_mean=(sum(lr_scores) / len(lr_scores) if lr_scores else None),
        ood_score_max=max(lr_scores) if lr_scores else None,
        ood_auc_exact=_auc(lr_scores, exact_labels) if lr_scores else None,
        ood_brier_exact=_brier(lr_scores, exact_labels) if lr_scores else None,
        ood_auc_ancestor=_auc(lr_scores, ancestor_labels) if lr_scores else None,
        ood_brier_ancestor=_brier(lr_scores, ancestor_labels) if lr_scores else None,
        ood_auc_block3=_auc(lr_scores, block3_labels) if lr_scores else None,
    )

    cal_lr_uniform = calibrate(
        calibrated_samples,
        alpha=alpha,
        non_critical_alpha=None,
        quality_threshold=base_cal.quality_threshold,
        calibration_split=base_cal.calibration_split,
        calibration_run=base_cal.calibration_run,
        calibration_documents=base_cal.calibration_documents,
        quality_proxy=base_cal.quality_proxy,
        score_version=CALIBRATED_SCORE_VERSION,
    )
    cal_lr_decoupled = calibrate(
        calibrated_samples,
        alpha=decoupled_alpha,
        non_critical_alpha=alpha,
        quality_threshold=base_cal.quality_threshold,
        calibration_split=base_cal.calibration_split,
        calibration_run=base_cal.calibration_run,
        calibration_documents=base_cal.calibration_documents,
        quality_proxy=base_cal.quality_proxy,
        score_version=CALIBRATED_SCORE_VERSION,
    )
    cal_heur_uniform = calibrate(
        heuristic_samples,
        alpha=alpha,
        non_critical_alpha=None,
        quality_threshold=base_cal.quality_threshold,
        calibration_split=base_cal.calibration_split,
        calibration_run=base_cal.calibration_run,
        calibration_documents=base_cal.calibration_documents,
        quality_proxy=base_cal.quality_proxy,
        score_version=SCORE_VERSION,
    )

    lr_items_by_mode: dict[str, list[tuple[MondrianStratum, float, bool]]] = {
        "exact": list(zip(strata_list, lr_scores, exact_labels, strict=True)),
        "hierarchy_ancestor": list(
            zip(strata_list, lr_scores, ancestor_labels, strict=True)
        ),
        "hierarchy_block3": list(
            zip(strata_list, lr_scores, block3_labels, strict=True)
        ),
    }
    heur_items_by_mode: dict[str, list[tuple[MondrianStratum, float, bool]]] = {
        "exact": list(zip(strata_list, heur_scores, exact_labels, strict=True)),
        "hierarchy_ancestor": list(
            zip(strata_list, heur_scores, ancestor_labels, strict=True)
        ),
        "hierarchy_block3": list(
            zip(strata_list, heur_scores, block3_labels, strict=True)
        ),
    }

    policies: list[OODPolicyEvaluation] = []
    for mode in ("exact", "hierarchy_ancestor", "hierarchy_block3"):
        policies.append(
            _evaluate_policy(
                f"calibrated-lr-v1 (alpha={alpha:g})",
                cal_lr_uniform,
                lr_items_by_mode,
                correctness_mode=mode,
            )
        )
        policies.append(
            _evaluate_policy(
                f"decoupled calibrated-lr-v1 (alpha_crit={decoupled_alpha:g})",
                cal_lr_decoupled,
                lr_items_by_mode,
                correctness_mode=mode,
            )
        )
        policies.append(
            _evaluate_policy(
                f"heuristic-v1 (alpha={alpha:g})",
                cal_heur_uniform,
                heur_items_by_mode,
                correctness_mode=mode,
            )
        )

    stream_docs_by_mode: dict[str, list[StreamDocument]] = {}
    for mode in ("exact", "hierarchy_ancestor", "hierarchy_block3"):
        by_doc: dict[str, list[StreamField]] = defaultdict(list)
        for item, stratum, score in zip(
            coded_mentions, strata_list, lr_scores, strict=True
        ):
            ok = (
                item.exact_correct
                if mode == "exact"
                else (
                    item.ancestor_correct
                    if mode == "hierarchy_ancestor"
                    else item.block3_correct
                )
            )
            by_doc[item.document_id].append(
                StreamField(stratum=stratum, score=score, correct=ok)
            )
        stream_docs_by_mode[mode] = [
            StreamDocument(
                document_id=case.article_id,
                fields=tuple(by_doc[case.article_id]),
            )
            for case in cases
        ]

    result = OODConformalResult(
        drift=drift,
        scorer=scorer_diag,
        policies=tuple(policies),
    )
    return result, stream_docs_by_mode, calibrated_samples, cal_lr_uniform


class ACISummaryRow(BaseModel):
    """Compact summary of one ACI OOD run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    correctness_mode: str
    epochs: int = Field(ge=1)
    initial_alpha: float
    final_alpha: float
    target_coverage: float
    cumulative_coverage: float | None
    long_run_coverage: float | None
    minimum_window_coverage: float | None
    review_volume: float | None
    meets_target: bool | None
    report: ACIReport


def evaluate_codiesp_aci(
    stream_docs_by_mode: Mapping[str, Sequence[StreamDocument]],
    calibrated_samples: Mapping[MondrianStratum, Sequence[Any]],
    cal_lr_uniform: MondrianCalibration,
    *,
    split: str,
    run_id: str,
    alpha: float = DEFAULT_ALPHA,
    gamma: float = DEFAULT_GAMMA,
    audit_rate: float = DEFAULT_AUDIT_RATE,
    window_documents: int = DEFAULT_WINDOW_DOCUMENTS,
    seed: int = DEFAULT_SEED,
) -> tuple[ACISummaryRow, ...]:
    """Run F3-05 online ACI across the CodiEsp stream for exact & hierarchy credit."""
    runs: list[ACISummaryRow] = []
    configs = (
        ("exact", 1),
        ("hierarchy_ancestor", 1),
        ("hierarchy_block3", 1),
        ("exact", 5),
        ("hierarchy_ancestor", 5),
    )
    for mode, epochs in configs:
        docs = stream_docs_by_mode[mode]
        report = run_aci(
            docs,
            calibrated_samples,
            alpha=alpha,
            gamma=gamma,
            audit_rate=audit_rate,
            window_documents=window_documents,
            epochs=epochs,
            seed=seed,
            variant=f"codiesp-{mode}",
            calibration_split=cal_lr_uniform.calibration_split,
            calibration_run=cal_lr_uniform.calibration_run,
            evaluation_split=f"codiesp-{split}",
            evaluation_run=run_id,
            quality_threshold=cal_lr_uniform.quality_threshold,
            quality_proxy=cal_lr_uniform.quality_proxy,
            score_version=cal_lr_uniform.score_version,
        )
        total_escalated = sum(row.escalated for row in report.strata)
        total_fields = sum(row.fields for row in report.strata)
        runs.append(
            ACISummaryRow(
                correctness_mode=mode,
                epochs=epochs,
                initial_alpha=alpha,
                final_alpha=report.final_alpha,
                target_coverage=report.target_coverage,
                cumulative_coverage=report.cumulative_coverage,
                long_run_coverage=report.long_run_coverage,
                minimum_window_coverage=report.minimum_window_coverage,
                review_volume=(
                    _ratio(total_escalated, total_fields) if total_fields else None
                ),
                meets_target=report.meets_target,
                report=report,
            )
        )
    return tuple(runs)


class ExtractionLatencyCostSummary(BaseModel):
    """Latency, token, and cost summary extracted from ``costs.json``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    calls: int = Field(ge=0)
    live_calls: int = Field(ge=0)
    cache_hit_calls: int = Field(ge=0)
    failed_calls: int = Field(ge=0)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: float | None = None
    cost_eur: float | None = None
    mean_call_ms: float | None = None
    p50_call_ms: float | None = None
    p95_call_ms: float | None = None
    total_wall_seconds: float | None = None


class CodiEspLLMReport(BaseModel):
    """Full end-to-end FR-14 OOD report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    split: str
    run_id: str
    documents: int = Field(ge=0)
    corpus_digest: str
    grounding: GroundingSummary
    usage: ExtractionLatencyCostSummary
    coding: CodingBenchmarkResult
    conformal: OODConformalResult
    aci: tuple[ACISummaryRow, ...]


def summarize_usage(
    costs_payload: Mapping[str, Any],
    *,
    model: str,
    total_wall_seconds: float | None = None,
) -> ExtractionLatencyCostSummary:
    """Summarize cost, tokens, and provider call latency from ``costs.json``."""
    totals = costs_payload.get("totals", {})
    calls = costs_payload.get("calls", [])
    live_ms = [
        float(row["milliseconds"])
        for row in calls
        if not row.get("cache_hit") and row.get("milliseconds") is not None
    ]
    return ExtractionLatencyCostSummary(
        model=model,
        calls=int(totals.get("calls", 0)),
        live_calls=int(totals.get("live_calls", 0)),
        cache_hit_calls=int(totals.get("cache_hit_calls", 0)),
        failed_calls=int(totals.get("failed_calls", 0)),
        prompt_tokens=totals.get("prompt_tokens"),
        completion_tokens=totals.get("completion_tokens"),
        total_tokens=totals.get("total_tokens"),
        cost_usd=totals.get("cost_usd"),
        cost_eur=totals.get("cost_eur"),
        mean_call_ms=(sum(live_ms) / len(live_ms) if live_ms else None),
        p50_call_ms=_percentile(live_ms, 0.50),
        p95_call_ms=_percentile(live_ms, 0.95),
        total_wall_seconds=total_wall_seconds,
    )


def evaluate_codiesp_llm(
    corpus: CodiEspCorpus,
    split_name: str,
    extractions: Mapping[str, DocumentExtraction],
    grounding: GroundingSummary,
    costs_payload: Mapping[str, Any],
    index: CodeIndex,
    *,
    run_id: str,
    model: str,
    calibration_split_dir: Path,
    calibration_predictions: Path,
    pool_size: int = RERANK_POOL,
    alpha: float = DEFAULT_ALPHA,
    decoupled_alpha: float = DEFAULT_DECOUPLED_ALPHA,
    gamma: float = DEFAULT_GAMMA,
    audit_rate: float = DEFAULT_AUDIT_RATE,
    window_documents: int = DEFAULT_WINDOW_DOCUMENTS,
    seed: int = DEFAULT_SEED,
    total_wall_seconds: float | None = None,
    include_oracle: bool = True,
    drift_reference: DriftReference | None = None,
    cases: Sequence[CodiEspCase] | None = None,
) -> CodiEspLLMReport:
    """Run all 4 FR-14 measurement pillars from extractions + local artifacts."""
    selected_cases = (
        list(cases) if cases is not None else list(corpus.for_split(split_name))
    )
    oracle = (
        evaluate_codesp_coding(index, corpus, split_name, pool_size=pool_size)
        if include_oracle
        else None
    )
    coding, coded_mentions = evaluate_codiesp_end_to_end_coding(
        selected_cases,
        extractions,
        index,
        pool_size=pool_size,
        oracle_result=oracle,
    )
    conformal, stream_docs, cal_samples, cal_lr_uniform = (
        evaluate_codiesp_ood_conformal(
            selected_cases,
            coded_mentions,
            calibration_split_dir=calibration_split_dir,
            calibration_predictions=calibration_predictions,
            alpha=alpha,
            decoupled_alpha=decoupled_alpha,
            drift_reference=drift_reference,
        )
    )
    aci_rows = evaluate_codiesp_aci(
        stream_docs,
        cal_samples,
        cal_lr_uniform,
        split=split_name,
        run_id=run_id,
        alpha=alpha,
        gamma=gamma,
        audit_rate=audit_rate,
        window_documents=window_documents,
        seed=seed,
    )
    usage = summarize_usage(
        costs_payload,
        model=model,
        total_wall_seconds=total_wall_seconds,
    )
    return CodiEspLLMReport(
        split=split_name,
        run_id=run_id,
        documents=len(selected_cases),
        corpus_digest=corpus.digest(),
        grounding=grounding,
        usage=usage,
        coding=coding,
        conformal=conformal,
        aci=aci_rows,
    )


def _pct(value: float | None, decimals: int = 1) -> str:
    """Format a 0..1 share as a percentage, or an em dash."""
    if value is None:
        return "—"
    return f"{value * 100:.{decimals}f} %"


def render_markdown(report: CodiEspLLMReport) -> str:
    """Render the full FR-14 CodiEsp LLM OOD benchmark report in Markdown."""
    g = report.grounding
    u = report.usage
    c = report.coding
    d = report.conformal.drift
    s = report.conformal.scorer

    cost_str = (
        "EUR 0.0000 (replay)"
        if u.live_calls == 0
        else (f"EUR {u.cost_eur:.4f}" if u.cost_eur is not None else "unknown")
    )
    lat_str = (
        f"{u.mean_call_ms:.0f} ms mean / {u.p50_call_ms:.0f} ms p50 / {u.p95_call_ms:.0f} ms p95"
        if u.mean_call_ms is not None
        else "0 ms (cache replay)"
    )

    lines = [
        f"# CodiEsp end-to-end LLM + OOD conformal benchmark ({report.split})",
        "",
        f"- Run: `{report.run_id}` | Model: `{u.model}` | Documents: {report.documents}",
        f"- Corpus digest: `{report.corpus_digest}`",
        "",
        "## 1. LLM extraction & verbatim grounding",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Schema-valid (final / attempt 0) | {g.valid_documents}/{g.documents} ({_pct(g.valid_rate)}) / {g.valid_first_attempt}/{g.documents} ({_pct(_ratio(g.valid_first_attempt, g.documents))}) |",
        f"| Retries / failed | {g.recovered_by_retry} recovered / {g.failed_documents} failed |",
        f"| Calls (live / cache hits) | {u.calls} ({u.live_calls} live / {u.cache_hit_calls} cache hits) |",
        f"| Tokens (prompt + completion) | {u.prompt_tokens} + {u.completion_tokens} = {u.total_tokens} |",
        f"| Cost | {cost_str} |",
        f"| Provider call latency | {lat_str} |",
        f"| Extracted mentions (present / negated) | {g.extracted_mentions} ({g.mentions_per_doc:.2f}/doc: {g.present_mentions} present, {g.negated_mentions} negated) |",
        f"| Attempt-0 raw groundedness / unsupported | {_pct(g.attempt0_groundedness)} / {_pct(g.attempt0_unsupported_rate)} ({g.raw_unsupported_attempt0}/{g.raw_claims_attempt0}) |",
        f"| Dropped ungrounded mentions (documents) | {g.dropped_ungrounded_mentions} ({g.documents_with_dropped_mentions} docs) |",
        f"| Final enforced verbatim groundedness | {_pct(g.final_groundedness)} ({g.final_grounded_claims}/{g.final_grounded_claims + g.final_unsupported_claims}) |",
        "",
        "## 2. End-to-end CIE-10-ES coding (no oracle localiser)",
        "",
        f"- Present mentions coded: {c.present_mentions_coded} ({c.unique_predicted_codes} unique doc-level codes, {c.predicted_codes_per_doc:.2f}/doc vs {c.gold_codes_per_doc:.2f} gold/doc and {c.covered_gold_codes_per_doc:.2f} ES2026-covered/doc)",
        f"- Mention-level coding (vs doc gold): retrieval top-1 {_pct(c.mention_retrieval_top1_exact)}, rerank top-1 {_pct(c.mention_rerank_top1_exact)} (top-5 {_pct(c.mention_rerank_top5_exact)}), ancestor {_pct(c.mention_rerank_top1_ancestor)}, 3-char block {_pct(c.mention_rerank_top1_block3)}",
        "",
        "| Gold scope | Match mode | Micro P | Micro R | Micro F1 | Macro P | Macro R | Macro F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in c.metrics:
        lines.append(
            f"| {row.gold_scope} | {row.match_mode} | {_pct(row.micro_precision)} | "
            f"{_pct(row.micro_recall)} | {_pct(row.micro_f1)} | "
            f"{_pct(row.macro_precision)} | {_pct(row.macro_recall)} | {_pct(row.macro_f1)} |"
        )
    if c.oracle_reference is not None:
        o = c.oracle_reference
        lines.extend(
            [
                "",
                f"FR-02 oracle-mention bound (for reference): {o.covered_instances}/{o.annotated_instances} covered, {o.evidenced_instances} evidenced, rerank top-1 of evidenced {_pct(o.oracle_rerank_top1_of_evidenced)}, end-to-end recall {_pct(o.oracle_end_to_end_recall)}.",
            ]
        )

    lines.extend(
        [
            "",
            "## 3. Zero-shot OOD Mondrian CRC & covariate drift",
            "",
            f"- Quality proxy `{d.quality_proxy}` (cutoff {d.quality_threshold:.3f}): {d.low_bucket_docs}/{d.documents} ({_pct(d.low_bucket_share)}) low-quality bucket vs {_pct(d.synthetic_low_bucket_share)} in synthetic `{d.synthetic_reference_split}`; mean OCR noise {d.mean_ocr_noise:.3f}, character noise {d.mean_character_noise:.3f}, perplexity {d.mean_perplexity:.3f}; quality score median {d.quality_score_median:.3f} [{d.quality_score_min:.3f}, {d.quality_score_max:.3f}].",
            f"- F3-08 `calibrated-lr-v1`: synthetic OOF AUC {s.synthetic_oof.auc:.3f} (Brier {s.synthetic_oof.brier:.3f}) -> OOD CodiEsp AUC exact {s.ood_auc_exact:.3f} / ancestor {s.ood_auc_ancestor:.3f} (Brier exact {s.ood_brier_exact:.3f}); score mean {s.ood_score_mean:.3f}, median {s.ood_score_median:.3f}."
            if s.ood_auc_exact is not None
            and s.ood_auc_ancestor is not None
            and s.ood_brier_exact is not None
            and s.ood_score_mean is not None
            and s.ood_score_median is not None
            else "- F3-08 `calibrated-lr-v1`: no mentions scored.",
            "",
            "### Covariate drift vs synthetic calibration reference",
            "",
            "| Feature | Ref mean | OOD mean | KS | PSI | Alert (KS > 0.25) |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for feat in d.features:
        lines.append(
            f"| {feat.feature} | {feat.reference_mean:.3f} | {feat.observed_mean:.3f} | "
            f"{feat.ks:.3f} | {feat.psi:.3f} | {'FIRING' if feat.alert_triggered else 'ok'} |"
        )

    lines.extend(
        [
            "",
            "### Zero-shot frozen Mondrian CRC transfer (pooled Condition.code)",
            "",
            "| Policy | Correctness | Fields | Raw acc. | Review vol. | Coverage | Accepted-error risk | Accepted loss |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for pol in report.conformal.policies:
        p = pol.pooled
        lines.append(
            f"| {pol.policy} | {pol.correctness_mode} | {p.fields} | "
            f"{_pct(p.raw_accuracy)} | {_pct(p.review_volume)} | {_pct(p.coverage)} | "
            f"{_pct(p.accepted_error_risk)} | {_pct(p.accepted_error_loss)} |"
        )

    lines.extend(
        [
            "",
            "## 4. Online ACI under real OOD shift (10% audit rate)",
            "",
            "| Correctness | Epochs | Init alpha | Final alpha | Cumulative cov. | Long-run cov. | Min window | Review vol. | Target (90%) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in report.aci:
        verdict = (
            "n/a"
            if row.meets_target is None
            else ("pass" if row.meets_target else "FAIL")
        )
        lines.append(
            f"| {row.correctness_mode} | {row.epochs} | {row.initial_alpha:.3f} | "
            f"{row.final_alpha:.4f} | {_pct(row.cumulative_coverage)} | "
            f"{_pct(row.long_run_coverage)} | {_pct(row.minimum_window_coverage)} | "
            f"{_pct(row.review_volume)} | {verdict} |"
        )
    return "\n".join(lines) + "\n"


def write_codesp_llm_report(
    report: CodiEspLLMReport,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Write deterministic JSON and Markdown FR-14 reports to ``out_dir``."""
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
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path


__all__ = [
    "DEFAULT_DECOUPLED_ALPHA",
    "DRIFT_ALERT_KS_THRESHOLD",
    "JSON_REPORT",
    "MARKDOWN_REPORT",
    "ACISummaryRow",
    "CodedMention",
    "CodiEspLLMReport",
    "CodingBenchmarkResult",
    "CodingMetricBlock",
    "ExtractionLatencyCostSummary",
    "FeatureDriftRow",
    "OODConformalResult",
    "OODPolicyEvaluation",
    "OODStratumPolicyRow",
    "OracleComparison",
    "QualityDriftSummary",
    "ScorerDiagnostics",
    "evaluate_codiesp_aci",
    "evaluate_codiesp_end_to_end_coding",
    "evaluate_codiesp_llm",
    "evaluate_codiesp_ood_conformal",
    "render_markdown",
    "summarize_usage",
    "write_codesp_llm_report",
]
