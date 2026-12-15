"""CodiEsp end-to-end ablation: BM25 -> crosswalk -> hybrid/ONNX -> LLM rerank.

Runs the same extracted mentions through each coding configuration:

1. ``baseline`` — FR-14 BM25 + lexical reranker, no crosswalk.
2. ``baseline_crosswalk`` — adds the 2020<->2026 retired-code crosswalk.
3. ``hybrid_retrieval`` — BM25 + dense RRF retrieval, lexical reranker.
4. ``hybrid_retrieval_crosswalk`` — hybrid retrieval + crosswalk.
5. ``full`` — adds the contextual ONNX cross-encoder signal.
6. ``full_llm_rerank`` — batched contextual LLM selection from the
   context-expanded candidate pool (when an LLM run is supplied).

Every configuration is scored with the FR-14 document-level micro/macro P/R/F1
contract. Paired document bootstrap intervals resample the 250 CodiEsp case
reports (same draw for baseline and variant), so the reported delta and CI
respect within-document correlation. Candidate-pool recall@20/@50 is measured
explicitly beside the ablation so the reranker ceiling is visible.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from cdi.code.context_rerank import sentence_context
from cdi.code.crosswalk import Crosswalk
from cdi.code.hybrid import context_retrieval_query
from cdi.code.retrieval import Candidate, CodeIndex
from cdi.eval.codiesp import CodiEspCase
from cdi.eval.codiesp_llm import (
    CodedMention,
    CodingBenchmarkResult,
    _block3_credit,
    _max_half_credit_matching,
    _ratio,
    evaluate_codiesp_end_to_end_coding,
)
from cdi.eval.codiesp_llm_rerank import LLMRerankResult
from cdi.eval.coding import hierarchy_credit
from cdi.extract import DocumentExtraction, Presence, ResourceType

DEFAULT_BOOTSTRAP_RESAMPLES: Final = 2000
DEFAULT_BOOTSTRAP_SEED: Final = 20260101
DEFAULT_BOOTSTRAP_CONFIDENCE: Final = 0.95
JSON_REPORT: Final = "codiesp-hybrid.json"
MARKDOWN_REPORT: Final = "codiesp-hybrid.md"

SCOPES: Final = (
    ("all", "exact"),
    ("all", "hierarchy_ancestor"),
    ("all", "hierarchy_block3"),
    ("es2026_covered", "exact"),
)


class CrosswalkRecovery(BaseModel):
    """How much of the CodiEsp vintage gap the crosswalk resolves."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    annotated_instances: int = Field(ge=0)
    active_covered_instances: int = Field(ge=0)
    retired_instances: int = Field(ge=0)
    resolved_retired_instances: int = Field(ge=0)
    unresolved_retired_instances: int = Field(ge=0)
    active_coverage: float = Field(ge=0.0, le=1.0)
    crosswalk_coverage: float = Field(ge=0.0, le=1.0)
    vintage_gap_instances: int = Field(ge=0)
    vintage_gap_recovered_share: float = Field(ge=0.0, le=1.0)


class CandidateRecallSummary(BaseModel):
    """Candidate-pool recall@20/@50 for mention, sentence and union queries."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mentions: int = Field(ge=0)
    gold_mode: str
    mention_recall_at_20: float = Field(ge=0.0, le=1.0)
    mention_recall_at_50: float = Field(ge=0.0, le=1.0)
    context_recall_at_20: float = Field(ge=0.0, le=1.0)
    context_recall_at_50: float = Field(ge=0.0, le=1.0)
    union_recall_at_20: float = Field(ge=0.0, le=1.0)
    union_recall_at_50: float = Field(ge=0.0, le=1.0)
    llm_pool_recall: float = Field(ge=0.0, le=1.0)
    llm_pool_mean_candidates: float = Field(ge=0.0)
    pool_per_query: int = Field(ge=1)
    max_candidates: int = Field(ge=1)


class LLMRerankSummary(BaseModel):
    """Deterministic summary of the batched contextual LLM rerank run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    model: str
    prompt_version: str
    schema_name: str
    documents: int = Field(ge=0)
    calls: int = Field(ge=0)
    mentions: int = Field(ge=0)
    selected_mentions: int = Field(ge=0)
    null_selections: int = Field(ge=0)
    invalid_choices: int = Field(ge=0)
    missing_selections: int = Field(ge=0)
    failed_documents: int = Field(ge=0)
    pool_per_query: int = Field(ge=1)
    max_candidates: int = Field(ge=1)
    mean_candidates: float = Field(ge=0.0)


class CodingStageSummary(BaseModel):
    """One coding configuration and its FR-14 document metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    retriever: str
    reranker: str
    crosswalk: bool
    result: CodingBenchmarkResult


class PairedBootstrapRow(BaseModel):
    """Paired document bootstrap comparison of one stage against FR-14."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: str
    gold_scope: str
    match_mode: str
    baseline_micro_f1: float = Field(ge=0.0, le=1.0)
    stage_micro_f1: float = Field(ge=0.0, le=1.0)
    delta_micro_f1: float
    delta_micro_f1_ci_low: float
    delta_micro_f1_ci_high: float
    baseline_macro_f1: float = Field(ge=0.0, le=1.0)
    stage_macro_f1: float = Field(ge=0.0, le=1.0)
    delta_macro_f1: float
    delta_macro_f1_ci_low: float
    delta_macro_f1_ci_high: float
    p_delta_le_zero: float = Field(ge=0.0, le=1.0)


class HybridCodingReport(BaseModel):
    """Complete offline ablation report for CodiEsp hybrid coding."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    split: str
    documents: int = Field(ge=0)
    resamples: int = Field(ge=1)
    seed: int
    confidence: float = Field(gt=0.0, lt=1.0)
    crosswalk: CrosswalkRecovery
    candidate_recall: CandidateRecallSummary
    llm_rerank: LLMRerankSummary | None = None
    stages: tuple[CodingStageSummary, ...]
    paired_bootstrap: tuple[PairedBootstrapRow, ...]


@dataclass(frozen=True, slots=True)
class StageEvaluation:
    """Internal stage output carrying predictions for paired resampling."""

    summary: CodingStageSummary
    coded_mentions: tuple[CodedMention, ...]
    crosswalk: Crosswalk | None


def _coded_document_predictions(
    coded_mentions: Sequence[CodedMention],
) -> dict[str, tuple[str, ...]]:
    by_doc: dict[str, list[str]] = defaultdict(list)
    for item in coded_mentions:
        if item.rerank_top1 is not None:
            by_doc[item.document_id].append(item.rerank_top1)
    return {
        document_id: tuple(dict.fromkeys(codes))
        for document_id, codes in by_doc.items()
    }


def _document_rows(
    cases: Sequence[CodiEspCase],
    coded_mentions: Sequence[CodedMention],
    index: CodeIndex,
    *,
    gold_scope: str,
    match_mode: str,
    crosswalk: Crosswalk | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-document credit, prediction count and gold count."""
    pred_sets = _coded_document_predictions(coded_mentions)
    credit = np.zeros(len(cases), dtype=np.float64)
    preds = np.zeros(len(cases), dtype=np.float64)
    golds = np.zeros(len(cases), dtype=np.float64)
    equivalents = crosswalk.equivalents if crosswalk is not None else None
    for position, case in enumerate(cases):
        doc_preds = pred_sets.get(case.article_id, ())
        gold_all = tuple(sorted(set(case.codes)))
        if gold_scope == "all":
            doc_golds = gold_all
        else:
            doc_golds = tuple(code for code in gold_all if code in index.terminology)
        if match_mode == "exact" and crosswalk is None:
            doc_credit = float(len(set(doc_preds) & set(doc_golds)))
        else:
            credit_fn = (
                (lambda _gold, _pred: 0.0)
                if match_mode == "exact"
                else (
                    hierarchy_credit
                    if match_mode == "hierarchy_ancestor"
                    else _block3_credit
                )
            )
            doc_credit = _max_half_credit_matching(
                doc_preds,
                doc_golds,
                credit_fn,
                equivalents=equivalents,
            )
        credit[position] = doc_credit
        preds[position] = len(doc_preds)
        golds[position] = len(doc_golds)
    return credit, preds, golds


def _f1(credit: np.ndarray, preds: np.ndarray, golds: np.ndarray) -> np.ndarray:
    denominator = preds + golds
    safe = np.where(denominator > 0, denominator, 1.0)
    return np.where(denominator > 0, 2.0 * credit / safe, 0.0)


def _bootstrap_indices(
    documents: int,
    resamples: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, documents, size=(resamples, documents))


def _paired_row(
    stage: str,
    gold_scope: str,
    match_mode: str,
    baseline_arrays: Mapping[str, np.ndarray],
    stage_arrays: Mapping[str, np.ndarray],
    samples: np.ndarray,
    *,
    confidence: float,
) -> PairedBootstrapRow:
    base_credit, base_preds, base_golds = (
        baseline_arrays["credit"],
        baseline_arrays["preds"],
        baseline_arrays["golds"],
    )
    cand_credit, cand_preds, cand_golds = (
        stage_arrays["credit"],
        stage_arrays["preds"],
        stage_arrays["golds"],
    )
    base_point_micro = float(
        _f1(
            np.asarray([base_credit.sum()]),
            np.asarray([base_preds.sum()]),
            np.asarray([base_golds.sum()]),
        )[0]
    )
    cand_point_micro = float(
        _f1(
            np.asarray([cand_credit.sum()]),
            np.asarray([cand_preds.sum()]),
            np.asarray([cand_golds.sum()]),
        )[0]
    )
    base_point_macro = float(_f1(base_credit, base_preds, base_golds).mean())
    cand_point_macro = float(_f1(cand_credit, cand_preds, cand_golds).mean())
    base_micro_samples = _f1(
        base_credit[samples].sum(axis=1),
        base_preds[samples].sum(axis=1),
        base_golds[samples].sum(axis=1),
    )
    cand_micro_samples = _f1(
        cand_credit[samples].sum(axis=1),
        cand_preds[samples].sum(axis=1),
        cand_golds[samples].sum(axis=1),
    )
    base_macro_samples = _f1(
        base_credit[samples], base_preds[samples], base_golds[samples]
    ).mean(axis=1)
    cand_macro_samples = _f1(
        cand_credit[samples], cand_preds[samples], cand_golds[samples]
    ).mean(axis=1)
    micro_delta = cand_micro_samples - base_micro_samples
    macro_delta = cand_macro_samples - base_macro_samples
    alpha = (1.0 - confidence) / 2.0
    micro_low, micro_high = np.quantile(micro_delta, [alpha, 1.0 - alpha])
    macro_low, macro_high = np.quantile(macro_delta, [alpha, 1.0 - alpha])
    return PairedBootstrapRow(
        stage=stage,
        gold_scope=gold_scope,
        match_mode=match_mode,
        baseline_micro_f1=base_point_micro,
        stage_micro_f1=cand_point_micro,
        delta_micro_f1=cand_point_micro - base_point_micro,
        delta_micro_f1_ci_low=float(micro_low),
        delta_micro_f1_ci_high=float(micro_high),
        baseline_macro_f1=base_point_macro,
        stage_macro_f1=cand_point_macro,
        delta_macro_f1=cand_point_macro - base_point_macro,
        delta_macro_f1_ci_low=float(macro_low),
        delta_macro_f1_ci_high=float(macro_high),
        p_delta_le_zero=float(np.mean(micro_delta <= 0.0)),
    )


def crosswalk_recovery(
    cases: Sequence[CodiEspCase],
    index: CodeIndex,
    crosswalk: Crosswalk,
) -> CrosswalkRecovery:
    """Measure how many annotated CodiEsp instances the crosswalk recovers."""
    annotated = 0
    active_covered = 0
    retired = 0
    resolved = 0
    for case in cases:
        for code in case.codes:
            annotated += 1
            if code in index.terminology:
                active_covered += 1
                continue
            retired += 1
            if crosswalk.resolve(code):
                resolved += 1
    unresolved = retired - resolved
    gap = annotated - active_covered
    return CrosswalkRecovery(
        annotated_instances=annotated,
        active_covered_instances=active_covered,
        retired_instances=retired,
        resolved_retired_instances=resolved,
        unresolved_retired_instances=unresolved,
        active_coverage=_ratio(active_covered, annotated),
        crosswalk_coverage=_ratio(active_covered + resolved, annotated),
        vintage_gap_instances=gap,
        vintage_gap_recovered_share=_ratio(resolved, gap),
    )


def _gold_equivalents(case: CodiEspCase, crosswalk: Crosswalk) -> frozenset[str]:
    """Return every active successor of a case's annotated gold codes."""
    return frozenset(
        code for gold in case.codes for code in crosswalk.equivalents(gold)
    )


def _hit(codes: Sequence[str], equivalents: frozenset[str]) -> bool:
    return any(code in equivalents for code in codes)


def measure_candidate_recall(
    cases: Sequence[CodiEspCase],
    extractions: Mapping[str, DocumentExtraction],
    retriever: Any,
    crosswalk: Crosswalk,
    *,
    pool_per_query: int = 20,
    max_candidates: int = 40,
) -> CandidateRecallSummary:
    """Measure candidate-pool recall@20 and recall@50 on every present mention.

    Gold membership is evaluated against the active 2026 equivalents of every
    gold code in the owning document (via the crosswalk). Three query modes are
    reported separately: the bare mention, the mention + surrounding sentence,
    and their deduplicated union (the pool handed to the LLM reranker).
    """
    if pool_per_query <= 0 or max_candidates <= 0:
        raise ValueError("pool sizes must be positive")
    prepared_queries: list[str] = []
    rows: list[tuple[str, str, frozenset[str], str]] = []
    for case in cases:
        extraction = extractions.get(case.article_id)
        if extraction is None:
            continue
        equivalents = _gold_equivalents(case, crosswalk)
        for field in sorted(
            (
                item
                for item in extraction.fields
                if item.resource_type is ResourceType.CONDITION
                and item.field_path == "code"
                and item.presence is Presence.PRESENT
                and item.value
            ),
            key=lambda item: item.occurrence_index,
        ):
            mention = field.value or ""
            context = (
                sentence_context(case.text, field.evidence.start, field.evidence.end)
                if field.evidence is not None
                else sentence_context(case.text, None, None)
            )
            query = context_retrieval_query(mention, context)
            rows.append((mention, query, equivalents, context))
            prepared_queries.extend((mention, query))
    if prepared_queries and hasattr(retriever, "dense"):
        retriever.dense.prepare_queries(list(dict.fromkeys(prepared_queries)))
    mentions = len(rows)
    if not mentions:
        return CandidateRecallSummary(
            mentions=0,
            gold_mode="es2026_successors_via_crosswalk",
            mention_recall_at_20=0.0,
            mention_recall_at_50=0.0,
            context_recall_at_20=0.0,
            context_recall_at_50=0.0,
            union_recall_at_20=0.0,
            union_recall_at_50=0.0,
            llm_pool_recall=0.0,
            llm_pool_mean_candidates=0.0,
            pool_per_query=pool_per_query,
            max_candidates=max_candidates,
        )
    mention20 = mention50 = context20 = context50 = 0
    union20 = union50 = llm_pool = 0
    pool_sizes = 0
    for mention, query, equivalents, _ in rows:
        mention_codes = retriever.retrieve_codes(mention, k=50)
        context_codes = (
            mention_codes if query == mention else retriever.retrieve_codes(query, k=50)
        )
        mention20 += _hit(mention_codes[:20], equivalents)
        mention50 += _hit(mention_codes[:50], equivalents)
        context20 += _hit(context_codes[:20], equivalents)
        context50 += _hit(context_codes[:50], equivalents)
        union_20_codes = tuple(dict.fromkeys(mention_codes[:20] + context_codes[:20]))
        union_50_codes = tuple(dict.fromkeys(mention_codes[:50] + context_codes[:50]))
        union20 += _hit(union_20_codes, equivalents)
        union50 += _hit(union_50_codes, equivalents)
        llm_codes = list(union_20_codes[:max_candidates])
        llm_pool += _hit(llm_codes, equivalents)
        pool_sizes += len(llm_codes)
    return CandidateRecallSummary(
        mentions=mentions,
        gold_mode="es2026_successors_via_crosswalk",
        mention_recall_at_20=mention20 / mentions,
        mention_recall_at_50=mention50 / mentions,
        context_recall_at_20=context20 / mentions,
        context_recall_at_50=context50 / mentions,
        union_recall_at_20=union20 / mentions,
        union_recall_at_50=union50 / mentions,
        llm_pool_recall=llm_pool / mentions,
        llm_pool_mean_candidates=pool_sizes / mentions,
        pool_per_query=pool_per_query,
        max_candidates=max_candidates,
    )


def evaluate_stage(
    name: str,
    cases: Sequence[CodiEspCase],
    extractions: Mapping[str, DocumentExtraction],
    index: CodeIndex,
    *,
    retriever_name: str,
    reranker_name: str,
    retriever: Any | None = None,
    reranker: Any | None = None,
    crosswalk: Crosswalk | None = None,
    pool_size: int,
    candidate_lookup: Any | None = None,
    selection_overrides: Mapping[tuple[str, int], str | None] | None = None,
) -> StageEvaluation:
    """Evaluate one coding configuration and keep its coded mentions."""
    result, mentions = evaluate_codiesp_end_to_end_coding(
        cases,
        extractions,
        index,
        pool_size=pool_size,
        retriever=retriever,
        reranker=reranker,
        crosswalk=crosswalk,
        candidate_lookup=candidate_lookup,
        selection_overrides=selection_overrides,
    )
    summary = CodingStageSummary(
        name=name,
        retriever=retriever_name,
        reranker=reranker_name,
        crosswalk=crosswalk is not None,
        result=result,
    )
    return StageEvaluation(
        summary=summary,
        coded_mentions=tuple(mentions),
        crosswalk=crosswalk,
    )


def run_hybrid_coding_ablation(
    cases: Sequence[CodiEspCase],
    extractions: Mapping[str, DocumentExtraction],
    index: CodeIndex,
    *,
    split: str,
    hybrid_retriever: Any | None = None,
    contextual_reranker: Any | None = None,
    crosswalk: Crosswalk | None = None,
    llm_rerank_result: LLMRerankResult | None = None,
    pool_size: int = 20,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    confidence: float = DEFAULT_BOOTSTRAP_CONFIDENCE,
    measure_recall: bool = True,
) -> HybridCodingReport:
    """Run the four-stage CodiEsp ablation with paired bootstrap CIs."""
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be within (0, 1)")
    if crosswalk is None:
        raise ValueError("crosswalk is required for the hybrid ablation")

    stages: list[StageEvaluation] = []
    baseline = evaluate_stage(
        "baseline",
        cases,
        extractions,
        index,
        retriever_name="bm25",
        reranker_name="lexical",
        pool_size=pool_size,
    )
    stages.append(baseline)
    baseline_crosswalk = evaluate_stage(
        "baseline_crosswalk",
        cases,
        extractions,
        index,
        retriever_name="bm25",
        reranker_name="lexical",
        crosswalk=crosswalk,
        pool_size=pool_size,
    )
    stages.append(baseline_crosswalk)
    if hybrid_retriever is not None:
        hybrid_lexical = evaluate_stage(
            "hybrid_retrieval",
            cases,
            extractions,
            index,
            retriever_name="hybrid_rrf",
            reranker_name="lexical",
            retriever=hybrid_retriever,
            pool_size=pool_size,
        )
        stages.append(hybrid_lexical)
        hybrid_crosswalk = evaluate_stage(
            "hybrid_retrieval_crosswalk",
            cases,
            extractions,
            index,
            retriever_name="hybrid_rrf",
            reranker_name="lexical",
            retriever=hybrid_retriever,
            crosswalk=crosswalk,
            pool_size=pool_size,
        )
        stages.append(hybrid_crosswalk)
        full_reranker = contextual_reranker
        stages.append(
            evaluate_stage(
                "full",
                cases,
                extractions,
                index,
                retriever_name="hybrid_rrf",
                reranker_name=(
                    "contextual_cross_encoder"
                    if contextual_reranker is not None
                    else "lexical"
                ),
                retriever=hybrid_retriever,
                reranker=full_reranker,
                crosswalk=crosswalk,
                pool_size=pool_size,
            )
        )
        if llm_rerank_result is not None:
            artifact = llm_rerank_result.artifact
            selections: dict[tuple[str, int], str | None] = {}
            candidate_codes: dict[tuple[str, int], tuple[str, ...]] = {}
            for document in artifact.documents:
                for selection in document.selections:
                    key = (document.document_id, selection.occurrence_index)
                    selections[key] = selection.selected_code
                    candidate_codes[key] = selection.candidate_codes

            def _candidate_lookup(
                document_id: str,
                occurrence_index: int,
                mention: str,
                context: str,
            ) -> list[Candidate]:
                codes = candidate_codes.get((document_id, occurrence_index), ())
                return [
                    Candidate(
                        code=code,
                        description=index.terminology.require(code).description,
                        score=0.0,
                    )
                    for code in codes
                ]

            stages.append(
                evaluate_stage(
                    "full_llm_rerank",
                    cases,
                    extractions,
                    index,
                    retriever_name="hybrid_rrf",
                    reranker_name="llm_contextual_batched",
                    retriever=hybrid_retriever,
                    crosswalk=crosswalk,
                    pool_size=pool_size,
                    candidate_lookup=_candidate_lookup,
                    selection_overrides=selections,
                )
            )

    samples = _bootstrap_indices(len(cases), resamples, seed)
    rows: list[PairedBootstrapRow] = []
    for gold_scope, match_mode in SCOPES:
        baseline_arrays = _arrays_by_key(baseline, cases, index, gold_scope, match_mode)
        for stage in stages[1:]:
            stage_arrays = _arrays_by_key(stage, cases, index, gold_scope, match_mode)
            rows.append(
                _paired_row(
                    stage.summary.name,
                    gold_scope,
                    match_mode,
                    baseline_arrays,
                    stage_arrays,
                    samples,
                    confidence=confidence,
                )
            )

    recall_retriever = hybrid_retriever if hybrid_retriever is not None else index
    pool_per_query = (
        llm_rerank_result.artifact.pool_per_query
        if llm_rerank_result is not None
        else 20
    )
    max_candidates = (
        llm_rerank_result.artifact.max_candidates
        if llm_rerank_result is not None
        else 40
    )
    recall = (
        measure_candidate_recall(
            cases,
            extractions,
            recall_retriever,
            crosswalk,
            pool_per_query=pool_per_query,
            max_candidates=max_candidates,
        )
        if measure_recall
        else CandidateRecallSummary(
            mentions=0,
            gold_mode="es2026_successors_via_crosswalk",
            mention_recall_at_20=0.0,
            mention_recall_at_50=0.0,
            context_recall_at_20=0.0,
            context_recall_at_50=0.0,
            union_recall_at_20=0.0,
            union_recall_at_50=0.0,
            llm_pool_recall=0.0,
            llm_pool_mean_candidates=0.0,
            pool_per_query=pool_per_query,
            max_candidates=max_candidates,
        )
    )
    llm_summary: LLMRerankSummary | None = None
    if llm_rerank_result is not None:
        artifact = llm_rerank_result.artifact
        candidate_counts = [
            len(selection.candidate_codes)
            for document in artifact.documents
            for selection in document.selections
        ]
        llm_summary = LLMRerankSummary(
            run_id=artifact.run_id,
            model=artifact.model,
            prompt_version=artifact.prompt_version,
            schema_name=artifact.schema_name,
            documents=len(artifact.documents),
            calls=artifact.calls,
            mentions=artifact.mentions,
            selected_mentions=artifact.selected_mentions,
            null_selections=artifact.null_selections,
            invalid_choices=artifact.invalid_choices,
            missing_selections=artifact.missing_selections,
            failed_documents=artifact.failed_documents,
            pool_per_query=artifact.pool_per_query,
            max_candidates=artifact.max_candidates,
            mean_candidates=(
                sum(candidate_counts) / len(candidate_counts)
                if candidate_counts
                else 0.0
            ),
        )
    return HybridCodingReport(
        split=split,
        documents=len(cases),
        resamples=resamples,
        seed=seed,
        confidence=confidence,
        crosswalk=crosswalk_recovery(cases, index, crosswalk),
        candidate_recall=recall,
        llm_rerank=llm_summary,
        stages=tuple(stage.summary for stage in stages),
        paired_bootstrap=tuple(rows),
    )


def _arrays_by_key(
    stage: StageEvaluation,
    cases: Sequence[CodiEspCase],
    index: CodeIndex,
    gold_scope: str,
    match_mode: str,
) -> dict[str, np.ndarray]:
    credit, preds, golds = _document_rows(
        cases,
        stage.coded_mentions,
        index,
        gold_scope=gold_scope,
        match_mode=match_mode,
        crosswalk=stage.crosswalk,
    )
    return {"credit": credit, "preds": preds, "golds": golds}


def _pct(value: float) -> str:
    return f"{value * 100:.1f} %"


def render_markdown(report: HybridCodingReport) -> str:
    """Render the ablation report as deterministic Markdown."""
    cw = report.crosswalk
    lines = [
        f"# CodiEsp hybrid CIE-10-ES coding ablation ({report.split})",
        "",
        f"- Documents: {report.documents} | Paired document bootstrap: "
        f"{report.resamples} resamples, seed {report.seed}, "
        f"{report.confidence * 100:.0f}% interval",
        "",
        "## Crosswalk vintage recovery",
        "",
        f"- Active ES2026 coverage: {cw.active_covered_instances}/"
        f"{cw.annotated_instances} ({_pct(cw.active_coverage)})",
        f"- Retired 2020 codes resolved to ES2026 equivalents: "
        f"{cw.resolved_retired_instances}/{cw.retired_instances} "
        f"({_pct(_ratio(cw.resolved_retired_instances, cw.retired_instances))})",
        f"- Crosswalk coverage: {cw.active_covered_instances + cw.resolved_retired_instances}/"
        f"{cw.annotated_instances} ({_pct(cw.crosswalk_coverage)}); vintage gap "
        f"recovered {_pct(cw.vintage_gap_recovered_share)} "
        f"({cw.resolved_retired_instances}/{cw.vintage_gap_instances})",
        "",
        "## Candidate-pool recall (gold via 2020-2026 crosswalk successors)",
        "",
        f"- Mentions: {report.candidate_recall.mentions} | gold equivalence: "
        f"`{report.candidate_recall.gold_mode}` | pooled pool size: "
        f"{report.candidate_recall.pool_per_query} per query, cap "
        f"{report.candidate_recall.max_candidates} "
        f"(mean {report.candidate_recall.llm_pool_mean_candidates:.1f} candidates)",
        "",
        "| Query mode | Recall@20 | Recall@50 |",
        "|---|---:|---:|",
        f"| Mention only | {_pct(report.candidate_recall.mention_recall_at_20)} | "
        f"{_pct(report.candidate_recall.mention_recall_at_50)} |",
        f"| Mention + sentence context | {_pct(report.candidate_recall.context_recall_at_20)} | "
        f"{_pct(report.candidate_recall.context_recall_at_50)} |",
        f"| Union (LLM candidate pool) | {_pct(report.candidate_recall.union_recall_at_20)} | "
        f"{_pct(report.candidate_recall.union_recall_at_50)} |",
        f"| Actual LLM pool (cap {report.candidate_recall.max_candidates}) | "
        f"{_pct(report.candidate_recall.llm_pool_recall)} | — |",
    ]
    if report.llm_rerank is not None:
        llm = report.llm_rerank
        lines.extend(
            [
                "",
                "## Batched contextual LLM rerank",
                "",
                f"- Run: `{llm.run_id}` | Model: `{llm.model}` | Prompt: "
                f"`{llm.prompt_version}` | Documents/calls: "
                f"{llm.documents}/{llm.calls} | Mentions: {llm.mentions}",
                f"- Selected: {llm.selected_mentions} | Null/NONE: "
                f"{llm.null_selections} | Invalid choices rejected: "
                f"{llm.invalid_choices} | Missing: {llm.missing_selections} | "
                f"Failed docs: {llm.failed_documents} | Candidate pool: "
                f"{llm.pool_per_query} per query, cap {llm.max_candidates} "
                f"(mean {llm.mean_candidates:.1f})",
            ]
        )
    lines.extend(
        [
            "",
            "## Stages (all gold, exact micro F1)",
            "",
            "| Stage | Retriever | Reranker | Crosswalk | Mention top-1 | Micro P | Micro R | Micro F1 | Macro F1 |",
            "|---|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for stage in report.stages:
        row = next(
            metric
            for metric in stage.result.metrics
            if metric.gold_scope == "all" and metric.match_mode == "exact"
        )
        lines.append(
            f"| {stage.name} | {stage.retriever} | {stage.reranker} | "
            f"{'yes' if stage.crosswalk else 'no'} | "
            f"{_pct(stage.result.mention_rerank_top1_exact)} | "
            f"{_pct(row.micro_precision)} | {_pct(row.micro_recall)} | "
            f"{_pct(row.micro_f1)} | {_pct(row.macro_f1)} |"
        )
    lines.extend(
        [
            "",
            "## Paired document bootstrap vs FR-14 baseline",
            "",
            "| Stage | Scope | Match | Baseline micro F1 | Stage micro F1 | Delta (pp) | 95% CI (pp) | p(Δ≤0) | Delta macro F1 (pp) | 95% CI (pp) |",
            "|---|---|---|---:|---:|---:|---|---:|---:|---|",
        ]
    )
    for item in report.paired_bootstrap:
        lines.append(
            f"| {item.stage} | {item.gold_scope} | {item.match_mode} | "
            f"{_pct(item.baseline_micro_f1)} | {_pct(item.stage_micro_f1)} | "
            f"{item.delta_micro_f1 * 100:+.2f} | "
            f"[{item.delta_micro_f1_ci_low * 100:+.2f}, "
            f"{item.delta_micro_f1_ci_high * 100:+.2f}] | "
            f"{item.p_delta_le_zero:.4f} | "
            f"{item.delta_macro_f1 * 100:+.2f} | "
            f"[{item.delta_macro_f1_ci_low * 100:+.2f}, "
            f"{item.delta_macro_f1_ci_high * 100:+.2f}] |"
        )
    return "\n".join(lines) + "\n"


def write_hybrid_coding_report(
    report: HybridCodingReport,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Write deterministic JSON and Markdown reports."""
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
    "DEFAULT_BOOTSTRAP_CONFIDENCE",
    "DEFAULT_BOOTSTRAP_RESAMPLES",
    "DEFAULT_BOOTSTRAP_SEED",
    "JSON_REPORT",
    "MARKDOWN_REPORT",
    "CandidateRecallSummary",
    "CodingStageSummary",
    "CrosswalkRecovery",
    "HybridCodingReport",
    "LLMRerankSummary",
    "PairedBootstrapRow",
    "StageEvaluation",
    "crosswalk_recovery",
    "evaluate_stage",
    "measure_candidate_recall",
    "render_markdown",
    "run_hybrid_coding_ablation",
    "write_hybrid_coding_report",
]
