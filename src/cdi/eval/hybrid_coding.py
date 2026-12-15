"""CodiEsp end-to-end ablation: BM25 baseline vs hybrid + contextual + crosswalk.

Runs the same extracted mentions through four coding configurations offline
(no LLM calls):

1. ``baseline`` — FR-14 BM25 + lexical reranker, no crosswalk.
2. ``hybrid_retrieval`` — BM25 + dense RRF retrieval, lexical reranker.
3. ``hybrid_retrieval_crosswalk`` — adds the 2020<->2026 retired-code
   crosswalk to gold equivalence.
4. ``full`` — adds the contextual cross-encoder top-20 reranker.

Every configuration is scored with the FR-14 document-level micro/macro P/R/F1
contract. Paired document bootstrap intervals resample the 250 CodiEsp case
reports (same draw for baseline and variant), so the reported delta and CI
respect within-document correlation. Metadata, per-stage metrics, crosswalk
recovery and the paired comparison table are written to JSON and Markdown.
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

from cdi.code.crosswalk import Crosswalk
from cdi.code.retrieval import CodeIndex
from cdi.eval.codiesp import CodiEspCase
from cdi.eval.codiesp_llm import (
    CodedMention,
    CodingBenchmarkResult,
    _block3_credit,
    _max_half_credit_matching,
    _ratio,
    evaluate_codiesp_end_to_end_coding,
)
from cdi.eval.coding import hierarchy_credit
from cdi.extract import DocumentExtraction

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
    pool_size: int = 20,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    confidence: float = DEFAULT_BOOTSTRAP_CONFIDENCE,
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

    return HybridCodingReport(
        split=split,
        documents=len(cases),
        resamples=resamples,
        seed=seed,
        confidence=confidence,
        crosswalk=crosswalk_recovery(cases, index, crosswalk),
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
        "## Stages (all gold, exact micro F1)",
        "",
        "| Stage | Retriever | Reranker | Crosswalk | Mention top-1 | Micro P | Micro R | Micro F1 | Macro F1 |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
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
    "CodingStageSummary",
    "CrosswalkRecovery",
    "HybridCodingReport",
    "PairedBootstrapRow",
    "StageEvaluation",
    "crosswalk_recovery",
    "evaluate_stage",
    "render_markdown",
    "run_hybrid_coding_ablation",
    "write_hybrid_coding_report",
]
