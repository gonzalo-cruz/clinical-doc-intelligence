"""Fit and evaluate the domain-agnostic coder scorer on synthetic and CodiEsp.

Synthetic calibration rows come from the frozen ``calibration`` split
predictions: every present Spanish ``Condition.code`` mention is coded with the
same retrieval/rerank stack used on real text, its SNOMED gold is mapped to the
declared CIE-10-ES target, and the mention gets the uncertainty features from
:mod:`cdi.conformal.coder`. CodiEsp dev rows are the FR-14 extracted mentions
coded by the same offline stack and, when a rerank artifact is supplied, by the
batched LLM candidate reranker. The scorer is fitted out-of-fold on synthetic
patients only and applied zero-shot to CodiEsp; no real-text label is used to
fit or tune the model.
"""

from __future__ import annotations

import json
import logging
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field

from cdi.code.dense import DenseIndex
from cdi.code.rerank import CodeReranker
from cdi.code.synthetic_targets import SyntheticVocabularyError, target_for
from cdi.conformal.calibrated import _auc, _brier, _log_loss
from cdi.conformal.coder import (
    CALIBRATED_CODER_VERSION,
    DEFAULT_FOLD_SEED,
    DEFAULT_FOLDS,
    CoderScoreArtifact,
    CoderScoreRow,
    CoderSignals,
    coder_features,
    fit_coder_score,
    normalised_entropy,
    relative_margin,
    self_consistency_score,
    view_consistency_score,
)
from cdi.conformal.fit import load_run
from cdi.eval.codiesp import CodiEspCase
from cdi.eval.codiesp_llm_rerank import RERANK_FILE, LLMRerankArtifact
from cdi.eval.predictions import Variant
from cdi.extract import DocumentExtraction, Language, Presence, ResourceType

JSON_REPORT: Final = "codiesp-scorer.json"
MARKDOWN_REPORT: Final = "codiesp-scorer.md"
DEFAULT_POOL_SIZE: Final = 20

logger = logging.getLogger("cdi.eval.coder_scorer")


class MetricSummary(BaseModel):
    """Probability quality and distribution for one scored population."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rows: int = Field(ge=0)
    wrong_rate: float = Field(ge=0.0, le=1.0)
    auc: float = Field(ge=0.0, le=1.0)
    brier: float = Field(ge=0.0, le=1.0)
    log_loss: float = Field(ge=0.0)
    score_min: float | None = None
    score_median: float | None = None
    score_mean: float | None = None
    score_max: float | None = None


class SyntheticScorerReport(BaseModel):
    """Out-of-fold synthetic calibration result."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    artifact: CoderScoreArtifact
    metrics: MetricSummary


class CodiEspScorerReport(BaseModel):
    """Zero-shot CodiEsp OOD metrics for the offline and optional LLM coder."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    documents: int = Field(ge=0)
    mentions: int = Field(ge=0)
    offline: MetricSummary
    llm_rerank: MetricSummary | None = None
    rerank_run_id: str | None = None


class CoderScorerReport(BaseModel):
    """Complete synthetic OOF + CodiEsp zero-shot calibration report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    split: str
    version: str
    synthetic: SyntheticScorerReport
    codiesp: CodiEspScorerReport
    feature_rows: dict[str, dict[str, int]] = Field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CodedMentionSignals:
    """Observable coding signals of one CodiEsp or synthetic mention."""

    mention: str
    offline_selected: str | None
    offline_signals: CoderSignals
    llm_selected: str | None = None
    llm_signals: CoderSignals | None = None
    llm_status: str = "not_run"


def _prepare_dense_queries(dense: DenseIndex | None, mentions: Sequence[str]) -> None:
    """Batch-embed all unique mentions once when a dense index is available."""
    if dense is None or not mentions:
        return
    unique = list(dict.fromkeys(mentions))
    if hasattr(dense, "prepare_queries"):
        with suppress(Exception):
            dense.prepare_queries(unique)


def mention_signals(
    mention: str,
    *,
    retriever: Any,
    reranker: CodeReranker,
    dense: DenseIndex | None,
    pool_size: int,
    llm_selection: Any | None = None,
    self_consistency: float | None = None,
    llm_logprob: float | None = None,
    candidate_codes: Sequence[str] | None = None,
) -> CodedMentionSignals:
    """Compute offline and optional LLM uncertainty signals for one mention.

    Retrieval/reranker uncertainty is always measured on the same offline stack
    used to fit the synthetic calibration rows, so those buckets are comparable
    across domains. The optional LLM stage adds selection status, rank in its
    supplied candidate pool, agreement and semantic alignment only.
    """
    candidates = list(retriever.retrieve(mention, k=pool_size))
    reranked = reranker.rerank(mention, candidates)
    offline_selected = reranked[0].code if reranked else None
    retrieval_scores = [candidate.score for candidate in candidates]
    rerank_scores = [candidate.score for candidate in reranked]
    top1_code = reranked[0].code if reranked else None

    similarity = dense.similarity if dense is not None else None

    def _sim(code: str | None) -> float | None:
        if code is None or similarity is None:
            return None
        try:
            return float(similarity(mention, [code])[0])
        except Exception:  # noqa: BLE001 - unknown code or detached dense index
            return None

    offline_sim = _sim(offline_selected)
    top1_sim = _sim(top1_code)
    view_choices = [
        candidates[0].code if candidates else None,
        offline_selected,
    ]
    offline_signals = CoderSignals(
        retrieval_margin=relative_margin(retrieval_scores),
        retrieval_entropy=normalised_entropy(retrieval_scores),
        rerank_margin=relative_margin(rerank_scores),
        rerank_entropy=normalised_entropy(rerank_scores),
        semantic_similarity=offline_sim,
        top1_similarity=top1_sim,
        llm_status="not_run",
        view_consistency=view_consistency_score(view_choices),
    )

    llm_selected: str | None = None
    llm_signals: CoderSignals | None = None
    llm_status = "not_run"
    if llm_selection is not None:
        llm_status = str(getattr(llm_selection, "status", "not_run"))
        llm_selected = getattr(llm_selection, "selected_code", None)
        if llm_selected is not None:
            view_choices.append(llm_selected)
            order = (
                list(candidate_codes)
                if candidate_codes is not None
                else [candidate.code for candidate in reranked]
            )
            llm_rank = None
            for index, code in enumerate(order, start=1):
                if code == llm_selected:
                    llm_rank = index
                    break
            agreement = llm_selected == offline_selected
        else:
            llm_rank = None
            agreement = False
        llm_signals = CoderSignals(
            retrieval_margin=offline_signals.retrieval_margin,
            retrieval_entropy=offline_signals.retrieval_entropy,
            rerank_margin=offline_signals.rerank_margin,
            rerank_entropy=offline_signals.rerank_entropy,
            semantic_similarity=_sim(llm_selected),
            top1_similarity=top1_sim,
            llm_status=llm_status,
            llm_rank=llm_rank,
            llm_offline_agreement=agreement,
            llm_self_consistency=self_consistency,
            llm_logprob=llm_logprob,
            view_consistency=view_consistency_score(view_choices),
        )
    else:
        # Offline rows carry no LLM stage; keep all LLM buckets at "not_run".
        llm_signals = CoderSignals(
            retrieval_margin=offline_signals.retrieval_margin,
            retrieval_entropy=offline_signals.retrieval_entropy,
            rerank_margin=offline_signals.rerank_margin,
            rerank_entropy=offline_signals.rerank_entropy,
            semantic_similarity=offline_sim,
            top1_similarity=top1_sim,
            llm_status="not_run",
            view_consistency=offline_signals.view_consistency,
        )

    return CodedMentionSignals(
        mention=mention,
        offline_selected=offline_selected,
        offline_signals=offline_signals,
        llm_selected=llm_selected,
        llm_signals=llm_signals,
        llm_status=llm_status,
    )


def _metric_summary(scores: Sequence[float], correct: Sequence[bool]) -> MetricSummary:
    """Summarise AUC/Brier/log loss and score distribution of one population."""
    if not scores:
        return MetricSummary(
            rows=0,
            wrong_rate=0.0,
            auc=0.5,
            brier=0.0,
            log_loss=0.0,
        )
    return MetricSummary(
        rows=len(scores),
        wrong_rate=sum(1 for value in correct if not value) / len(correct),
        auc=_auc(scores, correct),
        brier=_brier(scores, correct),
        log_loss=_log_loss(scores, correct),
        score_min=min(scores),
        score_median=statistics.median(scores),
        score_mean=sum(scores) / len(scores),
        score_max=max(scores),
    )


def collect_synthetic_rows(
    *,
    split_dir: Path,
    predictions_dir: Path,
    retriever: Any,
    reranker: CodeReranker,
    dense: DenseIndex | None = None,
    pool_size: int = DEFAULT_POOL_SIZE,
    language: Language = Language.ES,
) -> list[CoderScoreRow]:
    """Build labelled synthetic calibration rows from one frozen run."""
    ground_truth, _run, predictions = load_run(split_dir, predictions_dir)
    patients = {
        entry.document_id: entry.patient_id for entry in ground_truth.manifest.documents
    }
    mentions: list[str] = []
    raw_rows: list[tuple[str, str, str, str, str, str, bool]] = []
    for variant in (Variant.CLEAN, Variant.DEGRADED):
        if variant not in predictions:
            continue
        for document_id, extraction in predictions[variant].items():
            if ground_truth.language_of(document_id) is not language:
                continue
            document = ground_truth.documents[document_id]
            gold_fields = {
                (field.resource_type, field.field_path, field.occurrence_index): field
                for field in document.fields
            }
            for claim in extraction.fields:
                if (
                    claim.resource_type is not ResourceType.CONDITION
                    or claim.field_path != "code"
                    or claim.presence is not Presence.PRESENT
                    or not claim.value
                ):
                    continue
                gold_field = gold_fields.get(
                    (
                        claim.resource_type,
                        claim.field_path,
                        claim.occurrence_index,
                    )
                )
                if gold_field is None or not gold_field.value:
                    continue
                try:
                    gold = target_for(gold_field.value)
                except (SyntheticVocabularyError, KeyError):
                    gold = None
                if gold is None:
                    continue
                mentions.append(claim.value)
                raw_rows.append(
                    (
                        patients[document_id],
                        document_id,
                        f"{variant.value}:{document_id}:{claim.occurrence_index}",
                        variant.value,
                        claim.value,
                        gold,
                        True,
                    )
                )
    _prepare_dense_queries(dense, mentions)
    cache: dict[str, CodedMentionSignals] = {}
    rows: list[CoderScoreRow] = []
    for patient_id, document_id, mention_id, variant, mention, gold, _ in raw_rows:
        if mention not in cache:
            cache[mention] = mention_signals(
                mention,
                retriever=retriever,
                reranker=reranker,
                dense=dense,
                pool_size=pool_size,
            )
        result = cache[mention]
        if result.offline_selected is None:
            continue
        rows.append(
            CoderScoreRow(
                patient_id=patient_id,
                document_id=document_id,
                mention_id=mention_id,
                variant=variant,
                correct=result.offline_selected == gold,
                features=coder_features(result.offline_signals),
            )
        )
    return rows


def load_rerank_artifact(run_dir: Path) -> LLMRerankArtifact:
    """Load a batched LLM rerank artifact from its run directory."""
    path = run_dir / RERANK_FILE
    return LLMRerankArtifact.model_validate(
        json.loads(path.read_text(encoding="utf-8"))
    )


def consistency_from_artifacts(
    artifacts: Sequence[LLMRerankArtifact],
    *,
    critical_keys: set[tuple[str, int]] | None = None,
) -> dict[tuple[str, int], float]:
    """Return N-sample majority agreement per mention from N>=2 rerank runs.

    This is the N=2-3 self-consistency signal for critical fields: repeated
    reranks of the same mention produce a code or abstention per sample, and
    the feature is the majority agreement fraction. Mention keys absent from
    either run, or with fewer than two samples, are omitted (``na`` in the
    feature vector).
    """
    if len(artifacts) < 2:
        return {}
    samples: dict[tuple[str, int], list[str | None]] = defaultdict(list)
    for artifact in artifacts:
        for document in artifact.documents:
            for selection in document.selections:
                key = (document.document_id, selection.occurrence_index)
                if critical_keys is not None and key not in critical_keys:
                    continue
                if selection.status not in {"selected", "none"}:
                    continue
                samples[key].append(
                    selection.selected_code if selection.status == "selected" else None
                )
    agreement: dict[tuple[str, int], float] = {}
    for key, values in samples.items():
        score = self_consistency_score(values)
        if score is not None:
            agreement[key] = score
    return agreement


def _rerank_lookup(
    artifact: LLMRerankArtifact | None,
) -> dict[tuple[str, int], Any]:
    """Index rerank selections by ``(document_id, occurrence_index)``."""
    if artifact is None:
        return {}
    return {
        (document.document_id, selection.occurrence_index): selection
        for document in artifact.documents
        for selection in document.selections
    }


def _codesp_samples(
    cases: Sequence[CodiEspCase],
    extractions: Mapping[str, DocumentExtraction],
    *,
    retriever: Any,
    reranker: CodeReranker,
    dense: DenseIndex | None,
    pool_size: int,
    rerank_artifact: LLMRerankArtifact | None,
    consistency: Mapping[tuple[str, int], float] | None = None,
) -> tuple[list[CoderScoreRow], list[CoderScoreRow]]:
    """Build zero-shot CodiEsp offline and LLM-rerank rows."""
    selection_map = _rerank_lookup(rerank_artifact)
    consistency_map = consistency or {}
    mentions: list[str] = []
    raw: list[tuple[str, int, str, set[str], Any]] = []
    for case in cases:
        extraction = extractions.get(case.article_id)
        if extraction is None:
            continue
        gold = set(case.codes)
        for field in sorted(extraction.fields, key=lambda item: item.occurrence_index):
            if (
                field.resource_type is not ResourceType.CONDITION
                or field.field_path != "code"
                or field.presence is not Presence.PRESENT
                or not field.value
            ):
                continue
            selection = selection_map.get((case.article_id, field.occurrence_index))
            mentions.append(field.value)
            raw.append(
                (case.article_id, field.occurrence_index, field.value, gold, selection)
            )
    _prepare_dense_queries(dense, mentions)
    cache: dict[tuple[str, int | None], CodedMentionSignals] = {}
    offline_rows: list[CoderScoreRow] = []
    llm_rows: list[CoderScoreRow] = []
    for document_id, occurrence, mention, gold, selection in raw:
        key = (mention, None)
        if key not in cache:
            cache[key] = mention_signals(
                mention,
                retriever=retriever,
                reranker=reranker,
                dense=dense,
                pool_size=pool_size,
            )
        offline = cache[key]
        if offline.offline_selected is not None:
            offline_rows.append(
                CoderScoreRow(
                    patient_id=document_id,
                    document_id=document_id,
                    mention_id=f"{document_id}:{occurrence}",
                    variant="codiesp",
                    correct=offline.offline_selected in gold,
                    features=coder_features(offline.offline_signals),
                )
            )
        if selection is not None:
            llm_key = (mention, id(selection))
            if llm_key not in cache:
                cache[llm_key] = mention_signals(
                    mention,
                    retriever=retriever,
                    reranker=reranker,
                    dense=dense,
                    pool_size=pool_size,
                    llm_selection=selection,
                    candidate_codes=selection.candidate_codes,
                    self_consistency=consistency_map.get((document_id, occurrence)),
                )
            llm = cache[llm_key]
            selected = llm.llm_selected
            llm_rows.append(
                CoderScoreRow(
                    patient_id=document_id,
                    document_id=document_id,
                    mention_id=f"{document_id}:{occurrence}",
                    variant="codiesp",
                    correct=selected is not None and selected in gold,
                    features=coder_features(llm.llm_signals or llm.offline_signals),
                )
            )
    return offline_rows, llm_rows


def _feature_counts(rows: Sequence[CoderScoreRow]) -> dict[str, int]:
    """Summarise rows per feature bucket for the report."""
    counts: dict[str, int] = {}
    for row in rows:
        for feature, value in row.features.items():
            key = f"{feature}={value}"
            counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def run_coder_scorer_evaluation(
    *,
    cases: Sequence[CodiEspCase],
    extractions: Mapping[str, DocumentExtraction],
    calibration_split_dir: Path,
    calibration_predictions: Path,
    retriever: Any,
    reranker: CodeReranker,
    dense: DenseIndex | None = None,
    rerank_run_dir: Path | None = None,
    consistency_run_dirs: Sequence[Path] | None = None,
    split: str = "dev",
    folds: int = DEFAULT_FOLDS,
    fold_seed: int = DEFAULT_FOLD_SEED,
    pool_size: int = DEFAULT_POOL_SIZE,
) -> CoderScorerReport:
    """Fit the coder scorer OOF on synthetic and evaluate CodiEsp zero-shot."""
    synthetic_rows = collect_synthetic_rows(
        split_dir=calibration_split_dir,
        predictions_dir=calibration_predictions,
        retriever=retriever,
        reranker=reranker,
        dense=dense,
        pool_size=pool_size,
    )
    score_model, oof_scores = fit_coder_score(
        synthetic_rows, folds=folds, seed=fold_seed
    )
    synthetic_correct = [row.correct for row in synthetic_rows]
    artifact = score_model.artifact
    rerank_artifact = (
        load_rerank_artifact(rerank_run_dir) if rerank_run_dir is not None else None
    )
    consistency = (
        consistency_from_artifacts(
            [load_rerank_artifact(path) for path in consistency_run_dirs]
        )
        if consistency_run_dirs
        else None
    )
    offline_rows, llm_rows = _codesp_samples(
        cases,
        extractions,
        retriever=retriever,
        reranker=reranker,
        dense=dense,
        pool_size=pool_size,
        rerank_artifact=rerank_artifact,
        consistency=consistency,
    )
    offline_scores = score_model.score(offline_rows)
    offline_correct = [row.correct for row in offline_rows]
    llm_metrics = None
    if llm_rows:
        llm_scores = score_model.score(llm_rows)
        llm_correct = [row.correct for row in llm_rows]
        llm_metrics = _metric_summary(llm_scores, llm_correct)
    return CoderScorerReport(
        split=split,
        version=CALIBRATED_CODER_VERSION,
        synthetic=SyntheticScorerReport(
            artifact=artifact,
            metrics=_metric_summary(list(oof_scores), synthetic_correct),
        ),
        codiesp=CodiEspScorerReport(
            documents=len(cases),
            mentions=len(offline_rows),
            offline=_metric_summary(list(offline_scores), offline_correct),
            llm_rerank=llm_metrics,
            rerank_run_id=(
                rerank_artifact.run_id if rerank_artifact is not None else None
            ),
        ),
        feature_rows={
            "synthetic": _feature_counts(synthetic_rows),
            "codiesp_offline": _feature_counts(offline_rows),
            "codiesp_llm": _feature_counts(llm_rows),
        },
    )


def render_coder_scorer_markdown(report: CoderScorerReport) -> str:
    """Render a concise human-readable report of both OOD metrics."""
    lines = [
        f"# Domain-agnostic coder scorer ({report.split})",
        "",
        f"Version: `{report.version}`. "
        f"Synthetic calibration: {report.synthetic.metrics.rows} mentions / "
        f"{report.synthetic.artifact.patients} patients "
        f"({report.synthetic.artifact.folds}-fold patient-grouped OOF).",
        "",
        "| Population | Rows | Wrong % | AUC | Brier | Log loss |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    rows = [
        ("Synthetic OOF", report.synthetic.metrics),
        ("CodiEsp OOD offline", report.codiesp.offline),
    ]
    if report.codiesp.llm_rerank is not None:
        rows.append(("CodiEsp OOD LLM rerank", report.codiesp.llm_rerank))
    for label, metrics in rows:
        lines.append(
            f"| {label} | {metrics.rows} | {metrics.wrong_rate:.1%} | "
            f"{metrics.auc:.3f} | {metrics.brier:.3f} | "
            f"{metrics.log_loss:.3f} |"
        )
    return "\n".join(lines) + "\n"


def write_coder_scorer_report(
    report: CoderScorerReport, out_dir: Path
) -> tuple[Path, Path]:
    """Write the JSON and Markdown scorer report."""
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
    md_path.write_text(render_coder_scorer_markdown(report), encoding="utf-8")
    return json_path, md_path


__all__ = [
    "CodedMentionSignals",
    "CoderScorerReport",
    "CodiEspScorerReport",
    "JSON_REPORT",
    "MARKDOWN_REPORT",
    "MetricSummary",
    "SyntheticScorerReport",
    "collect_synthetic_rows",
    "consistency_from_artifacts",
    "load_rerank_artifact",
    "mention_signals",
    "render_coder_scorer_markdown",
    "run_coder_scorer_evaluation",
    "write_coder_scorer_report",
]
