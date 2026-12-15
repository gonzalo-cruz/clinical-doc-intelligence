"""Tests for the domain-agnostic coder scorer and its uncertainty features."""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace

import numpy as np
import pytest

from cdi.code import (
    Candidate,
    CodeEntry,
    CodeIndex,
    DenseIndex,
    TableSource,
    Terminology,
)
from cdi.code.rerank import CodeReranker
from cdi.conformal.coder import (
    FEATURES,
    CoderScoreRow,
    CoderSignals,
    coder_features,
    fit_coder_score,
    normalised_entropy,
    patient_grouped_folds,
    relative_margin,
    self_consistency_score,
    view_consistency_score,
)
from cdi.eval.cli import build_parser, main
from cdi.eval.coder_scorer import consistency_from_artifacts, mention_signals
from cdi.eval.codiesp_llm_rerank import (
    LLMRerankArtifact,
    RerankDocumentRecord,
    RerankSelectionRecord,
)

SOURCE = TableSource(
    name="test table",
    edition="test",
    url="https://example.test/table.xlsx",
    sha256="0" * 64,
    sheet="test",
    license="test fixture",
)

ENTRIES = [
    CodeEntry("I10", "Hipertensión esencial (primaria)"),
    CodeEntry("E11.9", "Diabetes mellitus tipo 2"),
    CodeEntry("J18.9", "Neumonía, no especificada"),
]


def _terminology() -> Terminology:
    return Terminology(ENTRIES, SOURCE)


def _row(patient: str, correct: bool, *, risky: bool) -> CoderScoreRow:
    signals = (
        CoderSignals(
            retrieval_margin=0.0,
            retrieval_entropy=1.0,
            rerank_margin=0.0,
            rerank_entropy=1.0,
            semantic_similarity=0.2,
            top1_similarity=0.2,
        )
        if risky
        else CoderSignals(
            retrieval_margin=0.5,
            retrieval_entropy=0.1,
            rerank_margin=0.5,
            rerank_entropy=0.1,
            semantic_similarity=0.9,
            top1_similarity=0.9,
        )
    )
    return CoderScoreRow(
        patient_id=patient,
        document_id=f"doc-{patient}",
        mention_id=f"{patient}-{'risky' if risky else 'clean'}",
        variant="clean",
        correct=correct,
        features=coder_features(signals),
    )


def _rows() -> list[CoderScoreRow]:
    rows: list[CoderScoreRow] = []
    for index in range(10):
        patient = f"patient-{index:02d}"
        rows.append(_row(patient, False, risky=True))
        rows.append(_row(patient, True, risky=False))
    return rows


def test_features_cover_the_fixed_schema_and_bucket_uncertainty() -> None:
    """Every feature is present and maps high uncertainty to low confidence."""
    confident = coder_features(
        CoderSignals(
            retrieval_margin=0.4,
            retrieval_entropy=0.1,
            rerank_margin=0.4,
            rerank_entropy=0.1,
            semantic_similarity=0.85,
            top1_similarity=0.85,
            llm_status="selected",
            llm_rank=1,
            llm_offline_agreement=True,
            llm_self_consistency=1.0,
            llm_logprob=-0.05,
            view_consistency=1.0,
        )
    )
    risky = coder_features(
        CoderSignals(
            retrieval_margin=0.0,
            retrieval_entropy=1.0,
            rerank_margin=0.0,
            rerank_entropy=1.0,
            semantic_similarity=0.2,
            top1_similarity=0.2,
            llm_status="none",
            llm_rank=None,
            llm_offline_agreement=False,
            llm_self_consistency=0.25,
            llm_logprob=-2.0,
            view_consistency=0.0,
        )
    )
    assert set(confident) == set(FEATURES) == set(risky)
    assert confident["retrieval_margin"] == "large"
    assert confident["semantic_similarity"] == "near"
    assert confident["llm_status"] == "selected"
    assert confident["llm_self_consistency"] == "unanimous"
    assert confident["llm_logprob"] == "high"
    assert risky["retrieval_margin"] == "none"
    assert risky["semantic_similarity"] == "low"
    assert risky["llm_rank"] == "na"
    assert risky["llm_self_consistency"] == "split"
    assert risky["llm_logprob"] == "very_low"


def test_margin_entropy_and_consistency_math() -> None:
    """Numeric summaries handle ties, uniform scores and N=2-3 samples."""
    assert relative_margin([0.5, 0.25]) == pytest.approx(0.5)
    assert relative_margin([0.5]) == 0.0
    assert normalised_entropy([1.0, 1.0]) == pytest.approx(1.0)
    assert normalised_entropy([1.0, 0.0]) == pytest.approx(0.0)
    assert normalised_entropy([0.0]) == 0.0
    assert self_consistency_score(["E11.9"]) is None
    assert self_consistency_score(["E11.9", "E11.9"]) == pytest.approx(1.0)
    assert self_consistency_score(["E11.9", "I10"]) == pytest.approx(0.5)
    assert self_consistency_score(["E11.9", "E11.9", "I10"]) == pytest.approx(2 / 3)
    assert view_consistency_score([None, None]) is None
    assert view_consistency_score(["I10", "I10", "E11.9"]) == pytest.approx(2 / 3)


def test_patient_grouped_folds_never_split_a_patient() -> None:
    """Grouped CV keeps a patient's variants together and is deterministic."""
    patients = [f"p{index:02d}" for index in range(10) for _ in range(3)]
    first = patient_grouped_folds(patients, folds=5, seed=7)
    second = patient_grouped_folds(patients, folds=5, seed=7)
    assert first == second
    by_patient: dict[str, set[int]] = {}
    for patient, fold in zip(patients, first, strict=True):
        by_patient.setdefault(patient, set()).add(fold)
    assert all(len(folds) == 1 for folds in by_patient.values())
    assert {next(iter(folds)) for folds in by_patient.values()} == {0, 1, 2, 3, 4}
    with pytest.raises(ValueError, match="patients cannot fill"):
        patient_grouped_folds(["p0", "p1"], folds=5, seed=1)


def test_fit_coder_score_is_deterministic_and_ranks_risky_rows() -> None:
    """OOF fit replays and a lower-confidence feature vector scores riskier."""
    rows = _rows()
    first, first_oof = fit_coder_score(rows, folds=5, seed=3)
    second, second_oof = fit_coder_score(rows, folds=5, seed=3)
    assert first_oof == second_oof
    assert first.artifact == second.artifact
    assert first.artifact.features == FEATURES
    assert first.artifact.patients == 10
    assert first.artifact.rows == 20
    assert first.artifact.auc > 0.5
    assert all(0.0 < score < 1.0 for score in first.score(rows))
    risky = _row("new", False, risky=True)
    safe = _row("new", True, risky=False)
    assert first.score([risky])[0] > first.score([safe])[0]
    with pytest.raises(ValueError, match="missing features"):
        bad = rows[0]
        fit_coder_score(
            [
                CoderScoreRow(
                    patient_id=bad.patient_id,
                    document_id=bad.document_id,
                    mention_id="bad",
                    variant="clean",
                    correct=True,
                    features={},
                )
            ]
        )


class _KeywordEncoder:
    """Tiny deterministic encoder for mention-to-description cosine tests."""

    name = "fake-coder-v1"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(
            [
                [
                    1.0 if "hipertens" in text.casefold() else 0.0,
                    1.0 if "diabetes" in text.casefold() else 0.0,
                    1.0 if "neumon" in text.casefold() else 0.0,
                ]
                for text in texts
            ],
            dtype=np.float32,
        )


class _FixedRetriever:
    """Retriever returning fixed-score candidates without a full index."""

    def __init__(self, terminology: Terminology) -> None:
        self.terminology = terminology

    def retrieve(self, mention: str, k: int = 20) -> list[Candidate]:
        assert k > 0
        return [
            Candidate(
                code="I10",
                description=self.terminology.require("I10").description,
                score=0.9,
            ),
            Candidate(
                code="E11.9",
                description=self.terminology.require("E11.9").description,
                score=0.5,
            ),
        ]


def test_mention_signals_add_llm_status_rank_and_semantic_similarity() -> None:
    """Signals include margins, entropy, dense cosine and LLM consistency."""
    terminology = _terminology()
    dense = DenseIndex.build(terminology, _KeywordEncoder(), cache_dir=None)
    dense.set_encoder(_KeywordEncoder())
    dense.prepare_queries(["hipertensión"])
    selection = SimpleNamespace(
        status="selected",
        selected_code="E11.9",
        candidate_codes=["I10", "E11.9"],
    )
    result = mention_signals(
        "hipertensión",
        retriever=_FixedRetriever(terminology),
        reranker=CodeReranker(CodeIndex(terminology)),
        dense=dense,
        pool_size=2,
        llm_selection=selection,
        self_consistency=2 / 3,
    )
    assert result.offline_selected is not None
    assert result.offline_signals.retrieval_margin == pytest.approx((0.9 - 0.5) / 0.9)
    assert result.offline_signals.retrieval_entropy > 0.0
    assert result.offline_signals.semantic_similarity is not None
    assert result.llm_signals is not None
    assert result.llm_selected == "E11.9"
    assert result.llm_signals.llm_status == "selected"
    assert result.llm_signals.llm_rank == 2
    assert result.llm_signals.llm_self_consistency == pytest.approx(2 / 3)
    assert result.llm_signals.llm_offline_agreement is not None


def _artifact(selected: str | None) -> LLMRerankArtifact:
    status = "selected" if selected is not None else "none"
    selection = RerankSelectionRecord(
        document_id="doc-1",
        occurrence_index=0,
        mention="hipertensión",
        sentence="Paciente con hipertensión.",
        candidate_codes=("I10", "E11.9"),
        selected_code=selected,
        status=status,
    )
    return LLMRerankArtifact(
        run_id="test",
        split="dev",
        model="fake",
        prompt_version="v1",
        schema_name="schema",
        prompt_sha256="0" * 64,
        pool_per_query=2,
        max_candidates=2,
        documents=(RerankDocumentRecord(document_id="doc-1", selections=(selection,)),),
        calls=1,
        mentions=1,
        selected_mentions=1 if selected is not None else 0,
        null_selections=0 if selected is not None else 1,
        invalid_choices=0,
        missing_selections=0,
        failed_documents=0,
    )


def test_consistency_from_artifacts_computes_n_sample_agreement() -> None:
    """Two/three rerank runs yield majority agreement per mention."""
    same = consistency_from_artifacts([_artifact("I10"), _artifact("I10")])
    assert same == {("doc-1", 0): pytest.approx(1.0)}
    split = consistency_from_artifacts(
        [_artifact("I10"), _artifact("I10"), _artifact("E11.9")]
    )
    assert split == {("doc-1", 0): pytest.approx(2 / 3)}
    assert consistency_from_artifacts([_artifact("I10")]) == {}
    assert (
        consistency_from_artifacts(
            [_artifact("I10"), _artifact("I10")],
            critical_keys={("other", 0)},
        )
        == {}
    )


def test_codiesp_scorer_cli_parses_defaults_and_validates_settings() -> None:
    """The CLI exposes the OOF + OOD scorer with repeatable consistency runs."""
    parsed = build_parser().parse_args(["codiesp-scorer"])
    assert parsed.command == "codiesp-scorer"
    assert parsed.folds == 5
    assert parsed.consistency_run_dir is None
    assert main(["codiesp-scorer", "--pool", "0"]) == 2
    assert main(["codiesp-scorer", "--folds", "1"]) == 2
