"""The coding fixture: CIE-10-ES gold for the synthetic corpus, and its eval.

The synthetic notes print a Spanish label for a SNOMED concept (D30); the
coding target is CIE-10-ES. :mod:`cdi.code.synthetic_targets` holds the
declared-partial map between the two (D46). This module turns the dev split's
condition rows into coding cases and measures two stages **separately**:

1. **Retrieval.** BM25 must put the gold code in the candidate pool.
   ``recall@k`` is the ceiling no reranker can exceed.
2. **Reranking.** The reranker reorders that pool; ``top-1`` is what it can
   improve.

A fixture case is one distinct mention. Duplicate mentions inside and across
documents collapse into one case with an occurrence count, so a frequent label
does not dominate the accuracy; the row-level coverage is reported beside it.
Two SNOMED concepts sharing a Spanish label would be indistinguishable to a
coder, so the fixture refuses that vocabulary instead of silently keeping the
last concept seen. Condition rows whose concept has no curated Spanish label
(the English ``coding.display`` fallback) are outside the fixture: coding them
would mix languages and measure a different task.

Caveat-ruled-out records are excluded, not scored against a default they
contradict. Today the only resolvable rule is diabetic nephropathy with type 1
diabetes: the map assumes E11.21 (type 2), so a record that documents type 1 is
not a valid example. Recurrence for major depression and the encounter status of
intimate-partner violence are not stated by the corpus, so those caveats stay
declared as approximate targets instead of inventing a record-level rule. The
excluded-row count and the approximate-target count are both reported.

Only synthetic ground truth is read. Nothing here touches real patient data,
and the official table still supplies every code the index can return.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Final

from cdi.code.rerank import RERANK_POOL, CodeReranker
from cdi.code.retrieval import CodeIndex
from cdi.code.synthetic_targets import CAVEATS, target_for
from cdi.extract.criticality import ResourceType
from cdi.extract.fields import Presence
from cdi.ingest.flatten import GroundTruthDocument, GroundTruthField
from cdi.render.terms import SPANISH_CONDITION_TERMS

# SNOMED CT "Type 1 diabetes mellitus". The corpus's curated display vocabulary
# does not include it, but a record may still state it as an untranslated code.
TYPE_1_DIABETES_SNOMED: Final = "46635009"
NEPHROPATHY_SNOMED: Final = "127013003"


@dataclass(frozen=True, slots=True)
class CodingCase:
    """One mention with its CIE-10-ES gold code."""

    mention: str
    gold: str
    snomed: str
    approximate: bool
    occurrences: int = 1


@dataclass(frozen=True, slots=True)
class CodingCoverage:
    """How much of the split the fixture covers, and why the rest does not."""

    condition_rows: int
    in_vocabulary_rows: int
    mapped_rows: int
    unmapped_rows: int
    excluded_rows: int
    outside_vocabulary_rows: int
    distinct_mentions: int
    approximate_mentions: int

    @property
    def vocabulary_share(self) -> float:
        """Return the share of condition rows with a curated Spanish label."""
        if not self.condition_rows:
            return 0.0
        return self.in_vocabulary_rows / self.condition_rows

    @property
    def mapped_share(self) -> float:
        """Return the share of in-vocabulary rows that became fixture cases."""
        if not self.in_vocabulary_rows:
            return 0.0
        return self.mapped_rows / self.in_vocabulary_rows


@dataclass(frozen=True, slots=True)
class CodingFixture:
    """The coding cases built from one split and their coverage."""

    cases: tuple[CodingCase, ...]
    coverage: CodingCoverage


@dataclass(frozen=True, slots=True)
class CodingMiss:
    """One case the reranker does not answer exactly."""

    mention: str
    gold: str
    retrieved: str | None
    reranked: str | None


@dataclass(frozen=True, slots=True)
class CodingSubset:
    """Top-1 counts for one target-quality subset (exact or approximate)."""

    cases: int
    retrieval_top1: int
    rerank_top1: int


@dataclass(frozen=True, slots=True)
class CodingEval:
    """Retrieval and rerank measured on the same coding fixture."""

    coverage: CodingCoverage
    pool_size: int
    cases: int
    retrieved_in_pool: int
    retrieval_top1: int
    rerank_top1: int
    retrieval_credit: float
    rerank_credit: float
    exact: CodingSubset
    approximate: CodingSubset
    misses: tuple[CodingMiss, ...]

    @property
    def recall(self) -> float:
        """Return the share of cases whose gold code reached the pool."""
        return self.retrieved_in_pool / self.cases if self.cases else 0.0

    @property
    def retrieval_accuracy(self) -> float:
        """Return BM25's exact top-1 accuracy."""
        return self.retrieval_top1 / self.cases if self.cases else 0.0

    @property
    def rerank_accuracy(self) -> float:
        """Return the reranker's exact top-1 accuracy."""
        return self.rerank_top1 / self.cases if self.cases else 0.0

    @property
    def top1_gain(self) -> int:
        """Return how many more cases the reranker answers exactly."""
        return self.rerank_top1 - self.retrieval_top1


def build_coding_cases(
    documents: Mapping[str, GroundTruthDocument],
) -> CodingFixture:
    """Build the fixture from a split's condition ground truth.

    Args:
        documents: Ground truth keyed by document id (dev, never golden).

    Returns:
        Distinct coding cases plus row-level coverage counts.

    Raises:
        ValueError: If two mapped concepts share one Spanish label. The
            fixture is keyed by the mention, so the ambiguity must be resolved
            in the vocabulary map, not by insertion order.
    """
    counts: Counter[str] = Counter()
    mapped: dict[str, tuple[str, str]] = {}
    coverage = {
        "condition_rows": 0,
        "in_vocabulary_rows": 0,
        "mapped_rows": 0,
        "unmapped_rows": 0,
        "excluded_rows": 0,
        "outside_vocabulary_rows": 0,
    }
    for document in documents.values():
        codes = frozenset(
            field.value or ""
            for field in document.fields
            if field.resource_type is ResourceType.CONDITION
            and field.field_path == "code"
            and field.presence is Presence.PRESENT
        )
        for snomed in _condition_codes(document.fields):
            coverage["condition_rows"] += 1
            if snomed not in SPANISH_CONDITION_TERMS:
                coverage["outside_vocabulary_rows"] += 1
                continue
            coverage["in_vocabulary_rows"] += 1
            gold = target_for(snomed)
            if gold is None:
                coverage["unmapped_rows"] += 1
                continue
            if _is_excluded(snomed, codes):
                coverage["excluded_rows"] += 1
                continue
            coverage["mapped_rows"] += 1
            mention = SPANISH_CONDITION_TERMS[snomed]
            previous = mapped.get(mention)
            if previous is not None and previous[0] != snomed:
                raise ValueError(
                    f"the label {mention!r} is shared by SNOMED {previous[0]} "
                    f"and {snomed}; the coding fixture cannot tell those "
                    "concepts apart"
                )
            counts[mention] += 1
            mapped[mention] = (snomed, gold)
    cases = tuple(
        CodingCase(
            mention=mention,
            gold=gold,
            snomed=snomed,
            approximate=snomed in CAVEATS,
            occurrences=counts[mention],
        )
        for mention, (snomed, gold) in sorted(mapped.items())
    )
    return CodingFixture(
        cases=cases,
        coverage=CodingCoverage(
            **coverage,
            distinct_mentions=len(cases),
            approximate_mentions=sum(case.approximate for case in cases),
        ),
    )


def evaluate_coding(
    index: CodeIndex,
    fixture: CodingFixture,
    *,
    pool_size: int = RERANK_POOL,
) -> CodingEval:
    """Measure retrieval and reranking on the same fixture.

    Args:
        index: Retrieval index over the official table.
        fixture: Coding cases built from one split.
        pool_size: Candidate depth retrieval supplies to the reranker.

    Returns:
        Counts and hierarchy-aware credit for both stages.

    Raises:
        ValueError: If ``pool_size`` is not positive.
    """
    if pool_size <= 0:
        raise ValueError("pool_size must be positive")
    reranker = CodeReranker(index)
    retrieved_in_pool = 0
    retrieval_top1 = 0
    rerank_top1 = 0
    retrieval_credit = 0.0
    rerank_credit = 0.0
    exact_cases = exact_retrieval = exact_rerank = 0
    approximate_cases = approximate_retrieval = approximate_rerank = 0
    misses: list[CodingMiss] = []
    for case in fixture.cases:
        candidates = index.retrieve(case.mention, k=pool_size)
        codes = [candidate.code for candidate in candidates]
        if case.gold in codes:
            retrieved_in_pool += 1
        exact_retrieval_hit = codes[:1] == [case.gold]
        if exact_retrieval_hit:
            retrieval_top1 += 1
        reranked = reranker.rerank(case.mention, candidates)
        reranked_top = reranked[0].code if reranked else None
        exact_rerank_hit = reranked_top == case.gold
        if exact_rerank_hit:
            rerank_top1 += 1
        else:
            misses.append(
                CodingMiss(
                    mention=case.mention,
                    gold=case.gold,
                    retrieved=codes[0] if codes else None,
                    reranked=reranked_top,
                )
            )
        if case.approximate:
            approximate_cases += 1
            approximate_retrieval += exact_retrieval_hit
            approximate_rerank += exact_rerank_hit
        else:
            exact_cases += 1
            exact_retrieval += exact_retrieval_hit
            exact_rerank += exact_rerank_hit
        retrieval_credit += hierarchy_credit(case.gold, codes[0] if codes else None)
        rerank_credit += hierarchy_credit(case.gold, reranked_top)
    cases = len(fixture.cases)
    return CodingEval(
        coverage=fixture.coverage,
        pool_size=pool_size,
        cases=cases,
        retrieved_in_pool=retrieved_in_pool,
        retrieval_top1=retrieval_top1,
        rerank_top1=rerank_top1,
        retrieval_credit=retrieval_credit / cases if cases else 0.0,
        rerank_credit=rerank_credit / cases if cases else 0.0,
        exact=CodingSubset(exact_cases, exact_retrieval, exact_rerank),
        approximate=CodingSubset(
            approximate_cases, approximate_retrieval, approximate_rerank
        ),
        misses=tuple(misses),
    )


def hierarchy_credit(gold: str, predicted: str | None) -> float:
    """Return CIE-10-ES credit: 1.0 exact, 0.5 parent, 0 otherwise.

    Partial credit is symmetric: it applies when either code is a strict
    ancestor of the other (the prediction is coarser or finer within the same
    branch). A sibling (two codes under the same category) is a different
    diagnosis, so it earns none; this mirrors the evaluation design's
    hierarchy-aware coding metric (§4).

    Args:
        gold: The official gold code.
        predicted: The returned code, or ``None`` when nothing was returned.

    Returns:
        ``1.0``, ``0.5`` or ``0.0``.
    """
    if predicted is None:
        return 0.0
    if predicted == gold:
        return 1.0
    if gold.startswith(predicted) or predicted.startswith(gold):
        return 0.5
    return 0.0


def render_coding_report(result: CodingEval) -> str:
    """Render the retrieval-vs-rerank block the CLI prints and the docs quote.

    Args:
        result: Output of :func:`evaluate_coding`.

    Returns:
        A plain-text report, one metric per line.
    """
    coverage = result.coverage
    cases = result.cases
    return "\n".join(
        [
            (
                f"condition rows: {coverage.condition_rows} "
                f"({coverage.in_vocabulary_rows} with a curated Spanish label, "
                f"{coverage.vocabulary_share:.1%})"
            ),
            (
                f"  mapped: {coverage.mapped_rows} "
                f"({coverage.mapped_share:.1%} of vocabulary rows; "
                f"{coverage.excluded_rows} excluded by caveat)"
            ),
            (f"  unmapped: {coverage.unmapped_rows} (declared situations, D46)"),
            (
                f"  outside vocabulary: {coverage.outside_vocabulary_rows} "
                "(English fallback label, D30)"
            ),
            (
                f"distinct mentions: {coverage.distinct_mentions} "
                f"({coverage.approximate_mentions} approximate targets)"
            ),
            (
                f"exact targets: retrieval top-1 {result.exact.retrieval_top1}/"
                f"{result.exact.cases}, rerank top-1 {result.exact.rerank_top1}/"
                f"{result.exact.cases}"
            ),
            (
                f"approximate targets: retrieval top-1 "
                f"{result.approximate.retrieval_top1}/{result.approximate.cases}, "
                f"rerank top-1 {result.approximate.rerank_top1}/"
                f"{result.approximate.cases}"
            ),
            (
                f"retrieval (BM25, pool {result.pool_size}): "
                f"recall@{result.pool_size} {result.retrieved_in_pool}/{cases} "
                f"({result.recall:.1%}), "
                f"top-1 {result.retrieval_top1}/{cases} "
                f"({result.retrieval_accuracy:.1%}), "
                f"hierarchy credit {result.retrieval_credit:.3f}"
            ),
            (
                f"rerank (pool {result.pool_size}): "
                f"top-1 {result.rerank_top1}/{cases} "
                f"({result.rerank_accuracy:.1%}), "
                f"hierarchy credit {result.rerank_credit:.3f}"
            ),
            (
                f"top-1 gain: {result.top1_gain:+d} cases "
                f"({100 * (result.rerank_accuracy - result.retrieval_accuracy):+.1f} pts)"
            ),
        ]
    )


def _condition_codes(fields: Iterable[GroundTruthField]) -> list[str]:
    """Return present Condition.code values in occurrence order."""
    return [
        field.value
        for field in fields
        if field.resource_type is ResourceType.CONDITION
        and field.field_path == "code"
        and field.presence is Presence.PRESENT
        and field.value
    ]


def _is_excluded(snomed: str, document_codes: frozenset[str]) -> bool:
    """Return whether a record contradicts the map's default for a concept.

    Diabetic nephropathy is mapped to E11.21 because CIE-10-ES requires the
    diabetes type and the map assumes type 2 (D46). A record that also documents
    type 1 diabetes is therefore not a valid example of that gold code.

    Args:
        snomed: SNOMED concept in the condition row.
        document_codes: Every present Condition.code in the same record.

    Returns:
        ``True`` when the row must be excluded from the fixture.
    """
    return snomed == NEPHROPATHY_SNOMED and TYPE_1_DIABETES_SNOMED in document_codes


__all__ = [
    "NEPHROPATHY_SNOMED",
    "TYPE_1_DIABETES_SNOMED",
    "CodingCase",
    "CodingCoverage",
    "CodingEval",
    "CodingFixture",
    "CodingMiss",
    "CodingSubset",
    "build_coding_cases",
    "evaluate_coding",
    "hierarchy_credit",
    "render_coding_report",
]
