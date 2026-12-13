"""CodiEsp out-of-distribution coding: real note spans to CIE-10-ES codes.

CodiEsp annotates whole case reports with CIE-10 (2020) diagnosis codes and
gives no mention spans. A mention-level coding score therefore needs a
localiser, and the project refuses to invent one. This module supplies the
cheapest honest one: a **lexical evidencing** rule that only reads the note.

For each gold code that exists in the CIE-10-ES table, the code's official
description is compared with the note, and the longest contiguous run of shared
content tokens becomes the mention. The run must carry at least one token with
``idf >= IDF_FLOOR``: a token present in more than ~5% of the table's
descriptions is not evidence that the note names this diagnosis. The floor is
deliberately permissive and filters function words, not weak medical ones
("no" is 2.65 and fails; "enfermedad" is 4.60 and passes). The mention is the
note text, not the description, so the retriever is asked to code the words the
note actually used.

Two consequences are reported, not hidden. **Coverage** says how much of the
real code inventory the 2026 table can answer at all; CodiEsp carries the 2020
vintage, so codes that changed or disappeared are unreachable. **Evidencing**
says how often the note lexically names the concept at all; the rest need a
paraphrase-aware localiser and remain outside the reach of a lexical coder.

The measurement is deliberately **oracle-mention and evidence-conditional**: the
gold code selects which span to query, though never the answer. It bounds the
coding step on real text and is not an end-to-end coding score. Row-level
numbers are therefore always printed beside the denominator, and the synthetic
comparison runs the identical procedure on rendered ES notes so the delta
isolates the corpus, not the protocol.

Retrieval and ranking stay separate, the pool is 20 and top-5 is read from the
same candidate list, and hierarchy-aware credit is the same function the
synthetic fixture uses (exact 1.0, ancestor 0.5). Every returned code still
comes from :class:`cdi.code.terminology.Terminology`.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

from cdi.code.rerank import RERANK_POOL, CodeReranker
from cdi.code.retrieval import ABBREVIATIONS, STOPWORDS, CodeIndex, tokenize
from cdi.code.synthetic_targets import target_for
from cdi.eval.codiesp import CodiEspCorpus, CodiEspSplit
from cdi.eval.coding import (
    NEPHROPATHY_SNOMED,
    TYPE_1_DIABETES_SNOMED,
    hierarchy_credit,
)
from cdi.eval.harness import SplitGroundTruth
from cdi.eval.predictions import Variant
from cdi.extract import Language
from cdi.extract.criticality import ResourceType
from cdi.extract.fields import Presence
from cdi.ingest.flatten import GroundTruthDocument
from cdi.render.terms import SPANISH_CONDITION_TERMS

# A token in at most ~5% of the table's descriptions (df ≈ 3,700 of 74,260
# under the index's BM25 idf). The floor filters function words, not weak
# medical ones: "no" is 2.65 and fails, "enfermedad" 4.60 and "hipertensión"
# 6.84 pass. The train sweep in docs/13 shows the composite is flat around it.
IDF_FLOOR: Final = 3.0
TOP_K: Final = 5
MAX_EXAMPLES: Final = 5

_SIN: Final = re.compile(r"\bsin\b", re.IGNORECASE)
_WORD: Final = re.compile(r"[0-9a-z]+", re.ASCII)

logger = logging.getLogger("cdi.eval.codesp_coding")


@dataclass(frozen=True, slots=True)
class LexicalMention:
    """A note span that lexically evidences a gold code."""

    mention: str
    tokens: int
    idf: float


@dataclass(frozen=True, slots=True)
class CodingScores:
    """Retrieval or reranking counts over the evidenced instances."""

    instances: int
    top1: int
    top5: int
    credit: float

    @property
    def top1_share(self) -> float:
        """Return exact top-1 accuracy over the scored instances."""
        return self.top1 / self.instances if self.instances else 0.0

    @property
    def top5_share(self) -> float:
        """Return the share whose gold code is in the first five answers."""
        return self.top5 / self.instances if self.instances else 0.0


@dataclass(frozen=True, slots=True)
class RealCodingResult:
    """One corpus's coverage, evidencing and coding result."""

    label: str
    documents: int
    annotated: int
    covered: int
    evidenced: int
    multi_token: int
    distinct_annotated: int
    distinct_evidenced: int
    pool_size: int
    retrieval: CodingScores
    rerank: CodingScores
    examples: tuple[str, ...] = ()

    @property
    def covered_share(self) -> float:
        """Return the share of annotated instances the 2026 table can answer."""
        return self.covered / self.annotated if self.annotated else 0.0

    @property
    def evidenced_share(self) -> float:
        """Return the share of covered instances with a lexical mention."""
        return self.evidenced / self.covered if self.covered else 0.0

    @property
    def end_to_end(self) -> float:
        """Return top-1 over every annotated instance, not only the evidenced.

        This is the product of coverage, evidencing and reranked top-1: the
        share of annotated diagnoses a lexical localiser plus this coder would
        place first. It bounds the pipeline on real text; it is not an
        end-to-end claim, because the localiser is label-driven.
        """
        if not self.annotated:
            return 0.0
        return self.rerank.top1 / self.annotated


def _fold_with_offsets(text: str) -> tuple[str, list[int]]:
    """Fold ``text`` to lowercase ASCII and map each folded char to its source."""
    characters: list[str] = []
    offsets: list[int] = []
    for position, character in enumerate(text):
        for part in unicodedata.normalize("NFKD", character):
            if unicodedata.combining(part):
                continue
            for folded in part.casefold():
                characters.append(folded)
                offsets.append(position)
    return "".join(characters), offsets


def note_tokens(text: str) -> tuple[tuple[str, int, int], ...]:
    """Return folded content tokens with their character spans in ``text``.

    Abbreviations expand exactly as they do on the query side of retrieval, and
    every expanded token keeps the span of the abbreviation it came from, so a
    mention is always a slice of the original note.

    Args:
        text: Note text as written.

    Returns:
        ``(token, start, end)`` tuples in text order.
    """
    folded, offsets = _fold_with_offsets(text)
    tokens: list[tuple[str, int, int]] = []
    for match in _WORD.finditer(folded):
        start = offsets[match.start()]
        end = offsets[match.end() - 1] + 1
        word = match.group()
        for token in ABBREVIATIONS.get(word, (word,)):
            if token not in STOPWORDS:
                tokens.append((token, start, end))
    return tuple(tokens)


def label_tokens(description: str) -> tuple[str, ...]:
    """Return the description's positive content tokens, as the index sees them.

    The negated tail after ``sin`` is dropped for the same reason the index
    drops it: it names what the code excludes, so it is not evidence for the
    code. ``no especificada`` is dropped by :func:`tokenize`.
    """
    head = _SIN.split(description, maxsplit=1)[0]
    return tuple(tokenize(head))


def longest_overlap(note: Sequence[str], label: Sequence[str]) -> tuple[int, int, int]:
    """Return the longest contiguous run shared by note and label tokens.

    Args:
        note: Note tokens in text order.
        label: Description tokens in description order.

    Returns:
        ``(start, end, length)`` over ``note``; the earliest run wins a tie, so
        the mention is deterministic.
    """
    best = (0, 0, 0)
    previous = [0] * (len(label) + 1)
    for index, token in enumerate(note, start=1):
        current = [0] * (len(label) + 1)
        for position, candidate in enumerate(label, start=1):
            if token == candidate:
                current[position] = previous[position - 1] + 1
                if current[position] > best[2]:
                    best = (index - current[position], index, current[position])
        previous = current
    return best


def find_mention(
    index: CodeIndex,
    text: str,
    tokens: Sequence[tuple[str, int, int]],
    code: str,
    *,
    idf_floor: float = IDF_FLOOR,
) -> LexicalMention | None:
    """Return the note's lexical mention of ``code``, or ``None``.

    Args:
        index: Retrieval index over the official table; supplies the code's
            description and the token IDFs.
        text: Note text, used to slice the mention.
        tokens: Output of :func:`note_tokens` for the same text.
        code: Gold code to evidence; it must exist in the table.
        idf_floor: Minimum IDF the run's most informative token must reach.

    Returns:
        The mention, its token count and its highest token IDF, or ``None``
        when the note shares no qualifying run with the description.
    """
    description = index.terminology.require(code).description
    start, end, length = longest_overlap(
        [token for token, _, _ in tokens], label_tokens(description)
    )
    if length == 0:
        return None
    idf = max(index.idf(token) for token, _, _ in tokens[start:end])
    if idf < idf_floor:
        return None
    return LexicalMention(
        mention=text[tokens[start][1] : tokens[end - 1][2]],
        tokens=length,
        idf=idf,
    )


def _score(
    index: CodeIndex,
    reranker: CodeReranker,
    mentions: Iterable[tuple[str, str]],
    pool_size: int,
) -> tuple[CodingScores, CodingScores]:
    """Score mention/gold pairs for retrieval and reranking."""
    retrieval_top1 = retrieval_top5 = rerank_top1 = rerank_top5 = 0
    retrieval_credit = rerank_credit = 0.0
    instances = 0
    for mention, gold in mentions:
        instances += 1
        candidates = index.retrieve(mention, k=pool_size)
        codes = [candidate.code for candidate in candidates]
        retrieval_top1 += codes[:1] == [gold]
        retrieval_top5 += gold in codes[:TOP_K]
        retrieval_credit += hierarchy_credit(gold, codes[0] if codes else None)
        reranked = [
            candidate.code for candidate in reranker.rerank(mention, candidates)
        ]
        rerank_top1 += reranked[:1] == [gold]
        rerank_top5 += gold in reranked[:TOP_K]
        rerank_credit += hierarchy_credit(gold, reranked[0] if reranked else None)
    return (
        CodingScores(
            instances=instances,
            top1=retrieval_top1,
            top5=retrieval_top5,
            credit=retrieval_credit / instances if instances else 0.0,
        ),
        CodingScores(
            instances=instances,
            top1=rerank_top1,
            top5=rerank_top5,
            credit=rerank_credit / instances if instances else 0.0,
        ),
    )


def _result(
    label: str,
    documents: int,
    annotated: Sequence[str],
    covered: Sequence[str],
    evidenced: Sequence[str],
    multi_token: int,
    mentions: Sequence[tuple[str, str]],
    examples: Sequence[str],
    index: CodeIndex,
    pool_size: int,
    reranker: CodeReranker,
) -> RealCodingResult:
    """Assemble one corpus's result from the per-instance rows."""
    retrieval, rerank = _score(index, reranker, mentions, pool_size)
    return RealCodingResult(
        label=label,
        documents=documents,
        annotated=len(annotated),
        covered=len(covered),
        evidenced=len(evidenced),
        multi_token=multi_token,
        distinct_annotated=len(set(annotated)),
        distinct_evidenced=len(set(evidenced)),
        pool_size=pool_size,
        retrieval=retrieval,
        rerank=rerank,
        examples=tuple(examples[:MAX_EXAMPLES]),
    )


def _log_examples(examples: Sequence[str]) -> None:
    """Log up to ``MAX_EXAMPLES`` evidenced spans for a manual sanity check."""
    for example in examples[:MAX_EXAMPLES]:
        logger.debug("  %s", example)


def evaluate_codesp_coding(
    index: CodeIndex,
    corpus: CodiEspCorpus,
    split: CodiEspSplit | str,
    *,
    pool_size: int = RERANK_POOL,
    idf_floor: float = IDF_FLOOR,
) -> RealCodingResult:
    """Measure evidencing and coding on one CodiEsp split.

    Args:
        index: Retrieval index over the official table.
        corpus: Loaded and verified CodiEsp corpus.
        split: Split to score; only its annotated diagnosis codes are read.
        pool_size: Candidate depth retrieval supplies to the reranker.
        idf_floor: Minimum IDF for a token to count as lexical evidence.

    Returns:
        Coverage, evidencing, retrieval and reranking counts for the split.

    Raises:
        ValueError: If ``pool_size`` is smaller than ``TOP_K`` or ``idf_floor``
            is negative.
    """
    _validate(pool_size, idf_floor)
    cases = corpus.for_split(split)
    split_name = CodiEspSplit(split)
    annotated: list[str] = []
    covered: list[str] = []
    evidenced: list[str] = []
    mentions: list[tuple[str, str]] = []
    examples: list[str] = []
    multi_token = 0
    for case in cases:
        tokens = note_tokens(case.text)
        for code in case.codes:
            annotated.append(code)
            if code not in index.terminology:
                continue
            covered.append(code)
            found = find_mention(index, case.text, tokens, code, idf_floor=idf_floor)
            if found is None:
                continue
            evidenced.append(code)
            multi_token += found.tokens >= 2
            mentions.append((found.mention, code))
            examples.append(
                f"{case.article_id} {code} <- {found.mention!r} "
                f"({found.tokens} token(s), idf {found.idf:.1f})"
            )
    _log_examples(examples)
    return _result(
        label=f"CodiEsp {split_name.value} (real Spanish case reports)",
        documents=len(cases),
        annotated=annotated,
        covered=covered,
        evidenced=evidenced,
        multi_token=multi_token,
        mentions=mentions,
        examples=examples,
        index=index,
        pool_size=pool_size,
        reranker=CodeReranker(index),
    )


def evaluate_synthetic_coding(
    index: CodeIndex,
    split: SplitGroundTruth,
    *,
    variant: Variant = Variant.CLEAN,
    pool_size: int = RERANK_POOL,
    idf_floor: float = IDF_FLOOR,
) -> RealCodingResult:
    """Run the identical evidence-and-code procedure on rendered ES notes.

    The synthetic side is the control: same table, same localiser, same
    retriever, so the delta against CodiEsp isolates the corpus and its
    vocabulary. Only Spanish documents enter; the English notes state the
    English display fallback, which is outside the Spanish coding vocabulary by
    design (D30). Unmapped D46 concepts stay out, and the one implemented
    caveat (diabetic nephropathy with documented type 1 diabetes) is excluded as
    the synthetic fixture excludes it.

    Args:
        index: Retrieval index over the official table.
        split: Loaded dev/calibration/golden split; never the golden split for
            iteration, though this module never writes anything.
        variant: Note variant to read (clean or degraded).
        pool_size: Candidate depth retrieval supplies to the reranker.
        idf_floor: Minimum IDF for a token to count as lexical evidence.

    Returns:
        Coverage, evidencing, retrieval and reranking counts for ES documents.

    Raises:
        ValueError: If ``pool_size`` is smaller than ``TOP_K`` or ``idf_floor``
            is negative.
    """
    _validate(pool_size, idf_floor)
    annotated: list[str] = []
    covered: list[str] = []
    evidenced: list[str] = []
    mentions: list[tuple[str, str]] = []
    examples: list[str] = []
    multi_token = 0
    documents = 0
    for document_id in sorted(split.documents):
        if split.language_of(document_id) is not Language.ES:
            continue
        document = split.documents[document_id]
        text = split.texts[document_id][variant]
        tokens = note_tokens(text)
        present = _condition_codes(document)
        documents += 1
        for snomed in _condition_values(document):
            if snomed not in SPANISH_CONDITION_TERMS:
                continue
            gold = target_for(snomed)
            if gold is None:
                continue
            if _is_excluded(snomed, present):
                continue
            annotated.append(gold)
            if gold not in index.terminology:
                continue
            covered.append(gold)
            found = find_mention(index, text, tokens, gold, idf_floor=idf_floor)
            if found is None:
                continue
            evidenced.append(gold)
            multi_token += found.tokens >= 2
            mentions.append((found.mention, gold))
            examples.append(
                f"{document_id} {gold} <- {found.mention!r} "
                f"({found.tokens} token(s), idf {found.idf:.1f})"
            )
    _log_examples(examples)
    return _result(
        label=f"synthetic {variant.value} ES notes",
        documents=documents,
        annotated=annotated,
        covered=covered,
        evidenced=evidenced,
        multi_token=multi_token,
        mentions=mentions,
        examples=examples,
        index=index,
        pool_size=pool_size,
        reranker=CodeReranker(index),
    )


def _validate(pool_size: int, idf_floor: float) -> None:
    """Reject settings that would make top-5 or the evidence rule meaningless."""
    if pool_size < TOP_K:
        raise ValueError(f"pool_size must be at least {TOP_K}")
    if idf_floor < 0:
        raise ValueError("idf_floor must not be negative")


def _condition_values(document: GroundTruthDocument) -> list[str]:
    """Return present Condition.code values in occurrence order."""
    return [
        field.value
        for field in document.fields
        if field.resource_type is ResourceType.CONDITION
        and field.field_path == "code"
        and field.presence is Presence.PRESENT
        and field.value
    ]


def _condition_codes(document: GroundTruthDocument) -> frozenset[str]:
    """Return every present Condition.code, for the D46 exclusion."""
    return frozenset(_condition_values(document))


def _is_excluded(snomed: str, document_codes: frozenset[str]) -> bool:
    """Return whether the D46 caveat rules this row out of the fixture.

    Diabetic nephropathy maps to E11.21 and assumes type 2 diabetes; a record
    that also documents type 1 diabetes is not a valid example of that code.
    """
    return snomed == NEPHROPATHY_SNOMED and TYPE_1_DIABETES_SNOMED in document_codes


def render_codesp_report(results: Sequence[RealCodingResult]) -> str:
    """Render the report the CLI prints and the docs quote.

    Args:
        results: One result per corpus; the first is CodiEsp and a second, when
            present, is the synthetic control.

    Returns:
        A plain-text report with one block per corpus and, for two results, the
        synthetic-to-real delta.
    """
    lines: list[str] = []
    for result in results:
        lines.extend(_render_block(result))
    if len(results) == 2:
        lines.extend(_render_delta(results[0], results[1]))
    return "\n".join(lines)


def _render_block(result: RealCodingResult) -> list[str]:
    """Render one corpus block with every rate next to its denominator."""
    retrieval = result.retrieval
    rerank = result.rerank
    return [
        result.label,
        (
            f"  {result.documents} documents, {result.annotated} annotated "
            f"diagnosis instances ({result.distinct_annotated} distinct codes)"
        ),
        (
            f"  covered by the CIE-10-ES table: {result.covered}/"
            f"{result.annotated} ({result.covered_share:.1%})"
        ),
        (
            f"  lexically evidenced: {result.evidenced}/{result.covered} "
            f"({result.evidenced_share:.1%} of covered; "
            f"{result.distinct_evidenced} distinct codes; "
            f"{result.multi_token} with a 2+ token run)"
        ),
        (
            f"  retrieval (BM25, pool {result.pool_size}): "
            f"top-1 {retrieval.top1}/{retrieval.instances} "
            f"({retrieval.top1_share:.1%}), "
            f"top-5 {retrieval.top5}/{retrieval.instances} "
            f"({retrieval.top5_share:.1%}), "
            f"hierarchy credit {retrieval.credit:.3f}"
        ),
        (
            f"  rerank: top-1 {rerank.top1}/{rerank.instances} "
            f"({rerank.top1_share:.1%}), "
            f"top-5 {rerank.top5}/{rerank.instances} "
            f"({rerank.top5_share:.1%}), "
            f"hierarchy credit {rerank.credit:.3f}"
        ),
        (
            "  end to end (covered x evidenced x rerank top-1): "
            f"{result.end_to_end:.1%} of annotated"
        ),
    ]


def _render_delta(real: RealCodingResult, synthetic: RealCodingResult) -> list[str]:
    """Render the synthetic-minus-real delta for the same procedure."""
    return [
        "",
        "synthetic -> real delta (identical localiser, table and coder)",
        _delta_line(
            "table coverage",
            synthetic.covered_share,
            real.covered_share,
        ),
        _delta_line(
            "lexical evidencing (of covered)",
            synthetic.evidenced_share,
            real.evidenced_share,
        ),
        _delta_line(
            "rerank top-1", synthetic.rerank.top1_share, real.rerank.top1_share
        ),
        _delta_line(
            "rerank top-5", synthetic.rerank.top5_share, real.rerank.top5_share
        ),
        (
            f"  hierarchy credit: {synthetic.rerank.credit:.3f} -> "
            f"{real.rerank.credit:.3f} "
            f"({real.rerank.credit - synthetic.rerank.credit:+.3f})"
        ),
        _delta_line("end to end", synthetic.end_to_end, real.end_to_end),
    ]


def _delta_line(label: str, synthetic: float, real: float) -> str:
    """Render one synthetic -> real rate comparison in percentage points."""
    return (
        f"  {label}: {synthetic:.1%} -> {real:.1%} "
        f"({100 * (real - synthetic):+.1f} pts)"
    )


def write_codesp_report(
    results: Sequence[RealCodingResult],
    path: Path,
    *,
    split: str,
    pool_size: int,
    idf_floor: float,
) -> Path:
    """Write the numeric report for reproducibility and later reuse.

    Args:
        results: One result per corpus.
        path: JSON destination; parent directories are created.
        split: CodiEsp split the first result was measured on.
        pool_size: Candidate depth used for retrieval.
        idf_floor: Evidence floor used for the run.

    Returns:
        The path written.

    Raises:
        OSError: If the file cannot be written.
    """
    payload = {
        "codiesp_split": split,
        "pool_size": pool_size,
        "idf_floor": idf_floor,
        "results": [asdict(result) for result in results],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


__all__ = [
    "IDF_FLOOR",
    "TOP_K",
    "CodingScores",
    "LexicalMention",
    "RealCodingResult",
    "evaluate_codesp_coding",
    "evaluate_synthetic_coding",
    "find_mention",
    "label_tokens",
    "longest_overlap",
    "note_tokens",
    "render_codesp_report",
    "write_codesp_report",
]
