"""Lexical CIE-10-ES retrieval: mention text in, ranked official codes out.

Coding v0 is retrieval, not generation. A condition mention ("hipertensión
arterial esencial") is scored against the official diagnosis descriptions, and
the top-k candidates are returned with the code, the description and the score.
Generation is deliberately absent: a model that writes a plausible code can
invent one, and the acceptance rule for this stage is that every returned code
exists in the official table.

Retrieval is BM25 over accent-folded Spanish tokens. The choice is pragmatic:
the corpus is small, the vocabulary is controlled, and BM25 needs no model,
no GPU and no network, so the coding path runs offline and its failures are
explainable (a term that is not in any description scores nothing). A reranker
(FE-07) can improve ranking later; it cannot repair a candidate list that never
contained the right code, which is why the two stages are measured separately.

The index is built from :class:`cdi.code.Terminology`, so a candidate's code is
in the official table by construction — there is no path that fabricates one.
The query-side abbreviation table is declared **partial**, the same convention
as the Spanish display terms (D30): it covers the shorthand the notes and
reports in scope use most, and an unknown abbreviation simply contributes no
extra terms instead of guessing.

Scope: this retriever returns CIE-10-ES codes. The synthetic corpus states
SNOMED codes in its ground truth, so scoring synthetic conditions against this
index requires a SNOMED-to-CIE-10-ES map that v0 does not have; the real-text
coding evaluation (CodiEsp, F4) is the O(1) path this module serves.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from cdi.code.terminology import (
    CodeEntry,
    InvalidCodeError,
    Terminology,
    canonical_code,
)

BM25_K1: Final = 1.5
BM25_B: Final = 0.75
DEFAULT_TOP_K: Final = 5

_TOKEN_SEPARATOR: Final = re.compile(r"[^0-9a-z]+", re.ASCII)
_UNSPECIFIED: Final = re.compile(r"\bno especificad[oa]s?\b")

# Spanish function words that carry no diagnosis signal. Descriptions are
# short, so keeping "de"/"la" would add noise to nearly every document.
STOPWORDS: Final = frozenset(
    {
        "a",
        "al",
        "con",
        "de",
        "del",
        "e",
        "el",
        "en",
        "entre",
        "la",
        "las",
        "lo",
        "los",
        "o",
        "para",
        "por",
        "sin",
        "su",
        "sus",
        "un",
        "una",
        "y",
    }
)

# Query-side shorthand expansion. Keys are accent-folded, lowercase tokens.
ABBREVIATIONS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "acv": ("accidente", "cerebrovascular"),
        "avc": ("accidente", "cerebrovascular"),
        "dlp": ("dislipidemia",),
        "dislipemia": ("dislipidemia",),
        "dm1": ("diabetes", "mellitus", "tipo", "1"),
        "dm2": ("diabetes", "mellitus", "tipo", "2"),
        "epoc": ("enfermedad", "pulmonar", "obstructiva", "cronica"),
        "erc": ("enfermedad", "renal", "cronica"),
        "fa": ("fibrilacion", "auricular"),
        "hta": ("hipertension",),
        "iam": ("infarto", "agudo", "miocardio"),
        "icc": ("insuficiencia", "cardiaca", "congestiva"),
        "irc": ("insuficiencia", "renal", "cronica"),
        "sdr": ("sindrome",),
        "tep": ("tromboembolismo", "pulmonar"),
        "tvp": ("trombosis", "venosa", "profunda"),
    }
)


@dataclass(frozen=True, slots=True)
class Candidate:
    """One retrieved code, ranked by its BM25 score."""

    code: str
    description: str
    score: float


class CodeIndex:
    """A BM25 index over one terminology table."""

    __slots__ = (
        "_average_length",
        "_b",
        "_docs",
        "_idf",
        "_k1",
        "_lengths",
        "_postings",
        "_terminology",
    )

    def __init__(
        self,
        terminology: Terminology,
        *,
        k1: float = BM25_K1,
        b: float = BM25_B,
    ) -> None:
        """Tokenise every description and build the inverted index.

        Args:
            terminology: Official table the index may answer from.
            k1: BM25 term-frequency saturation.
            b: BM25 length normalisation.
        """
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 needs k1 > 0 and 0 <= b <= 1")
        self._terminology = terminology
        self._k1 = k1
        self._b = b
        docs = list(terminology)
        postings: dict[str, dict[int, int]] = defaultdict(dict)
        lengths: list[int] = []
        for position, entry in enumerate(docs):
            tokens = _index_tokens(entry.description)
            lengths.append(len(tokens))
            for token in tokens:
                postings[token][position] = postings[token].get(position, 0) + 1
        document_count = len(docs)
        average = sum(lengths) / document_count if document_count else 0.0
        self._docs = docs
        self._lengths = lengths
        self._average_length = average
        self._postings = {
            token: dict(frequencies) for token, frequencies in postings.items()
        }
        self._idf = {
            token: math.log(
                1 + (document_count - len(frequencies) + 0.5) / (len(frequencies) + 0.5)
            )
            for token, frequencies in self._postings.items()
        }

    @property
    def terminology(self) -> Terminology:
        """Return the table every candidate code is guaranteed to belong to."""
        return self._terminology

    def idf(self, token: str) -> float:
        """Return the inverse document frequency of an indexed token.

        A token that no description contains has zero weight, never a default:
        callers use this to measure how much a description adds beyond a
        mention without inventing evidence for an unseen term.

        Args:
            token: Accent-folded token, as produced by :func:`tokenize`.

        Returns:
            The token's IDF, or ``0.0`` when it is not in the index.
        """
        return self._idf.get(token, 0.0)

    @property
    def size(self) -> int:
        """Return the number of indexed codes."""
        return len(self._docs)

    def retrieve(self, mention: str, k: int = DEFAULT_TOP_K) -> list[Candidate]:
        """Return the best official codes for a condition mention.

        An exact code query returns just that code (when it is assignable), so
        the index also answers the trivial case without ranking noise. A blank
        or non-informative mention returns an empty list; the caller decides
        whether that means "abstain", never this function.

        Args:
            mention: Condition text as written in the document.
            k: Maximum number of candidates.

        Returns:
            Candidates ordered by descending score, ties by code.

        Raises:
            ValueError: If ``k`` is not positive.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        exact = self._exact_code(mention)
        if exact is not None:
            return [exact]
        tokens = list(dict.fromkeys(tokenize(mention)))
        if not tokens:
            return []
        scores: dict[int, float] = defaultdict(float)
        for token in tokens:
            idf = self._idf.get(token)
            frequencies = self._postings.get(token)
            if idf is None or frequencies is None:
                continue
            for position, frequency in frequencies.items():
                length = self._lengths[position]
                normaliser = self._k1 * (
                    1 - self._b + self._b * length / self._average_length
                )
                scores[position] += (
                    idf * frequency * (self._k1 + 1) / (frequency + normaliser)
                )
        ranked = sorted(
            scores.items(), key=lambda item: (-item[1], self._docs[item[0]].code)
        )
        return [
            Candidate(
                code=self._docs[position].code,
                description=self._docs[position].description,
                score=score,
            )
            for position, score in ranked[:k]
        ]

    def retrieve_codes(self, mention: str, k: int = DEFAULT_TOP_K) -> list[str]:
        """Return only the codes of :meth:`retrieve`, in the same order."""
        return [candidate.code for candidate in self.retrieve(mention, k=k)]

    def _exact_code(self, mention: str) -> Candidate | None:
        """Return the mention as a candidate when it is an assignable code."""
        try:
            code = canonical_code(mention)
        except InvalidCodeError:
            return None
        if code not in self._terminology:
            return None
        entry: CodeEntry = self._terminology.require(code)
        return Candidate(code=entry.code, description=entry.description, score=1.0)


def tokenize(text: str) -> list[str]:
    """Return the accent-folded, abbreviation-expanded terms of a text.

    ``no especificada`` is dropped because it names the generic form of the
    head concept rather than new clinical content: indexing it would make
    "insuficiencia cardíaca" a longer document than the specific variants and
    push the unspecified code down the list.

    Args:
        text: Spanish (or code-switched) condition text.

    Returns:
        Lowercase ASCII tokens without stopwords, in text order.
    """
    folded = _fold(text).casefold()
    folded = _UNSPECIFIED.sub(" ", folded)
    tokens: list[str] = []
    for token in _TOKEN_SEPARATOR.split(folded):
        if not token:
            continue
        tokens.extend(ABBREVIATIONS.get(token, (token,)))
    return [token for token in tokens if token not in STOPWORDS]


def _fold(text: str) -> str:
    """Return lowercase text without combining accents."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(
        character for character in decomposed if not unicodedata.combining(character)
    ).casefold()


def _index_tokens(description: str) -> list[str]:
    """Return the positive terms of an official description.

    A description says what the code *is* and then, often, what it is not:
    ``Enfermedad cardíaca hipertensiva sin insuficiencia cardíaca``. Indexing
    the negated tail would make that code a strong match for "insuficiencia
    cardíaca", which is the opposite of its meaning. The head before ``sin`` is
    the positive label, so only that part is indexed.
    """
    head = re.split(r"\bsin\b", _fold(description), maxsplit=1)[0]
    return tokenize(head)


__all__ = [
    "ABBREVIATIONS",
    "BM25_B",
    "BM25_K1",
    "DEFAULT_TOP_K",
    "STOPWORDS",
    "Candidate",
    "CodeIndex",
    "tokenize",
]
