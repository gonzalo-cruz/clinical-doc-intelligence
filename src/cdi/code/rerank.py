"""Lexical reranking of retrieved CIE-10-ES candidates.

Retrieval answers "which descriptions share words with the mention". That is
enough to get the right code into the candidate list, but not to choose
between relatives. A lone generic label ties with every specific variant that
shares its words: "asma" scores ``Asma no especificada`` and ``Asma
eosinofílica`` alike, and BM25 length normalisation can push the generic code
down when it carries extra words the mention never said (``Migraña, no
especificada, no intratable, …``). Ties are then decided by code order, which
is not a clinical decision.

The reranker re-scores a candidate list **relative to the mention** instead of
only to the corpus:

- **Specificity penalty.** Qualifiers the mention never stated — chronicity,
  severity, laterality, type, stage, treatability, encounter — are evidence
  against a candidate, not neutral text. "dolor crónico" should not prefer a
  post-thoracotomy code just because that description is longer.
- **Unmatched-token penalty, weighted by IDF.** Any description token the
  mention lacks counts against it, and a rare one counts more: adding
  "postoracotomía" makes a code more specific than adding "otro". This handles
  qualifiers that are not in the curated list without pretending to know all
  of Spanish clinical vocabulary.
- **Parenthetical glosses are ignored.** Content in parentheses explains a
  code ("estadio 2 (leve)") rather than adding a qualifier the coder could
  have written, so it must not be penalised as a forgotten detail.
- **A negated qualifier is absent.** ``no intratable`` means the code does not
  require intractability; indexing it against a bare "migraña" would make the
  generic code look more specific than its variants. Scope runs through the
  phrase's continuation words (``sin otra especificación``, ``no debido a``)
  and stops at the first content word, so ``sin desplazamiento de apófisis
  posterior`` still owns the anatomy as specificity.
- **A bare mention prefers the unspecified form.** "migraña" states no aura,
  treatability or frequency. When the description starts with that term and
  marks itself unspecified, it is the code for what the record documents;
  choosing a named subtype would add information the mention never had.

The reranker cannot create a candidate. If retrieval never returned the gold
code, reranking cannot recover it — which is why the coding evaluation reports
retrieval recall and the reranked top-1 as separate numbers. Every candidate
still comes from :class:`cdi.code.Terminology`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from cdi.code.retrieval import Candidate, CodeIndex, _fold, tokenize

RERANK_POOL: Final = 20
QUALIFIER_PENALTY: Final = 0.5
UNMATCHED_PENALTY: Final = 0.3
GENERIC_BONUS: Final = 0.5

# Specificity the mention can state. Only terms that change which code is
# correct belong here: a code that adds "crónica" to a mention that did not say
# it is a different (narrower) diagnosis, whereas "otro" or "no especificada"
# is the generic form and must not be penalised.
QUALIFIERS: Final = frozenset(
    {
        "aguda",
        "agudo",
        "agudos",
        "aura",
        "bilateral",
        "complicacion",
        "complicaciones",
        "confirmados",
        "cronica",
        "cronico",
        "cronicos",
        "derecha",
        "derecho",
        "esencial",
        "estadio",
        "grave",
        "graves",
        "infecciosa",
        "inicial",
        "intratable",
        "izquierda",
        "izquierdo",
        "leve",
        "leves",
        "moderada",
        "moderado",
        "primaria",
        "primario",
        "recurrente",
        "secuela",
        "secundaria",
        "secundario",
        "severo",
        "severa",
        "sindrome",
        "sucesivo",
        "tipo",
        "traumatica",
        "traumatico",
        "unilateral",
    }
)

_PARENTHETICAL: Final = re.compile(r"\([^)]*\)")
_RAW_TOKEN: Final = re.compile(r"[^0-9a-z]+", re.ASCII)
_NEGATIONS: Final = frozenset({"no", "sin"})

# Words that continue a negation phrase without being the negated content:
# "sin otra especificación", "no debido a una sustancia", "intención no
# determinada". Scope stops at the first other token, so a description such as
# "fractura sin desplazamiento de apófisis posterior" still counts the anatomy.
_NEGATION_CONTINUATIONS: Final = frozenset(
    {
        "a",
        "al",
        "de",
        "del",
        "debida",
        "debidas",
        "debido",
        "debidos",
        "determinada",
        "determinadas",
        "determinado",
        "determinados",
        "determinar",
        "el",
        "especificacion",
        "especificaciones",
        "especificada",
        "especificadas",
        "especificado",
        "especificados",
        "intencionada",
        "intencionadas",
        "intencionado",
        "intencionados",
        "la",
        "las",
        "los",
        "mas",
        "otra",
        "otras",
        "otro",
        "otros",
        "ulterior",
        "ulteriores",
        "un",
        "una",
        "unas",
        "unos",
    }
)


@dataclass(frozen=True, slots=True)
class CodeReranker:
    """Re-score retrieved candidates by how well each description fits the mention."""

    index: CodeIndex
    qualifier_penalty: float = QUALIFIER_PENALTY
    unmatched_penalty: float = UNMATCHED_PENALTY
    generic_bonus: float = GENERIC_BONUS

    def __post_init__(self) -> None:
        """Reject negative weights, which would reward missing detail.

        Raises:
            ValueError: If a penalty or the generic bonus is negative.
        """
        if (
            self.qualifier_penalty < 0
            or self.unmatched_penalty < 0
            or self.generic_bonus < 0
        ):
            raise ValueError("rerank weights must be non-negative")

    def rerank(
        self,
        mention: str,
        candidates: Sequence[Candidate],
        *,
        context: str | None = None,
    ) -> list[Candidate]:
        """Return the same candidates ordered by fit to the mention.

        The BM25 score is normalised by the best score in the list, so the
        reranker is comparable across mentions and its penalties do not depend
        on query length. Ties break by code, matching retrieval's determinism.
        ``context`` is accepted for protocol compatibility with contextual
        rerankers; this lexical reranker only reads the mention.

        Args:
            mention: Condition text as written in the document.
            candidates: Retrieved candidates, typically the top-k pool.
            context: Surrounding sentence, ignored by the lexical reranker.

        Returns:
            The candidates with their rerank score. A single candidate is
            returned unchanged and keeps its original retrieval score.
        """
        if not candidates:
            return []
        if len(candidates) == 1:
            return list(candidates)
        best = max(candidate.score for candidate in candidates)
        scale = best if best > 0 else 1.0
        query = set(tokenize(mention))
        rescored = [
            Candidate(
                code=candidate.code,
                description=candidate.description,
                score=(
                    candidate.score / scale
                    - self.qualifier_penalty * self.extra_qualifiers(mention, candidate)
                    - self.unmatched_penalty
                    * self.unmatched_share(query, candidate.description)
                    + self.generic_bonus * self.generic_form(query, candidate)
                ),
            )
            for candidate in candidates
        ]
        return sorted(
            rescored, key=lambda candidate: (-candidate.score, candidate.code)
        )

    def generic_form(self, query: set[str], candidate: Candidate) -> float:
        """Return whether a bare mention should prefer the unspecified form.

        A one-token mention names a code family without stating any qualifier:
        "migraña" says nothing about aura, treatability or chronicity. The table
        encodes that as a description that starts with the term and calls
        itself unspecified ("Migraña, no especificada, …"). Preferring it over
        a named subtype is the coding rule "code only what the record
        documents", not a bonus for length.

        Args:
            query: Tokenised mention.
            candidate: Retrieved candidate.

        Returns:
            ``1.0`` when the description is the unspecified head form, else
            ``0.0``.
        """
        if len(query) != 1:
            return 0.0
        description = tokenize(candidate.description)
        if not description or description[0] not in query:
            return 0.0
        return 1.0 if "no especificad" in _fold(candidate.description) else 0.0

    def extra_qualifiers(self, mention: str, candidate: Candidate) -> int:
        """Return how many specificity qualifiers the description adds.

        Args:
            mention: Condition text as written in the document.
            candidate: Retrieved candidate.

        Returns:
            The number of curated qualifiers present in the description but
            absent from the mention, excluding negated ones.
        """
        return len(self._added_tokens(mention, candidate.description) & QUALIFIERS)

    def unmatched_share(self, query: set[str], description: str) -> float:
        """Return the IDF-weighted share of description tokens not in the query.

        Args:
            query: Tokenised mention.
            description: Official description of a candidate.

        Returns:
            A value in ``[0, 1]``; ``0`` when the description adds nothing.
        """
        text = _PARENTHETICAL.sub(" ", description)
        added = self._added_tokens_from_query(query, description)
        total = sum(self.index.idf(token) for token in sorted(set(tokenize(text))))
        if total <= 0:
            return 0.0
        return sum(self.index.idf(token) for token in sorted(added)) / total

    def _added_tokens(self, mention: str, description: str) -> set[str]:
        """Return description tokens absent from the mention, minus negations."""
        return self._added_tokens_from_query(set(tokenize(mention)), description)

    def _added_tokens_from_query(self, query: set[str], description: str) -> set[str]:
        """Return description tokens outside a query, honouring negations."""
        text = _PARENTHETICAL.sub(" ", description)
        raw = [token for token in _RAW_TOKEN.split(_fold(text)) if token]
        return set(tokenize(text)) - query - _negated_tokens(raw) - _NEGATIONS


def _negated_tokens(raw: list[str]) -> set[str]:
    """Return the tokens a negation makes absent from a description.

    A negation covers its head ("no intratable", "sin aura") and the words
    that continue the phrase the table writes ("sin otra especificación", "no
    debido a una sustancia"): charging the mention for those would reward a
    code that says the opposite. Scope stops at the first other token, so
    "sin desplazamiento de apófisis posterior" still counts the anatomy as
    specificity.

    Args:
        raw: Punctuation-split, accent-folded description tokens.

    Returns:
        Every token inside a negation phrase, excluding the negation word.
    """
    negated: set[str] = set()
    for position, token in enumerate(raw):
        if token not in _NEGATIONS or position + 1 == len(raw):
            continue
        negated.add(raw[position + 1])
        for following in raw[position + 2 :]:
            if following not in _NEGATION_CONTINUATIONS:
                break
            negated.add(following)
    return negated


__all__ = [
    "GENERIC_BONUS",
    "QUALIFIERS",
    "QUALIFIER_PENALTY",
    "RERANK_POOL",
    "UNMATCHED_PENALTY",
    "CodeReranker",
]
