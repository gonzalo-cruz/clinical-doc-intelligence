"""Negation and uncertainty cues used to read a field's presence.

The degradation engine inserts these cues before a value, and the renderer's
"no known allergies" wording uses the same language. Extraction needs them to
check that the span it cites actually supports a negated presence: a span that
holds ``penicilina`` alone does not show that the note denies it.

The vocabulary is copied from :mod:`cdi.degrade.tables` rather than imported,
because extraction must not depend on the degradation engine.
``tests/test_b0.py`` pins the copy to its source so it cannot drift silently.
"""

from __future__ import annotations

from cdi.extract.fields import Language

# Cues in the order they are matched; longer phrases are matched first so
# "no presenta" is not read as the shorter "no".
NEGATION_CUES: tuple[tuple[str, Language], ...] = (
    ("no evidence of", Language.EN),
    ("cannot confirm", Language.EN),
    ("no constatar", Language.ES),
    ("no presenta", Language.ES),
    ("denies", Language.EN),
    ("without", Language.EN),
    ("niega", Language.ES),
    ("sin", Language.ES),
)

UNCERTAINTY_CUES: tuple[tuple[str, Language], ...] = (
    ("no descartado", Language.ES),
    ("not excluded", Language.EN),
    ("descartar", Language.ES),
    ("possible", Language.EN),
    ("probable", Language.EN),
    ("posible", Language.ES),
    ("probable", Language.ES),
    ("rule out", Language.EN),
)

# A cue on one side of these does not reach a mention on the other:
# "Niega asma, pero confirma alergia a penicilina" denies asthma, not the
# penicillin allergy. Split clauses at them before associating a cue.
CONTRAST_MARKERS: tuple[str, ...] = (
    "pero",
    "aunque",
    "sin embargo",
    "no obstante",
    "but",
    "however",
    "although",
    "yet",
)
