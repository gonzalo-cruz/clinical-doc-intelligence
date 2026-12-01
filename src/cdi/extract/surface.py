"""Surface-form normalisation shared by extraction and evaluation.

Grounding compares the text a note prints, not the canonical value the
pipeline stores: a condition's evidence must carry its display term, never its
code (D30). Extraction and the evaluator must agree on that comparison or a
span would pass one and fail the other, so both normalise through this module.
Value equality is a different question and stays accent-sensitive.
"""

from __future__ import annotations

import unicodedata


def normalise_surface(text: str) -> str:
    """Return the comparison form of a surface string.

    NFKD plus combining-mark removal makes accent loss invisible, as OCR and
    some models produce ``hipertension`` for ``hipertensión``. Case folding
    removes capitalisation, and whitespace runs collapse to one space so a
    quote that joins two lines still matches the note.

    Args:
        text: Raw text from the note, a quote or a label.

    Returns:
        The normalised string.
    """
    decomposed = unicodedata.normalize("NFKD", text)
    unaccented = "".join(
        character for character in decomposed if not unicodedata.combining(character)
    )
    return " ".join(unaccented.casefold().split())


def contains_surface_form(span_text: str, surface_form: str) -> bool:
    """Return whether a cited span contains a surface form after normalisation.

    Args:
        span_text: Text of the evidence span, read from the note.
        surface_form: Text the note is expected to print for the field.

    Returns:
        ``True`` when the normalised surface form appears in the normalised
        span. An empty surface form is never contained.
    """
    expected = normalise_surface(surface_form)
    return bool(expected) and expected in normalise_surface(span_text)
