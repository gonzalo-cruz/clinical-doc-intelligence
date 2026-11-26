"""Curated Spanish display terms for the corpus's most frequent diagnoses.

A note that prints the SNOMED code beside each diagnosis turns coding into
copying, so the renderer writes a human label and keeps the code as metadata
(D27, D28). The table below is **declared partial**: it covers the 50 codes
that account for 5,763 of the 6,486 condition rows (88.9%) the discharge-episode
filter keeps in the 620-patient corpus (seed ``20260101``, FC-13). The remaining
148 codes fall back to the English ``coding.display`` the generator states,
which keeps Spanish notes mixed-language for those codes; inventing a
translation would be worse than naming the gap. English notes require that
source display: the Spanish table is not an English fallback.

The labels are our own clinical Spanish (CIE-10-ES style), not a SNOMED
Spanish edition: no licensed translation is reproduced. They are chosen for
clinical fidelity, not to fit the realism study's surface regexes; cue words
inside a fixed label vocabulary ("pendiente", "sin aura") are excluded from the
clean-text cue count by measuring outside diagnosis-label spans (FC-14). Codes
are looked up as canonical strings, the same form ``flatten`` writes, and this
module never returns the bare code.
"""

from __future__ import annotations

import re
from types import MappingProxyType
from typing import Final

from cdi.extract import Language
from cdi.render.model import RenderError

SPANISH_CONDITION_TERMS: Final[MappingProxyType[str, str]] = MappingProxyType(
    {
        "314529007": "revisión de medicación pendiente",
        "224299000": "educación universitaria",
        "73595000": "estrés",
        "160903007": "empleo a tiempo completo",
        "307426000": "cistitis infecciosa aguda",
        "422650009": "aislamiento social",
        "423315002": "contacto social limitado",
        "82423001": "dolor crónico",
        "714628002": "prediabetes",
        "271737000": "anemia",
        "446654005": "persona refugiada",
        "162864005": "obesidad",
        "6525002": "drogodependencia",
        "196416002": "molares incluidos",
        "160968000": "conducta de riesgo",
        "124171000119105": "migraña crónica intratable sin aura",
        "40055000": "sinusitis crónica",
        "59621000": "hipertensión arterial esencial",
        "706893006": "víctima de violencia de pareja",
        "278860009": "lumbalgia crónica",
        "160904001": "empleo a tiempo parcial",
        "161744009": "antecedente de aborto",
        "1121000119107": "cervicalgia crónica",
        "37796009": "migraña",
        "266948004": "antecedentes penales",
        "55822004": "hiperlipidemia",
        "237602007": "síndrome metabólico",
        "370143000": "trastorno depresivo mayor",
        "235595009": "enfermedad por reflujo gastroesofágico",
        "741062008": "fuera de la población activa",
        "127013003": "nefropatía diabética",
        "302870006": "hipertrigliceridemia",
        "44054006": "diabetes mellitus tipo 2",
        "225444004": "riesgo de suicidio",
        "21897009": "trastorno de ansiedad generalizada",
        "414545008": "cardiopatía isquémica",
        "274531002": "hallazgos anormales en imagen cardiaca y coronaria",
        "431855005": "enfermedad renal crónica estadio 1",
        "195967001": "asma",
        "399261000": "antecedente de bypass coronario",
        "235919008": "litiasis vesicular",
        "239873007": "artrosis de rodilla",
        "10939881000119105": "consumo de alcohol de riesgo",
        "424393004": "violencia en el entorno",
        "90781000119102": "microalbuminuria por diabetes tipo 2",
        "431856006": "enfermedad renal crónica estadio 2",
        "1187604002": "servicio militar",
        "428251008": "antecedente de apendicectomía",
        "399211009": "antecedente de infarto de miocardio",
        "9014002": "psoriasis",
    }
)


def condition_display(code: str, display: str | None, language: Language) -> str:
    """Return the label a note prints for a coded diagnosis.

    Spanish prefers the curated term and falls back to the source display.
    English requires the source display: the curated table is Spanish, and
    using it in an English note would silently switch language. The bare code
    is never a candidate.

    Args:
        code: Canonical diagnosis code as flattened (upper-case SNOMED).
        display: Human label the source record states, if any.
        language: Language of the note being rendered.

    Returns:
        The text the note uses in place of the code.

    Raises:
        RenderError: If no usable label exists, or the only candidate is the
            code or a bare number.
    """
    curated = SPANISH_CONDITION_TERMS.get(code)
    candidates = (curated, display) if language is Language.ES else (display,)
    for candidate in candidates:
        if _is_label(candidate, code):
            return candidate
    raise RenderError(f"condition {code} has no display term; refusing to print a code")


_LONG_NUMBER = re.compile(r"\b\d{6,}\b")


def _is_label(candidate: str | None, code: str) -> bool:
    """Return whether a candidate is prose rather than the code or a number."""
    if not candidate:
        return False
    stripped = candidate.strip()
    if not stripped or stripped.isdigit() or stripped == code:
        return False
    if re.search(rf"(?<!\w){re.escape(code)}(?!\w)", stripped):
        return False
    return _LONG_NUMBER.search(stripped) is None
