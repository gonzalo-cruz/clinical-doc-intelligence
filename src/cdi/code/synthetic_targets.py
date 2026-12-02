"""CIE-10-ES targets for the synthetic corpus's top-50 SNOMED conditions.

The rendered notes state a Spanish label for a SNOMED concept (D30), while the
project's coding target is CIE-10-ES. The synthetic benchmark therefore needs a
SNOMED-to-CIE-10-ES map for the vocabulary the notes actually print. This
module is that map: **45 of the 50 codes are mapped**, and the other five are
declared unmapped with a reason instead of being forced onto a code that does
not mean the same thing.

Scope and rules:

- **A diagnosis is not a situation.** "Medication review due", "university
  education", "full-time employment" and "not in the labour force" are social
  or care-management situations. CIE-10-ES can describe some of them as Z
  codes, but those codes are problems *related to* the situation, not the
  situation itself; mapping them would teach the coder a false equivalence.
  They stay unmapped, and the coding fixture skips them.
- **The code must exist in the official table.** Tests assert every target
  against the downloaded table (`--check` for the index is the same rule).
- **One code per concept, with the awkward ones declared.** CIE-10-ES demands
  details the SNOMED concept does not carry — diabetes type for diabetic
  nephropathy, single versus recurrent episode for major depression, chronicity
  for low back pain. The chosen default and its caveat are in ``CAVEATS``; the
  fixture builder is responsible for excluding records the caveat rules out.
- **Approximate is labelled approximate.** Social determinants whose exact
  CIE-10-ES equivalent is absent use the closest generic Z code and say so.
  The fixture reports coverage, so an approximate target is visible rather than
  hidden in a single accuracy number.

This table is evaluation data, not a production coding rule. The production
path retrieves from the official table (:mod:`cdi.code.retrieval`); nothing here
lets a code bypass the table.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

# SNOMED concept -> CIE-10-ES diagnosis. Keys are the canonical strings the
# corpus flattening writes; see cdi.render.terms for the label each one prints.
SYNTHETIC_TARGETS: Final[Mapping[str, str]] = MappingProxyType(
    {
        # Mental health and lifestyle situations with a direct Z/F code.
        "73595000": "Z73.3",  # estrés -> estrés no clasificado bajo otro concepto
        "160968000": "Z72.89",  # conducta de riesgo -> otros problemas de estilo de vida
        "10939881000119105": "F10.10",  # consumo de alcohol de riesgo -> abuso
        "225444004": "R45.851",  # riesgo de suicidio -> ideaciones suicidas
        "21897009": "F41.1",  # ansiedad generalizada
        "370143000": "F32.9",  # depresión mayor, episodio único no especificado
        "6525002": "F19.20",  # drogodependencia -> dependencia de otra sustancia
        # Social determinants: closest generic Z code, all approximate.
        "422650009": "Z60.8",  # aislamiento social -> otros problemas del entorno social
        "423315002": "Z60.8",  # contacto social limitado -> idem
        "446654005": "Z65.8",  # persona refugiada -> otras circunstancias psicosociales
        "266948004": "Z65.3",  # antecedentes penales -> otras circunstancias legales
        "424393004": "Z65.8",  # violencia en el entorno -> otras circunstancias psicosociales
        "1187604002": "Z56.82",  # servicio militar -> estado de misión militar
        "706893006": "T74.91XA",  # víctima de violencia de pareja -> malos tratos confirmados
        # Cardiovascular and metabolic conditions.
        "59621000": "I10",
        "414545008": "I25.9",
        "399211009": "I25.2",
        "399261000": "Z95.1",
        "274531002": "R93.1",
        "55822004": "E78.5",
        "302870006": "E78.1",
        "237602007": "E88.810",
        "44054006": "E11.9",
        "127013003": "E11.21",  # nefropatía diabética: asume tipo 2 (CAVEATS)
        "90781000119102": "E11.29",
        "714628002": "R73.03",
        "162864005": "E66.9",
        "271737000": "D64.9",
        # Renal, respiratory and infectious conditions.
        "431855005": "N18.1",
        "431856006": "N18.2",
        "195967001": "J45.909",
        "40055000": "J32.9",
        "235595009": "K21.9",
        "307426000": "N30.00",
        # Musculoskeletal, dermatological and dental conditions.
        "82423001": "G89.29",
        "278860009": "M54.50",
        "1121000119107": "M54.2",
        "239873007": "M17.9",
        "9014002": "L40.9",
        "196416002": "K01.1",
        "235919008": "K80.20",
        # Neurological conditions.
        "37796009": "G43.909",
        "124171000119105": "G43.719",
        # History and aftercare.
        "428251008": "Z90.89",
        "161744009": "Z87.59",
    }
)

# SNOMED concept -> why it has no CIE-10-ES gold. These are excluded from the
# coding fixture; keeping the reason next to the key makes the gap auditable.
UNMAPPED_SYNTHETIC_CODES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "314529007": (
            "medication review due is a care-management situation, not a "
            "diagnosis; no CIE-10-ES code means the same thing"
        ),
        "224299000": (
            "university education is educational attainment, not a health "
            "problem; Z55 codes describe problems related to education"
        ),
        "160903007": (
            "full-time employment is an employment status; Z56 codes describe "
            "problems related to employment, not employment itself"
        ),
        "160904001": (
            "part-time employment is an employment status; Z56 codes describe "
            "problems related to employment, not employment itself"
        ),
        "741062008": (
            "not being in the labour force is an employment status, not a "
            "diagnosis or a documented problem"
        ),
    }
)

# Where the single gold code is a default rather than an exact equivalence.
CAVEATS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "127013003": (
            "CIE-10-ES requires the diabetes type; E11.21 assumes type 2. The "
            "fixture must exclude records whose diabetes is type 1."
        ),
        "370143000": (
            "F32.9 is the single-episode unspecified form; F33.9 (recurrent) "
            "would also be defensible when the record documents recurrence."
        ),
        "278860009": (
            "CIE-10-ES does not encode chronicity of low back pain in M54.50; "
            "the label says chronic, the code does not."
        ),
        "1121000119107": (
            "M54.2 does not encode chronicity; the label says chronic, the "
            "code does not."
        ),
        "10939881000119105": (
            "risky drinking has no dedicated CIE-10-ES code; F10.10 (alcohol "
            "abuse) is the closest harmful-use code, not a screening code."
        ),
        "706893006": (
            "T74.91XA is confirmed adult maltreatment, initial encounter; a "
            "current problem list may also carry the Y07 external-cause code."
        ),
        "161744009": (
            "no abortion-specific history code; Z87.59 covers other pregnancy, "
            "childbirth and puerperium history."
        ),
        "422650009": "Z60.8 is a generic social-environment problem, not an isolation code.",
        "423315002": "Z60.8 is a generic social-environment problem, not a contact-frequency code.",
        "446654005": "no refugee-specific code in CIE-10-ES; Z65.8 is generic.",
        "266948004": "Z65.3 is the generic legal-circumstances code, not a conviction code.",
        "424393004": "Z65.8 is the generic psychosocial-circumstances code.",
        "1187604002": "Z56.82 describes military deployment status, not service in general.",
        "225444004": (
            "R45.851 codes suicidal ideation, not a documented suicide-risk "
            "assessment; it is the closest symptom code, not an equivalent."
        ),
    }
)


class SyntheticVocabularyError(KeyError):
    """A SNOMED code is neither mapped nor declared unmapped."""


def target_for(snomed: str) -> str | None:
    """Return the CIE-10-ES gold for a synthetic condition, if one exists.

    Args:
        snomed: Canonical SNOMED code as flattened from the corpus.

    Returns:
        The CIE-10-ES code, or ``None`` when the concept is declared unmapped.

    Raises:
        SyntheticVocabularyError: If the code is not in the declared
            vocabulary. A new corpus concept must be mapped or declared
            unmapped on purpose, never silently dropped from the fixture.
    """
    if snomed in SYNTHETIC_TARGETS:
        return SYNTHETIC_TARGETS[snomed]
    if snomed in UNMAPPED_SYNTHETIC_CODES:
        return None
    raise SyntheticVocabularyError(
        f"{snomed} is not in the synthetic vocabulary mapping"
    )


__all__ = [
    "CAVEATS",
    "SYNTHETIC_TARGETS",
    "UNMAPPED_SYNTHETIC_CODES",
    "SyntheticVocabularyError",
    "target_for",
]
