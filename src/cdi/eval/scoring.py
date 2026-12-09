"""Field-level scoring of predictions against a variant's field labels.

``docs/08-evaluation-design.md`` §3 fixes the scored unit and the hard-case
labels; §4 fixes the metrics. This module implements both:

- a field instance is ``(resource_type, field_path, occurrence_index)`` inside
  one document variant;
- the label is **per variant**: a clean note states a field, a degraded note may
  state it, negate it, drop it (structural loss) or damage it (OCR), and the
  label log is the authority, not the source record alone;
- a field the variant does not state is not a miss: a structurally removed
  field is ``absent``, so reporting absence is correct;
- a claim at an instance the label log does not state is a fabricated field: it
  costs precision and earns no recall, because the labels, not the prediction,
  define the field population;
- a negated field is correct only when returned with the negation flag and the
  source value, as §3's hard-case table requires;
- an OCR-unreadable field is excluded from accuracy and counted separately, as
  the integrity rule requires;
- a conflict keeps the source value authoritative: returning the stale copied
  value is wrong even though the note contains it;
- precision and recall are field-level: a wrong value is both a missed field
  and a fabricated one, because the system named something the document does
  not support;
- groundedness consumes the evidence span, never the value: a claim is grounded
  when its span contains the mention this variant prints for the field; the
  unsupported-claim rate is its complement over the checkable claims, and both
  are reported beside accuracy.

A coded condition enters every aggregate exactly once (D30): the code field is
scored as one instance, not as a mention plus a code.

The functions here are pure: no file or network access, so the harness can run
them offline and tests can exercise the arithmetic directly.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import NamedTuple

from cdi.extract import (
    DocumentExtraction,
    ExtractedField,
    FieldKey,
    HarmTier,
    Language,
    Presence,
    ResourceType,
    WeightScheme,
    tier_for,
    weight_for,
)
from cdi.extract.surface import contains_surface_form


class FieldInstance(NamedTuple):
    """Identity of one scored field inside one document."""

    resource_type: ResourceType
    field_path: str
    occurrence_index: int


@dataclass(frozen=True, slots=True)
class ExpectedField:
    """One field instance as the variant's label log states it.

    Attributes:
        instance: The field identity inside the document.
        presence: What the variant states: present, absent or negated.
        value: Canonical source value the field stands for, if it has one.
        expected_form: Text this variant prints for the field, used for
            grounding. ``None`` when the variant does not state the field.
        uncertain: An uncertainty cue ("posible", "descartar") was inserted.
            The field is still scored as present; the cue is reported as an
            integrity count because the schema has no uncertainty flag.
        conflict_present: Degradation planted a contradictory stale copy; the
            source value stays authoritative.
        unreadable: OCR damage makes the mention unreliable. The field is
            excluded from accuracy and counted in the integrity report.
        structural_absent: The source record states the field but structural
            loss removed it from this variant. Reporting absence is correct;
            the count explains why the variant states fewer fields.
    """

    instance: FieldInstance
    presence: Presence
    value: str | None
    expected_form: str | None
    uncertain: bool = False
    conflict_present: bool = False
    unreadable: bool = False
    structural_absent: bool = False

    @property
    def key(self) -> FieldKey:
        """Return the field catalogue key of this instance."""
        return FieldKey(self.instance.resource_type, self.instance.field_path)


_TIMING_KEY = FieldKey(ResourceType.MEDICATION_REQUEST, "dosageInstruction.timing")
_ALLERGY_CODE_KEY = FieldKey(ResourceType.ALLERGY_INTOLERANCE, "code")

_UNIT_SECONDS: dict[str, int] = {
    "s": 1,
    "min": 60,
    "h": 3600,
    "d": 86400,
    "wk": 604800,
}
_ORDERED_SECOND_UNITS: tuple[tuple[str, int], ...] = (
    ("wk", 604800),
    ("d", 86400),
    ("h", 3600),
    ("min", 60),
    ("s", 1),
)
_CALENDAR_MONTHS: dict[str, int] = {"mo": 1, "a": 12}
_ORDERED_CALENDAR_UNITS: tuple[tuple[str, int], ...] = (("a", 12), ("mo", 1))
_TIMING_PATTERN = re.compile(
    r"^(?P<freq>\d+(?:\.\d+)?)\s*(?:/\s*(?P<period>\d+(?:\.\d+)?))?\s*"
    r"(?P<unit>s|min|h|d|wk|mo|a)$"
)
# Synthea appends SNOMED semantic tags such as "(substance)" to allergy labels;
# models routinely drop them when quoting the clinical term.
_SYNTHEA_TAG_PATTERN = re.compile(
    r"(?:\s*\((?:substance|organism|finding|disorder)\))+\s*$"
)


def _format_fraction(value: Fraction) -> str:
    """Format a terminating positive rational without trailing decimal zeros."""
    if value.denominator == 1:
        return str(value.numerator)
    decimal = Decimal(value.numerator) / Decimal(value.denominator)
    return format(decimal.normalize(), "f")


def _normalise_timing(value: str) -> str:
    """Canonicalise equivalent timing period units (e.g. ``1/24 h`` -> ``1/1 d``)."""
    match = _TIMING_PATTERN.fullmatch(value)
    if match is None:
        return value
    freq = Fraction(Decimal(match["freq"]))
    period = Fraction(Decimal(match["period"])) if match["period"] else Fraction(1)
    if freq <= 0 or period <= 0:
        return value
    unit = match["unit"]
    if unit in _UNIT_SECONDS:
        total = period * _UNIT_SECONDS[unit]
        scale_table = _ORDERED_SECOND_UNITS
    else:
        total = period * _CALENDAR_MONTHS[unit]
        scale_table = _ORDERED_CALENDAR_UNITS
    freq_text = _format_fraction(freq)
    for target_unit, target_scale in scale_table:
        scaled = total / target_scale
        if scaled.denominator == 1:
            return f"{freq_text}/{scaled.numerator} {target_unit}"
    return value


def _strip_synthea_tags(value: str) -> str:
    """Strip trailing Synthea semantic parenthetical tags from an allergy label."""
    stripped = _SYNTHEA_TAG_PATTERN.sub("", value)
    return " ".join(stripped.split())


def normalise_value(value: str, *, key: FieldKey | None = None) -> str:
    """Return the comparison form of a field value.

    Value equality stays accent-sensitive: ``López`` and ``Lopez`` are different
    names, and a field value comparison must not forgive that. Grounding uses
    :func:`cdi.extract.surface.contains_surface_form` instead, which tolerates
    accent loss precisely because the note's text and OCR are what lose them.

    When ``key`` is supplied, field-specific canonicalisation eliminates
    artefactual string-formatting mismatches:

    - ``MedicationRequest.dosageInstruction.timing``: canonicalises equivalent
      period units (e.g. ``1/24 h`` and ``1/1 d`` both become ``1/1 d``).
    - ``AllergyIntolerance.code``: strips trailing Synthea semantic tags
      (``(substance)``, ``(organism)``, ``(finding)``, ``(disorder)``).

    Args:
        value: Raw value from the ground truth or a prediction.
        key: Optional field catalogue key selecting field-level canonicalisation.

    Returns:
        The normalised string.
    """
    collapsed = " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    if key == _TIMING_KEY:
        return _normalise_timing(collapsed)
    if key == _ALLERGY_CODE_KEY:
        return _strip_synthea_tags(collapsed)
    return collapsed


@dataclass(slots=True)
class Tally:
    """Running counters for one field (or a group of fields)."""

    gt_instances: int = 0
    gt_stated: int = 0
    gt_present: int = 0
    predicted_present: int = 0
    correct: int = 0
    presence_correct: int = 0
    grounded_claims: int = 0
    grounded: int = 0
    negated_total: int = 0
    negated_expected: int = 0
    negated_correct: int = 0
    unreadable: int = 0
    structural_absent: int = 0
    conflict: int = 0
    uncertain: int = 0

    @property
    def missed(self) -> int:
        """Count stated instances the system did not return correctly."""
        return self.gt_stated - self.correct

    @property
    def fabricated(self) -> int:
        """Count returned instances that are not correct ground truth."""
        return self.predicted_present - self.correct

    def merge(self, other: Tally) -> None:
        """Add another tally's counters into this one."""
        self.gt_instances += other.gt_instances
        self.gt_stated += other.gt_stated
        self.gt_present += other.gt_present
        self.predicted_present += other.predicted_present
        self.correct += other.correct
        self.presence_correct += other.presence_correct
        self.grounded_claims += other.grounded_claims
        self.grounded += other.grounded
        self.negated_total += other.negated_total
        self.negated_expected += other.negated_expected
        self.negated_correct += other.negated_correct
        self.unreadable += other.unreadable
        self.structural_absent += other.structural_absent
        self.conflict += other.conflict
        self.uncertain += other.uncertain


def _ratio(numerator: int, denominator: int) -> float | None:
    """Return ``numerator / denominator``, or ``None`` for an empty group."""
    if denominator == 0:
        return None
    return numerator / denominator


@dataclass(frozen=True, slots=True)
class Summary:
    """Counts and derived metrics for a field group."""

    gt_instances: int
    gt_stated: int
    gt_present: int
    predicted_present: int
    correct: int
    missed: int
    fabricated: int
    precision: float | None
    recall: float | None
    f1: float | None
    presence_accuracy: float | None
    negated_total: int
    negated_expected: int
    negated_correct: int
    negated_accuracy: float | None
    unreadable: int
    structural_absent: int
    conflict: int
    uncertain: int
    critical_stated: int
    critical_missed: int
    critical_miss: float | None
    grounded_claims: int
    grounded: int
    grounded_fraction: float | None
    unsupported_claims: int
    unsupported_claim_rate: float | None
    weighted_miss: Mapping[WeightScheme, float | None]


def _precision(tally: Tally) -> float | None:
    """Return precision, with an empty prediction set scoring zero when needed."""
    if tally.predicted_present:
        return tally.correct / tally.predicted_present
    if tally.gt_stated:
        return 0.0
    return None


def _recall(tally: Tally) -> float | None:
    """Return recall; a field the variant does not state is not evaluated."""
    return _ratio(tally.correct, tally.gt_stated)


def _f1(precision: float | None, recall: float | None) -> float | None:
    """Return the harmonic mean, or zero when recall is zero."""
    if precision is None or recall is None:
        return None
    if precision + recall == 0.0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _weighted_miss(
    by_field: Mapping[FieldKey, Tally],
) -> dict[WeightScheme, float | None]:
    """Return the weighted miss rate under every weighting scheme."""
    weighted: dict[WeightScheme, float | None] = {}
    for scheme in WeightScheme:
        missed = 0
        total = 0
        for key, tally in by_field.items():
            weight = weight_for(key.resource_type, key.field_path, scheme)
            missed += weight * tally.missed
            total += weight * tally.gt_stated
        weighted[scheme] = _ratio(missed, total)
    return weighted


def summarise(by_field: Mapping[FieldKey, Tally]) -> Summary:
    """Aggregate per-field tallies into one summary.

    Args:
        by_field: Counters keyed by field identity. The mapping may hold a
            single field, one language's fields or a whole variant.

    Returns:
        The pooled counts and the derived metrics the report prints.
    """
    total = Tally()
    critical = Tally()
    for key, tally in by_field.items():
        total.merge(tally)
        if tier_for(key.resource_type, key.field_path) is HarmTier.CRITICAL:
            critical.merge(tally)

    precision = _precision(total)
    recall = _recall(total)
    return Summary(
        gt_instances=total.gt_instances,
        gt_stated=total.gt_stated,
        gt_present=total.gt_present,
        predicted_present=total.predicted_present,
        correct=total.correct,
        missed=total.missed,
        fabricated=total.fabricated,
        precision=precision,
        recall=recall,
        f1=_f1(precision, recall),
        presence_accuracy=_ratio(total.presence_correct, total.gt_instances),
        negated_total=total.negated_total,
        negated_expected=total.negated_expected,
        negated_correct=total.negated_correct,
        negated_accuracy=_ratio(total.negated_correct, total.negated_expected),
        unreadable=total.unreadable,
        structural_absent=total.structural_absent,
        conflict=total.conflict,
        uncertain=total.uncertain,
        critical_stated=critical.gt_stated,
        critical_missed=critical.missed,
        critical_miss=_ratio(critical.missed, critical.gt_stated),
        grounded_claims=total.grounded_claims,
        grounded=total.grounded,
        grounded_fraction=_ratio(total.grounded, total.grounded_claims),
        unsupported_claims=total.grounded_claims - total.grounded,
        unsupported_claim_rate=_ratio(
            total.grounded_claims - total.grounded, total.grounded_claims
        ),
        weighted_miss=_weighted_miss(by_field),
    )


@dataclass(frozen=True, slots=True)
class MacroMetrics:
    """Macro-averaged P/R/F1 over the fields the variant states."""

    fields: int
    precision: float | None
    recall: float | None
    f1: float | None


def macro_metrics(summaries: Iterable[Summary]) -> MacroMetrics:
    """Average precision, recall and F1 over one common field population.

    All three rates use the fields that have a defined recall (the variant
    states at least one instance). Averaging precision over a wider set would
    let a field the note never states dilute a number it is not part of.

    Args:
        summaries: One summary per field.

    Returns:
        The macro metrics and the number of eligible fields.
    """
    eligible = [item for item in summaries if item.recall is not None]
    precisions = [item.precision for item in eligible if item.precision is not None]
    recalls = [item.recall for item in eligible if item.recall is not None]
    f1s = [item.f1 for item in eligible if item.f1 is not None]
    return MacroMetrics(
        fields=len(eligible),
        precision=sum(precisions) / len(precisions) if precisions else None,
        recall=sum(recalls) / len(recalls) if recalls else None,
        f1=sum(f1s) / len(f1s) if f1s else None,
    )


def index_prediction(
    prediction: DocumentExtraction,
    text: str,
) -> dict[FieldInstance, ExtractedField]:
    """Index a prediction, proving every evidence span sits where it claims.

    Raises:
        ValueError: If a predicted evidence span does not sit at its offsets in
            the variant text.
    """
    index: dict[FieldInstance, ExtractedField] = {}
    for field in prediction.fields:
        instance = FieldInstance(
            field.resource_type, field.field_path, field.occurrence_index
        )
        if field.evidence is not None:
            span = field.evidence
            if span.end > len(text) or text[span.start : span.end] != span.text:
                raise ValueError(
                    f"evidence span for {instance} does not match the document text"
                )
        index[instance] = field
    return index


def value_matches(
    label: ExpectedField,
    claim: ExtractedField | None,
) -> bool:
    """Return whether a claim agrees with a label's presence and value.

    This is the one correctness rule shared by the harness counters and the
    conformal coverage check. An absent label is matched by an absent claim; a
    stated label needs the same presence and the same normalised value. A
    missing claim is an absent answer, not a missing comparison.
    """
    predicted_presence = Presence.ABSENT if claim is None else claim.presence
    if predicted_presence is not label.presence:
        return False
    if label.presence is Presence.ABSENT:
        return True
    if claim is None or claim.value is None or label.value is None:
        return False
    return normalise_value(claim.value, key=label.key) == normalise_value(
        label.value, key=label.key
    )


def _tally_unlabelled(
    prediction: DocumentExtraction,
    known: set[FieldInstance],
    language: Language,
    tallies: dict[tuple[Language, FieldKey], Tally],
) -> None:
    """Count claims about instances the variant's label log does not state.

    The label log lists only the fields the variant states, so a claimed value
    at an instance it omits is a fabricated field: it costs precision and earns
    no recall. Claiming absence for an unlabelled instance is not an error.
    """
    for field in prediction.fields:
        instance = FieldInstance(
            field.resource_type, field.field_path, field.occurrence_index
        )
        if instance in known or field.presence is Presence.ABSENT:
            continue
        key = FieldKey(field.resource_type, field.field_path)
        tallies.setdefault((language, key), Tally()).predicted_present += 1


def score_document(
    expected: Iterable[ExpectedField],
    prediction: DocumentExtraction | None,
    language: Language,
    text: str,
    tallies: dict[tuple[Language, FieldKey], Tally],
) -> None:
    """Score one document variant into the running tallies.

    Args:
        expected: The variant's labels for every ground-truth instance,
            including instances the record does not state (``absent``).
        prediction: The system's extraction, or ``None`` when the run produced
            no output for this document. A missing prediction is scored as an
            entirely empty extraction, so the document shows up as missed
            rather than disappearing from the run; it earns no presence credit,
            because a failed document is not a claim of absence.
        language: Language of the variant being scored.
        text: The clean or degraded text the evidence spans must match.
        tallies: Mutable counters keyed by language and field.

    Raises:
        ValueError: If a predicted evidence span does not sit at its offsets in
            the variant text.
    """
    labels = list(expected)
    known = {label.instance for label in labels}
    index = {} if prediction is None else index_prediction(prediction, text)
    has_output = prediction is not None

    for label in labels:
        key = label.key
        tally = tallies.setdefault((language, key), Tally())

        if label.structural_absent:
            tally.structural_absent += 1
        if label.conflict_present:
            tally.conflict += 1
        if label.uncertain:
            tally.uncertain += 1
        if label.presence is Presence.NEGATED:
            tally.negated_total += 1
        if label.unreadable:
            # Accuracy excludes the damaged mention; the integrity counts above
            # still describe the label, because the flags can co-occur.
            tally.unreadable += 1
            continue

        tally.gt_instances += 1
        if label.presence is Presence.NEGATED:
            tally.negated_expected += 1

        claim = index.get(label.instance)
        predicted_presence = Presence.ABSENT if claim is None else claim.presence
        if has_output and predicted_presence is label.presence:
            tally.presence_correct += 1

        stated = label.presence is not Presence.ABSENT
        predicted_stated = predicted_presence is not Presence.ABSENT
        if stated:
            tally.gt_stated += 1
            if label.presence is Presence.PRESENT:
                tally.gt_present += 1
        if predicted_stated:
            tally.predicted_present += 1

        correct = stated and value_matches(label, claim)
        if correct:
            tally.correct += 1
            if label.presence is Presence.NEGATED:
                tally.negated_correct += 1

        if (
            predicted_stated
            and claim is not None
            and claim.evidence is not None
            and label.expected_form is not None
        ):
            tally.grounded_claims += 1
            if contains_surface_form(claim.evidence.text, label.expected_form):
                tally.grounded += 1

    if prediction is not None:
        _tally_unlabelled(prediction, known, language, tallies)
