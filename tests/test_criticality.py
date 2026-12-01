"""Tests for the field catalogue and criticality weights."""

from __future__ import annotations

import pytest

from cdi.extract import (
    FIELD_SPECS,
    WEIGHTS,
    CriticalityStratum,
    FieldKey,
    HarmTier,
    ResourceType,
    ValueForm,
    WeightScheme,
    is_critical,
    stratum_for,
    tier_for,
    value_form_for,
    weight_for,
)

# The tier of every catalogue field: the spec's harm table plus
# Condition.clinicalStatus, which says whether a code is a current problem.
EXPECTED_TIERS: dict[tuple[ResourceType, str], HarmTier] = {
    (ResourceType.PATIENT, "name"): HarmTier.CONTEXTUAL,
    (ResourceType.PATIENT, "birthDate"): HarmTier.IMPORTANT,
    (ResourceType.PATIENT, "gender"): HarmTier.CONTEXTUAL,
    (ResourceType.CONDITION, "code"): HarmTier.CRITICAL,
    (ResourceType.CONDITION, "clinicalStatus"): HarmTier.IMPORTANT,
    (ResourceType.CONDITION, "onsetDateTime"): HarmTier.IMPORTANT,
    (ResourceType.MEDICATION_REQUEST, "medicationCodeableConcept"): HarmTier.IMPORTANT,
    (
        ResourceType.MEDICATION_REQUEST,
        "dosageInstruction.doseAndRate.doseQuantity",
    ): HarmTier.CRITICAL,
    (ResourceType.MEDICATION_REQUEST, "dosageInstruction.timing"): HarmTier.CRITICAL,
    (ResourceType.ALLERGY_INTOLERANCE, "code"): HarmTier.CRITICAL,
    (ResourceType.ALLERGY_INTOLERANCE, "reaction.manifestation"): HarmTier.CRITICAL,
}


def test_catalogue_covers_the_spec_fields() -> None:
    """The catalogue matches the harm table, plus the qualifier for 'active'."""
    catalogued = {spec.key: spec.tier for spec in FIELD_SPECS}

    assert catalogued == EXPECTED_TIERS


def test_catalogue_has_no_duplicates() -> None:
    """A duplicate key would make the tier depend on declaration order."""
    keys = [spec.key for spec in FIELD_SPECS]

    assert len(keys) == len(set(keys))


def test_every_resource_is_represented() -> None:
    """All four in-scope resources contribute at least one field."""
    assert {spec.resource_type for spec in FIELD_SPECS} == set(ResourceType)


def test_tier_lookup_accepts_plain_strings() -> None:
    """Callers from JSON-land need not construct enums."""
    assert tier_for("Condition", "code") is HarmTier.CRITICAL
    assert tier_for(ResourceType.CONDITION, "code") is HarmTier.CRITICAL


def test_value_form_separates_printed_surfaces_from_canonical_values() -> None:
    """Grounding may require a printed value; a canonical rendering cannot be."""
    printed = {
        (ResourceType.PATIENT, "name"),
        (ResourceType.CONDITION, "code"),
        (ResourceType.MEDICATION_REQUEST, "medicationCodeableConcept"),
        (ResourceType.ALLERGY_INTOLERANCE, "code"),
        (ResourceType.ALLERGY_INTOLERANCE, "reaction.manifestation"),
    }
    catalogued = {spec.key: spec.value_form for spec in FIELD_SPECS}

    assert {key for key, form in catalogued.items() if form is ValueForm.PRINTED} == (
        printed
    )
    assert value_form_for("Condition", "code") is ValueForm.PRINTED
    assert value_form_for("Patient", "birthDate") is ValueForm.CANONICAL


def test_unknown_field_raises_key_error_for_the_value_form() -> None:
    """The value form is catalogue-only, like the tier."""
    with pytest.raises(KeyError, match="Condition.note"):
        value_form_for(ResourceType.CONDITION, "note")


def test_unknown_field_raises_key_error() -> None:
    """An uncatalogued field cannot silently score at weight 1."""
    with pytest.raises(KeyError, match="Condition.note"):
        tier_for(ResourceType.CONDITION, "note")
    with pytest.raises(KeyError, match="Observation.code"):
        tier_for("Observation", "code")


def test_clinical_scheme_weights() -> None:
    """The headline scheme is 5 / 3 / 1."""
    assert weight_for("Condition", "code") == 5
    assert weight_for("Condition", "onsetDateTime") == 3
    assert weight_for("Patient", "name") == 1


@pytest.mark.parametrize(
    ("scheme", "critical", "important", "contextual"),
    [
        (WeightScheme.CLINICAL, 5, 3, 1),
        (WeightScheme.FLAT, 1, 1, 1),
        (WeightScheme.CLINICAL_TEN, 10, 3, 1),
    ],
)
def test_sensitivity_schemes(
    scheme: WeightScheme, critical: int, important: int, contextual: int
) -> None:
    """The two alternative weightings match the evaluation design."""
    weights = WEIGHTS[scheme]

    assert weights[HarmTier.CRITICAL] == critical
    assert weights[HarmTier.IMPORTANT] == important
    assert weights[HarmTier.CONTEXTUAL] == contextual


def test_is_critical_only_for_the_critical_tier() -> None:
    """Criticality is the top tier, not 'anything but contextual'."""
    assert is_critical("AllergyIntolerance", "code")
    assert not is_critical("Patient", "birthDate")
    assert not is_critical("Patient", "gender")


@pytest.mark.parametrize(
    ("tier", "stratum"),
    [
        (HarmTier.CRITICAL, CriticalityStratum.CRITICAL),
        (HarmTier.IMPORTANT, CriticalityStratum.NON_CRITICAL),
        (HarmTier.CONTEXTUAL, CriticalityStratum.NON_CRITICAL),
    ],
)
def test_stratum_collapses_to_two_values(tier: HarmTier, stratum: str) -> None:
    """Mondrian uses one binary criticality axis, so 3 tiers become 2 strata."""
    assert stratum_for(tier) is stratum


def test_field_key_is_hashable() -> None:
    """Field keys are used as dict keys throughout the evaluator."""
    key = FieldKey(ResourceType.CONDITION, "code")
    mapping = {key: 1}

    assert mapping[FieldKey("Condition", "code")] == 1
