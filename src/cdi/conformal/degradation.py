"""Coverage by degradation class: a diagnostic, never a guarantee (F3-02).

The deployed claim is per observable stratum (``docs/08-evaluation-design.md``
§4). The degradation class is not observable at inference, so conditioning
coverage on it cannot be promised; this module measures it anyway, on the
degraded variant of a held-out split, to show **where** the pooled claim
breaks.

Attribution follows what the class did in each document:

- a class whose transforms name a field (capture, encoding, lexical, negation,
  a planted conflict) enters only the fields they point at;
- a structural kind (layout, structural loss, duplicated sections) rewrites the
  document, so every field of that document is in scope;
- a target-less leaf edit, such as an accent lost in a header, changed no
  scored field and enters no row.

A document usually carries several classes, so a field can enter several rows;
the rows overlap and never sum to the pooled total. The clean row is the
undegraded reference. An empty class keeps a visible ``n/a`` row instead of
disappearing, so tables from different runs stay comparable.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping

from clinical_degradations import TextClass, Transform, TransformKind
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cdi.conformal.calibration import MondrianCalibration
from cdi.conformal.evaluation import (
    DEFAULT_CONFIDENCE,
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    GATE_TOLERANCE,
    BootstrapInterval,
    FieldOutcome,
    bootstrap_coverage,
    collect_outcomes,
    summarize_policy,
)
from cdi.eval.harness import SplitGroundTruth, expected_fields
from cdi.eval.predictions import Variant
from cdi.eval.scoring import FieldInstance
from cdi.extract import DocumentExtraction

DEGRADATION_DIAGNOSTIC_VERSION = "degradation-classes-v1"

# What a class did inside one document. ``None`` targets mean the whole
# document is in scope; a set means only those field instances are.
ClassScope = frozenset[FieldInstance] | None

# Kinds that rewrite structure rather than one token inside a scored field.
# Their transforms carry no field target by design, so every field of an
# affected document is in scope. A target-less leaf edit (an accent lost in a
# header, say) changed no scored field and enters no row.
DOCUMENT_WIDE_KINDS = frozenset(
    {
        TransformKind.TABLE_FLOW,
        TransformKind.COLUMN_BLEED,
        TransformKind.FOOTNOTE_REORDER,
        TransformKind.SECTION_DUPLICATION,
        TransformKind.SECTION_DROP,
        TransformKind.SECTION_REORDER,
        TransformKind.TRUNCATION,
    }
)

SCOPE_FIELDS = "fields"
SCOPE_DOCUMENT = "document"
SCOPE_MIXED = "mixed"
SCOPE_NONE = "none"
SCOPE_REFERENCE = "reference"
SCOPE_ALL = "all"


class DegradationClassRow(BaseModel):
    """Coverage of one degradation class on the degraded variant."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text_class: str = Field(
        min_length=1,
        description="Degradation class, or ``clean``/``degraded`` for a reference row.",
    )
    scope: str = Field(
        min_length=1,
        description=(
            "``fields`` when the class named the instances it edited, "
            "``document`` when a structural transform put the whole document "
            "in scope, ``mixed`` when both happened, ``none`` when no field "
            "was in scope."
        ),
    )
    documents: int = Field(ge=0)
    fields: int = Field(ge=0)
    accepted: int = Field(ge=0)
    reviewed: int = Field(ge=0)
    excluded_unreadable: int = Field(
        ge=0,
        description=(
            "In-scope fields dropped before scoring because OCR damage made "
            "them unreadable. Shown so a class row is read as conditioned on "
            "surviving damage, not as covering every edit."
        ),
    )
    coverage: float | None = Field(
        default=None,
        description=(
            "Correct after the policy, over the class's fields. Diagnostic "
            "only: the class is unobservable in production."
        ),
    )
    coverage_interval: BootstrapInterval | None = None
    auto_acceptance: float | None = None
    risk: float | None = None
    target: float = Field(
        gt=0.0,
        lt=1.0,
        description="The deployed target, 1 - alpha, this row is compared to.",
    )
    meets_target: bool | None = Field(
        default=None,
        description=(
            "Coverage reaches 1 - alpha. A FAIL here locates where the marginal "
            "claim breaks; the class is unobservable, so it does not fail the "
            "deployed gate."
        ),
    )
    floor: float = Field(
        ge=0.0,
        lt=1.0,
        description="Gate 3 floor (1 - alpha - 0.05) this row is compared to.",
    )
    meets_floor: bool | None = Field(
        default=None,
        description=(
            "Coverage reaches the Gate 3 floor. A row can miss the target but "
            "clear the floor; both are shown so the tolerance is not hidden."
        ),
    )

    @property
    def label(self) -> str:
        """Return the row's table label."""
        return self.text_class


class DegradationDiagnostic(BaseModel):
    """Coverage per degradation class, with clean and pooled references."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = Field(min_length=1)
    variant: str = Field(min_length=1)
    clean: DegradationClassRow | None = None
    pooled: DegradationClassRow
    classes: tuple[DegradationClassRow, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_classes(self) -> DegradationDiagnostic:
        """Require each degradation class exactly once."""
        expected = {text_class.value for text_class in TextClass}
        if {row.label for row in self.classes} != expected:
            raise ValueError("the diagnostic must carry each degradation class once")
        return self


def degradation_scope_by_document(
    ground_truth: SplitGroundTruth,
) -> dict[str, dict[TextClass, ClassScope]]:
    """Map each document and class to the fields that class put in scope.

    Args:
        ground_truth: The split's documents and transform logs.

    Returns:
        Per document id, per class: ``None`` when a structural transform put
        the whole document in scope, otherwise the set of edited field
        instances. A class that only edited non-field text is omitted for that
        document.
    """
    scopes: dict[str, dict[TextClass, ClassScope]] = {}
    for entry in ground_truth.manifest.documents:
        transforms: dict[TextClass, list[Transform]] = defaultdict(list)
        for transform in entry.transforms:
            transforms[transform.text_class].append(transform)
        by_class: dict[TextClass, ClassScope] = {}
        for text_class, group in transforms.items():
            if any(transform.kind in DOCUMENT_WIDE_KINDS for transform in group):
                by_class[text_class] = None
                continue
            targets = frozenset(
                FieldInstance(
                    resource_type=transform.target.resource_type,
                    field_path=transform.target.field_path,
                    occurrence_index=transform.target.occurrence_index,
                )
                for transform in group
                if transform.target is not None
            )
            if targets:
                by_class[text_class] = targets
        scopes[entry.document_id] = by_class
    return scopes


def unreadable_by_document(
    ground_truth: SplitGroundTruth, variant: Variant
) -> dict[str, frozenset[FieldInstance]]:
    """Return the instances one variant marks unreadable, per document.

    The harness excludes these fields before scoring, so a class row is
    conditioned on the damage that stayed evaluable. Counting them keeps that
    conditioning visible instead of silently shrinking a row's denominator.

    Args:
        ground_truth: The split's documents and label logs.
        variant: Clean or degraded labels.

    Returns:
        Unreadable field instances keyed by document id.
    """
    unreadable: dict[str, frozenset[FieldInstance]] = {}
    for entry in ground_truth.manifest.documents:
        labels = expected_fields(
            ground_truth.documents[entry.document_id],
            ground_truth.labels[entry.document_id][variant],
            language=entry.language,
        )
        unreadable[entry.document_id] = frozenset(
            label.instance for label in labels if label.unreadable
        )
    return unreadable


def _class_row(
    label: str,
    outcomes: Iterable[FieldOutcome],
    calibration: MondrianCalibration,
    *,
    scope: str,
    excluded_unreadable: int,
    resamples: int,
    confidence: float,
    seed: int,
) -> DegradationClassRow:
    """Aggregate one class's outcomes into a diagnostic row."""
    rows = list(outcomes)
    counts = summarize_policy(rows, calibration)
    target = calibration.target_coverage
    # Mirrors the stratum check: alpha >= 0.95 makes the floor zero rather than
    # negative, and an empty class has no coverage to compare.
    floor = max(0.0, target - GATE_TOLERANCE)
    coverage = counts.coverage
    return DegradationClassRow(
        text_class=label,
        scope=scope,
        documents=len({row.document_id for row in rows}),
        fields=counts.fields,
        accepted=counts.accepted,
        reviewed=counts.reviewed,
        excluded_unreadable=excluded_unreadable,
        coverage=coverage,
        coverage_interval=bootstrap_coverage(
            rows,
            calibration,
            resamples=resamples,
            confidence=confidence,
            seed=seed,
        ),
        auto_acceptance=counts.auto_acceptance,
        risk=counts.risk,
        target=target,
        meets_target=None if coverage is None else coverage >= target,
        floor=floor,
        meets_floor=None if coverage is None else coverage >= floor,
    )


def _by_document(outcomes: Iterable[FieldOutcome]) -> dict[str, list[FieldOutcome]]:
    """Group outcomes by the document that carries them."""
    grouped: dict[str, list[FieldOutcome]] = defaultdict(list)
    for outcome in outcomes:
        grouped[outcome.document_id].append(outcome)
    return dict(grouped)


def _scope_label(scopes: set[str]) -> str:
    """Name the attribution that contributed a class's fields."""
    if not scopes:
        return SCOPE_NONE
    if len(scopes) == 1:
        return next(iter(scopes))
    return SCOPE_MIXED


def _select_in_scope(
    document_outcomes: Iterable[FieldOutcome], scope: ClassScope
) -> list[FieldOutcome]:
    """Return the outcomes a class's document scope covers."""
    if scope is None:
        return list(document_outcomes)
    targeted = set(scope)
    return [
        outcome
        for outcome in document_outcomes
        if outcome.instance is not None and outcome.instance in targeted
    ]


def evaluate_degradation_classes(
    ground_truth: SplitGroundTruth,
    predictions: Mapping[Variant, Mapping[str, DocumentExtraction]],
    calibration: MondrianCalibration,
    *,
    resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
) -> DegradationDiagnostic | None:
    """Measure coverage per degradation class on the degraded variant.

    A class is scored on the fields its transforms edited, or on every field of
    a document when the class acts document-wide. The population rule and
    correctness predicate are the stratum table's, so the rows are directly
    comparable.

    Args:
        ground_truth: The evaluated split's documents, texts and labels.
        predictions: The evaluated run's extractions by variant. The degraded
            variant is required; the clean one is an optional reference.
        calibration: The artifact fitted on the calibration split.
        resamples: Bootstrap resamples per class.
        confidence: Interval confidence.
        seed: Fixed bootstrap seed.

    Returns:
        The diagnostic, or ``None`` when the run scored no degraded variant.
    """
    degraded = predictions.get(Variant.DEGRADED)
    if degraded is None:
        return None

    outcomes = collect_outcomes(ground_truth, degraded, Variant.DEGRADED, calibration)
    by_document = _by_document(outcomes)
    scopes = degradation_scope_by_document(ground_truth)
    unreadable = unreadable_by_document(ground_truth, Variant.DEGRADED)

    clean = None
    if Variant.CLEAN in predictions:
        clean_outcomes = collect_outcomes(
            ground_truth, predictions[Variant.CLEAN], Variant.CLEAN, calibration
        )
        clean = _class_row(
            "clean",
            clean_outcomes,
            calibration,
            scope=SCOPE_REFERENCE,
            excluded_unreadable=sum(
                len(instances)
                for instances in unreadable_by_document(
                    ground_truth, Variant.CLEAN
                ).values()
            ),
            resamples=resamples,
            confidence=confidence,
            seed=seed,
        )

    classes = []
    for text_class in TextClass:
        selected: list[FieldOutcome] = []
        observed: set[str] = set()
        excluded = 0
        for document_id, document_scopes in scopes.items():
            if text_class not in document_scopes:
                continue
            scope = document_scopes[text_class]
            observed.add(SCOPE_DOCUMENT if scope is None else SCOPE_FIELDS)
            unreadable_here = unreadable.get(document_id, frozenset())
            excluded += (
                len(unreadable_here) if scope is None else len(scope & unreadable_here)
            )
            selected.extend(_select_in_scope(by_document.get(document_id, []), scope))
        classes.append(
            _class_row(
                text_class.value,
                selected,
                calibration,
                scope=_scope_label(observed),
                excluded_unreadable=excluded,
                resamples=resamples,
                confidence=confidence,
                seed=seed,
            )
        )
    return DegradationDiagnostic(
        version=DEGRADATION_DIAGNOSTIC_VERSION,
        variant=Variant.DEGRADED.value,
        clean=clean,
        pooled=_class_row(
            "degraded",
            outcomes,
            calibration,
            scope=SCOPE_ALL,
            excluded_unreadable=sum(
                len(instances) for instances in unreadable.values()
            ),
            resamples=resamples,
            confidence=confidence,
            seed=seed,
        ),
        classes=tuple(classes),
    )
