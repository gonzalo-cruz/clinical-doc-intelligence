"""Score a prediction run against one split and assemble the report.

The harness is deliberately I/O-heavy and offline: the split's document
artifacts carry the clean text, the degraded text, the shared source record and
one field label log per variant (D34/D35), and a prediction run is a directory
of ``DocumentExtraction`` files (``cdi.eval.predictions``). Nothing here reads
FHIR or calls a provider, so a rerun with the same inputs produces the same
bytes.

Per-variant labels matter. Structural loss makes a field absent from the
degraded document, OCR damage makes it unreadable and negation changes its
presence state; scoring a degraded note against the clean labels would charge
the system for label changes it cannot control. The label log is therefore the
authority for what each variant states (``docs/08-evaluation-design.md`` §3).

Failure is loud by design. A truncated artifact, a missing label, a prediction
for a document the split does not contain, an evidence span that does not sit
at its offsets or a run labelled with another split all raise instead of
shrinking the denominator.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from cdi import __version__
from cdi.eval.predictions import (
    PredictionError,
    PredictionRun,
    Variant,
    document_path,
    list_variant_documents,
    load_extraction,
    load_prediction_run,
)
from cdi.eval.report import (
    EvalReport,
    SplitProvenance,
    VariantReport,
    build_deltas,
    build_variant_report,
)
from cdi.eval.scoring import (
    ExpectedField,
    FieldInstance,
    Tally,
    macro_metrics,
    score_document,
    summarise,
)
from cdi.eval.splits import (
    SplitDocument,
    SplitManifest,
    canonical_digest,
    field_log_digest,
    sha256_text,
)
from cdi.extract import (
    FIELD_SPECS,
    DocumentExtraction,
    EvidenceSpan,
    FieldKey,
    Language,
    Presence,
    ResourceType,
    tier_for,
)
from cdi.extract.surface import normalise_surface
from cdi.ingest import GroundTruthDocument
from cdi.render.medications import medication_display
from cdi.render.terms import condition_display

_FIELD_ORDER = {spec.key: index for index, spec in enumerate(FIELD_SPECS)}


class HarnessError(RuntimeError):
    """The split or the prediction run cannot be scored as given."""


class VariantField(BaseModel):
    """One field of one variant's label log, as written into a split artifact."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    resource_type: ResourceType
    field_path: str
    occurrence_index: int = 0
    presence: Presence
    span: EvidenceSpan | None = None
    uncertain: bool = False
    conflict_present: bool = False
    unreadable: bool = False

    @property
    def instance(self) -> FieldInstance:
        """Return the field identity shared with the ground-truth rows."""
        return FieldInstance(self.resource_type, self.field_path, self.occurrence_index)


@dataclass(frozen=True, slots=True)
class SplitGroundTruth:
    """One split's manifest, flattened rows, variant texts and label logs."""

    manifest: SplitManifest
    documents: Mapping[str, GroundTruthDocument]
    texts: Mapping[str, Mapping[Variant, str]]
    labels: Mapping[str, Mapping[Variant, tuple[VariantField, ...]]]
    languages: Mapping[str, Language]

    def language_of(self, document_id: str) -> Language:
        """Return the language of a document in this split."""
        return self.languages[document_id]


def load_split_ground_truth(split_dir: Path) -> SplitGroundTruth:
    """Read a split manifest and every document artifact it names.

    Args:
        split_dir: One split directory, e.g. ``data/splits/dev``.

    Returns:
        The manifest, the ground truth keyed by document id, both variant
        texts and both label logs.

    Raises:
        HarnessError: If the manifest or an artifact is missing or malformed,
            the artifact names another document, its text does not hash to the
            digest the manifest records, or a label log does not cover the
            document's present fields exactly.
    """
    manifest_path = split_dir / "manifest.json"
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HarnessError(f"split manifest not found: {manifest_path}") from exc
    except UnicodeDecodeError as exc:
        raise HarnessError(f"{manifest_path} is not UTF-8 text: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise HarnessError(f"{manifest_path} is not valid JSON: {exc}") from exc

    try:
        manifest = SplitManifest.model_validate(payload)
    except ValidationError as exc:
        raise HarnessError(
            f"{manifest_path} is not a valid split manifest: {exc}"
        ) from exc

    documents: dict[str, GroundTruthDocument] = {}
    texts: dict[str, dict[Variant, str]] = {}
    labels: dict[str, dict[Variant, tuple[VariantField, ...]]] = {}
    languages: dict[str, Language] = {}
    for entry in manifest.documents:
        artifact_path = split_dir / entry.artifact
        (
            documents[entry.document_id],
            texts[entry.document_id],
            labels[entry.document_id],
        ) = _load_artifact(artifact_path, entry)
        languages[entry.document_id] = entry.language
    return SplitGroundTruth(
        manifest=manifest,
        documents=documents,
        texts=texts,
        labels=labels,
        languages=languages,
    )


def _load_artifact(
    path: Path, entry: SplitDocument
) -> tuple[
    GroundTruthDocument,
    dict[Variant, str],
    dict[Variant, tuple[VariantField, ...]],
]:
    """Read one document artifact and check it against its manifest row."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HarnessError(f"document artifact not found: {path}") from exc
    except UnicodeDecodeError as exc:
        raise HarnessError(f"{path} is not UTF-8 text: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise HarnessError(f"{path} is not valid JSON: {exc}") from exc

    required = (
        "clean_text",
        "degraded_text",
        "ground_truth",
        "clean_fields",
        "degraded_fields",
    )
    for key in required:
        if key not in payload:
            raise HarnessError(
                f"{path} has no {key!r}; regenerate the split with a current "
                "`eval splits`"
            )

    clean_text = payload["clean_text"]
    degraded_text = payload["degraded_text"]
    if not isinstance(clean_text, str) or not isinstance(degraded_text, str):
        raise HarnessError(f"{path} carries a non-string note text")
    for variant, text, expected in (
        (Variant.CLEAN, clean_text, entry.clean_sha256),
        (Variant.DEGRADED, degraded_text, entry.degraded_sha256),
    ):
        if sha256_text(text) != expected:
            raise HarnessError(
                f"{path} {variant.value} text does not match its manifest digest"
            )

    if canonical_digest(payload["ground_truth"]) != entry.ground_truth_sha256:
        raise HarnessError(f"{path} ground truth does not match its manifest digest")

    try:
        document = GroundTruthDocument.model_validate(payload["ground_truth"])
    except ValidationError as exc:
        raise HarnessError(f"{path} has malformed ground truth: {exc}") from exc

    if not document.fields:
        raise HarnessError(f"{path} has an empty ground truth")
    if document.document_id != entry.document_id:
        raise HarnessError(
            f"{path} carries ground truth for {document.document_id!r}, "
            f"expected {entry.document_id!r}"
        )

    raw_logs = {
        Variant.CLEAN: payload["clean_fields"],
        Variant.DEGRADED: payload["degraded_fields"],
    }
    label_logs: dict[Variant, tuple[VariantField, ...]] = {}
    for variant, raw in raw_logs.items():
        if not isinstance(raw, list):
            raise HarnessError(f"{path} has a non-list {variant.value} field log")
        expected_digest = (
            entry.clean_fields_sha256
            if variant is Variant.CLEAN
            else entry.degraded_fields_sha256
        )
        if field_log_digest(raw) != expected_digest:
            raise HarnessError(
                f"{path} {variant.value} label log does not match its manifest digest"
            )
        label_logs[variant] = _parse_labels(path, raw, variant)

    texts = {Variant.CLEAN: clean_text, Variant.DEGRADED: degraded_text}
    for variant, fields in label_logs.items():
        _check_labels(document, fields, variant, path, texts[variant])

    return document, texts, label_logs


def _parse_labels(
    path: Path, payload: list[object], variant: Variant
) -> tuple[VariantField, ...]:
    """Validate one variant's field log."""
    fields: list[VariantField] = []
    seen: set[FieldInstance] = set()
    for item in payload:
        try:
            field = VariantField.model_validate(item)
        except ValidationError as exc:
            raise HarnessError(
                f"{path} has a malformed {variant.value} field log: {exc}"
            ) from exc
        if field.instance in seen:
            raise HarnessError(
                f"{path} repeats field {field.instance} in its "
                f"{variant.value} field log"
            )
        seen.add(field.instance)
        if field.presence is Presence.ABSENT and field.span is not None:
            raise HarnessError(
                f"{path} field {field.instance} is absent but carries a span in "
                f"its {variant.value} field log"
            )
        if field.presence is not Presence.ABSENT and field.span is None:
            raise HarnessError(
                f"{path} field {field.instance} is {field.presence.value} but "
                f"carries no span in its {variant.value} field log"
            )
        if variant is Variant.CLEAN and (
            field.presence is not Presence.PRESENT
            or field.uncertain
            or field.conflict_present
            or field.unreadable
        ):
            raise HarnessError(
                f"{path} clean field {field.instance} must be unflagged present"
            )
        fields.append(field)
    return tuple(fields)


def _check_labels(
    document: GroundTruthDocument,
    labels: Sequence[VariantField],
    variant: Variant,
    path: Path,
    text: str,
) -> None:
    """Require one label per record-present field, spans inside the note text."""
    for label in labels:
        if label.span is None:
            continue
        span = label.span
        if span.end > len(text) or text[span.start : span.end] != span.text:
            raise HarnessError(
                f"{path} {variant.value} label span for {label.instance} does "
                "not match the note text"
            )

    present = {
        FieldInstance(row.resource_type, row.field_path, row.occurrence_index)
        for row in document.fields
        if row.presence is Presence.PRESENT
    }
    labelled = {label.instance for label in labels}
    missing = sorted(present - labelled)
    extra = sorted(labelled - present)
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing labels for {missing[:3]}")
        if extra:
            parts.append(f"labels for unstated fields {extra[:3]}")
        raise HarnessError(f"{path} {variant.value} field log: " + "; ".join(parts))


def _medication_value(
    value: str, label: VariantField, language: Language | None
) -> str:
    """Return the medication value a variant actually prints.

    New Spanish renders use the AEMPS/CIMA generic name while older frozen
    benchmark artifacts print the Synthea US product string. The variant's
    label span says which surface the note carries, so compare the span with
    both forms and keep the closer one. That keeps frozen releases scorable
    without weakening value equality for the current renderer.
    """
    if language is None:
        return value
    display = medication_display(value, language)
    if display == value:
        return value
    if label.span is None:
        return display
    printed = normalise_surface(label.span.text)
    translated = normalise_surface(display)
    source = normalise_surface(value)
    translated_score = SequenceMatcher(None, printed, translated).ratio()
    source_score = SequenceMatcher(None, printed, source).ratio()
    return display if translated_score >= source_score else value


def expected_fields(
    document: GroundTruthDocument,
    labels: Sequence[VariantField],
    *,
    language: Language | None = None,
) -> list[ExpectedField]:
    """Merge the source record with one variant's label log.

    For ``Condition.code``, extraction-stage scoring compares against the printed
    diagnosis display term (D30/FE-03) rather than the canonical SNOMED code;
    code assignment is scored separately in ``cdi.eval.coding``. For
    ``MedicationRequest.medicationCodeableConcept``, a Spanish note prints the
    AEMPS/CIMA generic name (V2-08); the label span selects that display form
    when the note actually carries it.
    """
    by_instance = {label.instance: label for label in labels}
    expected: list[ExpectedField] = []
    for row in document.fields:
        instance = FieldInstance(
            row.resource_type, row.field_path, row.occurrence_index
        )
        label = by_instance.get(instance)
        if row.presence is not Presence.PRESENT:
            expected.append(
                ExpectedField(
                    instance=instance,
                    presence=Presence.ABSENT,
                    value=None,
                    expected_form=None,
                )
            )
            continue
        if label is None:  # pragma: no cover - _check_labels rejects this
            raise HarnessError(f"{document.document_id} has no label for {instance}")
        value = row.value
        if (
            row.resource_type is ResourceType.CONDITION
            and row.field_path == "code"
            and row.value is not None
        ):
            if language is not None:
                value = condition_display(row.value, row.display, language)
            elif row.display is not None:
                value = row.display
        if (
            row.resource_type is ResourceType.MEDICATION_REQUEST
            and row.field_path == "medicationCodeableConcept"
            and row.value is not None
        ):
            value = _medication_value(row.value, label, language)
        expected.append(
            ExpectedField(
                instance=instance,
                presence=label.presence,
                value=value,
                expected_form=label.span.text if label.span is not None else None,
                uncertain=label.uncertain,
                conflict_present=label.conflict_present,
                unreadable=label.unreadable,
                structural_absent=label.presence is Presence.ABSENT,
            )
        )
    return expected


def load_variant_predictions(
    run_dir: Path,
    ground_truth: SplitGroundTruth,
    run: PredictionRun,
    variant: Variant,
) -> dict[str, DocumentExtraction]:
    """Load and validate every prediction file of one variant."""
    document_ids = list_variant_documents(run_dir, variant)
    if not document_ids:
        raise PredictionError(
            f"run declares variant {variant.value!r} but {run_dir / variant.value} "
            "holds no predictions"
        )

    known = set(ground_truth.documents)
    unknown = sorted(set(document_ids) - known)
    if unknown:
        raise PredictionError(
            f"run has {variant.value} predictions for documents outside "
            f"split {ground_truth.manifest.split.value!r}: {', '.join(unknown[:5])}"
        )

    predictions: dict[str, DocumentExtraction] = {}
    for document_id in document_ids:
        extraction = load_extraction(
            document_path(run_dir, variant, document_id),
            document_id=document_id,
            variant=variant,
        )
        expected_language = ground_truth.language_of(document_id)
        if extraction.language is not expected_language:
            raise PredictionError(
                f"{variant.value} prediction for {document_id} is "
                f"{extraction.language.value!r}, split says "
                f"{expected_language.value!r}"
            )
        predictions[document_id] = extraction
    return predictions


def variant_tallies(
    ground_truth: SplitGroundTruth,
    predictions: Mapping[str, DocumentExtraction],
    variant: Variant,
    *,
    documents: Iterable[SplitDocument] | None = None,
) -> dict[tuple[Language, FieldKey], Tally]:
    """Score one variant's documents into per-language, per-field tallies.

    Args:
        ground_truth: The split's documents, texts and labels.
        predictions: Extractions keyed by document id. A document with no
            entry is scored as an empty extraction, so a failed document is a
            miss rather than a silent absence.
        variant: Clean or degraded labels and text.
        documents: Manifest entries to score; the whole split by default. A
            partial run narrows the population to what it attempted, which is
            what ``scripts/score_subset.py`` reports.

    Returns:
        Tallies keyed by language and field identity, ready for
        :func:`~cdi.eval.scoring.summarise`.
    """
    entries = ground_truth.manifest.documents if documents is None else documents
    tallies: dict[tuple[Language, FieldKey], Tally] = {}
    for entry in entries:
        score_document(
            expected_fields(
                ground_truth.documents[entry.document_id],
                ground_truth.labels[entry.document_id][variant],
                language=entry.language,
            ),
            predictions.get(entry.document_id),
            entry.language,
            ground_truth.texts[entry.document_id][variant],
            tallies,
        )
    return tallies


def _variant_report(
    ground_truth: SplitGroundTruth,
    predictions: Mapping[str, DocumentExtraction],
    variant: Variant,
) -> VariantReport:
    """Score one variant and shape its per-field and per-language rows."""
    tallies = variant_tallies(ground_truth, predictions, variant)

    by_field: dict[FieldKey, Tally] = {}
    by_language: dict[Language, dict[FieldKey, Tally]] = {}
    for (language, key), tally in tallies.items():
        by_field.setdefault(key, Tally()).merge(tally)
        by_language.setdefault(language, {}).setdefault(key, Tally()).merge(tally)

    fields = sorted(by_field, key=lambda key: _FIELD_ORDER[key])
    field_rows = [
        (
            key.resource_type,
            key.field_path,
            tier_for(key.resource_type, key.field_path),
            summarise({key: by_field[key]}),
        )
        for key in fields
    ]
    language_rows = [
        (
            language,
            summarise(by_language[language]),
            macro_metrics(
                summarise({key: by_language[language][key]})
                for key in sorted(
                    by_language[language], key=lambda key: _FIELD_ORDER[key]
                )
            ),
        )
        for language in sorted(by_language)
    ]

    expected = [entry.document_id for entry in ground_truth.manifest.documents]
    missing = [
        document_id for document_id in expected if document_id not in predictions
    ]
    return build_variant_report(
        variant,
        documents_expected=len(expected),
        documents_scored=len(predictions),
        documents_missing=missing,
        summary=summarise(by_field),
        fields=field_rows,
        languages=language_rows,
    )


def evaluate(split_dir: Path, predictions_dir: Path) -> EvalReport:
    """Score one prediction run against one split.

    Args:
        split_dir: Directory written by ``uv run eval splits``.
        predictions_dir: Directory written by a predictor (see
            ``cdi.eval.predictions``).

    Returns:
        The typed report, ready to write as JSON and markdown.

    Raises:
        HarnessError: If the split and run disagree, or a prediction is
            malformed.
        PredictionError: If the prediction run itself cannot be read.
    """
    ground_truth = load_split_ground_truth(split_dir)
    run = load_prediction_run(predictions_dir)
    manifest = ground_truth.manifest
    if run.split is not manifest.split:
        raise HarnessError(
            f"run {run.run_id!r} targets split {run.split.value!r}, "
            f"but {split_dir} is the {manifest.split.value!r} split"
        )

    reports = []
    for variant in (item for item in Variant if item in run.variants):
        predictions = load_variant_predictions(
            predictions_dir, ground_truth, run, variant
        )
        try:
            reports.append(_variant_report(ground_truth, predictions, variant))
        except ValueError as exc:
            raise HarnessError(f"{variant.value} scoring failed: {exc}") from exc

    deltas = []
    by_variant = {row.variant: row for row in reports}
    if Variant.CLEAN in by_variant and Variant.DEGRADED in by_variant:
        deltas = build_deltas(by_variant[Variant.CLEAN], by_variant[Variant.DEGRADED])

    return EvalReport(
        run_id=run.run_id,
        predictor=run.predictor,
        regime=run.regime,
        run_metadata=dict(run.metadata),
        split=manifest.split,
        package_version=__version__,
        provenance=SplitProvenance(
            split=manifest.split,
            document_type=manifest.document_type,
            generator=manifest.generator,
            generator_version=manifest.generator_version,
            seed=manifest.seed,
            split_seed=manifest.split_seed,
            render_seed=manifest.render_seed,
            degradation_seed=manifest.degradation_seed,
            corpus_sha256=manifest.corpus_sha256,
            languages=manifest.languages,
        ),
        variants=reports,
        deltas=deltas,
    )
