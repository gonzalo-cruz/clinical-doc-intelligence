"""The harness report: typed JSON plus a readable markdown rendering.

The report is the contract between the harness and everything downstream —
``FO-01`` logs its metrics, the README figures cite it, and a reviewer reruns
the same inputs to get the same bytes. Two consequences shape this module:

- the JSON uses stable, sorted keys and contains no timestamp, so an identical
  run produces an identical file;
- the markdown is generated from the same typed models, never hand-written, so
  the prose cannot drift from the numbers.

Metric definitions live in ``docs/08-evaluation-design.md`` §4 and in
``cdi.eval.scoring``; this module only aggregates and formats them.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from cdi.eval.copy_code import CopyCodeCheck
from cdi.eval.gate import GateCheck
from cdi.eval.predictions import Regime, Variant
from cdi.eval.scoring import MacroMetrics, Summary, macro_metrics
from cdi.eval.splits import SplitName
from cdi.extract import HarmTier, Language, ResourceType, WeightScheme

JSON_REPORT = "report.json"
MARKDOWN_REPORT = "report.md"


class ScoreSummary(BaseModel):
    """Counts and rates for one field group."""

    model_config = ConfigDict(extra="forbid", frozen=True)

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
    weighted_miss: dict[WeightScheme, float | None]

    @classmethod
    def from_summary(cls, summary: Summary) -> ScoreSummary:
        """Build the report row from the scoring counters."""
        return cls(
            gt_instances=summary.gt_instances,
            gt_stated=summary.gt_stated,
            gt_present=summary.gt_present,
            predicted_present=summary.predicted_present,
            correct=summary.correct,
            missed=summary.missed,
            fabricated=summary.fabricated,
            precision=summary.precision,
            recall=summary.recall,
            f1=summary.f1,
            presence_accuracy=summary.presence_accuracy,
            negated_total=summary.negated_total,
            negated_expected=summary.negated_expected,
            negated_correct=summary.negated_correct,
            negated_accuracy=summary.negated_accuracy,
            unreadable=summary.unreadable,
            structural_absent=summary.structural_absent,
            conflict=summary.conflict,
            uncertain=summary.uncertain,
            critical_stated=summary.critical_stated,
            critical_missed=summary.critical_missed,
            critical_miss=summary.critical_miss,
            grounded_claims=summary.grounded_claims,
            grounded=summary.grounded,
            grounded_fraction=summary.grounded_fraction,
            unsupported_claims=summary.unsupported_claims,
            unsupported_claim_rate=summary.unsupported_claim_rate,
            weighted_miss=dict(summary.weighted_miss),
        )


class MacroScore(BaseModel):
    """Macro-averaged P/R/F1 across fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fields: int
    precision: float | None
    recall: float | None
    f1: float | None

    @classmethod
    def from_metrics(cls, metrics: MacroMetrics) -> MacroScore:
        """Build the report row from the scoring macro metrics."""
        return cls(
            fields=metrics.fields,
            precision=metrics.precision,
            recall=metrics.recall,
            f1=metrics.f1,
        )


class FieldScore(BaseModel):
    """One field path's score inside a variant."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    resource_type: ResourceType
    field_path: str = Field(min_length=1)
    tier: HarmTier
    summary: ScoreSummary


class LanguageScore(BaseModel):
    """One language's score inside a variant."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    language: Language
    summary: ScoreSummary
    macro: MacroScore


class VariantReport(BaseModel):
    """Everything scored for one clean or degraded variant."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    variant: Variant
    documents_expected: int
    documents_scored: int
    documents_missing: list[str] = Field(default_factory=list)
    summary: ScoreSummary
    macro: MacroScore
    fields: list[FieldScore] = Field(default_factory=list)
    languages: list[LanguageScore] = Field(default_factory=list)


class SplitProvenance(BaseModel):
    """The manifest fields a reader needs to reproduce the inputs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    split: SplitName
    document_type: str = Field(min_length=1)
    generator: str = Field(min_length=1)
    generator_version: str = Field(min_length=1)
    seed: int
    split_seed: int
    render_seed: int
    degradation_seed: int
    corpus_sha256: str | None
    languages: tuple[Language, ...]


class MetricDelta(BaseModel):
    """One metric's clean → degraded change."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: str = Field(min_length=1)
    higher_is_better: bool
    clean: float
    degraded: float
    delta: float


class EvalReport(BaseModel):
    """The complete, deterministic result of scoring one prediction run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(min_length=1)
    predictor: str = Field(min_length=1)
    regime: Regime
    run_metadata: dict[str, str] = Field(default_factory=dict)
    split: SplitName
    package_version: str = Field(min_length=1)
    provenance: SplitProvenance
    variants: list[VariantReport] = Field(min_length=1)
    deltas: list[MetricDelta] = Field(default_factory=list)
    copy_code: CopyCodeCheck | None = Field(
        default=None,
        description=(
            "Copy-the-code shortcut check. Present for the B0 baseline, absent "
            "for predictors whose code claims are not a surface copy."
        ),
    )
    gate: GateCheck | None = Field(
        default=None,
        description=(
            "Gate 1 verdict: the clean → degraded macro-F1 drop with its "
            "paired bootstrap CI. Present for the B0 baseline, absent from a "
            "'score' run that does not recompute it."
        ),
    )


def build_variant_report(
    variant: Variant,
    *,
    documents_expected: int,
    documents_scored: int,
    documents_missing: Sequence[str],
    summary: Summary,
    fields: Iterable[tuple[ResourceType, str, HarmTier, Summary]],
    languages: Iterable[tuple[Language, Summary, MacroMetrics]],
) -> VariantReport:
    """Assemble one variant's report from scored counters.

    Args:
        variant: Which half of the clean/degraded pair was scored.
        documents_expected: Documents the split names.
        documents_scored: Documents the run produced a prediction for.
        documents_missing: Document ids with no prediction.
        summary: Pooled summary for the variant.
        fields: ``(resource_type, field_path, tier, summary)`` in catalogue
            order.
        languages: ``(language, summary, macro)`` rows.

    Returns:
        The variant report.
    """
    field_entries = list(fields)
    field_scores = [
        FieldScore(
            resource_type=resource_type,
            field_path=field_path,
            tier=tier,
            summary=ScoreSummary.from_summary(field_summary),
        )
        for resource_type, field_path, tier, field_summary in field_entries
    ]
    language_entries = list(languages)
    language_scores = [
        LanguageScore(
            language=language,
            summary=ScoreSummary.from_summary(language_summary),
            macro=MacroScore.from_metrics(language_macro),
        )
        for language, language_summary, language_macro in language_entries
    ]
    macro = macro_metrics(entry[3] for entry in field_entries)
    return VariantReport(
        variant=variant,
        documents_expected=documents_expected,
        documents_scored=documents_scored,
        documents_missing=sorted(documents_missing),
        summary=ScoreSummary.from_summary(summary),
        macro=MacroScore.from_metrics(macro),
        fields=field_scores,
        languages=language_scores,
    )


def build_deltas(clean: VariantReport, degraded: VariantReport) -> list[MetricDelta]:
    """Return the clean → degraded deltas a gate reads.

    The delta is always ``degraded - clean``. ``higher_is_better`` records the
    direction so a reader never has to guess whether a negative number is good.

    Args:
        clean: The clean variant's report.
        degraded: The degraded variant's report.

    Returns:
        One row per metric that has a value on both sides.
    """
    weighted = WeightScheme.CLINICAL
    rows = [
        _delta("macro_f1", True, clean.macro.f1, degraded.macro.f1),
        _delta("micro_f1", True, clean.summary.f1, degraded.summary.f1),
        _delta(
            "presence_accuracy",
            True,
            clean.summary.presence_accuracy,
            degraded.summary.presence_accuracy,
        ),
        _delta(
            "critical_miss",
            False,
            clean.summary.critical_miss,
            degraded.summary.critical_miss,
        ),
        _delta(
            "weighted_miss_clinical",
            False,
            clean.summary.weighted_miss.get(weighted),
            degraded.summary.weighted_miss.get(weighted),
        ),
        _delta(
            "grounded_fraction",
            True,
            clean.summary.grounded_fraction,
            degraded.summary.grounded_fraction,
        ),
        _delta(
            "unsupported_claim_rate",
            False,
            clean.summary.unsupported_claim_rate,
            degraded.summary.unsupported_claim_rate,
        ),
    ]

    clean_languages = {row.language: row for row in clean.languages}
    degraded_languages = {row.language: row for row in degraded.languages}
    for language in sorted(set(clean_languages) & set(degraded_languages)):
        rows.append(
            _delta(
                f"macro_f1:{language.value}",
                True,
                clean_languages[language].macro.f1,
                degraded_languages[language].macro.f1,
            )
        )
    return [row for row in rows if row is not None]


def _delta(
    metric: str,
    higher_is_better: bool,
    clean: float | None,
    degraded: float | None,
) -> MetricDelta | None:
    """Return one delta row, or ``None`` when either side is undefined."""
    if clean is None or degraded is None:
        return None
    return MetricDelta(
        metric=metric,
        higher_is_better=higher_is_better,
        clean=clean,
        degraded=degraded,
        delta=degraded - clean,
    )


def _format_ratio(value: float | None) -> str:
    """Render a 0–1 rate as a percentage, or an em dash when undefined."""
    if value is None:
        return "—"
    return f"{value * 100:.1f}%"


def _format_delta(row: MetricDelta) -> str:
    """Render a signed delta as percentage points, marking the good direction."""
    points = row.delta * 100
    if abs(points) < 0.05:
        return f"{abs(points):.1f} pp unchanged"
    good = (points > 0) if row.higher_is_better else (points < 0)
    return f"{points:+.1f} pp {'better' if good else 'worse'}"


def _one_line(value: str) -> str:
    """Collapse any line break so a free-form value stays on one line."""
    return " ".join(value.splitlines())


def _cell(value: str) -> str:
    """Make one table cell safe: no pipes, no stray backslashes, no newlines."""
    return _one_line(value).replace("\\", "\\\\").replace("|", "\\|")


def _table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    """Render a markdown table, escaping pipes and line breaks per cell."""
    lines = [
        "| " + " | ".join(_cell(header) for header in headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_cell(value) for value in row) + " |")
    return lines


def render_markdown(report: EvalReport) -> str:
    """Render an ``EvalReport`` as deterministic markdown.

    Args:
        report: The typed report.

    Returns:
        Markdown with a final newline.
    """
    provenance = report.provenance
    lines: list[str] = [
        f"# Eval report — {report.split.value}",
        "",
        f"- Run: `{report.run_id}`",
        f"- Predictor: `{_one_line(report.predictor)}`",
        f"- Regime: {report.regime.value}",
        f"- Package: `{report.package_version}`",
    ]
    if report.run_metadata:
        lines.append(
            "- Metadata: "
            + ", ".join(
                f"`{_one_line(key)}={_one_line(value)}`"
                for key, value in sorted(report.run_metadata.items())
            )
        )
    lines += [
        "",
        "## Split provenance",
        "",
        *_table(
            ("Item", "Value"),
            [
                ("Split", provenance.split.value),
                ("Document type", provenance.document_type),
                (
                    "Generator",
                    f"{provenance.generator} {provenance.generator_version}",
                ),
                ("Corpus seed", str(provenance.seed)),
                ("Split seed", str(provenance.split_seed)),
                ("Render seed", str(provenance.render_seed)),
                ("Degradation seed", str(provenance.degradation_seed)),
                ("Corpus SHA-256", provenance.corpus_sha256 or "—"),
                (
                    "Languages",
                    ", ".join(language.value for language in provenance.languages),
                ),
            ],
        ),
        "",
        "## Headline",
        "",
        *_table(
            (
                "Variant",
                "Documents",
                "Missing",
                "Fields",
                "Macro F1",
                "Micro F1",
                "Presence",
                "Critical miss",
                "Weighted miss (clinical)",
                "Grounded",
                "Unsupported claims",
            ),
            [
                (
                    variant.variant.value,
                    f"{variant.documents_scored}/{variant.documents_expected}",
                    str(len(variant.documents_missing)),
                    str(variant.summary.gt_stated),
                    _format_ratio(variant.macro.f1),
                    _format_ratio(variant.summary.f1),
                    _format_ratio(variant.summary.presence_accuracy),
                    _format_ratio(variant.summary.critical_miss),
                    _format_ratio(
                        variant.summary.weighted_miss.get(WeightScheme.CLINICAL)
                    ),
                    _format_ratio(variant.summary.grounded_fraction),
                    _format_ratio(variant.summary.unsupported_claim_rate),
                )
                for variant in report.variants
            ],
        ),
    ]

    if report.copy_code is not None:
        check = report.copy_code
        verdict = (
            "PASS — no condition code is printed in the notes, so a correct "
            "code claim cannot come from copying"
            if check.passed
            else "FAIL — codes or copied code claims were found; the code "
            "score is inflated by copying"
        )
        lines += [
            "",
            "## Copy-code check",
            "",
            *_table(
                ("Item", "Value"),
                [
                    ("Field", check.field),
                    ("Document variants", str(check.documents)),
                    ("Condition codes", str(check.instances)),
                    ("Codes printed verbatim", str(check.codes_in_text)),
                    ("Correct code claims", str(check.correct)),
                    ("Correct claims copied from text", str(check.copied_correct)),
                    (
                        "Copied share of correct",
                        _format_ratio(check.copy_share),
                    ),
                    ("Verdict", verdict),
                ],
            ),
        ]
        if check.examples:
            lines += [
                "",
                "Examples: " + ", ".join(f"`{item}`" for item in check.examples),
            ]

    if report.gate is not None:
        gate = report.gate
        reasons = []
        if not gate.delta_passed:
            reasons.append(
                f"ΔF1 is {gate.delta_pp:.1f} pp, below the "
                f"{gate.threshold_pp:.1f} pp threshold"
            )
        if not gate.ci_passed:
            reasons.append("the paired bootstrap CI includes zero")
        verdict = (
            f"PASS — ΔF1 clears {gate.threshold_pp:.1f} pp and the paired "
            "bootstrap CI excludes zero"
            if gate.passed
            else "FAIL — " + " and ".join(reasons)
        )
        lines += [
            "",
            "## Gate 1",
            "",
            *_table(
                ("Item", "Value"),
                [
                    ("Gate", f"{gate.gate} — the benchmark bites (GT-01)"),
                    ("Metric", f"{gate.metric}, clean − degraded"),
                    ("Threshold", f"≥ {gate.threshold_pp:.1f} pp"),
                    ("ΔF1", f"{gate.delta_pp:.1f} pp"),
                    (
                        f"Paired bootstrap {gate.confidence * 100:.0f}% CI",
                        f"{gate.ci_low_pp:.1f} to {gate.ci_high_pp:.1f} pp",
                    ),
                    (
                        "Resamples",
                        f"{gate.resamples} over {gate.documents} documents, "
                        f"seed {gate.seed}",
                    ),
                    (
                        f"ΔF1 ≥ {gate.threshold_pp:.1f} pp",
                        "PASS" if gate.delta_passed else "FAIL",
                    ),
                    (
                        "CI lower bound > 0",
                        "PASS" if gate.ci_passed else "FAIL",
                    ),
                    ("Verdict", verdict),
                ],
            ),
        ]
        if not gate.passed:
            lines += [
                "",
                "If the gate fails, fix the renderer or the degradation engine "
                "(GT-01); do not build extraction on a benchmark that does not "
                "hurt.",
            ]

    if report.deltas:
        lines += [
            "",
            "## Clean → degraded",
            "",
            *_table(
                ("Metric", "Direction", "Clean", "Degraded", "Delta"),
                [
                    (
                        row.metric,
                        "higher is better"
                        if row.higher_is_better
                        else "lower is better",
                        _format_ratio(row.clean),
                        _format_ratio(row.degraded),
                        _format_delta(row),
                    )
                    for row in report.deltas
                ],
            ),
        ]

    lines += [
        "",
        "## Integrity",
        "",
        *_table(
            (
                "Variant",
                "Stated",
                "Structurally absent",
                "Unreadable (excluded)",
                "Conflicts",
                "Uncertain cues",
                "Negated",
                "Negation acc.",
            ),
            [
                (
                    variant.variant.value,
                    str(variant.summary.gt_stated),
                    str(variant.summary.structural_absent),
                    str(variant.summary.unreadable),
                    str(variant.summary.conflict),
                    str(variant.summary.uncertain),
                    str(variant.summary.negated_total),
                    _format_ratio(variant.summary.negated_accuracy),
                )
                for variant in report.variants
            ],
        ),
        "",
        "## Per field",
    ]
    for variant in report.variants:
        lines += [
            "",
            f"### {variant.variant.value}",
            "",
            *_table(
                (
                    "Resource",
                    "Field",
                    "Tier",
                    "Stated",
                    "Predicted",
                    "Correct",
                    "Missed",
                    "Fabricated",
                    "Unreadable",
                    "P",
                    "R",
                    "F1",
                    "Grounded",
                    "Unsupported",
                ),
                [
                    (
                        field.resource_type.value,
                        field.field_path,
                        field.tier.value,
                        str(field.summary.gt_stated),
                        str(field.summary.predicted_present),
                        str(field.summary.correct),
                        str(field.summary.missed),
                        str(field.summary.fabricated),
                        str(field.summary.unreadable),
                        _format_ratio(field.summary.precision),
                        _format_ratio(field.summary.recall),
                        _format_ratio(field.summary.f1),
                        _format_ratio(field.summary.grounded_fraction),
                        _format_ratio(field.summary.unsupported_claim_rate),
                    )
                    for field in variant.fields
                ],
            ),
        ]

    lines += ["", "## Per language"]
    for variant in report.variants:
        rows = [
            (
                row.language.value,
                str(row.summary.gt_stated),
                _format_ratio(row.macro.f1),
                _format_ratio(row.summary.critical_miss),
                _format_ratio(row.summary.weighted_miss.get(WeightScheme.CLINICAL)),
                _format_ratio(row.summary.grounded_fraction),
                _format_ratio(row.summary.unsupported_claim_rate),
            )
            for row in variant.languages
        ]
        lines += [
            "",
            f"### {variant.variant.value}",
            "",
            *_table(
                (
                    "Language",
                    "n",
                    "Macro F1",
                    "Critical miss",
                    "Weighted miss (clinical)",
                    "Grounded",
                    "Unsupported claims",
                ),
                rows,
            ),
        ]

    lines += [
        "",
        "## Method notes",
        "",
        "- A field instance is `(resource_type, field_path, occurrence_index)` "
        "inside one document variant.",
        "- Values match after NFKC normalisation, case folding and "
        "whitespace collapse, with canonicalisation of equivalent timing period "
        "units (`1/24 h` vs `1/1 d`) and trailing Synthea semantic tags stripped "
        "from `AllergyIntolerance.code`; `Condition.code` is scored at the "
        "extraction stage against the printed diagnosis display term (D30/FE-03), "
        "leaving code assignment to the coding stage.",
        "- Precision and recall are field-level: a wrong value is both a "
        "missed field and a fabricated one.",
        "- Labels are per variant. A field the variant does not state is not "
        "a miss: structural loss marks it absent, so reporting absence is "
        "correct and counted as structurally absent. A negated field is "
        "correct only when returned with the "
        "negation flag and the source value. An OCR-unreadable field is "
        "excluded from accuracy and counted in the integrity table; a "
        "conflict keeps the source value authoritative.",
        "- Presence accuracy counts every scored ground-truth instance and "
        "compares the system's presence state with the label's. A document "
        "with no prediction earns no presence credit: a failed document is "
        "not a claim of absence.",
        "- Groundedness is the share of claims whose evidence span contains "
        "the mention this variant prints for the field: a diagnosis is "
        "grounded by its label, never by its code. Its complement, the "
        "unsupported-claim rate, is reported beside accuracy rather than in "
        "its place. Claims without a label or an expected form are excluded "
        "from both denominators; they already count as fabricated.",
        "- Weighted miss uses the harm weights from "
        "`cdi.extract.criticality`; critical miss is the unweighted rate over "
        "critical-tier fields.",
        "- The harness reads only local files. It makes no network call: the "
        "regime above says whether the predictions came from the replay cache "
        "or from an uncached sampling run.",
        "- Gate 1 reads macro F1: the drop is `clean − degraded`, so a positive "
        "number means degradation hurts. Its paired bootstrap resamples "
        "documents with replacement, drawing a document's clean and degraded "
        "twins together, with a fixed seed, so the interval replays.",
        "",
        "## Missing documents",
    ]
    for variant in report.variants:
        lines += ["", f"### {variant.variant.value}", ""]
        if variant.documents_missing:
            lines += [f"- `{document_id}`" for document_id in variant.documents_missing]
        else:
            lines.append("None.")
    return "\n".join(lines) + "\n"


def write_report(report: EvalReport, out_dir: Path) -> tuple[Path, Path]:
    """Write ``report.json`` and ``report.md`` into one directory.

    Args:
        report: The typed report.
        out_dir: Destination directory, created when missing. Existing reports
            are replaced: they are regenerable outputs, not inputs.

    Returns:
        The JSON and markdown paths.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / JSON_REPORT
    markdown_path = out_dir / MARKDOWN_REPORT
    payload = report.model_dump(mode="json")
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path
