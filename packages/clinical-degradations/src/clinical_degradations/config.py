"""Frozen configuration for the seeded degradation engine.

The evaluation design fixes one config block per degradation class
(``docs/08-evaluation-design.md`` §2). This module holds the seven blocks: the
three text classes FC-07 implements (lexical, negation, redundancy/conflict)
and the four physical classes FC-08 adds (layout, capture, encoding, structural
loss). Each block carries a seed and a rate; the engine derives a per-document
generator from ``(seed, document_id, language, class)``, the same pattern the
renderer uses, so the corpus does not depend on process state and a manifest
can replay the degradation exactly.

Changing any value here changes what a fixed seed produces. That is a corpus
version bump, not a tweak (D26, D31).
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

DEGRADATION_VERSION = "2.1"


class ClassConfig(BaseModel):
    """Settings shared by one degradation class.

    Attributes:
        seed: Class seed. ``None`` reuses the top-level config seed; either
            way the class name enters the generator derivation, so classes do
            not share draws.
        enabled: Whether the class runs. Disabling a class is part of the
            config, so an ablation is reproducible from the manifest.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int | None = None
    enabled: bool = True

    def effective_seed(self, root_seed: int) -> int:
        """Return the seed this class draws from."""
        return root_seed if self.seed is None else self.seed


class LexicalConfig(ClassConfig):
    """Abbreviation, clinical shorthand and ES/EN code-switch settings.

    Attributes:
        rate: Probability that one eligible field is rewritten. Eligible
            fields are diagnosis labels, allergy substances and medication
            timing.
    """

    rate: float = Field(default=0.5, ge=0.0, le=1.0)


class NegationConfig(ClassConfig):
    """Negation and uncertainty cue settings.

    Attributes:
        rate: Probability that one eligible diagnosis or allergy field is
            prefixed with a cue.
        uncertainty_share: Share of cues drawn from the uncertainty family
            ("posible", "descartar") rather than the negation family
            ("niega", "no constatar").
    """

    rate: float = Field(default=0.35, ge=0.0, le=1.0)
    uncertainty_share: float = Field(default=0.4, ge=0.0, le=1.0)


class RedundancyConfig(ClassConfig):
    """Section duplication and stale-copy contradiction settings.

    Attributes:
        duplication_rate: Probability that one clinical section is copied
            verbatim to the end of the note.
        conflict_rate: Probability that one field gains a contradictory copy.
            The copy is the field's line with a different value, appended at
            the end of the note as a stale pasted line; the authoritative
            occurrence keeps the source value and the field is labelled
            ``conflict_present``.
    """

    duplication_rate: float = Field(default=0.4, ge=0.0, le=1.0)
    conflict_rate: float = Field(default=0.25, ge=0.0, le=1.0)


class LayoutConfig(ClassConfig):
    """Table flattening, two-column bleed and footnote reorder settings.

    Attributes:
        table_flow_rate: Probability that one bulleted section is flattened
            into a flow line, losing the row/column structure.
        column_bleed_rate: Probability that a fragment of a neighbouring line
            is spliced into another line, as when a two-column page is read
            row by row.
        footnote_reorder_rate: Probability that the last line of a section is
            moved above the section heading, as when a page-bottom note is
            extracted first.
    """

    table_flow_rate: float = Field(default=0.5, ge=0.0, le=1.0)
    column_bleed_rate: float = Field(default=0.3, ge=0.0, le=1.0)
    footnote_reorder_rate: float = Field(default=0.3, ge=0.0, le=1.0)


class CaptureConfig(ClassConfig):
    """Seeded OCR simulation settings.

    The corpus degrades text with a seeded character-confusion model rather
    than a real Tesseract round-trip: a Tesseract build is not bit-for-bit
    reproducible across machines and versions, and the replay rule in
    ``08-evaluation-design.md`` §6 requires exactly that. The sampled render
    parameters (skew, contrast, resolution) are recorded in the manifest.

    Attributes:
        rate: Probability that one eligible field is misread before the skew
            and contrast severity scaling.
        unreadable_share: Share of OCR-damaged fields with at least two
            confusable characters that suffer severe multi-character corruption
            and are marked ``unreadable`` (excluded from accuracy, counted in
            the integrity report). Single-character OCR confusions stay legible
            and scored.
        max_skew_degrees: Page skew is drawn uniformly in
            ``[-max_skew_degrees, +max_skew_degrees]``.
        min_contrast: Lower bound of the drawn scan contrast.
        max_contrast: Upper bound of the drawn scan contrast.
        resolutions_dpi: Candidate scan resolutions; one is drawn per note.
    """

    rate: float = Field(default=0.15, ge=0.0, le=1.0)
    unreadable_share: float = Field(default=0.15, ge=0.0, le=1.0)
    max_skew_degrees: float = Field(default=2.0, ge=0.0, le=2.0)
    min_contrast: float = Field(default=0.7, ge=0.0, le=1.0)
    max_contrast: float = Field(default=1.0, ge=0.0, le=1.0)
    resolutions_dpi: tuple[int, ...] = (200, 300)

    @model_validator(mode="after")
    def _check_contrast_and_dpi(self) -> CaptureConfig:
        """Reject an inverted contrast range or an empty resolution list."""
        if self.max_contrast < self.min_contrast:
            raise ValueError("max_contrast must not be below min_contrast")
        if not self.resolutions_dpi or any(dpi <= 0 for dpi in self.resolutions_dpi):
            raise ValueError("resolutions_dpi must hold positive values")
        return self


class EncodingConfig(ClassConfig):
    """Mojibake and non-ASCII damage settings.

    Attributes:
        mojibake_rate: Share of non-ASCII characters re-encoded as UTF-8 and
            read back as Latin-1 (``ó`` becomes ``Ã³``).
        accent_loss_rate: Share of the remaining non-ASCII characters reduced
            to their base letter (``ó`` becomes ``o``).
    """

    mojibake_rate: float = Field(default=0.25, ge=0.0, le=1.0)
    accent_loss_rate: float = Field(default=0.25, ge=0.0, le=1.0)


class StructuralLossConfig(ClassConfig):
    """Section drop, truncation and reorder settings.

    Attributes:
        drop_rate: Probability that one whole section is removed.
        truncate_rate: Probability that the note is cut at a line boundary.
        reorder_rate: Probability that one section is moved elsewhere.
        truncation_fractions: Candidate cut points as a share of the note
            length; one is drawn per truncated note.
    """

    drop_rate: float = Field(default=0.15, ge=0.0, le=1.0)
    truncate_rate: float = Field(default=0.15, ge=0.0, le=1.0)
    reorder_rate: float = Field(default=0.15, ge=0.0, le=1.0)
    truncation_fractions: tuple[float, ...] = (0.70, 0.85, 0.95)

    @model_validator(mode="after")
    def _check_rates_and_fractions(self) -> StructuralLossConfig:
        """Reject overlapping action rates or a cut outside ``(0, 1)``."""
        if self.drop_rate + self.truncate_rate + self.reorder_rate > 1.0:
            raise ValueError("structural action rates must not sum above 1")
        if not self.truncation_fractions:
            raise ValueError("truncation_fractions must not be empty")
        if any(not 0.0 < fraction < 1.0 for fraction in self.truncation_fractions):
            raise ValueError("truncation fractions must lie strictly inside (0, 1)")
        return self


class DegradationConfig(BaseModel):
    """The full degradation config for one corpus.

    Attributes:
        seed: Corpus seed. Every transform is derived from it plus the
            document id, language and class.
        lexical: Lexical class block.
        negation: Negation class block.
        redundancy: Redundancy and conflict class block.
        layout: Layout class block.
        capture: Capture (OCR) class block.
        encoding: Encoding class block.
        structural_loss: Structural-loss class block.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int
    lexical: LexicalConfig = Field(default_factory=LexicalConfig)
    negation: NegationConfig = Field(default_factory=NegationConfig)
    redundancy: RedundancyConfig = Field(default_factory=RedundancyConfig)
    layout: LayoutConfig = Field(default_factory=LayoutConfig)
    capture: CaptureConfig = Field(default_factory=CaptureConfig)
    encoding: EncodingConfig = Field(default_factory=EncodingConfig)
    structural_loss: StructuralLossConfig = Field(default_factory=StructuralLossConfig)
