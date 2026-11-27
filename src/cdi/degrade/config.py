"""Frozen configuration for the seeded degradation engine.

The evaluation design fixes one config block per degradation class
(``docs/08-evaluation-design.md`` §2). This module holds the three text-class
blocks FC-07 implements. Each block carries a seed and a rate; the engine
derives a per-document generator from ``(seed, document_id, language, class)``,
the same pattern the renderer uses, so the corpus does not depend on process
state and a manifest can replay the degradation exactly.

Changing any value here changes what a fixed seed produces. That is a corpus
version bump, not a tweak (D26, D31).
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

DEGRADATION_VERSION = "1.0"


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


class DegradationConfig(BaseModel):
    """The text-class degradation config for one corpus.

    Attributes:
        seed: Corpus seed. Every transform is derived from it plus the
            document id, language and class.
        lexical: Lexical class block.
        negation: Negation class block.
        redundancy: Redundancy and conflict class block.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int
    lexical: LexicalConfig = Field(default_factory=LexicalConfig)
    negation: NegationConfig = Field(default_factory=NegationConfig)
    redundancy: RedundancyConfig = Field(default_factory=RedundancyConfig)
