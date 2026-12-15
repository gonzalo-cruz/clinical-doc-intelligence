"""Rolling covariate-drift gauges against the calibration reference (FO-08).

Production learns whether a note was degraded only when a reviewer says so, and
reviews arrive slowly. Drift on *observable* inference features is the early
signal: if the traffic stops looking like the calibration split, the conformal
thresholds and the quality buckets are being asked a question they were not
calibrated for.

Seven features are tracked, all computable from the request text:

- ``quality_score`` — the template-free OCR/noise/perplexity proxy in ``[0, 1]``.
- ``low_bucket`` — ``1`` when the note falls in the low quality bucket. Its mean
  is the low-bucket share, so its drift is the drift of that share.
- ``token_length`` — whitespace tokens, a monotone proxy for the provider token
  count without paying for a tokenizer in the request path.
- ``ocr_noise`` — OCR mixed-token severity in ``[0, 1]``.
- ``character_noise`` — encoding/control damage severity in ``[0, 1]``.
- ``perplexity`` — compression-perplexity penalty in ``[0, 1]``.
- ``es_share`` — ``1`` for a Spanish note. Its mean is the ES/EN mix.

Two statistics are exported per feature, because they fail differently. The
two-sample **Kolmogorov-Smirnov** distance is the one the alert uses: it is
distribution-free, needs no binning version to agree on, and its 95 % critical
value at a 50-note window against a 600-note reference is about 0.20
(``1.358 * sqrt((n + m) / (n * m))``), so the alert sits at 0.25. Seven
features are evaluated per scrape, which makes a nominal crossing more likely
than one statistic alone; the 0.25 line plus ``for: 5m`` and the measured
nominal margin are what keep that from paging. **PSI** is exported for the dashboard
and for readers used to the credit-risk convention. It is deliberately *not*
the alert trigger at this window size: with five bins and 50 observations the
null PSI is around 0.08 and its tail reaches the conventional 0.25 threshold
without any shift, so alerting on it would be noise dressed as rigour.

The reference is the degraded variant of the calibration split, committed as
package data and rebuilt by ``scripts/build_drift_reference.py``. The degraded
variant is the serving regime the corpus models (the replay demo serves it
too); a reference that mixed clean and degraded notes would alert on every
nominal replay. It carries the corpus digest and the quality threshold it was
built with, so a stale reference is visible rather than silent.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.resources import files
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, model_validator

REFERENCE_FORMAT: Final = "cdi-drift-reference-v1"
REFERENCE_NAME: Final = "drift_reference.json"

# A window long enough to average a handful of notes, short enough to react
# within a shift. The 50-note replay never fills it, which is why the gauge
# reports the observations actually inside the window.
DEFAULT_DRIFT_WINDOW: Final = 200
# Below this many observations the statistics are too noisy to publish. Gauges
# are absent instead of zero: an absent series cannot fire an alert.
DEFAULT_MIN_SAMPLES: Final = 30
# PSI bins. Five keeps the small-sample bias near 0.08 at a 50-note window;
# ten would sit at the conventional 0.25 threshold before any shift at all.
PSI_BINS: Final = 5
# A bin the observed window never visits must not make the logarithm infinite.
_PSI_EPSILON: Final = 1e-6

FEATURES: Final = (
    "quality_score",
    "low_bucket",
    "token_length",
    "ocr_noise",
    "character_noise",
    "perplexity",
    "es_share",
)


class DriftReferenceError(RuntimeError):
    """The committed reference is missing, malformed or inconsistent."""


@dataclass(frozen=True, slots=True)
class InferenceFeatures:
    """The observable features of one inference request.

    Attributes:
        quality_score: Template-free quality proxy in ``[0, 1]``, higher is cleaner.
        low_bucket: ``1.0`` when the note is in the low quality bucket.
        token_length: Whitespace token count of the note.
        ocr_noise: OCR mixed-token severity in ``[0, 1]``.
        character_noise: Encoding/control damage severity in ``[0, 1]``.
        perplexity: Compression-perplexity penalty in ``[0, 1]``.
        es_share: ``1.0`` for Spanish, ``0.0`` for English.
    """

    quality_score: float
    low_bucket: float
    token_length: float
    ocr_noise: float
    character_noise: float
    perplexity: float
    es_share: float

    def values(self) -> dict[str, float]:
        """Return the feature vector keyed by its published name."""
        return {
            "quality_score": self.quality_score,
            "low_bucket": self.low_bucket,
            "token_length": self.token_length,
            "ocr_noise": self.ocr_noise,
            "character_noise": self.character_noise,
            "perplexity": self.perplexity,
            "es_share": self.es_share,
        }


class DriftReference(BaseModel):
    """The calibration feature samples every drift gauge compares against."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    format: str = Field(min_length=1)
    source_split: str = Field(min_length=1)
    variant: str = Field(min_length=1)
    corpus_sha256: str = Field(min_length=64, max_length=64)
    quality_proxy: str = Field(min_length=1)
    quality_threshold: float = Field(ge=0.0, le=1.0)
    documents: int = Field(gt=0)
    features: Mapping[str, tuple[float, ...]]

    @model_validator(mode="after")
    def _check_features(self) -> DriftReference:
        """Require every feature exactly once and with the same sample count."""
        if self.format != REFERENCE_FORMAT:
            raise ValueError(
                f"unsupported drift reference format {self.format!r}; "
                f"expected {REFERENCE_FORMAT!r}"
            )
        if set(self.features) != set(FEATURES):
            raise ValueError(
                f"drift reference features must be {FEATURES}, "
                f"got {tuple(self.features)}"
            )
        for name, values in self.features.items():
            if len(values) != self.documents:
                raise ValueError(
                    f"feature {name!r} has {len(values)} samples for "
                    f"{self.documents} documents"
                )
        return self

    def samples(self, feature: str) -> tuple[float, ...]:
        """Return the reference sample of one feature.

        Raises:
            KeyError: If the feature is not part of the contract.
        """
        return self.features[feature]


@dataclass(frozen=True, slots=True)
class FeatureDrift:
    """One feature's distance from the reference at the current window.

    Attributes:
        feature: Published feature name.
        ks: Two-sample Kolmogorov-Smirnov distance in ``[0, 1]``.
        psi: Population stability index; unbounded above.
        observations: Notes inside the rolling window.
    """

    feature: str
    ks: float
    psi: float
    observations: int


def load_drift_reference() -> DriftReference:
    """Load and validate the committed calibration reference.

    Returns:
        The reference packaged with this module.

    Raises:
        DriftReferenceError: If the file is absent, is not JSON, or does not
            satisfy the schema.
    """
    try:
        text = files("cdi.observe").joinpath(REFERENCE_NAME).read_text(encoding="utf-8")
    except (FileNotFoundError, OSError) as exc:
        raise DriftReferenceError(f"could not read {REFERENCE_NAME}: {exc}") from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DriftReferenceError(f"{REFERENCE_NAME} is not valid JSON: {exc}") from exc
    try:
        return DriftReference.model_validate(payload)
    except ValueError as exc:
        raise DriftReferenceError(f"{REFERENCE_NAME} is invalid: {exc}") from exc


def kolmogorov_smirnov(reference: Sequence[float], observed: Sequence[float]) -> float:
    """Return the two-sample KS distance between two samples.

    The walk advances whichever side has the smaller next value and compares
    the two empirical CDFs at every step, which is the exact statistic and
    handles ties without interpolation.

    Args:
        reference: Reference sample.
        observed: Observed window.

    Returns:
        The maximum absolute CDF gap in ``[0, 1]``; ``0.0`` when either sample
        is empty.
    """
    if not reference or not observed:
        return 0.0
    left = sorted(reference)
    right = sorted(observed)
    n, m = len(left), len(right)
    i = j = 0
    distance = 0.0
    # Step through the union of observed values. Both CDFs must be advanced
    # past the same value before comparing, otherwise a tie (a binary feature,
    # a duplicated section count) would be measured mid-jump and report a gap
    # that neither distribution has.
    for value in sorted(set(left) | set(right)):
        while i < n and left[i] <= value:
            i += 1
        while j < m and right[j] <= value:
            j += 1
        distance = max(distance, abs(i / n - j / m))
    return distance


def observable_features(
    *,
    text: str,
    language: str,
    quality_score: float,
    ocr_noise: float,
    character_noise: float,
    perplexity: float,
    quality_threshold: float,
) -> InferenceFeatures:
    """Build the feature vector of one request from plain observable values.

    Kept free of the conformal and extraction imports so the metrics layer can
    stay a leaf: the service measures the quality signals and passes them here.

    Args:
        text: The note as received.
        language: ``es`` or ``en``.
        quality_score: Template-free quality proxy of the note.
        ocr_noise: OCR mixed-token noise severity.
        character_noise: Encoding/control damage severity.
        perplexity: Compression-perplexity penalty.
        quality_threshold: Calibrated bucket cutoff.

    Returns:
        The feature vector the monitor records.
    """
    return InferenceFeatures(
        quality_score=float(quality_score),
        low_bucket=1.0 if quality_score < quality_threshold else 0.0,
        token_length=float(len(text.split())),
        ocr_noise=float(ocr_noise),
        character_noise=float(character_noise),
        perplexity=float(perplexity),
        es_share=1.0 if language == "es" else 0.0,
    )


def _quantile_edges(reference: Sequence[float], bins: int) -> tuple[float, ...]:
    """Return deduplicated interior bin edges at reference quantiles.

    A feature with few distinct values (bucket share, language) collapses to a
    handful of edges, which is the category split rather than an arbitrary cut.
    """
    ordered = sorted(reference)
    if len(ordered) < 2:
        return ()
    edges = {
        ordered[min(len(ordered) - 1, math.ceil(len(ordered) * step / bins))]
        for step in range(1, bins)
    }
    edges.discard(ordered[-1])
    return tuple(sorted(edges))


def _bin_shares(values: Sequence[float], edges: Sequence[float]) -> list[float]:
    """Return the share of values in each interval defined by ``edges``."""
    counts = [0] * (len(edges) + 1)
    for value in values:
        counts[bisect_left(edges, value)] += 1
    total = len(values)
    return [count / total for count in counts]


def population_stability_index(
    reference: Sequence[float],
    observed: Sequence[float],
    *,
    bins: int = PSI_BINS,
) -> float:
    """Return the PSI between the reference and the observed window.

    Empty bins are replaced by :data:`_PSI_EPSILON`, the usual convention: a
    bin that disappears under shift is exactly what PSI is meant to surface,
    and the logarithm must stay finite.

    Args:
        reference: Reference sample.
        observed: Observed window.
        bins: Quantile bins cut on the reference.

    Returns:
        The PSI; ``0.0`` when either sample is empty.
    """
    if not reference or not observed:
        return 0.0
    edges = _quantile_edges(reference, bins)
    expected = _bin_shares(reference, edges)
    actual = _bin_shares(observed, edges)
    total = 0.0
    for left, right in zip(expected, actual, strict=True):
        left = max(left, _PSI_EPSILON)
        right = max(right, _PSI_EPSILON)
        total += (right - left) * math.log(right / left)
    return total


class DriftMonitor:
    """A fixed window of inference features and the gauges they move."""

    def __init__(
        self,
        reference: DriftReference,
        *,
        window: int = DEFAULT_DRIFT_WINDOW,
        min_samples: int = DEFAULT_MIN_SAMPLES,
    ) -> None:
        """Bind the monitor to a reference.

        Args:
            reference: Calibration feature samples.
            window: Maximum observations kept per feature.
            min_samples: Observations required before statistics are published.

        Raises:
            ValueError: If the window or the minimum is not positive.
        """
        if window <= 0 or min_samples <= 0:
            raise ValueError("window and min_samples must be positive")
        self.reference = reference
        self.window = window
        self.min_samples = min_samples
        self._observed: dict[str, deque[float]] = {
            feature: deque(maxlen=window) for feature in FEATURES
        }
        self._cache: dict[str, FeatureDrift] | None = None
        self._count = 0

    @property
    def observations(self) -> int:
        """Return how many notes are inside the window."""
        return self._count

    def observe(self, features: InferenceFeatures) -> None:
        """Append one request's feature vector to the window."""
        for name, value in features.values().items():
            self._observed[name].append(float(value))
        self._count = min(self._count + 1, self.window)
        self._cache = None

    def statistics(self) -> dict[str, FeatureDrift]:
        """Return one row per feature, or nothing before the window warms up."""
        if self._count < self.min_samples:
            return {}
        if self._cache is None:
            self._cache = {
                feature: FeatureDrift(
                    feature=feature,
                    ks=kolmogorov_smirnov(
                        self.reference.samples(feature),
                        self._observed[feature],
                    ),
                    psi=population_stability_index(
                        self.reference.samples(feature),
                        self._observed[feature],
                    ),
                    observations=self._count,
                )
                for feature in FEATURES
            }
        return self._cache


__all__ = [
    "DEFAULT_DRIFT_WINDOW",
    "DEFAULT_MIN_SAMPLES",
    "FEATURES",
    "PSI_BINS",
    "REFERENCE_FORMAT",
    "DriftMonitor",
    "DriftReference",
    "DriftReferenceError",
    "FeatureDrift",
    "InferenceFeatures",
    "kolmogorov_smirnov",
    "load_drift_reference",
    "observable_features",
    "population_stability_index",
]
