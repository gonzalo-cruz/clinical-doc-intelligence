"""Tests for the quality-proxy drift monitor (FO-08).

The statistics are pure functions, so they are pinned directly: KS on ties,
PSI on a vanished bin, and the reference contract. The monitor test then drives
the rolling window and reads the gauges back from the exposition, because that
is what Prometheus scrapes and what the alert rules consume.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from cdi.conformal.quality import QUALITY_PROXY_VERSION, quality_signals
from cdi.extract import Language
from cdi.observe.drift import (
    DEFAULT_MIN_SAMPLES,
    FEATURES,
    REFERENCE_FORMAT,
    DriftMonitor,
    DriftReference,
    InferenceFeatures,
    kolmogorov_smirnov,
    load_drift_reference,
    observable_features,
    population_stability_index,
)
from cdi.observe.metrics import DECLARED_METRICS, Metrics

ROOT = Path(__file__).resolve().parents[1]
TRAFFIC = ROOT / "evals" / "monitoring" / "traffic.json"


def _features(score: float = 0.9) -> InferenceFeatures:
    """Return one clean feature vector."""
    return InferenceFeatures(
        quality_score=score,
        low_bucket=0.0,
        token_length=120.0,
        ocr_noise=0.0,
        character_noise=0.0,
        perplexity=0.0,
        es_share=1.0,
    )


def test_ks_is_zero_for_identical_samples_and_one_for_disjoint() -> None:
    """The two extremes pin the normalisation of the statistic."""
    sample = [0.1, 0.2, 0.3, 0.4]

    assert kolmogorov_smirnov(sample, sample) == 0.0
    assert kolmogorov_smirnov([0.1, 0.2], [0.8, 0.9]) == 1.0


def test_ks_accounts_for_ties_without_measuring_mid_jump() -> None:
    """A binary feature must not report the gap between the ECDFs' steps.

    Half the reference is zero and half is one; an all-zero window moves the
    CDF by the same 0.5 the two atoms carry, and no more.
    """
    reference = [0.0] * 50 + [1.0] * 50

    assert kolmogorov_smirnov(reference, [0.0] * 50) == 0.5
    assert kolmogorov_smirnov(reference, [0.0] * 25 + [1.0] * 25) == 0.0


def test_psi_is_zero_on_an_unchanged_distribution_and_large_on_a_shift() -> None:
    """PSI grows with the mass that moves between bins."""
    reference = [float(value) for value in range(100)]
    shifted = [value + 40.0 for value in reference]

    assert population_stability_index(reference, reference) == pytest.approx(0.0)
    assert population_stability_index(reference, shifted) > 1.0


def test_psi_keeps_a_vanished_bin_finite() -> None:
    """An empty observed bin is the signal, not a domain error."""
    reference = [0.0] * 50 + [1.0] * 50

    value = population_stability_index(reference, [0.0] * 50)

    assert math.isfinite(value)
    # Half the reference mass moved out of the second bin, so the statistic is
    # dominated by the logarithm of the epsilon that keeps it finite.
    assert value > 6.0


def test_reference_matches_the_shipped_proxy_and_split() -> None:
    """The committed samples must describe the calibration split, not another."""
    reference = load_drift_reference()

    assert reference.format == REFERENCE_FORMAT
    assert reference.source_split == "calibration"
    assert reference.variant == "degraded"
    assert reference.quality_proxy == QUALITY_PROXY_VERSION
    assert reference.documents >= 300
    assert len(reference.corpus_sha256) == 64
    assert set(reference.features) == set(FEATURES)
    assert all(
        len(reference.samples(feature)) == reference.documents for feature in FEATURES
    )


def test_an_unknown_reference_format_is_rejected() -> None:
    """A stale artifact version must not be read as if it were current."""
    payload = load_drift_reference().model_dump()
    payload["format"] = "cdi-drift-reference-v0"

    with pytest.raises(ValueError, match="unsupported drift reference format"):
        DriftReference.model_validate(payload)


def test_the_monitor_publishes_nothing_before_the_window_warms_up() -> None:
    """A zero would claim "no drift" on no evidence; an absent series does not."""
    monitor = DriftMonitor(load_drift_reference())

    for _ in range(DEFAULT_MIN_SAMPLES - 1):
        monitor.observe(_features())

    assert monitor.observations == DEFAULT_MIN_SAMPLES - 1
    assert monitor.statistics() == {}

    monitor.observe(_features())

    assert set(monitor.statistics()) == set(FEATURES)


def test_the_window_discards_the_oldest_observations() -> None:
    """A long clean history must not dilute a recent shift forever."""
    reference = load_drift_reference()
    monitor = DriftMonitor(reference, window=10, min_samples=5)

    for _ in range(10):
        monitor.observe(_features(score=0.9))
    for _ in range(10):
        monitor.observe(
            InferenceFeatures(
                quality_score=0.05,
                low_bucket=1.0,
                token_length=5.0,
                ocr_noise=1.0,
                character_noise=1.0,
                perplexity=1.0,
                es_share=0.0,
            )
        )

    assert monitor.observations == 10
    assert monitor.statistics()["quality_score"].ks > 0.9


def test_observable_features_read_the_proxy_and_the_language() -> None:
    """Extraction of the feature vector is the bridge from a note to gauges."""
    traffic = json.loads(TRAFFIC.read_text(encoding="utf-8"))
    document = traffic["documents"][0]
    language = Language(document["language"])
    signals = quality_signals(document["text"], language)

    features = observable_features(
        text=document["text"],
        language=document["language"],
        quality_score=signals.score,
        ocr_noise=signals.ocr_noise,
        character_noise=signals.character_noise,
        perplexity=signals.perplexity,
        quality_threshold=0.8881042171739846,
    )

    assert 0.0 <= features.quality_score <= 1.0
    assert features.low_bucket == (1.0 if signals.score < 0.8881042171739846 else 0.0)
    assert features.token_length == len(document["text"].split())
    assert 0.0 <= features.ocr_noise <= 1.0
    assert 0.0 <= features.character_noise <= 1.0
    assert 0.0 <= features.perplexity <= 1.0
    assert features.es_share == (1.0 if document["language"] == "es" else 0.0)


def test_metrics_expose_the_drift_gauges_only_after_warmup() -> None:
    """The gauges the alert file queries arrive through the real exposition."""
    metrics = Metrics()

    metrics.observe_inference(_features())

    cold = metrics.render().decode("utf-8")
    assert "cdi_drift_ks{" not in cold
    assert "cdi_drift_observations 1.0" in cold
    assert f"cdi_drift_reference_documents {load_drift_reference().documents}.0" in cold

    for _ in range(DEFAULT_MIN_SAMPLES - 1):
        metrics.observe_inference(_features())

    warm = metrics.render().decode("utf-8")
    assert 'cdi_drift_ks{feature="quality_score"}' in warm
    assert 'cdi_drift_psi{feature="low_bucket"}' in warm
    assert f"cdi_drift_observations {DEFAULT_MIN_SAMPLES}.0" in warm


def test_every_drift_family_is_declared_for_the_dashboards() -> None:
    """The dashboard test walks panels against this declaration."""
    assert {
        "cdi_drift_ks",
        "cdi_drift_psi",
        "cdi_drift_observations",
        "cdi_drift_reference_documents",
    } <= set(DECLARED_METRICS)
