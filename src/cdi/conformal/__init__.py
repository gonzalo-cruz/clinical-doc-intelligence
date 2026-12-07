"""Mondrian conformal abstention over four observable strata (F3-01).

The deployed guarantee is per stratum, not marginal (D19): a note's observable
quality bucket crossed with a field's binary criticality gives the four strata
of ``docs/08-evaluation-design.md`` §4. This package owns the whole contract:

- :mod:`cdi.conformal.quality` scores a note's structural quality from the text
  alone — never from the degradation class, which production cannot observe.
- :mod:`cdi.conformal.scores` turns one field prediction into a label-free
  nonconformity score. A low score means "confident enough to auto-accept".
- :mod:`cdi.conformal.calibration` fits a risk-controlled threshold per
  stratum on the calibration split and decides accept/review.
- :mod:`cdi.conformal.evaluation` measures coverage and risk per stratum on a
  held-out split, with a cluster bootstrap CI over documents.

Import the public surface from here rather than from the submodules.
"""

from cdi.conformal.calibration import (
    CalibrationSample,
    MondrianCalibration,
    StratumCalibration,
    calibrate,
    decision_for,
    error_budget,
    risk_controlled_threshold,
    threshold_for,
)
from cdi.conformal.degradation import (
    DEGRADATION_DIAGNOSTIC_VERSION,
    DegradationClassRow,
    DegradationDiagnostic,
    degradation_scope_by_document,
    evaluate_degradation_classes,
)
from cdi.conformal.errors import ConformalError
from cdi.conformal.evaluation import (
    DEFAULT_ALPHA,
    DEFAULT_CONFIDENCE,
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    BootstrapInterval,
    FieldOutcome,
    StratumReport,
    bootstrap_coverage,
    collect_calibration_samples,
    collect_outcomes,
    evaluate_strata,
)
from cdi.conformal.fit import (
    calibration_quality_threshold,
    evaluate_conformal,
    fit_calibration,
    load_run,
)
from cdi.conformal.policy import ReviewPolicySummary, summarize_review_policy
from cdi.conformal.quality import (
    QUALITY_PROXY_VERSION,
    QualityBucket,
    QualitySignals,
    quality_bucket,
    quality_score,
    quality_signals,
)
from cdi.conformal.report import ConformalReport, write_conformal_report
from cdi.conformal.scores import (
    SCORE_VERSION,
    MondrianStratum,
    nonconformity_score,
    stratum_for_field,
)

__all__ = [
    "DEFAULT_ALPHA",
    "DEFAULT_CONFIDENCE",
    "DEFAULT_RESAMPLES",
    "DEFAULT_SEED",
    "DEGRADATION_DIAGNOSTIC_VERSION",
    "QUALITY_PROXY_VERSION",
    "SCORE_VERSION",
    "BootstrapInterval",
    "CalibrationSample",
    "ConformalError",
    "ConformalReport",
    "DegradationClassRow",
    "DegradationDiagnostic",
    "FieldOutcome",
    "MondrianCalibration",
    "MondrianStratum",
    "QualityBucket",
    "QualitySignals",
    "ReviewPolicySummary",
    "StratumCalibration",
    "StratumReport",
    "bootstrap_coverage",
    "calibrate",
    "calibration_quality_threshold",
    "collect_calibration_samples",
    "collect_outcomes",
    "decision_for",
    "degradation_scope_by_document",
    "error_budget",
    "evaluate_conformal",
    "evaluate_degradation_classes",
    "evaluate_strata",
    "fit_calibration",
    "load_run",
    "nonconformity_score",
    "quality_bucket",
    "quality_score",
    "quality_signals",
    "risk_controlled_threshold",
    "stratum_for_field",
    "summarize_review_policy",
    "threshold_for",
    "write_conformal_report",
]
