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
- :mod:`cdi.conformal.calibrated` fits an out-of-fold error probability from
  observable features, and :mod:`cdi.conformal.ablation` compares it with the
  heuristic policy under global and Mondrian thresholds.
- :mod:`cdi.conformal.pareto` sweeps the review-cost / critical-miss curve, and
  :mod:`cdi.conformal.aci` replays the adaptive loop fed by review labels.

Import the public surface from here rather than from the submodules.
"""

from cdi.conformal.ablation import (
    AblationReport,
    AblationRow,
    AblationStratumRow,
    build_ablation,
    summarize_outcomes,
    write_ablation_report,
)
from cdi.conformal.aci import (
    ACI_JSON,
    ACI_MARKDOWN,
    DEFAULT_AUDIT_RATE,
    DEFAULT_GAMMA,
    DEFAULT_WINDOW_DOCUMENTS,
    ACIReport,
    ACIStep,
    ACIStratumRow,
    StreamDocument,
    StreamField,
    aci_update,
    run_aci,
    thresholds_for,
    thresholds_for_alphas,
    write_aci_report,
)
from cdi.conformal.calibrated import (
    CALIBRATED_SCORE_VERSION,
    FEATURE_VERSION,
    CalibratedScoreArtifact,
    ScoreRow,
    collect_score_rows,
    fit_calibrated_from_run,
    fit_calibrated_score,
    fold_assignment,
    observable_features,
)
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
    calibration_and_samples,
    calibration_quality_threshold,
    evaluate_conformal,
    fit_calibration,
    load_run,
)
from cdi.conformal.pareto import (
    DEFAULT_ALPHAS,
    DEFAULT_NON_CRITICAL_ALPHA,
    DEFAULT_OPERATING_ALPHA,
    DEFAULT_TARGET,
    DEFAULT_THRESHOLD_STEP,
    DEFAULT_VARIANT,
    FIGURE,
    CurvePoint,
    ParetoReport,
    PolicyCurve,
    build_pareto,
    heuristic_curve,
    mark_frontier,
    measure_point,
    mondrian_curve,
    render_markdown,
    render_svg,
    threshold_grid,
    write_pareto_report,
)
from cdi.conformal.policy import ReviewPolicySummary, summarize_review_policy
from cdi.conformal.quality import (
    QUALITY_PROXY_VERSION,
    QualityBucket,
    QualityProxyConfig,
    QualitySignals,
    quality_bucket,
    quality_proxy_config,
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
    "ACI_JSON",
    "ACI_MARKDOWN",
    "CALIBRATED_SCORE_VERSION",
    "DEFAULT_ALPHA",
    "DEFAULT_ALPHAS",
    "DEFAULT_AUDIT_RATE",
    "DEFAULT_CONFIDENCE",
    "DEFAULT_GAMMA",
    "DEFAULT_NON_CRITICAL_ALPHA",
    "DEFAULT_OPERATING_ALPHA",
    "DEFAULT_RESAMPLES",
    "DEFAULT_SEED",
    "DEFAULT_TARGET",
    "DEFAULT_THRESHOLD_STEP",
    "DEFAULT_VARIANT",
    "DEFAULT_WINDOW_DOCUMENTS",
    "DEGRADATION_DIAGNOSTIC_VERSION",
    "FEATURE_VERSION",
    "FIGURE",
    "QUALITY_PROXY_VERSION",
    "SCORE_VERSION",
    "AblationReport",
    "AblationRow",
    "AblationStratumRow",
    "BootstrapInterval",
    "CalibratedScoreArtifact",
    "CalibrationSample",
    "CurvePoint",
    "ConformalError",
    "ConformalReport",
    "DegradationClassRow",
    "DegradationDiagnostic",
    "FieldOutcome",
    "MondrianCalibration",
    "MondrianStratum",
    "ParetoReport",
    "PolicyCurve",
    "QualityBucket",
    "QualityProxyConfig",
    "QualitySignals",
    "ReviewPolicySummary",
    "ScoreRow",
    "StratumCalibration",
    "StratumReport",
    "StreamDocument",
    "StreamField",
    "ACIReport",
    "ACIStratumRow",
    "ACIStep",
    "aci_update",
    "bootstrap_coverage",
    "build_ablation",
    "build_pareto",
    "calibrate",
    "calibration_and_samples",
    "calibration_quality_threshold",
    "collect_calibration_samples",
    "collect_outcomes",
    "collect_score_rows",
    "decision_for",
    "degradation_scope_by_document",
    "error_budget",
    "evaluate_conformal",
    "evaluate_degradation_classes",
    "evaluate_strata",
    "fit_calibration",
    "fit_calibrated_from_run",
    "fit_calibrated_score",
    "fold_assignment",
    "heuristic_curve",
    "load_run",
    "mark_frontier",
    "measure_point",
    "mondrian_curve",
    "nonconformity_score",
    "observable_features",
    "quality_bucket",
    "quality_proxy_config",
    "quality_score",
    "quality_signals",
    "render_markdown",
    "render_svg",
    "risk_controlled_threshold",
    "run_aci",
    "stratum_for_field",
    "summarize_outcomes",
    "summarize_review_policy",
    "threshold_for",
    "threshold_grid",
    "thresholds_for",
    "thresholds_for_alphas",
    "write_ablation_report",
    "write_aci_report",
    "write_conformal_report",
    "write_pareto_report",
]
