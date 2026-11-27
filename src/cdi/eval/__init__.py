"""Evaluation harness: metrics, reports, corpus splits and the CLI."""

from cdi.eval.harness import HarnessError, SplitGroundTruth, evaluate
from cdi.eval.predictions import (
    PredictionError,
    PredictionRun,
    Regime,
    Variant,
    load_prediction_run,
)
from cdi.eval.report import EvalReport, render_markdown, write_report
from cdi.eval.splits import (
    DEFAULT_LANGUAGES,
    DEFAULT_SPLIT_SIZES,
    SPLIT_ORDER,
    SplitAssignment,
    SplitCorpus,
    SplitDocument,
    SplitError,
    SplitManifest,
    SplitName,
    assign_splits,
    build_document,
    build_split_corpus,
    document_id_for,
    verify_splits,
)

__all__ = [
    "DEFAULT_LANGUAGES",
    "DEFAULT_SPLIT_SIZES",
    "SPLIT_ORDER",
    "EvalReport",
    "HarnessError",
    "PredictionError",
    "PredictionRun",
    "Regime",
    "SplitAssignment",
    "SplitCorpus",
    "SplitDocument",
    "SplitError",
    "SplitGroundTruth",
    "SplitManifest",
    "SplitName",
    "Variant",
    "assign_splits",
    "build_document",
    "build_split_corpus",
    "document_id_for",
    "evaluate",
    "load_prediction_run",
    "render_markdown",
    "verify_splits",
    "write_report",
]
