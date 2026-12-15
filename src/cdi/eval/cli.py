"""Command-line entry point behind ``uv run eval``."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import find_dotenv, load_dotenv

from cdi import __version__
from cdi.code import DEFAULT_INDEX_PATH, CodeIndex, TerminologyError, load_artifact
from cdi.code.context_rerank import (
    DEFAULT_CROSS_ENCODER_MODEL,
    ContextualReranker,
    FastEmbedCrossEncoder,
    OnnxCrossEncoder,
    RerankError,
)
from cdi.code.crosswalk import (
    DEFAULT_CROSSWALK_PATH,
    CrosswalkError,
    load_crosswalk,
)
from cdi.code.dense import (
    DEFAULT_DENSE_MODEL,
    DenseError,
    DenseIndex,
    FastEmbedEncoder,
)
from cdi.code.hybrid import DEFAULT_LEXICAL_WEIGHT, HybridIndex
from cdi.code.rerank import RERANK_POOL, CodeReranker
from cdi.conformal import (
    DEFAULT_ALPHA,
    DEFAULT_ALPHAS,
    DEFAULT_AUDIT_RATE,
    DEFAULT_CONFIDENCE,
    DEFAULT_GAMMA,
    DEFAULT_NON_CRITICAL_ALPHA,
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    DEFAULT_TARGET,
    DEFAULT_THRESHOLD_STEP,
    DEFAULT_VARIANT,
    DEFAULT_WINDOW_DOCUMENTS,
    ConformalError,
    StreamDocument,
    StreamField,
    build_ablation,
    build_pareto,
    calibration_and_samples,
    collect_outcomes,
    evaluate_conformal,
    fit_calibration,
    load_run,
    run_aci,
    write_ablation_report,
    write_aci_report,
    write_conformal_report,
    write_pareto_report,
)
from cdi.conformal.evaluation import GATE_TOLERANCE
from cdi.eval import blind_review
from cdi.eval.baseline import run_id_for, write_b0_run
from cdi.eval.ci_gate import (
    DEFAULT_BASELINE,
    DEFAULT_OUT_DIR,
    DEFAULT_RELEASE_DIR,
    DEFAULT_REPLAY_LOCK,
    DEFAULT_THRESHOLDS,
    GateError,
    run_gate,
)
from cdi.eval.coder_scorer import (
    render_coder_scorer_markdown,
    run_coder_scorer_evaluation,
    write_coder_scorer_report,
)
from cdi.eval.codesp_coding import (
    IDF_FLOOR as CODIESP_IDF_FLOOR,
)
from cdi.eval.codesp_coding import TOP_K as CODIESP_TOP_K
from cdi.eval.codesp_coding import (
    evaluate_codesp_coding,
    evaluate_synthetic_coding,
    render_codesp_report,
    write_codesp_report,
)
from cdi.eval.codiesp import (
    CODIESP_SPLIT_ORDER,
    CodiEspError,
    CodiEspSplit,
    load_codiesp_corpus,
)
from cdi.eval.codiesp import (
    DEFAULT_ARCHIVE as CODIESP_ARCHIVE,
)
from cdi.eval.codiesp import (
    DEFAULT_CHECKSUM_FILE as CODIESP_CHECKSUM_FILE,
)
from cdi.eval.codiesp_extract import (
    ReplayOnlyClient as CodiEspReplayOnlyClient,
)
from cdi.eval.codiesp_extract import (
    default_codesp_run_id,
    load_diagnosis_run,
    run_diagnosis_extraction,
)
from cdi.eval.codiesp_llm import (
    DEFAULT_DECOUPLED_ALPHA,
    evaluate_codiesp_llm,
    write_codesp_llm_report,
)
from cdi.eval.codiesp_llm import (
    render_markdown as render_codesp_llm_markdown,
)
from cdi.eval.codiesp_llm_rerank import (
    DEFAULT_LLM_RERANK_MAX_TOKENS,
    DEFAULT_LLM_RERANK_MODEL,
    DEFAULT_LLM_RERANK_WORKERS,
    DEFAULT_MAX_CANDIDATES,
    DEFAULT_POOL_PER_QUERY,
    LLMRerankError,
    default_llm_rerank_run_id,
    make_cached_client,
    run_llm_rerank,
)
from cdi.eval.codiesp_recalibration import (
    DEFAULT_TARGET_CRITICAL_MISS,
    DEFAULT_TRAIN_NOTES,
    DEFAULT_TRAIN_SEED,
    DEFAULT_TRIGGER_MAX_REVIEW_VOLUME,
    DEFAULT_TRIGGER_MIN_AUC,
    CoderModelRegistry,
    CoderRegistryError,
    RecalibrationTriggerConfig,
    RecalibrationTriggerMetrics,
    RegistryInfo,
    render_recalibration_markdown,
    run_recalibration,
    write_recalibration_report,
)
from cdi.eval.codiesp_recalibration import (
    EXPERIMENT_NAME as CODER_EXPERIMENT_NAME,
)
from cdi.eval.codiesp_recalibration import (
    MAX_TRAIN_NOTES as CODER_MAX_TRAIN_NOTES,
)
from cdi.eval.codiesp_recalibration import (
    MIN_TRAIN_NOTES as CODER_MIN_TRAIN_NOTES,
)
from cdi.eval.codiesp_recalibration import (
    MODEL_NAME as CODER_MODEL_NAME,
)
from cdi.eval.coding import build_coding_cases, evaluate_coding, render_coding_report
from cdi.eval.copy_code import check_copy_code
from cdi.eval.extraction import TRACES_FILE, default_run_id, write_llm_run
from cdi.eval.gate import check_gate1
from cdi.eval.golden import (
    DEFAULT_ALPHA_CRITICAL as GOLDEN_ALPHA_CRITICAL,
)
from cdi.eval.golden import (
    DEFAULT_ALPHA_NON_CRITICAL as GOLDEN_ALPHA_NON_CRITICAL,
)
from cdi.eval.golden import (
    DEFAULT_TARGET_CRITICAL_MISS as GOLDEN_TARGET,
)
from cdi.eval.golden import (
    build_golden_report,
    write_golden_report,
)
from cdi.eval.harness import HarnessError, evaluate, load_split_ground_truth
from cdi.eval.head_to_head import (
    DEFAULT_SYNTHETIC_PROSE_SPLIT,
    DEFAULT_SYNTHETIC_SPLIT,
    DEFAULT_SYNTHETIC_V1_COST_RUN,
    DEFAULT_SYNTHETIC_V1_RUN,
    DEFAULT_TRAIN_RERANK_RUN,
    DEFAULT_TRAIN_RUN,
    DEFAULT_V1_COST_RUN,
    DEFAULT_V1_RUN,
    DEFAULT_V2_RERANK_RUN,
    DEFAULT_V2_RUN,
    HeadToHeadError,
    HeadToHeadReport,
    build_prose_mirror_split,
    render_codesp_pareto_svg,
    render_head_to_head_markdown,
    run_codiesp_head_to_head,
    run_synthetic_head_to_head,
    write_head_to_head_report,
)
from cdi.eval.hybrid_coding import (
    DEFAULT_BOOTSTRAP_CONFIDENCE,
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    run_hybrid_coding_ablation,
    write_hybrid_coding_report,
)
from cdi.eval.hybrid_coding import (
    render_markdown as render_hybrid_coding_markdown,
)
from cdi.eval.leaderboard import (
    LEADERBOARD_DIR,
    SUBMISSIONS_DIR,
    LeaderboardError,
    build_leaderboard,
    score_submission,
)
from cdi.eval.local_compare import (
    DEFAULT_GPU_EUR_PER_HOUR,
    DEFAULT_HARDWARE_PATH,
    ComparisonError,
    build_comparison,
    load_hardware,
    write_comparison_report,
)
from cdi.eval.local_model import PortableSchemaClient
from cdi.eval.predictions import PredictionError, Variant
from cdi.eval.report import EvalReport, write_report
from cdi.eval.splits import (
    DEFAULT_LANGUAGES,
    DEFAULT_SPLIT_SIZES,
    SPLIT_ORDER,
    SplitError,
    SplitName,
    build_split_corpus,
    read_corpus_manifest,
)
from cdi.eval.tracking import TrackingError, resolve_target, track_report
from cdi.extract import ClinicalRecord, Language, Presence
from cdi.extract.cache import (
    CachedClient,
    CacheError,
    ReplayCache,
    cache_dir_from_env,
)
from cdi.extract.llm import (
    DEFAULT_MODEL,
    CompletionClient,
    ExtractionError,
    LiteLlmClient,
)
from cdi.ingest import record_from_bundle
from cdi.observe.registry import (
    ALIASES,
    CANDIDATE_ALIAS,
    DEFAULT_BUNDLE_EXPERIMENT,
    DEFAULT_MODEL_NAME,
    PRODUCTION_ALIAS,
    BundleError,
    BundleRegistry,
    build_bundle,
    bundle_digest,
    read_bundle,
    read_calibration,
    read_terminology_sha,
    write_bundle,
)
from cdi.observe.trace import LangfuseSink
from cdi.review import (
    DecisionInput,
    ReviewAction,
    ReviewError,
    ReviewItem,
    ReviewQueue,
    apply_decisions,
    build_queue,
    load_calibration,
    load_decisions,
    load_document,
    load_extraction,
    write_review,
)
from cdi.validate.repair import DEFAULT_MAX_RETRIES, MAX_RETRIES

PROG = "eval"

logger = logging.getLogger("cdi.eval")


def _add_tracking_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the MLflow tracking options to a parser or subparser.

    Every option suppresses its default so an option set on the top-level
    parser survives the subparser: ``argparse`` copies the subparser's namespace
    over the parent's, and a real default there would silently undo
    ``eval --no-track score``. The fallback lives in ``_track`` and
    ``resolve_target`` instead.
    """
    group = parser.add_argument_group("tracking")
    group.add_argument(
        "--track",
        dest="track",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Log the run to MLflow (default).",
    )
    group.add_argument(
        "--no-track",
        dest="track",
        action="store_false",
        default=argparse.SUPPRESS,
        help="Score without logging the run to MLflow.",
    )
    group.add_argument(
        "--tracking-uri",
        default=argparse.SUPPRESS,
        help=(
            "MLflow tracking URI. Defaults to $MLFLOW_TRACKING_URI, then a "
            "local SQLite store at data/mlflow/mlflow.db (no server needed)."
        ),
    )
    group.add_argument(
        "--experiment",
        default=argparse.SUPPRESS,
        help="MLflow experiment name (default cdi-eval).",
    )


def _add_bundle_registry_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the MLflow Registry options shared by the bundle commands."""
    group = parser.add_argument_group("bundle registry")
    group.add_argument(
        "--tracking-uri",
        default=None,
        help=(
            "MLflow tracking URI. Defaults to $MLFLOW_TRACKING_URI, then a "
            "local SQLite store at data/mlflow/mlflow.db (no server needed)."
        ),
    )
    group.add_argument(
        "--model-name",
        default=DEFAULT_MODEL_NAME,
        help=f"Registered-model name (default {DEFAULT_MODEL_NAME}).",
    )
    group.add_argument(
        "--experiment",
        default=None,
        help=(
            "Experiment that owns bundle artifacts "
            f"(default {DEFAULT_BUNDLE_EXPERIMENT})."
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for ``uv run eval``.

    Returns:
        A parser with the split, extraction, scoring, conformal, review and
        pipeline-bundle subcommands.
    """
    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Score predictions against ground truth and report field metrics, "
            "critical-field miss and integrity counts."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--baseline",
        choices=("b0",),
        default=None,
        help=(
            "Run a baseline end to end on a split: predict, score and write "
            "the report. b0 is the deterministic regex/template extractor."
        ),
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=Path("data/splits/dev"),
        help="Split the baseline runs on (default data/splits/dev).",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/synthetic"),
        help=(
            "Corpus used to build the split when it is missing "
            "(default data/synthetic)."
        ),
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("data/runs"),
        help="Root of the prediction runs (default data/runs).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Report directory (default data/reports/<run-id>).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )
    _add_tracking_arguments(parser)
    subparsers = parser.add_subparsers(dest="command")

    splits = subparsers.add_parser(
        "splits",
        help="Build the dev/calibration/golden/pool splits and their manifests.",
        description=(
            "Partition the corpus by patient, then render and degrade every "
            "document variant under one shared degradation config."
        ),
    )
    splits.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/synthetic"),
        help="Corpus directory with fhir/ and manifest.json (default data/synthetic).",
    )
    splits.add_argument(
        "--out",
        type=Path,
        default=Path("data/splits"),
        help="Destination for the split trees (default data/splits).",
    )
    splits.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Corpus seed; defaults to the seed in the corpus manifest.",
    )
    splits.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help="Seed for the patient ordering; defaults to the corpus seed.",
    )
    splits.add_argument(
        "--render-seed",
        type=int,
        default=None,
        help="Seed for template variation; defaults to the corpus seed.",
    )
    splits.add_argument(
        "--languages",
        nargs="+",
        choices=tuple(language.value for language in Language),
        default=[language.value for language in DEFAULT_LANGUAGES],
        help="Document languages to build (default es en).",
    )
    splits.add_argument(
        "--size",
        action="append",
        default=[],
        metavar="SPLIT=N",
        help=(
            "Override a fixed split size, e.g. --size dev=2 --size calibration=2 "
            "--size golden=1. Repeatable."
        ),
    )
    splits.add_argument(
        "--force",
        action="store_true",
        help="Replace existing split manifests.",
    )
    splits.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    extract = subparsers.add_parser(
        "extract",
        help="Run Extraction v0 (LiteLLM + JSON schema) over a split.",
        description=(
            "Call a structured-output model once per document variant, validate "
            "the result against the extraction schema, write the valid "
            "predictions as a run and report the schema-valid rate. Calls the "
            "provider, so it needs that provider's key and is not run in CI."
        ),
    )
    extract.add_argument(
        "--split-dir",
        type=Path,
        default=Path("data/splits/dev"),
        help="Split to extract (default data/splits/dev).",
    )
    extract.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Prediction-run directory (default data/runs/<run-id>).",
    )
    extract.add_argument(
        "--run-id",
        default=None,
        help="Run id written to manifest.json; defaults to llm-<split>-<model>.",
    )
    extract.add_argument(
        "--model",
        default=None,
        help=(
            "LiteLLM model id; defaults to $CDI_MODEL, then gemini/gemini-2.5-flash."
        ),
    )
    extract.add_argument(
        "--variant",
        dest="variants",
        action="append",
        choices=tuple(variant.value for variant in Variant),
        default=[],
        help="Variant to extract; repeatable (default clean and degraded).",
    )
    extract.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum documents per variant, for a smoke run.",
    )
    extract.add_argument(
        "--min-valid-rate",
        type=float,
        default=0.9,
        help=(
            "Acceptance threshold for valid documents (extraction + FHIR "
            "validation; default 0.9)."
        ),
    )
    extract.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help=(
            "Correction attempts after the first call; 0 disables the loop "
            f"(default {DEFAULT_MAX_RETRIES}, max {MAX_RETRIES})."
        ),
    )
    extract.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Optional output token cap per provider call (guards runaway loops).",
    )
    extract.add_argument(
        "--timeout",
        type=float,
        default=None,
        help=(
            "Per-call timeout in seconds (default: the client's 90 s). A "
            "self-hosted model can take minutes per document; raise it."
        ),
    )
    extract.add_argument(
        "--local-schema",
        action="store_true",
        help=(
            "Send standard JSON Schema instead of OpenAPI nullable, for "
            "guided decoders such as vLLM (FR-04)."
        ),
    )
    extract.add_argument(
        "--reasoning",
        choices=("off", "low", "high", "max"),
        default=None,
        help=(
            "Reasoning effort for models that expose it; 'off' disables "
            "thinking (default: provider default)."
        ),
    )
    extract.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent extraction threads (default 1; preserves manifest order).",
    )
    extract.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help=(
            "Replay cache directory; defaults to $CDI_CACHE_DIR, then data/cache/llm."
        ),
    )
    extract.add_argument(
        "--no-cache",
        action="store_true",
        help=(
            "Call the provider every time instead of reading and writing the "
            "replay cache (use for the uncached sampling study)."
        ),
    )
    extract.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )
    extract.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/synthetic"),
        help="Corpus used if the split is missing (default data/synthetic).",
    )

    score = subparsers.add_parser(
        "score",
        help="Score a prediction run and write report.json + report.md.",
        description=(
            "Pair a prediction run with a split's cached ground truth and "
            "report field metrics. Reads local files only; never calls a model."
        ),
    )
    score.add_argument(
        "--split-dir",
        type=Path,
        required=True,
        help="One split directory, e.g. data/splits/dev.",
    )
    score.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Prediction run directory with manifest.json and clean/degraded/.",
    )
    score.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Report directory (default data/reports/<run-id>).",
    )
    score.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )
    _add_tracking_arguments(score)

    local_compare = subparsers.add_parser(
        "local-compare",
        help="Compare the self-hosted and frontier runs (FR-05).",
        description=(
            "Verify the two runs share the split, prompt and correction cap, "
            "then compare schema validity, field quality, hardware, cost per "
            "document, p95 latency and tokens/s. Writes local_vs_frontier.json "
            "and local_vs_frontier.md. Reads local artifacts only; never calls "
            "a model."
        ),
    )
    local_compare.add_argument(
        "--split-dir",
        type=Path,
        default=Path("data/splits/dev"),
        help="Split both runs were extracted from (default data/splits/dev).",
    )
    local_compare.add_argument(
        "--local-run",
        type=Path,
        required=True,
        help="Self-hosted prediction run directory.",
    )
    local_compare.add_argument(
        "--frontier-run",
        type=Path,
        required=True,
        help="Frontier prediction run directory.",
    )
    local_compare.add_argument(
        "--hardware",
        type=Path,
        default=None,
        help=(
            "Recorded self-hosted hardware JSON; defaults to the committed "
            f"profile at {DEFAULT_HARDWARE_PATH} when present."
        ),
    )
    local_compare.add_argument(
        "--gpu-eur-per-hour",
        type=float,
        default=DEFAULT_GPU_EUR_PER_HOUR,
        help=(
            "Amortised GPU hourly rate for the local €/doc assumption "
            f"(default €{DEFAULT_GPU_EUR_PER_HOUR:.2f}/h)."
        ),
    )
    local_compare.add_argument(
        "--no-quality",
        action="store_true",
        help="Skip scoring both runs against the split labels.",
    )
    local_compare.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Report directory (default data/reports/local-vs-frontier).",
    )
    local_compare.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    blind = subparsers.add_parser(
        "blind-review",
        help="Build the blinded harm-weight packet and analyse FR-08 ratings.",
        description=(
            "Generate the seeded 30-50 field packet from clean dev (then pool) "
            "notes, optionally rate it with an LLM proxy, and apply the locked "
            "modal and agreement rules. Never samples golden."
        ),
    )
    blind_subparsers = blind.add_subparsers(dest="blind_review_command")
    blind_packet = blind_subparsers.add_parser(
        "packet",
        help="Sample and write the blinded packet and response form.",
    )
    blind_packet.add_argument(
        "--split-dir",
        type=Path,
        action="append",
        default=None,
        help=(
            "Split to sample from, repeatable in fallback order (default "
            "data/splits/dev then data/splits/pool)."
        ),
    )
    blind_packet.add_argument(
        "--out",
        type=Path,
        default=blind_review.DEFAULT_PACKET_DIR,
        help=f"Packet directory (default {blind_review.DEFAULT_PACKET_DIR}).",
    )
    blind_packet.add_argument(
        "--seed",
        type=int,
        default=blind_review.PACKET_SEED,
        help=f"Sampling and shuffle seed (default {blind_review.PACKET_SEED}).",
    )
    blind_packet.add_argument(
        "--per-path",
        type=int,
        default=blind_review.INSTANCES_PER_PATH,
        help=f"Instances per catalogue path (default {blind_review.INSTANCES_PER_PATH}).",
    )
    blind_packet.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    blind_rate = blind_subparsers.add_parser(
        "rate",
        help="Rate the packet with an LLM proxy (documented FR-08 deviation).",
    )
    blind_rate.add_argument(
        "--packet",
        type=Path,
        default=blind_review.DEFAULT_PACKET_DIR / "packet.json",
        help="Packet JSON produced by `blind-review packet`.",
    )
    blind_rate.add_argument(
        "--out",
        type=Path,
        default=blind_review.DEFAULT_PACKET_DIR / "responses.json",
        help="Where to write the proxy ratings JSON.",
    )
    blind_rate.add_argument(
        "--model",
        default=None,
        help="LiteLLM model id (default CDI_MODEL or gemini/gemini-2.5-flash).",
    )
    blind_rate.add_argument(
        "--max-tokens",
        type=int,
        default=6000,
        help="Completion token cap for the single rating call (default 6000).",
    )
    blind_rate.add_argument(
        "--rubric",
        type=Path,
        default=blind_review.RUBRIC_PATH,
        help=f"Locked rubric document (default {blind_review.RUBRIC_PATH}).",
    )
    blind_rate.add_argument(
        "--note",
        default=(
            "Non-expert LLM proxy under the FR-08 protocol deviation; no "
            "clinical coder was available. Reviewed, not clinically validated."
        ),
        help="Limit/note recorded with the reviewer metadata.",
    )
    blind_rate.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    blind_analyse = blind_subparsers.add_parser(
        "analyse",
        help="Apply the locked decision rules and write the FR-08 report.",
    )
    blind_analyse.add_argument(
        "--packet",
        type=Path,
        default=blind_review.DEFAULT_PACKET_DIR / "packet.json",
        help="Packet JSON produced by `blind-review packet`.",
    )
    blind_analyse.add_argument(
        "--responses",
        type=Path,
        required=True,
        help="Ratings JSON (proxy wrapper or list) or the CSV response form.",
    )
    blind_analyse.add_argument(
        "--out",
        type=Path,
        default=blind_review.DEFAULT_REPORT_DIR,
        help=f"Report directory (default {blind_review.DEFAULT_REPORT_DIR}).",
    )
    blind_analyse.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    coding = subparsers.add_parser(
        "coding",
        help="Measure CIE-10-ES retrieval and reranking on the coding fixture.",
        description=(
            "Build the coding fixture from a split's condition ground truth "
            "and report retrieval recall, retrieval top-1 and reranked top-1 "
            "separately. Reads local files only; never calls a model."
        ),
    )
    coding.add_argument(
        "--split-dir",
        type=Path,
        default=Path("data/splits/dev"),
        help="Split to build the fixture from (default data/splits/dev).",
    )
    coding.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_INDEX_PATH,
        help=f"Coding index artifact (default {DEFAULT_INDEX_PATH}).",
    )
    coding.add_argument(
        "--pool",
        type=int,
        default=RERANK_POOL,
        help=(
            "Candidate depth retrieval supplies to the reranker "
            f"(default {RERANK_POOL})."
        ),
    )
    coding.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    codiesp = subparsers.add_parser(
        "codiesp",
        help="Measure diagnosis-only coding on the real CodiEsp corpus.",
        description=(
            "Localise each annotated diagnosis code in its case report by "
            "lexical evidence, then code the note span with the same BM25 "
            "retriever and reranker the synthetic fixture uses. Reports "
            "table coverage, evidencing, top-1, top-5 and hierarchy-aware "
            "credit, and the synthetic-to-real delta. Reads local files only; "
            "never calls a model and never redistributes the corpus."
        ),
    )
    codiesp.add_argument(
        "--split",
        default=CodiEspSplit.DEV.value,
        choices=[split.value for split in CODIESP_SPLIT_ORDER],
        help="CodiEsp split to score (default dev).",
    )
    codiesp.add_argument(
        "--archive",
        type=Path,
        default=CODIESP_ARCHIVE,
        help=f"Downloaded codiesp.zip (default {CODIESP_ARCHIVE}).",
    )
    codiesp.add_argument(
        "--checksum-file",
        type=Path,
        default=CODIESP_CHECKSUM_FILE,
        help=f"Committed provenance record (default {CODIESP_CHECKSUM_FILE}).",
    )
    codiesp.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_INDEX_PATH,
        help=f"Coding index artifact (default {DEFAULT_INDEX_PATH}).",
    )
    codiesp.add_argument(
        "--pool",
        type=int,
        default=RERANK_POOL,
        help=(
            "Candidate depth retrieval supplies to the reranker "
            f"(default {RERANK_POOL})."
        ),
    )
    codiesp.add_argument(
        "--min-idf",
        type=float,
        default=CODIESP_IDF_FLOOR,
        help=(
            "Minimum IDF for a shared token to count as lexical evidence "
            f"(default {CODIESP_IDF_FLOOR})."
        ),
    )
    codiesp.add_argument(
        "--synthetic-split-dir",
        type=Path,
        default=Path("data/splits/dev"),
        help=(
            "Synthetic split for the control run (default data/splits/dev). "
            "Missing splits skip the delta with a warning; --no-synthetic "
            "skips it explicitly."
        ),
    )
    codiesp.add_argument(
        "--no-synthetic",
        action="store_true",
        help="Report CodiEsp only, without the synthetic control.",
    )
    codiesp.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Write the numeric result to this JSON path (optional).",
    )
    codiesp.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    codiesp_llm = subparsers.add_parser(
        "codiesp-llm",
        help="Run end-to-end LLM + coding + OOD Mondrian CRC + ACI on CodiEsp.",
        description=(
            "Extract diagnosis-only Condition.code mentions with verbatim "
            "evidence spans on CodiEsp, code present mentions via CIE-10-ES "
            "retrieval + reranking, apply frozen synthetic Mondrian CRC & "
            "decoupled alpha zero-shot, and run online ACI under OOD shift."
        ),
    )
    codiesp_llm.add_argument(
        "--split",
        default=CodiEspSplit.DEV.value,
        choices=[split.value for split in CODIESP_SPLIT_ORDER],
        help="CodiEsp split to evaluate (default dev).",
    )
    codiesp_llm.add_argument(
        "--archive",
        type=Path,
        default=CODIESP_ARCHIVE,
        help=f"Downloaded codiesp.zip (default {CODIESP_ARCHIVE}).",
    )
    codiesp_llm.add_argument(
        "--checksum-file",
        type=Path,
        default=CODIESP_CHECKSUM_FILE,
        help=f"Committed provenance record (default {CODIESP_CHECKSUM_FILE}).",
    )
    codiesp_llm.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_INDEX_PATH,
        help=f"Coding index artifact (default {DEFAULT_INDEX_PATH}).",
    )
    codiesp_llm.add_argument(
        "--pool",
        type=int,
        default=RERANK_POOL,
        help=f"Candidate depth for BM25 retrieval (default {RERANK_POOL}).",
    )
    codiesp_llm.add_argument(
        "--model",
        default=None,
        help="LiteLLM model id (defaults to $CDI_MODEL, then gemini/gemini-2.5-flash).",
    )
    codiesp_llm.add_argument(
        "--reasoning",
        choices=("off", "low", "high", "max"),
        default=None,
        help="Reasoning effort for models that expose it.",
    )
    codiesp_llm.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Optional output token cap per provider call.",
    )
    codiesp_llm.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help=f"Correction attempts after call 0 (default {DEFAULT_MAX_RETRIES}).",
    )
    codiesp_llm.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent extraction threads (default 1).",
    )
    codiesp_llm.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max cases for a smoke test.",
    )
    codiesp_llm.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Replay cache directory (default $CDI_CACHE_DIR or data/cache/llm).",
    )
    codiesp_llm.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass the replay cache (always call the live provider).",
    )
    codiesp_llm.add_argument(
        "--replay-only",
        action="store_true",
        help="Refuse live provider calls; fail loudly on any replay cache miss.",
    )
    codiesp_llm.add_argument(
        "--from-run",
        type=Path,
        default=None,
        help="Score an already-written CodiEsp diagnosis run directory offline.",
    )
    codiesp_llm.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Output directory for extraction artifacts (default data/runs/<run-id>).",
    )
    codiesp_llm.add_argument(
        "--run-id",
        default=None,
        help="Run id written to manifest and report.",
    )
    codiesp_llm.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting an existing --run-dir.",
    )
    codiesp_llm.add_argument(
        "--calibration-split-dir",
        type=Path,
        default=Path("data/splits/calibration"),
        help="Frozen synthetic calibration split (default data/splits/calibration).",
    )
    codiesp_llm.add_argument(
        "--calibration-predictions",
        type=Path,
        default=Path("data/runs/llm-calibration-deepseek-flash-v1"),
        help=(
            "Frozen synthetic calibration predictions "
            "(default data/runs/llm-calibration-deepseek-flash-v1)."
        ),
    )
    codiesp_llm.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help=f"Mondrian CRC / ACI target error budget (default {DEFAULT_ALPHA}).",
    )
    codiesp_llm.add_argument(
        "--decoupled-alpha",
        type=float,
        default=DEFAULT_DECOUPLED_ALPHA,
        help=f"Decoupled critical alpha from F3-14 (default {DEFAULT_DECOUPLED_ALPHA}).",
    )
    codiesp_llm.add_argument(
        "--gamma",
        type=float,
        default=DEFAULT_GAMMA,
        help=f"ACI step size (default {DEFAULT_GAMMA}).",
    )
    codiesp_llm.add_argument(
        "--audit-rate",
        type=float,
        default=DEFAULT_AUDIT_RATE,
        help=f"ACI audit rate on auto-accepted claims (default {DEFAULT_AUDIT_RATE}).",
    )
    codiesp_llm.add_argument(
        "--window",
        type=int,
        default=DEFAULT_WINDOW_DOCUMENTS,
        help=f"ACI documents per update (default {DEFAULT_WINDOW_DOCUMENTS}).",
    )
    codiesp_llm.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"ACI audit RNG seed (default {DEFAULT_SEED}).",
    )
    codiesp_llm.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Report output directory (default data/reports/codiesp-llm-<split>).",
    )
    codiesp_llm.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    codiesp_hybrid = subparsers.add_parser(
        "codiesp-hybrid",
        help="Measure hybrid dense+BM25 + contextual + crosswalk coding on CodiEsp.",
        description=(
            "Offline ablation of CIE-10-ES coding on an existing CodiEsp "
            "diagnosis run: FR-14 BM25+lexical baseline, hybrid dense+BM25 "
            "RRF retrieval, 2020<->2026 retired-code crosswalk, and the "
            "contextual top-20 cross-encoder reranker, with paired document "
            "bootstrap CIs over the FR-14 baseline."
        ),
    )
    codiesp_hybrid.add_argument(
        "--split",
        default=CodiEspSplit.DEV.value,
        choices=[split.value for split in CODIESP_SPLIT_ORDER],
        help="CodiEsp split to evaluate (default dev).",
    )
    codiesp_hybrid.add_argument(
        "--archive",
        type=Path,
        default=CODIESP_ARCHIVE,
        help=f"Downloaded codiesp.zip (default {CODIESP_ARCHIVE}).",
    )
    codiesp_hybrid.add_argument(
        "--checksum-file",
        type=Path,
        default=CODIESP_CHECKSUM_FILE,
        help=f"Committed provenance record (default {CODIESP_CHECKSUM_FILE}).",
    )
    codiesp_hybrid.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_INDEX_PATH,
        help=f"Coding index artifact (default {DEFAULT_INDEX_PATH}).",
    )
    codiesp_hybrid.add_argument(
        "--from-run",
        type=Path,
        default=Path("data/runs/codiesp-dev-deepseek-flash-v1-replay"),
        help=(
            "Existing CodiEsp diagnosis run directory to score offline "
            "(default data/runs/codiesp-dev-deepseek-flash-v1-replay)."
        ),
    )
    codiesp_hybrid.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of cases for a smoke test.",
    )
    codiesp_hybrid.add_argument(
        "--pool",
        type=int,
        default=RERANK_POOL,
        help=f"Candidate pool depth (default {RERANK_POOL}).",
    )
    codiesp_hybrid.add_argument(
        "--dense-model",
        default=DEFAULT_DENSE_MODEL,
        help=f"Embedding model for dense retrieval (default {DEFAULT_DENSE_MODEL}).",
    )
    codiesp_hybrid.add_argument(
        "--embedding-cache",
        type=Path,
        default=Path("data/cache/coding-dense"),
        help="Directory for cached dense matrices (default data/cache/coding-dense).",
    )
    codiesp_hybrid.add_argument(
        "--model-cache",
        type=Path,
        default=Path("data/cache/coding-models"),
        help="Directory for downloaded model files (default data/cache/coding-models).",
    )
    codiesp_hybrid.add_argument(
        "--lexical-weight",
        type=float,
        default=DEFAULT_LEXICAL_WEIGHT,
        help=f"RRF weight on BM25 vs dense (default {DEFAULT_LEXICAL_WEIGHT}).",
    )
    codiesp_hybrid.add_argument(
        "--cross-encoder-model",
        default=DEFAULT_CROSS_ENCODER_MODEL,
        help=(
            "Cross-encoder model for contextual reranking "
            f"(default {DEFAULT_CROSS_ENCODER_MODEL})."
        ),
    )
    codiesp_hybrid.add_argument(
        "--cross-encoder-backend",
        choices=("auto", "onnx", "fastembed"),
        default="auto",
        help=(
            "ONNX Hugging Face backend or fastembed backend for the "
            "cross-encoder (default auto)."
        ),
    )
    codiesp_hybrid.add_argument(
        "--rerank-cache",
        type=Path,
        default=Path("data/cache/coding-rerank.sqlite"),
        help="SQLite score cache for the cross-encoder.",
    )
    codiesp_hybrid.add_argument(
        "--cross-encoder-base-weight",
        type=float,
        default=0.0,
        help="RRF weight blending lexical rerank order with the cross-encoder.",
    )
    codiesp_hybrid.add_argument(
        "--cross-encoder-additive-weight",
        type=float,
        default=0.01,
        help=(
            "Z-scored cross-encoder weight added to the lexical rerank score "
            "(default 0.01; set 0 with base weight for RRF mode)."
        ),
    )
    codiesp_hybrid.add_argument(
        "--context-bonus-weight",
        type=float,
        default=0.1,
        help=("IDF-weighted surrounding-sentence overlap bonus (default 0.1)."),
    )
    codiesp_hybrid.add_argument(
        "--no-contextual",
        action="store_true",
        help="Skip the cross-encoder and report hybrid+lexical+crosswalk only.",
    )
    codiesp_hybrid.add_argument(
        "--crosswalk",
        type=Path,
        default=DEFAULT_CROSSWALK_PATH,
        help=f"Crosswalk artifact (default {DEFAULT_CROSSWALK_PATH}).",
    )
    codiesp_hybrid.add_argument(
        "--resamples",
        type=int,
        default=DEFAULT_BOOTSTRAP_RESAMPLES,
        help=f"Paired bootstrap resamples (default {DEFAULT_BOOTSTRAP_RESAMPLES}).",
    )
    codiesp_hybrid.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help=f"Bootstrap RNG seed (default {DEFAULT_BOOTSTRAP_SEED}).",
    )
    codiesp_hybrid.add_argument(
        "--confidence",
        type=float,
        default=DEFAULT_BOOTSTRAP_CONFIDENCE,
        help="Bootstrap interval confidence (default 0.95).",
    )
    codiesp_hybrid.add_argument(
        "--threads",
        type=int,
        default=8,
        help="CPU threads for ONNX models (default 8).",
    )
    codiesp_hybrid.add_argument(
        "--llm-rerank",
        action="store_true",
        help=(
            "Run/replay the batched contextual LLM candidate reranker "
            "(one JSON-schema call per document)."
        ),
    )
    codiesp_hybrid.add_argument(
        "--replay-only",
        action="store_true",
        help=(
            "Use the LLM rerank replay cache only; fail on a miss with zero "
            "live provider calls (implies --llm-rerank)."
        ),
    )
    codiesp_hybrid.add_argument(
        "--llm-model",
        default=DEFAULT_LLM_RERANK_MODEL,
        help=f"LiteLLM model for batched reranking (default {DEFAULT_LLM_RERANK_MODEL}).",
    )
    codiesp_hybrid.add_argument(
        "--llm-reasoning",
        choices=("off", "low", "high", "max"),
        default="off",
        help="Reasoning effort for the LLM reranker (default off).",
    )
    codiesp_hybrid.add_argument(
        "--llm-max-tokens",
        type=int,
        default=DEFAULT_LLM_RERANK_MAX_TOKENS,
        help=(
            "Max output tokens per batched rerank call "
            f"(default {DEFAULT_LLM_RERANK_MAX_TOKENS})."
        ),
    )
    codiesp_hybrid.add_argument(
        "--llm-workers",
        type=int,
        default=DEFAULT_LLM_RERANK_WORKERS,
        help=f"Concurrent LLM rerank calls (default {DEFAULT_LLM_RERANK_WORKERS}).",
    )
    codiesp_hybrid.add_argument(
        "--llm-cache-dir",
        type=Path,
        default=None,
        help="Replay cache directory for LLM rerank calls (default $CDI_CACHE_DIR).",
    )
    codiesp_hybrid.add_argument(
        "--llm-run-dir",
        type=Path,
        default=None,
        help="Directory for rerank.json/manifest.json/costs.json (default data/runs/<llm-run-id>).",
    )
    codiesp_hybrid.add_argument(
        "--llm-run-id",
        default=None,
        help="Run id for the LLM rerank artifact (default derived from split/model).",
    )
    codiesp_hybrid.add_argument(
        "--llm-pool-per-query",
        type=int,
        default=DEFAULT_POOL_PER_QUERY,
        help=f"Candidates from each mention/context ranking (default {DEFAULT_POOL_PER_QUERY}).",
    )
    codiesp_hybrid.add_argument(
        "--llm-max-candidates",
        type=int,
        default=DEFAULT_MAX_CANDIDATES,
        help=f"Max deduplicated candidates sent per mention (default {DEFAULT_MAX_CANDIDATES}).",
    )
    codiesp_hybrid.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting an existing --llm-run-dir.",
    )
    codiesp_hybrid.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Report output directory (default data/reports/codiesp-hybrid-<split>).",
    )
    codiesp_hybrid.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    codiesp_scorer = subparsers.add_parser(
        "codiesp-scorer",
        help="Fit the domain-agnostic coder scorer OOF and measure CodiEsp OOD.",
        description=(
            "Replace formatting-only uncertainty cues with retrieval/reranker "
            "margins, top-k entropy and mention-to-description embedding "
            "cosine similarity; fit out-of-fold with patient-grouped CV on "
            "synthetic calibration and report both synthetic and zero-shot "
            "CodiEsp OOD AUC/Brier."
        ),
    )
    codiesp_scorer.add_argument(
        "--split",
        default=CodiEspSplit.DEV.value,
        choices=[split.value for split in CODIESP_SPLIT_ORDER],
        help="CodiEsp split to evaluate (default dev).",
    )
    codiesp_scorer.add_argument(
        "--archive",
        type=Path,
        default=CODIESP_ARCHIVE,
        help=f"Downloaded codiesp.zip (default {CODIESP_ARCHIVE}).",
    )
    codiesp_scorer.add_argument(
        "--checksum-file",
        type=Path,
        default=CODIESP_CHECKSUM_FILE,
        help=f"Committed provenance record (default {CODIESP_CHECKSUM_FILE}).",
    )
    codiesp_scorer.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_INDEX_PATH,
        help=f"Coding index artifact (default {DEFAULT_INDEX_PATH}).",
    )
    codiesp_scorer.add_argument(
        "--calibration-split-dir",
        type=Path,
        default=Path("data/splits/calibration"),
        help="Frozen synthetic calibration split (default data/splits/calibration).",
    )
    codiesp_scorer.add_argument(
        "--calibration-predictions",
        type=Path,
        default=Path("data/runs/llm-calibration-deepseek-flash-v1"),
        help=(
            "Frozen synthetic calibration prediction run "
            "(default data/runs/llm-calibration-deepseek-flash-v1)."
        ),
    )
    codiesp_scorer.add_argument(
        "--from-run",
        type=Path,
        default=Path("data/runs/codiesp-dev-deepseek-flash-v1-replay"),
        help=(
            "CodiEsp diagnosis run to score zero-shot "
            "(default data/runs/codiesp-dev-deepseek-flash-v1-replay)."
        ),
    )
    codiesp_scorer.add_argument(
        "--rerank-run-dir",
        type=Path,
        default=None,
        help="Optional batched LLM rerank run directory for LLM-stage OOD metrics.",
    )
    codiesp_scorer.add_argument(
        "--consistency-run-dir",
        action="append",
        type=Path,
        default=None,
        help=(
            "Repeatable LLM rerank run directory; two or three runs enable "
            "the N-sample self-consistency feature on critical mentions."
        ),
    )
    codiesp_scorer.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of CodiEsp cases for a smoke test.",
    )
    codiesp_scorer.add_argument(
        "--pool",
        type=int,
        default=20,
        help="Candidate pool depth for retrieval/reranker features (default 20).",
    )
    codiesp_scorer.add_argument(
        "--dense-model",
        default=DEFAULT_DENSE_MODEL,
        help=f"Embedding model for semantic alignment (default {DEFAULT_DENSE_MODEL}).",
    )
    codiesp_scorer.add_argument(
        "--embedding-cache",
        type=Path,
        default=Path("data/cache/coding-dense"),
        help="Directory for cached dense matrices (default data/cache/coding-dense).",
    )
    codiesp_scorer.add_argument(
        "--model-cache",
        type=Path,
        default=Path("data/cache/coding-models"),
        help="Directory for downloaded model files (default data/cache/coding-models).",
    )
    codiesp_scorer.add_argument(
        "--lexical-weight",
        type=float,
        default=DEFAULT_LEXICAL_WEIGHT,
        help=f"RRF weight on BM25 vs dense (default {DEFAULT_LEXICAL_WEIGHT}).",
    )
    codiesp_scorer.add_argument(
        "--no-dense",
        action="store_true",
        help="Use BM25-only retrieval and leave embedding similarity as na.",
    )
    codiesp_scorer.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Patient-grouped CV folds (default 5).",
    )
    codiesp_scorer.add_argument(
        "--fold-seed",
        type=int,
        default=20260101,
        help="Patient fold-assignment seed (default 20260101).",
    )
    codiesp_scorer.add_argument(
        "--threads",
        type=int,
        default=8,
        help="CPU threads for ONNX embedding inference (default 8).",
    )
    codiesp_scorer.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Report output directory (default data/reports/codiesp-scorer-<split>).",
    )
    codiesp_scorer.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    codiesp_recalibrate = subparsers.add_parser(
        "codiesp-recalibrate",
        help="Trigger-driven CodiEsp-train refit of the coder scorer and CRC.",
        description=(
            "Close the OOD recovery loop: when the trigger fires, sample "
            f"{CODER_MIN_TRAIN_NOTES}-{CODER_MAX_TRAIN_NOTES} labelled CodiEsp "
            "train notes (disjoint from dev/test), refit the coder scorer and "
            "Mondrian CRC thresholds with an optional reviewer-error bound, "
            "register/promote the package in the MLflow Registry, and report "
            "the CodiEsp dev Pareto curve and per-stratum coverage offline."
        ),
    )
    codiesp_recalibrate.add_argument(
        "--split",
        default=CodiEspSplit.DEV.value,
        choices=(CodiEspSplit.DEV.value, CodiEspSplit.TEST.value),
        help="Held-out CodiEsp split to evaluate (default dev).",
    )
    codiesp_recalibrate.add_argument(
        "--archive",
        type=Path,
        default=CODIESP_ARCHIVE,
        help=f"Downloaded codiesp.zip (default {CODIESP_ARCHIVE}).",
    )
    codiesp_recalibrate.add_argument(
        "--checksum-file",
        type=Path,
        default=CODIESP_CHECKSUM_FILE,
        help=f"Committed provenance record (default {CODIESP_CHECKSUM_FILE}).",
    )
    codiesp_recalibrate.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_INDEX_PATH,
        help=f"Coding index artifact (default {DEFAULT_INDEX_PATH}).",
    )
    codiesp_recalibrate.add_argument(
        "--calibration-split-dir",
        type=Path,
        default=Path("data/splits/calibration"),
        help="Frozen synthetic calibration split (default data/splits/calibration).",
    )
    codiesp_recalibrate.add_argument(
        "--calibration-predictions",
        type=Path,
        default=Path("data/runs/llm-calibration-deepseek-flash-v1"),
        help=(
            "Frozen synthetic calibration run whose quality cutoff is reused "
            "(default data/runs/llm-calibration-deepseek-flash-v1)."
        ),
    )
    codiesp_recalibrate.add_argument(
        "--train-notes",
        type=int,
        default=DEFAULT_TRAIN_NOTES,
        help=(
            f"CodiEsp train notes to sample, {CODER_MIN_TRAIN_NOTES}-"
            f"{CODER_MAX_TRAIN_NOTES} (default {DEFAULT_TRAIN_NOTES})."
        ),
    )
    codiesp_recalibrate.add_argument(
        "--train-seed",
        type=int,
        default=DEFAULT_TRAIN_SEED,
        help=f"Train sampling seed (default {DEFAULT_TRAIN_SEED}).",
    )
    codiesp_recalibrate.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help=f"Operating accepted-error budget (default {DEFAULT_ALPHA}).",
    )
    codiesp_recalibrate.add_argument(
        "--reviewer-error-rate",
        type=float,
        default=0.0,
        help="Empirical reviewer error rate e_r in [0, 1) (default 0.0).",
    )
    codiesp_recalibrate.add_argument(
        "--target-miss",
        type=float,
        default=DEFAULT_TARGET_CRITICAL_MISS,
        help=(
            "Critical-miss target for the Pareto at-target row "
            f"(default {DEFAULT_TARGET_CRITICAL_MISS})."
        ),
    )
    codiesp_recalibrate.add_argument(
        "--trigger-ood-auc",
        type=float,
        default=None,
        help="Optional observed OOD AUC for the refit trigger.",
    )
    codiesp_recalibrate.add_argument(
        "--trigger-review-volume",
        type=float,
        default=1.0,
        help=(
            "Observed review volume for the refit trigger; default 1.0 is the "
            "fail-safe baseline when no CodiEsp-calibrated threshold exists."
        ),
    )
    codiesp_recalibrate.add_argument(
        "--trigger-drift-alerts",
        type=int,
        default=0,
        help="Observed drift alerts for the refit trigger (default 0).",
    )
    codiesp_recalibrate.add_argument(
        "--trigger-min-auc",
        type=float,
        default=DEFAULT_TRIGGER_MIN_AUC,
        help=f"Trigger floor on OOD AUC (default {DEFAULT_TRIGGER_MIN_AUC}).",
    )
    codiesp_recalibrate.add_argument(
        "--trigger-max-review-volume",
        type=float,
        default=DEFAULT_TRIGGER_MAX_REVIEW_VOLUME,
        help=(
            "Trigger ceiling on review volume "
            f"(default {DEFAULT_TRIGGER_MAX_REVIEW_VOLUME})."
        ),
    )
    codiesp_recalibrate.add_argument(
        "--trigger-max-drift-alerts",
        type=int,
        default=0,
        help="Trigger ceiling on drift alerts (default 0).",
    )
    codiesp_recalibrate.add_argument(
        "--pool",
        type=int,
        default=20,
        help="Candidate pool depth for retrieval/reranker features (default 20).",
    )
    codiesp_recalibrate.add_argument(
        "--dense-model",
        default=DEFAULT_DENSE_MODEL,
        help=f"Embedding model for semantic alignment (default {DEFAULT_DENSE_MODEL}).",
    )
    codiesp_recalibrate.add_argument(
        "--embedding-cache",
        type=Path,
        default=Path("data/cache/coding-dense"),
        help="Directory for cached dense matrices (default data/cache/coding-dense).",
    )
    codiesp_recalibrate.add_argument(
        "--model-cache",
        type=Path,
        default=Path("data/cache/coding-models"),
        help="Directory for downloaded model files (default data/cache/coding-models).",
    )
    codiesp_recalibrate.add_argument(
        "--no-dense",
        action="store_true",
        help="Use BM25-only retrieval and leave embedding similarity as na.",
    )
    codiesp_recalibrate.add_argument(
        "--lexical-weight",
        type=float,
        default=DEFAULT_LEXICAL_WEIGHT,
        help=f"Hybrid RRF lexical weight (default {DEFAULT_LEXICAL_WEIGHT}).",
    )
    codiesp_recalibrate.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Patient-grouped CV folds (default 5).",
    )
    codiesp_recalibrate.add_argument(
        "--fold-seed",
        type=int,
        default=20260101,
        help="Patient fold-assignment seed (default 20260101).",
    )
    codiesp_recalibrate.add_argument(
        "--threads",
        type=int,
        default=8,
        help="CPU threads for ONNX embedding inference (default 8).",
    )
    codiesp_recalibrate.add_argument(
        "--tracking-uri",
        default=None,
        help="MLflow tracking/registry URI (default local data/mlflow store).",
    )
    codiesp_recalibrate.add_argument(
        "--experiment",
        default=CODER_EXPERIMENT_NAME,
        help=f"MLflow experiment (default {CODER_EXPERIMENT_NAME}).",
    )
    codiesp_recalibrate.add_argument(
        "--model-name",
        default=CODER_MODEL_NAME,
        help=f"MLflow registered model name (default {CODER_MODEL_NAME}).",
    )
    codiesp_recalibrate.add_argument(
        "--no-register",
        action="store_true",
        help="Skip MLflow registration/promotion (report only).",
    )
    codiesp_recalibrate.add_argument(
        "--no-promote",
        action="store_true",
        help="Register @candidate but do not move @production.",
    )
    codiesp_recalibrate.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Report output directory (default data/reports/codiesp-recalibrate-<split>).",
    )
    codiesp_recalibrate.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    head_to_head = subparsers.add_parser(
        "head-to-head",
        aliases=["v2-benchmark"],
        help="Run the reproducible V2 vs V1 benchmark on CodiEsp and synthetic dev.",
        description=(
            "Assemble a paired-document-bootstrap V2 vs V1 comparison from "
            "cached artifacts: FR-14 BM25/calibrated-lr-v1 V1 baseline vs the "
            "V2-02 partial grounding + V2-01 hybrid/crosswalk/LLM reranker + "
            "V2-03/V2-04 coder scorer and per-stratum ACI, plus the synthetic "
            "dev template/prose rows. No provider call is made."
        ),
    )
    head_to_head.add_argument(
        "--split",
        default=CodiEspSplit.DEV.value,
        choices=(CodiEspSplit.DEV.value, CodiEspSplit.TEST.value),
        help="CodiEsp held-out split to evaluate (default dev).",
    )
    head_to_head.add_argument(
        "--archive",
        type=Path,
        default=CODIESP_ARCHIVE,
        help=f"Downloaded codiesp.zip (default {CODIESP_ARCHIVE}).",
    )
    head_to_head.add_argument(
        "--checksum-file",
        type=Path,
        default=CODIESP_CHECKSUM_FILE,
        help=f"Committed provenance record (default {CODIESP_CHECKSUM_FILE}).",
    )
    head_to_head.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_INDEX_PATH,
        help=f"Coding index artifact (default {DEFAULT_INDEX_PATH}).",
    )
    head_to_head.add_argument(
        "--v1-run",
        type=Path,
        default=DEFAULT_V1_RUN,
        help=f"Frozen FR-14 V1 extraction run (default {DEFAULT_V1_RUN}).",
    )
    head_to_head.add_argument(
        "--v1-cost-run",
        type=Path,
        default=DEFAULT_V1_COST_RUN,
        help=(
            "Original live V1 extraction run whose costs.json is reported "
            f"(default {DEFAULT_V1_COST_RUN})."
        ),
    )
    head_to_head.add_argument(
        "--v2-run",
        type=Path,
        default=DEFAULT_V2_RUN,
        help=f"V2-02 partial-grounding extraction run (default {DEFAULT_V2_RUN}).",
    )
    head_to_head.add_argument(
        "--v2-rerank-run",
        type=Path,
        default=DEFAULT_V2_RERANK_RUN,
        help=(
            "V2-01 batched LLM rerank artifact for the V2 extraction "
            f"(default {DEFAULT_V2_RERANK_RUN})."
        ),
    )
    head_to_head.add_argument(
        "--train-run",
        type=Path,
        default=DEFAULT_TRAIN_RUN,
        help=(
            "Cached CodiEsp-train extraction run used only for the V2-04 refit "
            f"(default {DEFAULT_TRAIN_RUN})."
        ),
    )
    head_to_head.add_argument(
        "--train-rerank-run",
        type=Path,
        default=DEFAULT_TRAIN_RERANK_RUN,
        help=(
            "Cached CodiEsp-train LLM rerank run used only for the V2-04 refit "
            f"(default {DEFAULT_TRAIN_RERANK_RUN})."
        ),
    )
    head_to_head.add_argument(
        "--calibration-split-dir",
        type=Path,
        default=Path("data/splits/calibration"),
        help="Frozen synthetic calibration split (default data/splits/calibration).",
    )
    head_to_head.add_argument(
        "--calibration-predictions",
        type=Path,
        default=Path("data/runs/llm-calibration-deepseek-flash-v1"),
        help=(
            "Frozen synthetic calibration run "
            "(default data/runs/llm-calibration-deepseek-flash-v1)."
        ),
    )
    head_to_head.add_argument(
        "--train-notes",
        type=int,
        default=DEFAULT_TRAIN_NOTES,
        help=f"CodiEsp train notes in the refit (default {DEFAULT_TRAIN_NOTES}).",
    )
    head_to_head.add_argument(
        "--train-seed",
        type=int,
        default=DEFAULT_TRAIN_SEED,
        help=f"CodiEsp train sampling seed (default {DEFAULT_TRAIN_SEED}).",
    )
    head_to_head.add_argument(
        "--dense-model",
        default=DEFAULT_DENSE_MODEL,
        help=f"Embedding model for semantic alignment (default {DEFAULT_DENSE_MODEL}).",
    )
    head_to_head.add_argument(
        "--embedding-cache",
        type=Path,
        default=Path("data/cache/coding-dense"),
        help="Directory for cached dense matrices (default data/cache/coding-dense).",
    )
    head_to_head.add_argument(
        "--model-cache",
        type=Path,
        default=Path("data/cache/coding-models"),
        help="Directory for downloaded model files (default data/cache/coding-models).",
    )
    head_to_head.add_argument(
        "--no-dense",
        action="store_true",
        help="Use BM25-only retrieval/features (semantic similarity becomes na).",
    )
    head_to_head.add_argument(
        "--lexical-weight",
        type=float,
        default=DEFAULT_LEXICAL_WEIGHT,
        help=f"Hybrid RRF lexical weight (default {DEFAULT_LEXICAL_WEIGHT}).",
    )
    head_to_head.add_argument(
        "--threads",
        type=int,
        default=8,
        help="CPU threads for ONNX embedding inference (default 8).",
    )
    head_to_head.add_argument(
        "--resamples",
        type=int,
        default=DEFAULT_BOOTSTRAP_RESAMPLES,
        help=f"Paired document bootstrap resamples (default {DEFAULT_BOOTSTRAP_RESAMPLES}).",
    )
    head_to_head.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help=f"Bootstrap/ACI seed (default {DEFAULT_BOOTSTRAP_SEED}).",
    )
    head_to_head.add_argument(
        "--confidence",
        type=float,
        default=DEFAULT_BOOTSTRAP_CONFIDENCE,
        help=f"Bootstrap confidence (default {DEFAULT_BOOTSTRAP_CONFIDENCE}).",
    )
    head_to_head.add_argument(
        "--target-miss",
        type=float,
        default=DEFAULT_TARGET_CRITICAL_MISS,
        help=f"Critical-miss target (default {DEFAULT_TARGET_CRITICAL_MISS}).",
    )
    head_to_head.add_argument(
        "--synthetic-split-dir",
        type=Path,
        default=DEFAULT_SYNTHETIC_SPLIT,
        help=f"Synthetic template dev split (default {DEFAULT_SYNTHETIC_SPLIT}).",
    )
    head_to_head.add_argument(
        "--synthetic-prose-split-dir",
        type=Path,
        default=DEFAULT_SYNTHETIC_PROSE_SPLIT,
        help=(
            "V2-08 prose mirror of synthetic dev "
            f"(default {DEFAULT_SYNTHETIC_PROSE_SPLIT})."
        ),
    )
    head_to_head.add_argument(
        "--synthetic-v1-run",
        type=Path,
        default=DEFAULT_SYNTHETIC_V1_RUN,
        help=f"Frozen synthetic V1 run (default {DEFAULT_SYNTHETIC_V1_RUN}).",
    )
    head_to_head.add_argument(
        "--synthetic-v1-cost-run",
        type=Path,
        default=DEFAULT_SYNTHETIC_V1_COST_RUN,
        help=(
            "Original live synthetic V1 run for cost/latency "
            f"(default {DEFAULT_SYNTHETIC_V1_COST_RUN})."
        ),
    )
    head_to_head.add_argument(
        "--synthetic-prose-run",
        type=Path,
        default=Path("data/runs/llm-dev-prose-deepseek-flash-v2"),
        help=(
            "Cached synthetic prose extraction run "
            "(default data/runs/llm-dev-prose-deepseek-flash-v2)."
        ),
    )
    head_to_head.add_argument(
        "--build-prose-split",
        action="store_true",
        help="Build the prose mirror split from --synthetic-split-dir when missing.",
    )
    head_to_head.add_argument(
        "--replay-only",
        action="store_true",
        help="Refuse to run unless every required artifact already exists.",
    )
    head_to_head.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Report output directory (default data/reports/head-to-head-<split>).",
    )
    head_to_head.add_argument(
        "--markdown",
        type=Path,
        default=None,
        help="Also write the rendered report to this committed docs path.",
    )
    head_to_head.add_argument(
        "--figure",
        type=Path,
        default=None,
        help="Also write the CodiEsp Pareto SVG to this path.",
    )
    head_to_head.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    conformal = subparsers.add_parser(
        "conformal",
        help="Fit Mondrian thresholds and measure per-stratum coverage.",
        description=(
            "Fit the four observable-strata risk-controlled thresholds on the "
            "calibration split, then measure coverage, review volume and "
            "accepted risk per stratum on a held-out split. Reads local "
            "predictions only; never calls a model."
        ),
    )
    conformal.add_argument(
        "--split-dir",
        type=Path,
        default=Path("data/splits/dev"),
        help="Split to evaluate coverage on (default data/splits/dev).",
    )
    conformal.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Evaluation prediction run directory.",
    )
    conformal.add_argument(
        "--calibration-split-dir",
        type=Path,
        default=Path("data/splits/calibration"),
        help="Calibration split (default data/splits/calibration).",
    )
    conformal.add_argument(
        "--calibration-predictions",
        type=Path,
        required=True,
        help="Calibration prediction run directory.",
    )
    conformal.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help=(
            "Accepted-error budget in (0, 1); the target coverage is "
            f"1 - alpha (default {DEFAULT_ALPHA})."
        ),
    )
    conformal.add_argument(
        "--non-critical-alpha",
        type=float,
        default=None,
        help=(
            "Optional accepted-error budget for the non-critical strata in "
            "(0, 1). Omit to keep every stratum on --alpha (uniform), which "
            "is the deployed default."
        ),
    )
    conformal.add_argument(
        "--resamples",
        type=int,
        default=DEFAULT_RESAMPLES,
        help=f"Bootstrap resamples per stratum (default {DEFAULT_RESAMPLES}).",
    )
    conformal.add_argument(
        "--confidence",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help=f"Bootstrap interval confidence (default {DEFAULT_CONFIDENCE}).",
    )
    conformal.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Bootstrap seed (default {DEFAULT_SEED}).",
    )
    conformal.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Report directory (default data/reports/conformal-<run-id>).",
    )
    conformal.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    pareto = subparsers.add_parser(
        "pareto",
        help="Sweep review volume against critical-field miss on one split.",
        description=(
            "Measure the review-cost / critical-miss curve for the "
            "heuristic-v1 score threshold, the Mondrian risk-controlled "
            "policy, the out-of-fold calibrated score and the same calibrated "
            "score with a fixed non-critical budget. Writes pareto.json, "
            "pareto.md and, with --figure, the committed SVG. Reads local "
            "predictions only; never calls a model."
        ),
    )
    pareto.add_argument(
        "--split-dir",
        type=Path,
        default=Path("data/splits/dev"),
        help="Split to measure the curve on (default data/splits/dev).",
    )
    pareto.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Evaluation prediction run directory.",
    )
    pareto.add_argument(
        "--calibration-split-dir",
        type=Path,
        default=Path("data/splits/calibration"),
        help="Calibration split (default data/splits/calibration).",
    )
    pareto.add_argument(
        "--calibration-predictions",
        type=Path,
        required=True,
        help="Calibration prediction run directory.",
    )
    pareto.add_argument(
        "--variant",
        choices=tuple(variant.value for variant in Variant),
        default=DEFAULT_VARIANT.value,
        help=(
            "Variant to measure (default degraded: the clean curve sits near "
            "the origin and flattens the axes)."
        ),
    )
    pareto.add_argument(
        "--target-critical-miss",
        type=float,
        default=DEFAULT_TARGET,
        help=(
            f"Critical-miss target the workload is read at (default {DEFAULT_TARGET})."
        ),
    )
    pareto.add_argument(
        "--threshold-step",
        type=float,
        default=DEFAULT_THRESHOLD_STEP,
        help=(
            "Spacing of the heuristic threshold sweep "
            f"(default {DEFAULT_THRESHOLD_STEP})."
        ),
    )
    pareto.add_argument(
        "--alphas",
        type=_parse_alphas,
        default=DEFAULT_ALPHAS,
        help="Comma-separated Mondrian alpha grid (default: documented grid).",
    )
    pareto.add_argument(
        "--non-critical-alpha",
        type=float,
        default=DEFAULT_NON_CRITICAL_ALPHA,
        help=(
            "Fixed non-critical error budget of the decoupled calibrated "
            f"curve (default {DEFAULT_NON_CRITICAL_ALPHA})."
        ),
    )
    pareto.add_argument(
        "--figure",
        type=Path,
        default=None,
        help=("Optional SVG path for the README figure, e.g. docs/figures/pareto.svg."),
    )
    pareto.add_argument(
        "--out",
        type=Path,
        default=None,
        help=("Report directory (default data/reports/pareto-<run-id>-<variant>)."),
    )
    pareto.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    ablation = subparsers.add_parser(
        "ablation",
        help="Compare heuristic, calibrated-global and calibrated-Mondrian scores.",
        description=(
            "Measure the three score policies at one error budget on the same "
            "fields: the deployed heuristic-v1 Mondrian policy, the "
            "out-of-fold calibrated score with one global threshold, and the "
            "calibrated score with Mondrian thresholds. Writes "
            "ablation.json + ablation.md. Reads local predictions only; never "
            "calls a model."
        ),
    )
    ablation.add_argument(
        "--split-dir",
        type=Path,
        default=Path("data/splits/dev"),
        help="Split the ablation is measured on (default data/splits/dev).",
    )
    ablation.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Evaluation prediction run directory.",
    )
    ablation.add_argument(
        "--calibration-split-dir",
        type=Path,
        default=Path("data/splits/calibration"),
        help="Calibration split (default data/splits/calibration).",
    )
    ablation.add_argument(
        "--calibration-predictions",
        type=Path,
        required=True,
        help="Calibration prediction run directory.",
    )
    ablation.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help=f"Accepted-error budget (default {DEFAULT_ALPHA}).",
    )
    ablation.add_argument(
        "--target-critical-miss",
        type=float,
        default=DEFAULT_TARGET,
        help=(
            f"Critical-miss target of the degraded Pareto reading "
            f"(default {DEFAULT_TARGET})."
        ),
    )
    ablation.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Patient-grouped folds of the calibrated score (default 5).",
    )
    ablation.add_argument(
        "--fold-seed",
        type=int,
        default=20260101,
        help="Fold-assignment seed (default 20260101).",
    )
    ablation.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Report directory (default data/reports/ablation-<run-id>).",
    )
    ablation.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    aci = subparsers.add_parser(
        "aci",
        help="Replay a labelled stream through the ACI loop from review labels.",
        description=(
            "Simulate the online loop on a labelled split: the calibrated "
            "policy decides, escalated fields are reviewed, a sampled audit "
            "labels accepted fields, and alpha is updated per window. Reports "
            "the long-run coverage and the per-stratum readout. Reads local "
            "predictions only; never calls a model."
        ),
    )
    aci.add_argument(
        "--split-dir",
        type=Path,
        default=Path("data/splits/dev"),
        help="Split the stream is scored from (default data/splits/dev).",
    )
    aci.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Evaluation prediction run directory.",
    )
    aci.add_argument(
        "--calibration-split-dir",
        type=Path,
        default=Path("data/splits/calibration"),
        help="Calibration split (default data/splits/calibration).",
    )
    aci.add_argument(
        "--calibration-predictions",
        type=Path,
        required=True,
        help="Calibration prediction run directory.",
    )
    aci.add_argument(
        "--variant",
        choices=("clean", "degraded", "both"),
        default="degraded",
        help=(
            "Stream to replay. `both` plays every clean note before the "
            "degraded ones, a labelled proxy for a shift; degraded-only is "
            "the stress stream (default degraded)."
        ),
    )
    aci.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help=(
            "Initial and target accepted-error budget in (0, 1); target "
            f"coverage is 1 - alpha (default {DEFAULT_ALPHA})."
        ),
    )
    aci.add_argument(
        "--gamma",
        type=float,
        default=DEFAULT_GAMMA,
        help=f"ACI step size (default {DEFAULT_GAMMA}).",
    )
    aci.add_argument(
        "--audit-rate",
        type=float,
        default=DEFAULT_AUDIT_RATE,
        help=(
            "Share of auto-accepted fields whose label the audit observes "
            f"(default {DEFAULT_AUDIT_RATE})."
        ),
    )
    aci.add_argument(
        "--window",
        type=int,
        default=DEFAULT_WINDOW_DOCUMENTS,
        help=f"Documents per alpha update (default {DEFAULT_WINDOW_DOCUMENTS}).",
    )
    aci.add_argument(
        "--epochs",
        type=int,
        default=1,
        help=(
            "Passes over the stream; more than one turns a finite split into "
            "a long-run trace (default 1)."
        ),
    )
    aci.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Audit seed (default {DEFAULT_SEED}).",
    )
    aci.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Report directory (default data/reports/aci-<run-id>-<variant>).",
    )
    aci.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    review = subparsers.add_parser(
        "review",
        help="Review an extraction's escalated fields (accept, edit or reject).",
        description=(
            "Build the review queue for one document and one extraction under "
            "a fitted calibration, collect one verdict per escalated field, "
            "and write review.json + review.md. Works on a document that never "
            "belonged to a split; reads local files only."
        ),
    )
    review.add_argument(
        "--document",
        type=Path,
        required=True,
        help="Document text the extraction was produced from.",
    )
    review.add_argument(
        "--extraction",
        type=Path,
        required=True,
        help="DocumentExtraction JSON for that document.",
    )
    review.add_argument(
        "--calibration",
        type=Path,
        required=True,
        help=(
            "Calibration artifact, or a conformal.json report carrying one "
            "(both forms are accepted)."
        ),
    )
    review.add_argument(
        "--reviewer",
        required=True,
        help="Name or handle recorded on every verdict.",
    )
    review.add_argument(
        "--decisions",
        type=Path,
        default=None,
        help=(
            "JSON decisions file. Omit it to answer interactively; a "
            "non-interactive run requires this file."
        ),
    )
    review.add_argument(
        "--review-id",
        default=None,
        help="Review identifier (default review-<document-stem>).",
    )
    review.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Review directory (default data/reviews/<review-id>).",
    )
    review.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing review.json in the output directory.",
    )
    review.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    golden = subparsers.add_parser(
        "golden",
        help="Report the once-only golden split with frozen calibration.",
        description=(
            "Measure the pre-registered decoupled calibrated Mondrian policy "
            "on the golden split, with the calibrated score and thresholds "
            "fitted only on calibration. Writes golden.json and golden.md. "
            "Reads local predictions only; never calls a model."
        ),
    )
    golden.add_argument(
        "--split-dir",
        type=Path,
        default=Path("data/splits/golden"),
        help="Split to evaluate (default data/splits/golden).",
    )
    golden.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Evaluation prediction run directory.",
    )
    golden.add_argument(
        "--calibration-split-dir",
        type=Path,
        default=Path("data/splits/calibration"),
        help="Calibration split (default data/splits/calibration).",
    )
    golden.add_argument(
        "--calibration-predictions",
        type=Path,
        required=True,
        help="Calibration prediction run directory.",
    )
    golden.add_argument(
        "--alpha-critical",
        type=float,
        default=GOLDEN_ALPHA_CRITICAL,
        help=(
            "Frozen accepted-error budget of the critical strata "
            f"(default {GOLDEN_ALPHA_CRITICAL:g})."
        ),
    )
    golden.add_argument(
        "--alpha-non-critical",
        type=float,
        default=GOLDEN_ALPHA_NON_CRITICAL,
        help=(
            "Frozen accepted-error budget of the non-critical strata "
            f"(default {GOLDEN_ALPHA_NON_CRITICAL:g})."
        ),
    )
    golden.add_argument(
        "--target-critical-miss",
        type=float,
        default=GOLDEN_TARGET,
        help=(
            f"Descriptive critical-miss target (default {GOLDEN_TARGET * 100:.0f}%%)."
        ),
    )
    golden.add_argument(
        "--resamples",
        type=int,
        default=DEFAULT_RESAMPLES,
        help=f"Bootstrap resamples per stratum (default {DEFAULT_RESAMPLES}).",
    )
    golden.add_argument(
        "--confidence",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help=f"Bootstrap interval confidence (default {DEFAULT_CONFIDENCE}).",
    )
    golden.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Bootstrap seed (default {DEFAULT_SEED}).",
    )
    golden.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Patient-grouped folds of the calibrated score (default 5).",
    )
    golden.add_argument(
        "--fold-seed",
        type=int,
        default=20260101,
        help="Fixed fold-assignment seed (default 20260101).",
    )
    golden.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Report directory (default data/reports/golden-<run-id>).",
    )
    golden.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    gate = subparsers.add_parser(
        "gate",
        help="Replay the frozen benchmark and enforce the production gate.",
        description=(
            "Score the committed dev benchmark release offline and check "
            "schema validity, per-stratum coverage and harm-weighted miss "
            "against the @production thresholds. Exits non-zero when any "
            "check fails, so the CI workflow never publishes an image for a "
            "regressed run. --regress-drop is fault injection for the "
            "proven-red job."
        ),
    )
    gate.add_argument(
        "--release",
        type=Path,
        default=DEFAULT_RELEASE_DIR,
        help=f"Benchmark release to replay (default {DEFAULT_RELEASE_DIR}).",
    )
    gate.add_argument(
        "--thresholds",
        type=Path,
        default=DEFAULT_THRESHOLDS,
        help=f"Gate contract JSON (default {DEFAULT_THRESHOLDS}).",
    )
    gate.add_argument(
        "--baseline",
        dest="gate_baseline",
        type=Path,
        default=DEFAULT_BASELINE,
        help=(
            "Baseline metric snapshot exported from the @production run "
            f"(default {DEFAULT_BASELINE})."
        ),
    )
    gate.add_argument(
        "--replay-lock",
        type=Path,
        default=DEFAULT_REPLAY_LOCK,
        help=(
            "Fingerprint of the code the frozen predictions came from "
            f"(default {DEFAULT_REPLAY_LOCK})."
        ),
    )
    gate.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Report directory (default {DEFAULT_OUT_DIR}).",
    )
    gate.add_argument(
        "--step-summary",
        type=Path,
        default=None,
        help=(
            "Append the Markdown verdict to this file; the workflow points it "
            "at $GITHUB_STEP_SUMMARY."
        ),
    )
    gate.add_argument(
        "--regress-drop",
        type=int,
        default=0,
        help=(
            "Fault injection: delete N degraded predictions from a temporary "
            "copy before scoring. Used to prove the gate turns red; never set "
            "in a release run."
        ),
    )
    gate.add_argument(
        "--write-baseline",
        type=Path,
        default=None,
        help="Write the measured metrics as the next baseline snapshot.",
    )
    gate.add_argument(
        "--write-replay-lock",
        type=Path,
        default=None,
        help=(
            "Write the current prediction-path fingerprint. Use it only after "
            "cutting a new benchmark release; it asserts the frozen "
            "predictions describe this code."
        ),
    )
    gate.add_argument(
        "--tracking-uri",
        default=None,
        help=(
            "MLflow tracking URI for --mlflow-run/--track; defaults to "
            "MLFLOW_TRACKING_URI."
        ),
    )
    gate.add_argument(
        "--mlflow-run",
        default=None,
        help="Read the baseline metrics from this MLflow run instead of JSON.",
    )
    gate.add_argument(
        "--track",
        action="store_true",
        help="Log the gate result to MLflow (needs a tracking URI).",
    )
    gate.add_argument(
        "--experiment",
        default="cdi-gate",
        help="MLflow experiment for --track (default cdi-gate).",
    )
    gate.add_argument(
        "--baseline-source",
        default=None,
        help="Provenance note stored with --write-baseline.",
    )
    gate.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    submit = subparsers.add_parser(
        "submit",
        help="Validate and score an external benchmark submission.",
        description=(
            "Verify a submission directory (submission.json plus a prediction "
            "run for the benchmark split) against the frozen release and print "
            "its scored leaderboard entry as JSON."
        ),
    )
    submit.add_argument(
        "submission",
        type=Path,
        help="Submission directory with submission.json, manifest.json and variants.",
    )
    submit.add_argument(
        "--release",
        type=Path,
        default=Path("evals/benchmark/v1.0"),
        help="Verified benchmark release (default evals/benchmark/v1.0).",
    )
    submit.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write the scored entry JSON to this path as well as stdout.",
    )
    submit.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    leaderboard = subparsers.add_parser(
        "leaderboard",
        help="Score submissions and build or verify the public leaderboard.",
        description=(
            "Score every directory under submissions/ against the verified "
            "benchmark release, rank the release baselines and submissions, "
            "and write leaderboard.json, leaderboard.md and index.html."
        ),
    )
    leaderboard.add_argument(
        "--release",
        type=Path,
        default=Path("evals/benchmark/v1.0"),
        help="Verified benchmark release (default evals/benchmark/v1.0).",
    )
    leaderboard.add_argument(
        "--submissions",
        type=Path,
        default=SUBMISSIONS_DIR,
        help=f"Submissions directory (default {SUBMISSIONS_DIR}).",
    )
    leaderboard.add_argument(
        "--out",
        type=Path,
        default=LEADERBOARD_DIR,
        help=f"Output directory (default {LEADERBOARD_DIR}).",
    )
    leaderboard.add_argument(
        "--check",
        action="store_true",
        help="Fail if the committed leaderboard files are missing or stale.",
    )
    leaderboard.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    bundle = subparsers.add_parser(
        "bundle",
        help="Package, register, promote or inspect immutable pipeline bundles.",
        description=(
            "Turn a fitted calibration into a versioned pipeline bundle "
            "(model, prompt and schema hashes, terminology SHA, Mondrian "
            "thresholds, quality proxy), register it in MLflow Registry and "
            "move the @candidate/@production aliases. Promotion and rollback "
            "are alias moves; no code changes."
        ),
    )
    bundle_subparsers = bundle.add_subparsers(dest="bundle_command")

    package = bundle_subparsers.add_parser(
        "package",
        help="Write a sealed bundle JSON from a calibration.",
        description=(
            "Read a calibration or conformal report and the terminology "
            "manifest, then write the immutable bundle payload. Hashing is "
            "content-addressed, so the bundle names the exact bytes it pins."
        ),
    )
    package.add_argument(
        "--calibration",
        type=Path,
        required=True,
        help="Calibration artifact or conformal.json report.",
    )
    package.add_argument(
        "--model",
        default=None,
        help=(
            "Provider model id. Defaults to $CDI_MODEL, then the extraction "
            f"default ({DEFAULT_MODEL})."
        ),
    )
    package.add_argument(
        "--terminology-manifest",
        type=Path,
        default=Path("data/external/cie10es/manifest.json"),
        help=(
            "CIE-10-ES artifact manifest whose workbook SHA-256 is pinned "
            "(default data/external/cie10es/manifest.json)."
        ),
    )
    package.add_argument(
        "--out",
        type=Path,
        default=Path("data/bundles/pipeline-bundle.json"),
        help="Bundle JSON path (default data/bundles/pipeline-bundle.json).",
    )
    package.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    register = bundle_subparsers.add_parser(
        "register",
        help="Register a bundle file as a new immutable model version.",
        description=(
            "Log the bundle artifact in a new MLflow run and register that run "
            "as the next model version. The file is verified before upload."
        ),
    )
    register.add_argument(
        "--bundle",
        type=Path,
        default=Path("data/bundles/pipeline-bundle.json"),
        help="Bundle JSON written by `bundle package`.",
    )
    register.add_argument(
        "--alias",
        choices=ALIASES,
        default=CANDIDATE_ALIAS,
        help=(
            "Alias to move to the new version. Register as @candidate by "
            "default; promote to @production after the eval gate."
        ),
    )
    _add_bundle_registry_arguments(register)
    register.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    promote = bundle_subparsers.add_parser(
        "promote",
        help="Point an alias at one registered version.",
        description=(
            "Move @candidate or @production to a chosen version. Promotion "
            "and rollback are the same alias move."
        ),
    )
    promote.add_argument(
        "--version",
        required=True,
        help="Registered-model version to serve.",
    )
    promote.add_argument(
        "--alias",
        choices=ALIASES,
        default=PRODUCTION_ALIAS,
        help="Alias to move (default production).",
    )
    _add_bundle_registry_arguments(promote)
    promote.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    rollback = bundle_subparsers.add_parser(
        "rollback",
        help="Restore @production to an earlier version.",
        description=(
            "Move @production back to a known-good version. Equivalent to "
            "`bundle promote --alias production`; named separately because "
            "the ops runbook calls for one command."
        ),
    )
    rollback.add_argument(
        "--to",
        required=True,
        help="Registered-model version to restore.",
    )
    rollback.add_argument(
        "--alias",
        choices=ALIASES,
        default=PRODUCTION_ALIAS,
        help="Alias to move (default production).",
    )
    _add_bundle_registry_arguments(rollback)
    rollback.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )

    show = bundle_subparsers.add_parser(
        "show",
        help="Print the bundle an alias currently resolves to.",
        description=(
            "Resolve the alias through MLflow Registry, verify the artifact "
            "digest and print the active bundle with its bundle_version."
        ),
    )
    show.add_argument(
        "--alias",
        choices=ALIASES,
        default=PRODUCTION_ALIAS,
        help="Alias to resolve (default production).",
    )
    _add_bundle_registry_arguments(show)
    show.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )
    return parser


def _parse_alphas(value: str) -> tuple[float, ...]:
    """Parse a comma-separated alpha grid for the Pareto sweep."""
    try:
        alphas = tuple(
            sorted({float(part) for part in value.split(",") if part.strip()})
        )
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "alphas must be comma-separated numbers"
        ) from exc
    if not alphas:
        raise argparse.ArgumentTypeError("at least one alpha is required")
    return alphas


def _parse_sizes(values: Sequence[str]) -> dict[SplitName, int] | None:
    """Parse repeated ``SPLIT=N`` overrides into a size mapping.

    Raises:
        SplitError: On a malformed override, an unknown split or the pool.
    """
    if not values:
        return None
    sizes = dict(DEFAULT_SPLIT_SIZES)
    for value in values:
        name, separator, count = value.partition("=")
        if not separator or not name or not count:
            raise SplitError(f"expected SPLIT=N, got {value!r}")
        try:
            split = SplitName(name)
        except ValueError as exc:
            allowed = ", ".join(item.value for item in SplitName)
            raise SplitError(f"unknown split {name!r}; choose from {allowed}") from exc
        if split is SplitName.POOL:
            raise SplitError("the pool takes the remainder and has no size")
        try:
            number = int(count)
        except ValueError as exc:
            raise SplitError(f"split size must be an integer, got {count!r}") from exc
        sizes[split] = number
    return sizes


def _load_records(
    corpus_dir: Path,
) -> tuple[dict[str, Any], dict[str, ClinicalRecord]]:
    """Load and validate every episode in a generated corpus.

    Args:
        corpus_dir: Directory written by ``scripts/generate_data.py``.

    Returns:
        The corpus manifest and records keyed by patient id.

    Raises:
        SplitError: If the corpus is missing, empty or inconsistent.
    """
    manifest = read_corpus_manifest(corpus_dir)
    fhir_dir = corpus_dir / "fhir"
    paths = sorted(fhir_dir.glob("*.json"))
    if not paths:
        raise SplitError(f"no FHIR bundles under {fhir_dir}")
    if len(paths) != manifest["patients"]:
        raise SplitError(
            f"{len(paths)} bundles under {fhir_dir} but the manifest says "
            f"{manifest['patients']}"
        )

    records = {}
    for path in paths:
        try:
            bundle = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SplitError(f"{path} is not valid JSON: {exc}") from exc
        records[path.stem] = record_from_bundle(bundle)
    return manifest, records


def _run_splits(args: argparse.Namespace) -> int:
    """Build and write the splits for one corpus."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    try:
        manifest, records = _load_records(args.corpus)
        seed = (
            args.seed if args.seed is not None else int(manifest["parameters"]["seed"])
        )
        corpus = build_split_corpus(
            records,
            seed=seed,
            generator=manifest["generator"],
            generator_version=manifest["version"],
            split_seed=args.split_seed,
            render_seed=args.render_seed,
            languages=tuple(Language(value) for value in args.languages),
            sizes=_parse_sizes(args.size),
            corpus_sha256=manifest["corpus_sha256"],
        )
        corpus.write(args.out, force=args.force)
    except SplitError as exc:
        logger.error("%s", exc)
        return 1

    for split in SPLIT_ORDER:
        item = corpus.manifests[split]
        logger.info(
            "%-11s %3d patients  %3d documents",
            split.value,
            item.patient_count,
            item.document_count,
        )
    return 0


def _ensure_split(split_dir: Path, corpus_dir: Path) -> None:
    """Build the split trees when the requested split is missing.

    Only an empty destination is built. A missing split beside existing
    siblings is refused: those trees may come from ``eval splits`` with
    non-default flags, and rebuilding the missing one from defaults would
    silently mix two configurations in one dataset.

    Raises:
        SplitError: If the destination already holds a split, or the corpus
            cannot be read or partitioned.
    """
    out_dir = split_dir.parent
    existing = sorted(
        split.value
        for split in SPLIT_ORDER
        if (out_dir / split.value / "manifest.json").exists()
    )
    if existing:
        raise SplitError(
            f"{split_dir} is missing but {', '.join(existing)} already exist "
            f"under {out_dir}; rebuild every split with 'uv run eval splits "
            f"--force --corpus {corpus_dir} --out {out_dir}', using the seed, "
            "size and language flags it was originally built with, instead of "
            "mixing one default split with the rest"
        )
    logger.info(
        "split %s is missing; building the split trees from %s", split_dir, corpus_dir
    )
    manifest, records = _load_records(corpus_dir)
    seed = int(manifest["parameters"]["seed"])
    corpus = build_split_corpus(
        records,
        seed=seed,
        generator=manifest["generator"],
        generator_version=manifest["version"],
        corpus_sha256=manifest["corpus_sha256"],
    )
    corpus.write(out_dir)


def _run_baseline(args: argparse.Namespace) -> int:
    """Run one baseline end to end: predict, score and write the report."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    split_dir = args.split_dir
    try:
        if not (split_dir / "manifest.json").exists():
            _ensure_split(split_dir, args.corpus)
        ground_truth = load_split_ground_truth(split_dir)
    except (SplitError, HarnessError) as exc:
        logger.error("%s", exc)
        return 1

    run_id = run_id_for(ground_truth.manifest.split.value)
    run_dir = args.runs_dir / run_id
    try:
        predictions = write_b0_run(ground_truth, run_dir)
        report = evaluate(split_dir, run_dir)
        report = report.model_copy(
            update={
                "copy_code": check_copy_code(
                    ground_truth.documents, ground_truth.texts, predictions
                ),
                "gate": check_gate1(ground_truth, predictions),
            }
        )
    except (HarnessError, PredictionError, OSError, ValueError) as exc:
        logger.error("baseline %s failed: %s", args.baseline, exc)
        return 1

    out_dir = args.out if args.out is not None else Path("data/reports") / run_id
    try:
        json_path, markdown_path = write_report(report, out_dir)
    except OSError as exc:
        logger.error("could not write the report: %s", exc)
        return 1

    for variant in report.variants:
        logger.info(
            "%-8s %3d/%3d documents  macro F1 %6s  critical miss %6s  missing %d",
            variant.variant.value,
            variant.documents_scored,
            variant.documents_expected,
            _format_rate(variant.macro.f1),
            _format_rate(variant.summary.critical_miss),
            len(variant.documents_missing),
        )
    check = report.copy_code
    if check is not None:
        logger.info(
            "copy-code: %d/%d codes printed, %d/%d correct claims copied → %s",
            check.codes_in_text,
            check.instances,
            check.copied_correct,
            check.correct,
            "PASS" if check.passed else "FAIL",
        )
    gate = report.gate
    if gate is not None:
        logger.info(
            "gate %s: ΔF1 %.1f pp (95%% CI %.1f to %.1f) vs ≥ %.1f pp → %s",
            gate.gate,
            gate.delta_pp,
            gate.ci_low_pp,
            gate.ci_high_pp,
            gate.threshold_pp,
            "PASS" if gate.passed else "FAIL",
        )
    logger.info("wrote %s and %s", json_path, markdown_path)
    _track(report, (json_path, markdown_path), args)
    return 0


def _run_extract(args: argparse.Namespace) -> int:
    """Run Extraction v0 on a split and report the schema-valid rate."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    variants = tuple(Variant(value) for value in args.variants) or (
        Variant.CLEAN,
        Variant.DEGRADED,
    )
    try:
        if not (args.split_dir / "manifest.json").exists():
            _ensure_split(args.split_dir, args.corpus)
        ground_truth = load_split_ground_truth(args.split_dir)
        provider_kwargs: dict[str, Any] = {
            "model": args.model or "",
            "max_tokens": args.max_tokens,
            "reasoning": args.reasoning,
        }
        if args.timeout is not None:
            provider_kwargs["timeout"] = args.timeout
        provider: CompletionClient = LiteLlmClient(**provider_kwargs)
        if args.local_schema:
            provider = PortableSchemaClient(provider)
        cache: CachedClient | None = None
        client: CompletionClient = provider
        if not args.no_cache:
            cache = CachedClient(
                provider,
                ReplayCache(args.cache_dir or cache_dir_from_env()),
            )
            client = cache
    except (SplitError, HarnessError, ExtractionError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    run_id = args.run_id or default_run_id(
        ground_truth.manifest.split.value, client.model
    )
    run_dir = args.out if args.out is not None else Path("data/runs") / run_id
    calls_before = len(client.ledger.calls)
    sink = LangfuseSink.from_env()
    try:
        report, corrections = write_llm_run(
            ground_truth,
            run_dir,
            client,
            variants=variants,
            limit=args.limit,
            run_id=run_id,
            minimum_rate=args.min_valid_rate,
            max_retries=args.max_retries,
            workers=args.workers,
            sink=sink,
        )
    except (CacheError, ExtractionError, ValueError, OSError) as exc:
        logger.error("extraction failed: %s", exc)
        return 1

    logger.info(
        "valid documents %d/%d (%s) vs >= %s",
        report.valid,
        report.documents,
        _format_rate(report.rate),
        _format_rate(args.min_valid_rate),
    )
    rounds = ", ".join(
        f"round {index}: {count}"
        for index, count in enumerate(corrections.recovered_by_round(), start=1)
    )
    logger.info(
        "self-correction: %d valid first try, recovered %s; %d failed (cap: %d "
        "retries); %d extra calls, %.1f s",
        corrections.valid_first_attempt,
        rounds or "none (loop disabled)",
        len(corrections.failed),
        corrections.max_retries,
        corrections.retry_calls,
        corrections.elapsed_seconds,
    )
    usage = client.ledger.snapshot(calls_before).totals()
    if usage["total_tokens"] is None:
        tokens = "tokens unknown"
    elif usage["prompt_tokens"] is None or usage["completion_tokens"] is None:
        tokens = f"{usage['total_tokens']} total tokens"
    else:
        tokens = (
            f"{usage['prompt_tokens']} prompt + "
            f"{usage['completion_tokens']} completion tokens"
        )
    if not usage["tokens_complete"]:
        tokens += " (known-only)"
    if usage["cost_eur"] is None:
        cost = "cost unknown"
    else:
        cost = f"EUR {usage['cost_eur']:.4f}"
        if not usage["cost_complete"]:
            cost += f" known-only ({usage['unpriced_calls']} unpriced calls)"
    logger.info(
        "llm usage: %d calls (%d failed), %s, %s, %.1f s in calls",
        usage["calls"],
        usage["failed_calls"],
        tokens,
        cost,
        usage["milliseconds"] / 1000.0,
    )
    if cache is not None:
        logger.info(
            "replay cache: %d hit(s), %d live call(s) at %s",
            cache.hits,
            cache.misses,
            cache.cache.directory,
        )
    else:
        logger.info("replay cache disabled (--no-cache)")
    for failure in report.failures[:5]:
        logger.info(
            "  %s [%s]: %s",
            failure.document_id,
            failure.variant.value,
            failure.reason,
        )
    if len(report.failures) > 5:
        logger.info("  ... %d more in %s", len(report.failures) - 5, run_dir)
    _log_trace_ledger(run_dir / TRACES_FILE, sink)
    logger.info("wrote %s", run_dir)
    if not report.meets(args.min_valid_rate):
        logger.error(
            "valid-document rate is below the %.0f%% acceptance threshold",
            args.min_valid_rate * 100,
        )
        return 1
    return 0


def _log_trace_ledger(path: Path, sink: LangfuseSink) -> None:
    """Log the run's trace totals, reconciliation and sink status."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("trace ledger unreadable: %s", exc)
        return
    totals = payload.get("totals", {})
    reconciliation = payload.get("reconciliation", {})
    total_tokens = totals.get("total_tokens")
    tokens = "tokens unknown" if total_tokens is None else f"{total_tokens} tokens"
    cost_eur = totals.get("cost_eur")
    cost = "cost unknown" if cost_eur is None else f"EUR {cost_eur:.4f}"
    logger.info(
        "traces: %d documents, %d spans, %d LLM calls, %s, %s; "
        "costs.json reconciliation → %s",
        totals.get("traces", 0),
        totals.get("spans", 0),
        totals.get("llm_calls", 0),
        tokens,
        cost,
        "PASS" if reconciliation.get("ok") else "FAIL",
    )
    cache_hits = totals.get("cache_hit_calls") or 0
    if cache_hits:
        replay = totals.get("replay_cost_eur")
        live = totals.get("live_cost_eur")
        logger.info(
            "  %d cache-hit calls (EUR %s) excluded from live cost of EUR %s",
            cache_hits,
            "unknown" if replay is None else f"{replay:.4f}",
            "unknown" if live is None else f"{live:.4f}",
        )
    if sink.enabled:
        logger.info("  traces also sent to Langfuse; local ledger at %s", path)
    else:
        logger.info(
            "  Langfuse disabled: %s; local ledger at %s", sink.disabled_reason, path
        )


def _run_score(args: argparse.Namespace) -> int:
    """Score one prediction run and write its two report artifacts."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    try:
        report = evaluate(args.split_dir, args.predictions)
    except (HarnessError, PredictionError) as exc:
        logger.error("%s", exc)
        return 1

    out_dir = args.out if args.out is not None else Path("data/reports") / report.run_id
    try:
        json_path, markdown_path = write_report(report, out_dir)
    except OSError as exc:
        logger.error("could not write the report: %s", exc)
        return 1

    for variant in report.variants:
        logger.info(
            "%-8s %3d/%3d documents  macro F1 %6s  critical miss %6s  missing %d",
            variant.variant.value,
            variant.documents_scored,
            variant.documents_expected,
            _format_rate(variant.macro.f1),
            _format_rate(variant.summary.critical_miss),
            len(variant.documents_missing),
        )
    logger.info("wrote %s and %s", json_path, markdown_path)
    _track(report, (json_path, markdown_path), args)
    return 0


def _run_blind_review(args: argparse.Namespace) -> int:
    """Build the packet, run the proxy rater or analyse ratings (FR-08)."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    command = getattr(args, "blind_review_command", None)
    if command == "packet":
        split_dirs = args.split_dir or [
            Path("data/splits/dev"),
            Path("data/splits/pool"),
        ]
        try:
            packet, coordinator = blind_review.build_packet(
                split_dirs, seed=args.seed, per_path=args.per_path
            )
            paths = blind_review.write_packet(packet, coordinator, args.out)
        except (blind_review.BlindReviewError, OSError, ValueError) as exc:
            logger.error("%s", exc)
            return 1
        logger.info(
            "%d instances over %d paths (%d skipped: %s); wrote %s",
            len(packet.instances),
            len(packet.coverage),
            len(packet.skipped_paths),
            ", ".join(packet.skipped_paths) or "none",
            paths["packet_markdown"],
        )
        return 0

    if command == "rate":
        try:
            packet = blind_review.load_packet(args.packet)
            client = LiteLlmClient(model=args.model or "", max_tokens=args.max_tokens)
            result = blind_review.rate_with_client(
                packet, client, rubric_path=args.rubric
            )
            payload = blind_review.RatingFile(
                reviewer=blind_review.ReviewerInfo(
                    kind="llm_proxy", model=result.model, note=args.note
                ),
                prompt_sha256=result.prompt_sha256,
                costs=result.costs,
                ratings=result.ratings,
            )
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(
                json.dumps(
                    payload.model_dump(mode="json"), ensure_ascii=False, indent=2
                )
                + "\n",
                encoding="utf-8",
            )
        except (
            blind_review.BlindReviewError,
            ExtractionError,
            OSError,
            ValueError,
        ) as exc:
            logger.error("%s", exc)
            return 1
        logger.info(
            "proxy %s rated %d instances; wrote %s",
            result.model,
            len(result.ratings),
            args.out,
        )
        return 0

    if command == "analyse":
        try:
            packet = blind_review.load_packet(args.packet)
            rating_file = blind_review.load_rating_file(args.responses)
            analysis = blind_review.analyse(
                packet,
                rating_file.ratings,
                reviewer=rating_file.reviewer,
                prompt_sha256=rating_file.prompt_sha256,
            )
            paths = blind_review.write_analysis(analysis, args.out)
        except (blind_review.BlindReviewError, OSError, ValueError) as exc:
            logger.error("%s", exc)
            return 1
        logger.info(
            "judged %d, unable %d, exact %s, kappa %s; %d correction(s); wrote %s",
            analysis.agreement.judged,
            analysis.agreement.unable,
            analysis.agreement.exact_agreement,
            analysis.agreement.quadratic_weighted_kappa,
            len(analysis.corrections),
            paths["markdown"],
        )
        return 0

    logger.error("choose a blind-review subcommand: packet, rate or analyse")
    return 2


def _run_local_compare(args: argparse.Namespace) -> int:
    """Compare the local and frontier runs and write the FR-05 report."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    hardware = None
    try:
        hardware_path = args.hardware
        if hardware_path is None and DEFAULT_HARDWARE_PATH.is_file():
            hardware_path = DEFAULT_HARDWARE_PATH
        if hardware_path is not None:
            hardware = load_hardware(hardware_path)
        report = build_comparison(
            args.split_dir,
            args.local_run,
            args.frontier_run,
            hardware=hardware,
            gpu_eur_per_hour=args.gpu_eur_per_hour,
            include_quality=not args.no_quality,
        )
    except (ComparisonError, OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    out_dir = (
        args.out if args.out is not None else Path("data/reports") / "local-vs-frontier"
    )
    try:
        json_path, markdown_path = write_comparison_report(report, out_dir)
    except OSError as exc:
        logger.error("could not write the comparison report: %s", exc)
        return 1

    logger.info(
        "local %s: %d/%d valid, %s/doc, p95 %s, %s tok/s",
        report.local.run_id,
        report.local.documents_valid,
        report.local.documents_expected,
        (
            f"EUR {report.local.euros_per_document:.5f}"
            if report.local.euros_per_document is not None
            else "n/a"
        ),
        (
            f"{report.local.document_latency_p95_ms / 1000:.1f} s"
            if report.local.document_latency_p95_ms is not None
            else "n/a"
        ),
        (
            f"{report.local.output_tokens_per_second:.1f}"
            if report.local.output_tokens_per_second is not None
            else "n/a"
        ),
    )
    logger.info(
        "frontier %s: %d/%d valid, %s/doc, p95 %s, %s tok/s",
        report.frontier.run_id,
        report.frontier.documents_valid,
        report.frontier.documents_expected,
        (
            f"EUR {report.frontier.euros_per_document:.5f}"
            if report.frontier.euros_per_document is not None
            else "n/a"
        ),
        (
            f"{report.frontier.document_latency_p95_ms / 1000:.1f} s"
            if report.frontier.document_latency_p95_ms is not None
            else "n/a"
        ),
        (
            f"{report.frontier.output_tokens_per_second:.1f}"
            if report.frontier.output_tokens_per_second is not None
            else "n/a"
        ),
    )
    logger.info("wrote %s and %s", json_path, markdown_path)
    if not report.comparable:
        logger.error(
            "runs are not comparable or a run has incomplete coverage; "
            "see the contract/coverage rows in %s",
            markdown_path,
        )
        return 1
    return 0


def _run_golden(args: argparse.Namespace) -> int:
    """Measure the once-only golden split with frozen thresholds."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    if not 0.0 < args.alpha_critical < 1.0:
        logger.error("--alpha-critical must be within (0, 1)")
        return 2
    if not 0.0 < args.alpha_non_critical < 1.0:
        logger.error("--alpha-non-critical must be within (0, 1)")
        return 2
    if not 0.0 <= args.target_critical_miss <= 1.0:
        logger.error("--target-critical-miss must be within [0, 1]")
        return 2
    if args.resamples <= 0:
        logger.error("--resamples must be positive")
        return 2
    if not 0.0 < args.confidence < 1.0:
        logger.error("--confidence must be within (0, 1)")
        return 2

    try:
        report = build_golden_report(
            args.split_dir,
            args.predictions,
            args.calibration_split_dir,
            args.calibration_predictions,
            alpha_critical=args.alpha_critical,
            alpha_non_critical=args.alpha_non_critical,
            target=args.target_critical_miss,
            resamples=args.resamples,
            confidence=args.confidence,
            seed=args.seed,
            folds=args.folds,
            fold_seed=args.fold_seed,
        )
    except (ConformalError, HarnessError, PredictionError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    out_dir = (
        args.out
        if args.out is not None
        else Path("data/reports") / f"golden-{report.evaluation_run}"
    )
    try:
        json_path, markdown_path = write_golden_report(report, out_dir)
    except OSError as exc:
        logger.error("could not write the golden report: %s", exc)
        return 1

    primary = report.variant("degraded")
    logger.info(
        "golden %s (%s): degraded critical miss %s (%d/%d), review %s of "
        "fields (%d/%d), %s of note variants (%d/%d)",
        report.split,
        report.evaluation_run,
        _format_rate(primary.critical_miss),
        primary.critical_missed,
        primary.critical_stated,
        _format_rate(primary.field_review_volume),
        primary.reviewed_fields,
        primary.fields,
        _format_rate(primary.document_review_volume),
        primary.reviewed_document_variants,
        primary.document_variants,
    )
    logger.info("wrote %s and %s", json_path, markdown_path)
    return 0


def _run_submit(args: argparse.Namespace) -> int:
    """Validate and score one external submission, printing JSON."""
    try:
        scored = score_submission(args.submission, args.release)
    except LeaderboardError as exc:
        logger.error("eval submit: %s", exc)
        return 1
    text = json.dumps(scored, indent=2, sort_keys=True) + "\n"
    sys.stdout.write(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    return 0


def _run_leaderboard(args: argparse.Namespace) -> int:
    """Build or check the public leaderboard."""
    try:
        payload = build_leaderboard(
            args.release,
            args.submissions,
            args.out,
            check=args.check,
        )
    except LeaderboardError as exc:
        logger.error("eval leaderboard: %s", exc)
        return 1
    if args.check:
        logger.info(
            "leaderboard is current: %d entries in %s",
            len(payload["entries"]),
            args.out,
        )
    else:
        logger.info(
            "wrote leaderboard: %d entries in %s",
            len(payload["entries"]),
            args.out,
        )
    return 0


def _run_gate(args: argparse.Namespace) -> int:
    """Replay the benchmark and enforce the production gate."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    try:
        result = run_gate(
            args.release,
            thresholds_path=args.thresholds,
            baseline_path=args.gate_baseline,
            replay_lock_path=args.replay_lock,
            write_replay_lock_to=args.write_replay_lock,
            out_dir=args.out,
            step_summary=args.step_summary,
            regression_drop=args.regress_drop,
            write_baseline_to=args.write_baseline,
            baseline_source=args.baseline_source,
            tracking_uri=args.tracking_uri,
            mlflow_run_id=args.mlflow_run,
            track=args.track,
            experiment=args.experiment,
        )
    except (GateError, OSError) as exc:
        logger.error("%s", exc)
        # 2 is a configuration/provenance error; 1 means the checks ran and
        # failed. The proven-red job asserts exactly 1, so a broken gate can
        # never masquerade as a proven red one.
        return 2
    if not result.passed:
        logger.error("the production gate failed; the image publish job must not run")
        return 1
    return 0


def _run_conformal(args: argparse.Namespace) -> int:
    """Fit Mondrian thresholds and report per-stratum coverage on a split."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    _warn_if_golden_split(args.split_dir)
    _warn_if_golden_split(args.calibration_split_dir)
    if any(part.casefold() == "golden" for part in args.calibration_split_dir.parts):
        logger.error(
            "the golden split never calibrates thresholds; use calibration "
            "(docs/08-evaluation-design.md §1)"
        )
        return 2
    if not 0.0 < args.alpha < 1.0:
        logger.error("--alpha must be within (0, 1)")
        return 2
    non_critical_alpha = getattr(args, "non_critical_alpha", None)
    if non_critical_alpha is not None and not 0.0 < non_critical_alpha < 1.0:
        logger.error("--non-critical-alpha must be within (0, 1)")
        return 2
    if args.resamples <= 0:
        logger.error("--resamples must be positive")
        return 2
    if not 0.0 < args.confidence < 1.0:
        logger.error("--confidence must be within (0, 1)")
        return 2

    try:
        cal_gt, cal_run, cal_predictions = load_run(
            args.calibration_split_dir, args.calibration_predictions
        )
        eval_gt, eval_run, eval_predictions = load_run(args.split_dir, args.predictions)
    except (ConformalError, HarnessError, PredictionError) as exc:
        logger.error("%s", exc)
        return 1

    if cal_gt.manifest.split is eval_gt.manifest.split:
        logger.error(
            "calibration and evaluation must use different splits "
            f"(both are {cal_gt.manifest.split.value!r}); reusing dev "
            "invalidates the coverage guarantee"
        )
        return 1

    try:
        calibration = fit_calibration(
            cal_gt,
            cal_run,
            cal_predictions,
            alpha=args.alpha,
            non_critical_alpha=non_critical_alpha,
        )
        report = evaluate_conformal(
            calibration,
            eval_gt,
            eval_run,
            eval_predictions,
            resamples=args.resamples,
            confidence=args.confidence,
            seed=args.seed,
        )
    except (ConformalError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    out_dir = (
        args.out
        if args.out is not None
        else Path("data/reports") / f"conformal-{eval_run.run_id}"
    )
    try:
        json_path, markdown_path = write_conformal_report(report, out_dir)
    except OSError as exc:
        logger.error("could not write the conformal report: %s", exc)
        return 1

    logger.info(
        "calibrated on %s (%s): alpha %.2f, quality cutoff %.3f, %d fields",
        calibration.calibration_split,
        calibration.calibration_run,
        calibration.alpha,
        calibration.quality_threshold,
        calibration.calibration_fields,
    )
    if calibration.non_critical_alpha is not None:
        logger.info(
            "non-critical strata use alpha %.2f (decoupled budget)",
            calibration.non_critical_alpha,
        )
    for row in report.strata:
        interval = row.coverage_interval
        ci = (
            "n/a"
            if interval is None
            else f"{interval.low * 100:.1f}-{interval.high * 100:.1f}%"
        )
        logger.info(
            "%-16s %5d fields  coverage %6s (CI %s)  review %6s  risk %6s  "
            "threshold %s",
            row.label,
            row.fields,
            _format_rate(row.coverage),
            ci,
            _format_rate(
                1.0 - row.auto_acceptance if row.auto_acceptance is not None else None
            ),
            _format_rate(row.risk),
            "n/a"
            if row.meets_threshold is None
            else ("pass" if row.meets_threshold else "FAIL"),
        )
    logger.info(
        "Threshold check (>= %.0f%% per stratum): %s; GT-03 is the human gate",
        (report.target_coverage - GATE_TOLERANCE) * 100,
        "not evaluable"
        if report.all_strata_meet_threshold is None
        else ("pass" if report.all_strata_meet_threshold else "FAIL"),
    )
    if report.policy is not None:
        logger.info(
            "Review policy at alpha %.2f: %s of fields (%d/%d), %s of "
            "note variants (%d/%d); pooled accepted-error loss %s (%s)",
            report.policy.alpha,
            _format_rate(report.policy.field_review_volume),
            report.policy.reviewed_fields,
            report.policy.fields,
            _format_rate(report.policy.document_review_volume),
            report.policy.reviewed_document_variants,
            report.policy.document_variants,
            _format_rate(report.policy.accepted_error_rate),
            "within budget"
            if report.policy.pooled_within_budget
            else (
                "ABOVE budget"
                if report.policy.pooled_within_budget is False
                else "not evaluable"
            ),
        )
    if report.degradation is not None:
        logger.info(
            "Coverage by degradation class (diagnostic; classes overlap, "
            "class is unobservable at inference):"
        )
        for row in report.degradation.classes:
            logger.info(
                "  %-18s %-8s %4d docs %6d fields (%3d unreadable)  "
                "coverage %6s  review %6s  target %s  floor %s",
                row.label,
                row.scope,
                row.documents,
                row.fields,
                row.excluded_unreadable,
                _format_rate(row.coverage),
                _format_rate(
                    None if row.auto_acceptance is None else 1.0 - row.auto_acceptance
                ),
                "n/a"
                if row.meets_target is None
                else ("pass" if row.meets_target else "FAIL"),
                "n/a"
                if row.meets_floor is None
                else ("pass" if row.meets_floor else "FAIL"),
            )
    logger.info("wrote %s and %s", json_path, markdown_path)
    return 0


def _run_pareto(args: argparse.Namespace) -> int:
    """Sweep review volume against critical-field miss and write the figure."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    _warn_if_golden_split(args.split_dir)
    _warn_if_golden_split(args.calibration_split_dir)
    if any(part.casefold() == "golden" for part in args.calibration_split_dir.parts):
        logger.error(
            "the golden split never calibrates thresholds; use calibration "
            "(docs/08-evaluation-design.md §1)"
        )
        return 2
    if not 0.0 <= args.target_critical_miss <= 1.0:
        logger.error("--target-critical-miss must be within [0, 1]")
        return 2
    if not 0.0 < args.threshold_step <= 1.0:
        logger.error("--threshold-step must be within (0, 1]")
        return 2
    if not 0.0 < args.non_critical_alpha < 1.0:
        logger.error("--non-critical-alpha must be within (0, 1)")
        return 2

    variant = Variant(args.variant)
    try:
        report = build_pareto(
            args.split_dir,
            args.predictions,
            args.calibration_split_dir,
            args.calibration_predictions,
            variant=variant,
            target=args.target_critical_miss,
            threshold_step=args.threshold_step,
            alphas=args.alphas,
            non_critical_alpha=args.non_critical_alpha,
        )
    except (ConformalError, HarnessError, PredictionError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    out_dir = (
        args.out
        if args.out is not None
        else Path("data/reports") / f"pareto-{report.evaluation_run}-{report.variant}"
    )
    try:
        json_path, markdown_path, figure_path = write_pareto_report(
            report, out_dir, figure=args.figure
        )
    except OSError as exc:
        logger.error("could not write the Pareto report: %s", exc)
        return 1

    logger.info(
        "Pareto curve on %s (%s): %d fields across %d documents, calibrated on %s",
        report.split,
        report.variant,
        report.fields,
        report.documents,
        report.calibration_split,
    )
    for curve in report.curves:
        point = curve.at_target
        if point is None:
            logger.info(
                "%-18s target %.1f%% miss: not reached on the swept grid",
                curve.policy,
                report.target_critical_miss * 100,
            )
        else:
            logger.info(
                "%-18s target %.1f%% miss: %s review (%s/%s), miss %s",
                curve.policy,
                report.target_critical_miss * 100,
                _format_rate(point.review_volume),
                f"{point.reviewed_fields:,}",
                f"{point.fields:,}",
                _format_rate(point.critical_miss),
            )
        if curve.operating is not None:
            logger.info(
                "%-18s alpha %.2f: %s review, miss %s",
                curve.policy,
                curve.operating.parameter,
                _format_rate(curve.operating.review_volume),
                _format_rate(curve.operating.critical_miss),
            )
    logger.info("Wrote %s and %s", json_path, markdown_path)
    if figure_path is not None:
        logger.info("Wrote figure %s", figure_path)
    return 0


def _run_ablation(args: argparse.Namespace) -> int:
    """Measure the three score policies at one error budget."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    _warn_if_golden_split(args.split_dir)
    _warn_if_golden_split(args.calibration_split_dir)
    if any(part.casefold() == "golden" for part in args.calibration_split_dir.parts):
        logger.error(
            "the golden split never calibrates thresholds; use calibration "
            "(docs/08-evaluation-design.md §1)"
        )
        return 2
    if not 0.0 < args.alpha < 1.0:
        logger.error("--alpha must be within (0, 1)")
        return 2
    if not 0.0 <= args.target_critical_miss <= 1.0:
        logger.error("--target-critical-miss must be within [0, 1]")
        return 2
    if args.folds < 2:
        logger.error("--folds must be at least 2")
        return 2

    try:
        report = build_ablation(
            args.split_dir,
            args.predictions,
            args.calibration_split_dir,
            args.calibration_predictions,
            alpha=args.alpha,
            target=args.target_critical_miss,
            folds=args.folds,
            fold_seed=args.fold_seed,
        )
    except (ConformalError, HarnessError, PredictionError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    out_dir = (
        args.out
        if args.out is not None
        else Path("data/reports") / f"ablation-{report.evaluation_run}"
    )
    try:
        json_path, markdown_path = write_ablation_report(report, out_dir)
    except OSError as exc:
        logger.error("could not write the ablation report: %s", exc)
        return 1

    logger.info(
        "Score ablation on %s: %d fields across %d documents, alpha %.2f",
        report.split,
        report.fields,
        report.documents,
        report.alpha,
    )
    for row in report.rows:
        low_critical = row.stratum("low", "critical")
        target = row.degraded_at_target
        logger.info(
            "%-34s review %s (low/critical %s), coverage %s, degraded at target %s",
            row.policy,
            _format_rate(row.review_volume),
            _format_rate(low_critical.review_volume),
            _format_rate(row.coverage),
            "not reached"
            if target is None
            else f"{_format_rate(target.review_volume)} review /"
            f" {_format_rate(target.critical_miss)} miss",
        )
    if report.calibrated is not None:
        logger.info(
            "calibrated score: %d folds, OOF AUC %.3f, log loss %.3f",
            report.calibrated.folds,
            report.calibrated.auc,
            report.calibrated.log_loss,
        )
    logger.info("Wrote %s and %s", json_path, markdown_path)
    return 0


def _run_aci(args: argparse.Namespace) -> int:
    """Replay a labelled split through the online ACI loop."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    _warn_if_golden_split(args.split_dir)
    if any(part.casefold() == "golden" for part in args.calibration_split_dir.parts):
        logger.error(
            "the golden split never calibrates thresholds; use calibration "
            "(docs/08-evaluation-design.md §1)"
        )
        return 2
    if not 0.0 < args.alpha < 1.0:
        logger.error("--alpha must be within (0, 1)")
        return 2
    if args.gamma <= 0.0:
        logger.error("--gamma must be positive")
        return 2
    if not 0.0 <= args.audit_rate <= 1.0:
        logger.error("--audit-rate must be within [0, 1]")
        return 2
    if args.window < 1:
        logger.error("--window must be positive")
        return 2
    if args.epochs < 1:
        logger.error("--epochs must be positive")
        return 2

    try:
        cal_gt, cal_run, cal_predictions = load_run(
            args.calibration_split_dir, args.calibration_predictions
        )
        eval_gt, eval_run, eval_predictions = load_run(args.split_dir, args.predictions)
    except (ConformalError, HarnessError, PredictionError) as exc:
        logger.error("%s", exc)
        return 1

    if cal_gt.manifest.split is eval_gt.manifest.split:
        logger.error(
            "calibration and evaluation must use different splits "
            f"(both are {cal_gt.manifest.split.value!r}); reusing dev "
            "invalidates the coverage guarantee"
        )
        return 1

    try:
        calibration, samples = calibration_and_samples(
            cal_gt, cal_run, cal_predictions, alpha=args.alpha
        )
    except (ConformalError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    if args.variant == "both":
        variants = (Variant.CLEAN, Variant.DEGRADED)
    else:
        variants = (Variant(args.variant),)

    documents: list[StreamDocument] = []
    for variant in variants:
        if variant not in eval_predictions:
            continue
        outcomes = collect_outcomes(
            eval_gt, eval_predictions[variant], variant, calibration
        )
        by_document: dict[str, list] = defaultdict(list)
        for outcome in outcomes:
            by_document[outcome.document_id].append(outcome)
        for document_id in sorted(by_document):
            documents.append(
                StreamDocument(
                    document_id=f"{variant.value}:{document_id}",
                    fields=tuple(
                        StreamField(
                            stratum=outcome.stratum,
                            score=outcome.score,
                            correct=outcome.correct,
                        )
                        for outcome in by_document[document_id]
                    ),
                )
            )
    if not documents:
        logger.error("the run has no predictions for variant %r", args.variant)
        return 1

    try:
        report = run_aci(
            documents,
            samples,
            alpha=args.alpha,
            gamma=args.gamma,
            audit_rate=args.audit_rate,
            window_documents=args.window,
            epochs=args.epochs,
            seed=args.seed,
            variant=args.variant,
            calibration_split=calibration.calibration_split,
            calibration_run=calibration.calibration_run,
            evaluation_split=eval_run.split.value,
            evaluation_run=eval_run.run_id,
            quality_threshold=calibration.quality_threshold,
            quality_proxy=calibration.quality_proxy,
            score_version=calibration.score_version,
        )
    except ValueError as exc:
        logger.error("%s", exc)
        return 1

    out_dir = (
        args.out
        if args.out is not None
        else Path("data/reports") / f"aci-{eval_run.run_id}-{args.variant}"
    )
    try:
        json_path, markdown_path = write_aci_report(report, out_dir)
    except OSError as exc:
        logger.error("could not write the ACI report: %s", exc)
        return 1

    logger.info(
        "ACI on %s (%s), variant %s: %d docs/epoch x %d, alpha %g, gamma %g, "
        "audit %s, window %d",
        report.evaluation_split,
        report.evaluation_run,
        report.variant,
        report.documents,
        report.epochs,
        report.target_alpha,
        report.gamma,
        _format_rate(report.audit_rate),
        report.window_documents,
    )
    logger.info(
        "final alpha %.4f; cumulative coverage %s; long-run coverage %s "
        "(target %s): %s",
        report.final_alpha,
        _format_rate(report.cumulative_coverage),
        _format_rate(report.long_run_coverage),
        _format_rate(report.target_coverage),
        "not evaluable"
        if report.meets_target is None
        else ("pass" if report.meets_target else "FAIL"),
    )
    for row in report.strata:
        logger.info(
            "  %-18s %7d fields  accepted %6d  escalated %6d  coverage %6s  target %s",
            row.label,
            row.fields,
            row.accepted,
            row.escalated,
            _format_rate(row.coverage),
            "n/a"
            if row.meets_target is None
            else ("pass" if row.meets_target else "FAIL"),
        )
    logger.info("wrote %s and %s", json_path, markdown_path)
    return 0


def _run_coding(args: argparse.Namespace) -> int:
    """Measure retrieval and reranking on a split's coding fixture."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    _warn_if_golden_split(args.split_dir)
    if args.pool <= 0:
        logger.error("--pool must be positive")
        return 2
    try:
        index = CodeIndex(load_artifact(args.index))
    except TerminologyError as error:
        logger.error("%s", error)
        return 2
    try:
        split = load_split_ground_truth(args.split_dir)
    except HarnessError as error:
        logger.error("%s", error)
        return 1
    fixture = build_coding_cases(split.documents)
    if not fixture.cases:
        logger.error("no mapped condition rows in %s", args.split_dir)
        return 1
    print(render_coding_report(evaluate_coding(index, fixture, pool_size=args.pool)))
    return 0


def _run_codesp(args: argparse.Namespace) -> int:
    """Measure diagnosis-only coding on the real CodiEsp split."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    _warn_if_golden_split(args.synthetic_split_dir)
    if args.pool < CODIESP_TOP_K:
        logger.error("--pool must be at least %d to report top-5", CODIESP_TOP_K)
        return 2
    if args.min_idf < 0:
        logger.error("--min-idf must not be negative")
        return 2
    try:
        index = CodeIndex(load_artifact(args.index))
    except TerminologyError as error:
        logger.error("%s", error)
        return 2
    try:
        corpus = load_codiesp_corpus(
            args.archive,
            args.checksum_file,
            splits=(args.split,),
        )
        real = evaluate_codesp_coding(
            index,
            corpus,
            args.split,
            pool_size=args.pool,
            idf_floor=args.min_idf,
        )
    except (CodiEspError, ValueError) as error:
        logger.error("%s", error)
        return 1

    results = [real]
    if not args.no_synthetic:
        try:
            split = load_split_ground_truth(args.synthetic_split_dir)
        except HarnessError as error:
            logger.warning("synthetic control skipped: %s", error)
        else:
            results.append(
                evaluate_synthetic_coding(
                    index,
                    split,
                    pool_size=args.pool,
                    idf_floor=args.min_idf,
                )
            )

    print(render_codesp_report(results))
    if args.json is not None:
        try:
            path = write_codesp_report(
                results,
                args.json,
                split=args.split,
                pool_size=args.pool,
                idf_floor=args.min_idf,
            )
        except OSError as error:
            logger.error("could not write the report: %s", error)
            return 1
        logger.info("wrote %s", path)
    return 0


def _run_codesp_llm(args: argparse.Namespace) -> int:
    """Run end-to-end LLM extraction, coding, OOD CRC and ACI on CodiEsp."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    if args.pool < CODIESP_TOP_K:
        logger.error("--pool must be at least %d", CODIESP_TOP_K)
        return 2
    if args.limit is not None and args.limit < 1:
        logger.error("--limit must be positive")
        return 2
    if args.from_run is not None and args.replay_only:
        logger.error("pass either --from-run or --replay-only, not both")
        return 2
    if args.replay_only and args.no_cache:
        logger.error("--replay-only cannot be combined with --no-cache")
        return 2

    try:
        index = CodeIndex(load_artifact(args.index))
        corpus = load_codiesp_corpus(
            args.archive,
            args.checksum_file,
            splits=(args.split,),
        )
    except (TerminologyError, CodiEspError) as exc:
        logger.error("%s", exc)
        return 1

    cases = corpus.for_split(args.split)
    if args.limit is not None:
        cases = cases[: args.limit]

    resolved_model = args.model or os.environ.get("CDI_MODEL") or DEFAULT_MODEL
    run_id = args.run_id or default_codesp_run_id(args.split, resolved_model)
    total_wall_seconds: float | None = None

    if args.from_run is not None:
        try:
            manifest_path = args.from_run / "manifest.json"
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                run_id = args.run_id or manifest.get("run_id", run_id)
                resolved_model = (
                    args.model
                    or manifest.get("metadata", {}).get("model")
                    or resolved_model
                )
            corr_path = args.from_run / "corrections.json"
            if corr_path.is_file():
                corr = json.loads(corr_path.read_text(encoding="utf-8"))
                total_wall_seconds = corr.get("cost", {}).get("elapsed_seconds")
            extractions, grounding, costs_payload = load_diagnosis_run(
                args.from_run, cases
            )
        except (OSError, ValueError) as exc:
            logger.error("could not load run %s: %s", args.from_run, exc)
            return 1
    else:
        try:
            if args.replay_only:
                inner: CompletionClient = CodiEspReplayOnlyClient(
                    model=resolved_model,
                    reasoning=args.reasoning,
                )
            else:
                inner = LiteLlmClient(
                    model=resolved_model,
                    max_tokens=args.max_tokens,
                    reasoning=args.reasoning,
                )
            cache: CachedClient | None = None
            client: CompletionClient = inner
            if not args.no_cache:
                cache = CachedClient(
                    inner,
                    ReplayCache(args.cache_dir or cache_dir_from_env()),
                )
                client = cache
        except (ExtractionError, ValueError) as exc:
            logger.error("%s", exc)
            return 1

        run_dir = (
            args.run_dir if args.run_dir is not None else Path("data/runs") / run_id
        )
        sink = None if args.replay_only else LangfuseSink.from_env()
        try:
            result = run_diagnosis_extraction(
                cases,
                client,
                run_id=run_id,
                split=args.split,
                run_dir=run_dir,
                max_retries=args.max_retries,
                workers=args.workers,
                cache_hit=args.replay_only,
                sink=sink,
                force=args.force,
            )
        except (CacheError, ExtractionError, ValueError, OSError) as exc:
            logger.error("CodiEsp diagnosis extraction failed: %s", exc)
            return 1
        extractions = result.extractions
        grounding = result.grounding
        costs_payload = result.costs_payload
        total_wall_seconds = result.corrections.elapsed_seconds
        if cache is not None:
            logger.info(
                "replay cache: %d hit(s), %d live call(s) at %s",
                cache.hits,
                cache.misses,
                cache.cache.directory,
            )

    try:
        report = evaluate_codiesp_llm(
            corpus,
            args.split,
            extractions,
            grounding,
            costs_payload,
            index,
            run_id=run_id,
            model=resolved_model,
            calibration_split_dir=args.calibration_split_dir,
            calibration_predictions=args.calibration_predictions,
            pool_size=args.pool,
            alpha=args.alpha,
            decoupled_alpha=args.decoupled_alpha,
            gamma=args.gamma,
            audit_rate=args.audit_rate,
            window_documents=args.window,
            seed=args.seed,
            total_wall_seconds=total_wall_seconds,
            include_oracle=args.limit is None,
            cases=cases,
        )
        out_dir = (
            args.out
            if args.out is not None
            else Path("data/reports") / f"codiesp-llm-{args.split}"
        )
        json_path, md_path = write_codesp_llm_report(report, out_dir)
    except (ConformalError, HarnessError, PredictionError, ValueError, OSError) as exc:
        logger.error("CodiEsp OOD evaluation failed: %s", exc)
        return 1

    print(render_codesp_llm_markdown(report))
    logger.info("wrote %s and %s", json_path, md_path)
    return 0


def _run_codiesp_hybrid(args: argparse.Namespace) -> int:
    """Measure hybrid dense+BM25 + contextual + crosswalk coding on CodiEsp."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    if args.pool <= 0:
        logger.error("--pool must be positive")
        return 2
    if args.limit is not None and args.limit < 1:
        logger.error("--limit must be positive")
        return 2
    if args.resamples <= 0:
        logger.error("--resamples must be positive")
        return 2
    if not 0.0 < args.confidence < 1.0:
        logger.error("--confidence must be within (0, 1)")
        return 2
    if args.llm_workers < 1:
        logger.error("--llm-workers must be positive")
        return 2
    if args.llm_max_tokens < 1:
        logger.error("--llm-max-tokens must be positive")
        return 2
    if args.llm_pool_per_query < 1 or args.llm_max_candidates < 1:
        logger.error("--llm-pool-per-query and --llm-max-candidates must be positive")
        return 2
    if args.replay_only:
        args.llm_rerank = True
    try:
        terminology = load_artifact(args.index)
        lexical = CodeIndex(terminology)
        crosswalk = load_crosswalk(terminology, args.crosswalk)
        corpus = load_codiesp_corpus(
            args.archive,
            args.checksum_file,
            splits=(args.split,),
        )
    except (TerminologyError, CrosswalkError, CodiEspError) as error:
        logger.error("%s", error)
        return 1
    cases = list(corpus.for_split(args.split))
    if args.limit is not None:
        cases = cases[: args.limit]
    try:
        extractions, _grounding, _costs = load_diagnosis_run(args.from_run, cases)
    except (OSError, ValueError) as error:
        logger.error("could not load run %s: %s", args.from_run, error)
        return 1
    if not extractions:
        logger.error("no extractions found in %s", args.from_run)
        return 1

    try:
        dense_encoder = FastEmbedEncoder(
            args.dense_model,
            cache_dir=args.model_cache,
            threads=args.threads,
        )
        dense = DenseIndex.build(
            terminology,
            dense_encoder,
            cache_dir=args.embedding_cache,
        )
        hybrid = HybridIndex(
            lexical,
            dense,
            lexical_weight=args.lexical_weight,
        )
        contextual: ContextualReranker | None = None
        if not args.no_contextual:
            backend = args.cross_encoder_backend
            if backend == "auto":
                fastembed_prefixes = ("BAAI/", "Xenova/", "jinaai/")
                backend = (
                    "fastembed"
                    if args.cross_encoder_model.startswith(fastembed_prefixes)
                    else "onnx"
                )
            if backend == "fastembed":
                scorer = FastEmbedCrossEncoder(
                    args.cross_encoder_model,
                    cache_path=args.rerank_cache,
                    cache_dir=args.model_cache,
                    threads=args.threads,
                )
            else:
                scorer = OnnxCrossEncoder(
                    args.cross_encoder_model,
                    cache_path=args.rerank_cache,
                    cache_dir=args.model_cache,
                    threads=args.threads,
                )
            contextual = ContextualReranker(
                scorer=scorer,
                base=CodeReranker(lexical),
                base_weight=args.cross_encoder_base_weight,
                additive_weight=args.cross_encoder_additive_weight,
                context_weight=args.context_bonus_weight,
            )
        llm_result = None
        if args.llm_rerank:
            if args.replay_only:
                inner = CodiEspReplayOnlyClient(
                    model=args.llm_model,
                    reasoning=args.llm_reasoning,
                )
            else:
                inner = LiteLlmClient(
                    model=args.llm_model,
                    max_tokens=args.llm_max_tokens,
                    reasoning=args.llm_reasoning,
                )
            cache_dir = args.llm_cache_dir or cache_dir_from_env()
            llm_client = make_cached_client(inner, cache_dir)
            llm_run_id = args.llm_run_id or default_llm_rerank_run_id(
                args.split, args.llm_model
            )
            llm_run_dir = (
                args.llm_run_dir
                if args.llm_run_dir is not None
                else Path("data/runs") / llm_run_id
            )
            llm_result = run_llm_rerank(
                cases,
                extractions,
                hybrid,
                llm_client,
                run_id=llm_run_id,
                split=args.split,
                pool_per_query=args.llm_pool_per_query,
                max_candidates=args.llm_max_candidates,
                workers=args.llm_workers,
                replay_only=args.replay_only,
                run_dir=llm_run_dir,
                force=args.force,
            )
            totals = llm_result.costs_payload.get("totals", {})
            logger.info(
                "LLM rerank calls=%s live=%s cache_hits=%s cost_eur=%s",
                totals.get("calls"),
                totals.get("live_calls"),
                totals.get("cache_hit_calls"),
                totals.get("cost_eur"),
            )
        report = run_hybrid_coding_ablation(
            cases,
            extractions,
            lexical,
            split=args.split,
            hybrid_retriever=hybrid,
            contextual_reranker=contextual,
            crosswalk=crosswalk,
            llm_rerank_result=llm_result,
            pool_size=args.pool,
            resamples=args.resamples,
            seed=args.seed,
            confidence=args.confidence,
        )
        out_dir = (
            args.out
            if args.out is not None
            else Path("data/reports") / f"codiesp-hybrid-{args.split}"
        )
        json_path, md_path = write_hybrid_coding_report(report, out_dir)
    except (
        DenseError,
        RerankError,
        LLMRerankError,
        ExtractionError,
        CacheError,
        ValueError,
        OSError,
    ) as error:
        logger.error("CodiEsp hybrid coding failed: %s", error)
        return 1
    print(render_hybrid_coding_markdown(report))
    logger.info("wrote %s and %s", json_path, md_path)
    return 0


def _run_codiesp_scorer(args: argparse.Namespace) -> int:
    """Fit the domain-agnostic coder scorer and report OOD AUC/Brier."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    if args.pool <= 0:
        logger.error("--pool must be positive")
        return 2
    if args.folds < 2:
        logger.error("--folds must be at least 2")
        return 2
    if args.limit is not None and args.limit < 1:
        logger.error("--limit must be positive")
        return 2
    try:
        terminology = load_artifact(args.index)
        lexical = CodeIndex(terminology)
        corpus = load_codiesp_corpus(
            args.archive,
            args.checksum_file,
            splits=(args.split,),
        )
    except (TerminologyError, CodiEspError) as error:
        logger.error("%s", error)
        return 1
    cases = list(corpus.for_split(args.split))
    if args.limit is not None:
        cases = cases[: args.limit]
    try:
        extractions, _grounding, _costs = load_diagnosis_run(args.from_run, cases)
    except (OSError, ValueError) as error:
        logger.error("could not load run %s: %s", args.from_run, error)
        return 1
    if not extractions:
        logger.error("no extractions found in %s", args.from_run)
        return 1
    try:
        dense: DenseIndex | None = None
        retriever: Any
        if args.no_dense:
            retriever = lexical
        else:
            dense_encoder = FastEmbedEncoder(
                args.dense_model,
                cache_dir=args.model_cache,
                threads=args.threads,
            )
            dense = DenseIndex.build(
                terminology,
                dense_encoder,
                cache_dir=args.embedding_cache,
            )
            retriever = HybridIndex(
                lexical,
                dense,
                lexical_weight=args.lexical_weight,
            )
        report = run_coder_scorer_evaluation(
            cases=cases,
            extractions=extractions,
            calibration_split_dir=args.calibration_split_dir,
            calibration_predictions=args.calibration_predictions,
            retriever=retriever,
            reranker=CodeReranker(lexical),
            dense=dense,
            rerank_run_dir=args.rerank_run_dir,
            consistency_run_dirs=args.consistency_run_dir,
            split=args.split,
            folds=args.folds,
            fold_seed=args.fold_seed,
            pool_size=args.pool,
        )
        out_dir = (
            args.out
            if args.out is not None
            else Path("data/reports") / f"codiesp-scorer-{args.split}"
        )
        json_path, md_path = write_coder_scorer_report(report, out_dir)
    except (DenseError, ValueError, OSError) as error:
        logger.error("CodiEsp coder scorer failed: %s", error)
        return 1
    print(render_coder_scorer_markdown(report))
    logger.info("wrote %s and %s", json_path, md_path)
    return 0


def _run_codiesp_recalibration(args: argparse.Namespace) -> int:
    """Run the trigger-driven CodiEsp-train refit and dev verification."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    if not CODER_MIN_TRAIN_NOTES <= args.train_notes <= CODER_MAX_TRAIN_NOTES:
        logger.error(
            "--train-notes must be between %d and %d",
            CODER_MIN_TRAIN_NOTES,
            CODER_MAX_TRAIN_NOTES,
        )
        return 2
    if not 0.0 < args.alpha < 1.0:
        logger.error("--alpha must be within (0, 1)")
        return 2
    if not 0.0 <= args.reviewer_error_rate < 1.0:
        logger.error("--reviewer-error-rate must be within [0, 1)")
        return 2
    if not 0.0 <= args.target_miss <= 1.0:
        logger.error("--target-miss must be within [0, 1]")
        return 2
    if args.pool <= 0:
        logger.error("--pool must be positive")
        return 2
    if args.folds < 2:
        logger.error("--folds must be at least 2")
        return 2
    try:
        trigger_config = RecalibrationTriggerConfig(
            min_ood_auc=args.trigger_min_auc,
            max_review_volume=args.trigger_max_review_volume,
            max_drift_alerts=args.trigger_max_drift_alerts,
        )
        trigger_metrics = RecalibrationTriggerMetrics(
            ood_auc=args.trigger_ood_auc,
            review_volume=args.trigger_review_volume,
            drift_alerts=args.trigger_drift_alerts,
        )
    except ValueError as error:
        logger.error("invalid trigger settings: %s", error)
        return 2
    try:
        terminology = load_artifact(args.index)
        lexical = CodeIndex(terminology)
        corpus = load_codiesp_corpus(
            args.archive,
            args.checksum_file,
            splits=CODIESP_SPLIT_ORDER,
        )
        cal_gt, cal_run, cal_predictions = load_run(
            args.calibration_split_dir,
            args.calibration_predictions,
        )
        base, _samples = calibration_and_samples(
            cal_gt,
            cal_run,
            cal_predictions,
            alpha=args.alpha,
        )
        dense: DenseIndex | None = None
        retriever: Any
        if args.no_dense:
            retriever = lexical
        else:
            dense_encoder = FastEmbedEncoder(
                args.dense_model,
                cache_dir=args.model_cache,
                threads=args.threads,
            )
            dense = DenseIndex.build(
                terminology,
                dense_encoder,
                cache_dir=args.embedding_cache,
            )
            retriever = HybridIndex(
                lexical,
                dense,
                lexical_weight=args.lexical_weight,
            )
        report, package = run_recalibration(
            corpus=corpus,
            split=args.split,
            index=lexical,
            retriever=retriever,
            reranker=CodeReranker(lexical),
            dense=dense,
            pool_size=args.pool,
            quality_threshold=base.quality_threshold,
            train_notes=args.train_notes,
            train_seed=args.train_seed,
            alpha=args.alpha,
            reviewer_error_rate=args.reviewer_error_rate,
            target_critical_miss=args.target_miss,
            folds=args.folds,
            fold_seed=args.fold_seed,
            trigger_config=trigger_config,
            trigger_metrics=trigger_metrics,
        )
        if package is not None and not args.no_register:
            registry = CoderModelRegistry(
                tracking_uri=args.tracking_uri,
                model_name=args.model_name,
                experiment=args.experiment,
            )
            loaded = registry.register(package, alias=CANDIDATE_ALIAS)
            alias = CANDIDATE_ALIAS
            if not args.no_promote:
                registry.promote(loaded.version, alias=PRODUCTION_ALIAS)
                alias = PRODUCTION_ALIAS
            report = report.model_copy(
                update={
                    "registry": RegistryInfo(
                        model_name=registry.model_name,
                        version=loaded.version,
                        alias=alias,
                        package_sha256=loaded.package_sha256,
                        run_id=loaded.run_id,
                        source=loaded.source,
                    )
                }
            )
        out_dir = (
            args.out
            if args.out is not None
            else Path("data/reports") / f"codiesp-recalibrate-{args.split}"
        )
        json_path, md_path = write_recalibration_report(report, out_dir)
    except (
        DenseError,
        TerminologyError,
        CodiEspError,
        ConformalError,
        HarnessError,
        PredictionError,
        CoderRegistryError,
        ValueError,
        OSError,
    ) as error:
        logger.error("CodiEsp recalibration failed: %s", error)
        return 1
    print(render_recalibration_markdown(report))
    logger.info("wrote %s and %s", json_path, md_path)
    return 0


def _run_head_to_head(args: argparse.Namespace) -> int:
    """Assemble and write the V2 vs V1 head-to-head benchmark."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    if args.resamples <= 0:
        logger.error("--resamples must be positive")
        return 2
    if not 0.0 < args.confidence < 1.0:
        logger.error("--confidence must be within (0, 1)")
        return 2
    if not 0.0 <= args.target_miss <= 1.0:
        logger.error("--target-miss must be within [0, 1]")
        return 2
    required = [
        args.v1_run,
        args.v2_run,
        args.v2_rerank_run,
        args.train_run,
        args.train_rerank_run,
        args.synthetic_v1_run,
        args.synthetic_prose_run,
    ]
    if args.replay_only:
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            logger.error(
                "replay-only benchmark is missing required artifacts: %s",
                ", ".join(missing),
            )
            return 1
    if (
        args.build_prose_split
        and not (args.synthetic_prose_split_dir / "manifest.json").is_file()
    ):
        try:
            build_prose_mirror_split(
                args.synthetic_split_dir,
                args.synthetic_prose_split_dir,
                force=True,
            )
        except (OSError, ValueError) as error:
            logger.error("could not build the prose split: %s", error)
            return 1
    try:
        terminology = load_artifact(args.index)
        lexical = CodeIndex(terminology)
        corpus = load_codiesp_corpus(
            args.archive,
            args.checksum_file,
            splits=CODIESP_SPLIT_ORDER,
        )
        crosswalk = load_crosswalk(terminology)
        dense: DenseIndex | None = None
        retriever: Any
        if args.no_dense:
            retriever = lexical
        else:
            dense_encoder = FastEmbedEncoder(
                args.dense_model,
                cache_dir=args.model_cache,
                threads=args.threads,
            )
            dense = DenseIndex.build(
                terminology,
                dense_encoder,
                cache_dir=args.embedding_cache,
            )
            retriever = HybridIndex(
                lexical,
                dense,
                lexical_weight=args.lexical_weight,
            )
        codiesp = run_codiesp_head_to_head(
            corpus=corpus,
            split=args.split,
            index=lexical,
            hybrid=retriever,
            dense=dense,
            crosswalk=crosswalk,
            v1_run=args.v1_run,
            v1_cost_run=args.v1_cost_run,
            v2_run=args.v2_run,
            v2_rerank_run=args.v2_rerank_run,
            train_run=args.train_run,
            train_rerank_run=args.train_rerank_run,
            calibration_split_dir=args.calibration_split_dir,
            calibration_predictions=args.calibration_predictions,
            train_notes=args.train_notes,
            train_seed=args.train_seed,
            resamples=args.resamples,
            seed=args.seed,
            confidence=args.confidence,
            target_critical_miss=args.target_miss,
        )
        synthetic = run_synthetic_head_to_head(
            synthetic_split_dir=args.synthetic_split_dir,
            synthetic_prose_split_dir=(
                args.synthetic_prose_split_dir
                if (args.synthetic_prose_split_dir / "manifest.json").is_file()
                else None
            ),
            v1_run=args.synthetic_v1_run,
            v1_cost_run=args.synthetic_v1_cost_run,
            prose_run=(
                args.synthetic_prose_run
                if (args.synthetic_prose_run / "manifest.json").is_file()
                else None
            ),
            calibration_split_dir=args.calibration_split_dir,
            calibration_predictions=args.calibration_predictions,
            resamples=args.resamples,
            seed=args.seed,
            confidence=args.confidence,
        )
        report = HeadToHeadReport(
            created=datetime.now(UTC).isoformat(timespec="seconds"),
            resamples=args.resamples,
            seed=args.seed,
            confidence=args.confidence,
            target_critical_miss=args.target_miss,
            codiesp=codiesp,
            synthetic=synthetic,
        )
        out_dir = (
            args.out
            if args.out is not None
            else Path("data/reports") / f"head-to-head-{args.split}"
        )
        json_path, md_path = write_head_to_head_report(
            report,
            out_dir,
            markdown_path=args.markdown,
        )
        if args.figure is not None:
            args.figure.parent.mkdir(parents=True, exist_ok=True)
            args.figure.write_text(
                render_codesp_pareto_svg(report.codiesp),
                encoding="utf-8",
            )
    except (
        DenseError,
        CrosswalkError,
        CodiEspError,
        TerminologyError,
        HeadToHeadError,
        ValueError,
        OSError,
    ) as error:
        logger.error("head-to-head benchmark failed: %s", error)
        return 1
    print(render_head_to_head_markdown(report))
    logger.info("wrote %s and %s", json_path, md_path)
    if args.markdown is not None:
        logger.info("wrote documentation report %s", args.markdown)
    if args.figure is not None:
        logger.info("wrote Pareto figure %s", args.figure)
    return 0


def _run_review(args: argparse.Namespace) -> int:
    """Build a review queue, collect verdicts and write the review artifacts."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    review_id = args.review_id or f"review-{args.document.stem}"
    try:
        text = load_document(args.document)
        extraction = load_extraction(args.extraction)
        calibration = load_calibration(args.calibration)
        queue = build_queue(text, extraction, calibration)
        if args.decisions is not None:
            decisions = load_decisions(args.decisions)
        elif not queue.escalated:
            decisions = ()
        elif sys.stdin.isatty():
            decisions = _collect_decisions(queue, text)
            if decisions is None:
                logger.info("review aborted; nothing written")
                return 1
        else:
            logger.error(
                "stdin is not a terminal; pass --decisions FILE with one verdict "
                "per escalated field"
            )
            return 1
        review = apply_decisions(
            queue,
            decisions,
            text,
            reviewer=args.reviewer,
            review_id=review_id,
        )
        out_dir = args.out if args.out is not None else Path("data/reviews") / review_id
        json_path, markdown_path = write_review(review, out_dir, force=args.force)
    except ReviewError as exc:
        logger.error("%s", exc)
        return 1

    summary = review.summary
    logger.info(
        "reviewed %s: %d/%d fields escalated (%s), %d critical; "
        "%d accepted, %d edited, %d rejected",
        review.document_id,
        summary.escalated,
        summary.fields,
        "n/a" if summary.review_volume is None else f"{summary.review_volume:.1%}",
        summary.critical_escalated,
        summary.accepted,
        summary.edited,
        summary.rejected,
    )
    logger.info("wrote %s and %s", json_path, markdown_path)
    return 0


def _run_bundle(args: argparse.Namespace) -> int:
    """Dispatch the pipeline-bundle subcommands."""
    logging.basicConfig(level=args.log_level, format="%(message)s")
    if args.bundle_command == "package":
        return _bundle_package(args)
    if args.bundle_command == "register":
        return _bundle_register(args)
    if args.bundle_command == "promote":
        return _bundle_promote(args, args.version)
    if args.bundle_command == "rollback":
        return _bundle_promote(args, args.to)
    if args.bundle_command == "show":
        return _bundle_show(args)
    logger.error(
        "choose a bundle subcommand: package, register, promote, rollback or show"
    )
    return 2


def _bundle_registry(args: argparse.Namespace) -> BundleRegistry:
    """Build the registry from the command's store options."""
    return BundleRegistry(
        tracking_uri=args.tracking_uri,
        model_name=args.model_name,
        experiment=args.experiment or DEFAULT_BUNDLE_EXPERIMENT,
    )


def _bundle_package(args: argparse.Namespace) -> int:
    """Write a sealed bundle from a calibration and the terminology manifest."""
    try:
        calibration = read_calibration(args.calibration)
        terminology_sha = read_terminology_sha(args.terminology_manifest)
        model_id = args.model or os.environ.get("CDI_MODEL") or DEFAULT_MODEL
        bundle = build_bundle(
            calibration,
            model_id=model_id,
            terminology_sha=terminology_sha,
        )
        path = write_bundle(bundle, args.out)
    except BundleError as exc:
        logger.error("%s", exc)
        return 1
    logger.info("wrote %s", path)
    logger.info(
        "model %s · schema %s · terminology %s · bundle sha256 %s",
        bundle.model_id,
        bundle.schema_version,
        bundle.terminology_sha,
        bundle_digest(bundle),
    )
    return 0


def _bundle_register(args: argparse.Namespace) -> int:
    """Register a bundle file as the next immutable model version."""
    try:
        artifact = read_bundle(args.bundle)
        registry = _bundle_registry(args)
        loaded = registry.register(artifact.bundle, alias=args.alias)
    except BundleError as exc:
        logger.error("%s", exc)
        return 1
    logger.info(
        "registered %s v%s (sha256 %s) from %s",
        registry.model_name,
        loaded.version,
        loaded.bundle_sha256,
        args.bundle,
    )
    logger.info("alias @%s now points at v%s", loaded.alias, loaded.version)
    return 0


def _bundle_promote(args: argparse.Namespace, version: str) -> int:
    """Move an alias to one version; promotion and rollback share this path."""
    try:
        registry = _bundle_registry(args)
        moved = registry.promote(version, alias=args.alias)
    except BundleError as exc:
        logger.error("%s", exc)
        return 1
    logger.info("@%s -> %s v%s", args.alias, registry.model_name, moved)
    return 0


def _bundle_show(args: argparse.Namespace) -> int:
    """Print the bundle an alias resolves to and its registry version."""
    try:
        loaded = _bundle_registry(args).load(args.alias)
    except BundleError as exc:
        logger.error("%s", exc)
        return 1
    payload = {
        "alias": loaded.alias,
        "bundle_version": loaded.bundle_version,
        "bundle_sha256": loaded.bundle_sha256,
        "source": loaded.source,
        "bundle": loaded.bundle.model_dump(mode="json"),
    }
    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


def _collect_decisions(
    queue: ReviewQueue,
    text: str,
) -> tuple[DecisionInput, ...] | None:
    """Ask the reviewer for one verdict per escalated field.

    Returns:
        The decisions, or ``None`` when the reviewer quits.
    """
    decisions: list[DecisionInput] = []
    total = len(queue.escalated)
    for position, item in enumerate(queue.escalated, start=1):
        _print_review_item(item, position, total)
        while True:
            try:
                choice = (
                    input("  verdict [a]ccept / [e]dit / [r]eject / [q]uit: ")
                    .strip()
                    .lower()
                )
                if choice in {"q", "quit"}:
                    return None
                if choice in {"a", "accept"}:
                    action = ReviewAction.ACCEPT
                elif choice in {"e", "edit"}:
                    action = ReviewAction.EDIT
                elif choice in {"r", "reject"}:
                    action = ReviewAction.REJECT
                else:
                    print("  choose a, e, r or q")
                    continue
                decision = _read_decision(item, action)
                if (
                    decision.action is ReviewAction.EDIT
                    and decision.presence is not Presence.ABSENT
                ):
                    quote = (
                        decision.evidence
                        if isinstance(decision.evidence, str)
                        else decision.value
                    )
                    if quote is not None:
                        occurrences = text.count(quote)
                        if occurrences == 0:
                            raise ValueError(
                                f"{quote!r} is not in the document; retype the "
                                "printed evidence quote"
                            )
                        if occurrences > 1:
                            raise ValueError(
                                f"{quote!r} appears {occurrences} times; type a "
                                "longer unique quote"
                            )
            except (EOFError, KeyboardInterrupt):
                return None
            except ValueError as exc:
                print(f"  {exc}")
                continue
            decisions.append(decision)
            break
    return tuple(decisions)


def _read_decision(item: ReviewItem, action: ReviewAction) -> DecisionInput:
    """Read the correction fields of an edit and build one decision."""
    if action is not ReviewAction.EDIT:
        return DecisionInput(
            resource_type=item.claim.resource_type,
            field_path=item.claim.field_path,
            occurrence_index=item.claim.occurrence_index,
            action=action,
        )

    raw_presence = (
        input("  presence [p]resent / [n]egated / [a]bsent (default p): ")
        .strip()
        .lower()
    )
    presence = {
        "": Presence.PRESENT,
        "p": Presence.PRESENT,
        "present": Presence.PRESENT,
        "n": Presence.NEGATED,
        "negated": Presence.NEGATED,
        "a": Presence.ABSENT,
        "absent": Presence.ABSENT,
    }.get(raw_presence)
    if presence is None:
        raise ValueError("presence must be p, n or a")

    value = None
    evidence = None
    if presence is not Presence.ABSENT:
        value = input("  corrected value: ").strip()
        evidence = (
            input(
                "  evidence quote (blank = search the value in the document): "
            ).strip()
            or None
        )
    note = input("  note (optional): ").strip() or None
    return DecisionInput(
        resource_type=item.claim.resource_type,
        field_path=item.claim.field_path,
        occurrence_index=item.claim.occurrence_index,
        action=action,
        presence=presence,
        value=value,
        evidence=evidence,
        note=note,
    )


def _print_review_item(item: ReviewItem, position: int, total: int) -> None:
    """Print one escalated field for a human reviewer."""
    claim = item.claim
    print()
    print(
        f"[{position}/{total}] {claim.resource_type.value}.{claim.field_path}"
        f"[{claim.occurrence_index}]  {item.criticality.value}, "
        f"{item.quality.value} quality"
    )
    value = "none" if claim.value is None else claim.value
    print(f"  claim: {claim.presence.value}: {value}")
    if claim.evidence is not None:
        print(
            f'  evidence: "{claim.evidence.text}" '
            f"[{claim.evidence.start}:{claim.evidence.end}]"
        )
    threshold = "uncalibrated" if item.threshold is None else f"{item.threshold:.3f}"
    print(f"  score {item.score:.3f} > threshold {threshold}")


def _warn_if_golden_split(split_dir: Path) -> None:
    """Warn when a read-only measurement runs on the golden split.

    ``eval coding`` never gates and never writes, so golden is technically
    safe to read. It is still reported once, at the end, by rule (AGENTS.md):
    a warning here keeps an accidental golden number out of the docs.
    """
    if any(part.casefold() == "golden" for part in split_dir.parts):
        logger.warning(
            "%s is the golden split; its numbers are reported once, at the end, "
            "and are never gated. Iterate on dev.",
            split_dir,
        )


def _track(
    report: EvalReport,
    artifacts: Sequence[Path],
    args: argparse.Namespace,
) -> None:
    """Log a scored report to MLflow unless tracking is disabled.

    Tracking is lineage, not the product: a failure is logged and the eval
    keeps its exit status, because the report is already on disk. Pass
    ``--no-track`` to skip the store entirely.

    Args:
        report: The scored report.
        artifacts: The report files to store with the run.
        args: Parsed CLI arguments carrying the tracking options.
    """
    if getattr(args, "track", None) is False:
        logger.info("MLflow tracking disabled (--no-track)")
        return
    try:
        target = resolve_target(
            tracking_uri=getattr(args, "tracking_uri", None),
            experiment=getattr(args, "experiment", None),
        )
        mlflow_run_id = track_report(report, artifacts, target=target)
    except (TrackingError, OSError) as exc:
        logger.error("MLflow tracking failed: %s", exc)
        return
    logger.info(
        "tracked %s in %s (experiment %s) -> run %s",
        report.run_id,
        target.tracking_uri,
        target.experiment,
        mlflow_run_id,
    )


def _format_rate(value: float | None) -> str:
    """Render a 0–1 rate for the CLI summary."""
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``eval`` command.

    Args:
        argv: Arguments to parse. Defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    # Provider keys live in the gitignored .env; load it before any client
    # checks for a key. An exported variable still wins, because load_dotenv
    # does not override, so CI and one-off overrides keep working. The search
    # starts at the working directory, which is how `uv run eval` finds the
    # project's file from a subdirectory too.
    load_dotenv(find_dotenv(usecwd=True))
    args = sys.argv[1:] if argv is None else list(argv)
    parser = build_parser()
    if not args:
        parser.print_help()
        return 0
    parsed = parser.parse_args(args)
    if parsed.baseline is not None:
        if parsed.command is not None:
            parser.error(
                "--baseline runs a whole baseline and cannot be combined with "
                f"the {parsed.command!r} subcommand; drop one of the two"
            )
        return _run_baseline(parsed)
    if parsed.command == "splits":
        return _run_splits(parsed)
    if parsed.command == "extract":
        return _run_extract(parsed)
    if parsed.command == "score":
        return _run_score(parsed)
    if parsed.command == "local-compare":
        return _run_local_compare(parsed)
    if parsed.command == "blind-review":
        return _run_blind_review(parsed)
    if parsed.command == "conformal":
        return _run_conformal(parsed)
    if parsed.command == "golden":
        return _run_golden(parsed)
    if parsed.command == "gate":
        return _run_gate(parsed)
    if parsed.command == "submit":
        return _run_submit(parsed)
    if parsed.command == "leaderboard":
        return _run_leaderboard(parsed)
    if parsed.command == "pareto":
        return _run_pareto(parsed)
    if parsed.command == "ablation":
        return _run_ablation(parsed)
    if parsed.command == "aci":
        return _run_aci(parsed)
    if parsed.command == "coding":
        return _run_coding(parsed)
    if parsed.command == "codiesp":
        return _run_codesp(parsed)
    if parsed.command == "codiesp-llm":
        return _run_codesp_llm(parsed)
    if parsed.command == "codiesp-hybrid":
        return _run_codiesp_hybrid(parsed)
    if parsed.command == "codiesp-scorer":
        return _run_codiesp_scorer(parsed)
    if parsed.command == "codiesp-recalibrate":
        return _run_codiesp_recalibration(parsed)
    if parsed.command in {"head-to-head", "v2-benchmark"}:
        return _run_head_to_head(parsed)
    if parsed.command == "review":
        return _run_review(parsed)
    if parsed.command == "bundle":
        return _run_bundle(parsed)
    parser.print_help()
    return 0
