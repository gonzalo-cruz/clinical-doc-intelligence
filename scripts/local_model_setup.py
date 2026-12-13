"""Measure a self-hosted model on one document (FR-03).

Runs the project's real extraction prompt and schema against an
OpenAI-compatible server (vLLM), and prints a JSON report with the GPU, peak
VRAM, quantization, context, model load time, tokens and output tokens per
second. One document from the committed replay fixture is enough for the setup
check; the full split run is FR-04.

The model id uses LiteLLM's ``hosted_vllm/`` prefix and reads the server from
``HOSTED_VLLM_API_BASE`` / ``HOSTED_VLLM_API_KEY`` (or ``--api-base`` /
``--api-key``). ``--local-schema`` is always on here: the server's guided
decoder needs standard JSON Schema, not OpenAPI's ``nullable``.

Usage:
    HOSTED_VLLM_API_BASE=http://127.0.0.1:8000/v1 \
    HOSTED_VLLM_API_KEY=local \
    uv run python scripts/local_model_setup.py \
        --model hosted_vllm/qwen2.5-7b-instruct-awq \
        --quant awq-4bit --context 8192 --load-seconds 95
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from cdi.eval.local_model import (
    LocalRunReport,
    PortableSchemaClient,
    VramSampler,
    fetch_vllm_generation_throughput,
    load_fixture_document,
    measure_local_document,
)
from cdi.extract import Language
from cdi.extract.llm import (
    SCHEMA_NAME,
    CompletionClient,
    ExtractionError,
    LiteLlmClient,
    build_messages,
    extraction_json_schema,
)

DEFAULT_FIXTURE = Path("evals/replay/fixture.json")

logger = logging.getLogger("cdi.eval.local_model")


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Run one document through the extraction prompt against a "
            "self-hosted OpenAI-compatible server and report hardware and "
            "throughput."
        ),
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        default=DEFAULT_FIXTURE,
        help=f"Replay fixture with note text (default {DEFAULT_FIXTURE}).",
    )
    parser.add_argument(
        "--document-id",
        default=None,
        help="Fixture document id; defaults to the first Spanish note.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "LiteLLM model id such as hosted_vllm/<served-name>; defaults to "
            "$CDI_MODEL."
        ),
    )
    parser.add_argument(
        "--quant",
        default="unknown",
        help="Quantization label recorded in the report (default unknown).",
    )
    parser.add_argument(
        "--context",
        dest="context_tokens",
        type=int,
        default=8192,
        help="Context window the server was started with (default 8192).",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=None,
        help="Fraction of VRAM the server reserved, recorded with the peak.",
    )
    parser.add_argument(
        "--load-seconds",
        type=float,
        default=None,
        help="Model load time measured by the caller, when available.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Per-call timeout in seconds (default 600).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="Output token cap (default 4096).",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help=(
            "Skip the discarded first call. The warm-up pays grammar and "
            "kernel compilation once so it does not deflate the measured rate."
        ),
    )
    parser.add_argument(
        "--api-base",
        default=None,
        help="Server base URL; sets HOSTED_VLLM_API_BASE for the call.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Server key; sets HOSTED_VLLM_API_KEY for the call.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Also write the JSON report to this path.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default INFO).",
    )
    return parser


def run(args: argparse.Namespace) -> LocalRunReport:
    """Run the measurement described by ``args``."""
    if args.api_base:
        os.environ["HOSTED_VLLM_API_BASE"] = args.api_base
    if args.api_key:
        os.environ["HOSTED_VLLM_API_KEY"] = args.api_key
    # The local model has no entry in LiteLLM's price map; the failed price
    # lookup prints a provider banner to stdout that would land above the JSON.
    import litellm

    litellm.suppress_debug_info = True
    document_id, text, language = load_fixture_document(
        args.fixture,
        document_id=args.document_id,
    )
    client = PortableSchemaClient(
        LiteLlmClient(
            model=args.model or "",
            max_tokens=args.max_tokens,
            timeout=args.timeout,
        )
    )
    if not args.no_warmup:
        warm_up(client, text=text, language=language)
    report = measure_local_document(
        document_id=document_id,
        language=language,
        text=text,
        client=client,
        quant=args.quant,
        context_tokens=args.context_tokens,
        load_seconds=args.load_seconds,
        gpu_memory_utilization=args.gpu_memory_utilization,
        sampler=VramSampler(),
    )
    api_base = os.environ.get("HOSTED_VLLM_API_BASE", "")
    server_rate = fetch_vllm_generation_throughput(api_base) if api_base else None
    if server_rate is None:
        return report
    return report.model_copy(
        update={"server_generation_tokens_per_second": server_rate}
    )


def warm_up(client: CompletionClient, *, text: str, language: Language) -> None:
    """Send one discarded call so the measured call excludes warm-up cost.

    The first request pays grammar compilation and CUDA graph capture, which
    would otherwise be charged to the single measured document. Its usage stays
    on the ledger but outside the measured window, so the report says what one
    steady-state call costs, not what the first call costs.
    """
    try:
        client.complete(
            messages=build_messages(text, language),
            response_schema=extraction_json_schema(),
            schema_name=SCHEMA_NAME,
        )
    except ExtractionError as exc:
        logger.warning("warm-up call failed: %s", exc)


def main(argv: list[str] | None = None) -> int:
    """Measure one document and print the JSON report.

    Returns:
        ``0`` when a provider call completed (even if the extraction failed
        validation), ``2`` when the call did not complete.
    """
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(message)s")
    try:
        report = run(args)
    except (OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 2
    payload = json.dumps(report.model_dump(mode="json"), indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    logger.info(
        "model %s · quant %s · context %s · load %s",
        report.model,
        report.quant,
        report.context_tokens,
        _seconds(report.load_seconds),
    )
    logger.info(
        "call %s · %s prompt + %s completion tokens · %s output tok/s",
        _seconds(report.call_seconds),
        report.prompt_tokens,
        report.completion_tokens,
        _rate(report.output_tokens_per_second),
    )
    logger.info(
        "gpu %s · peak VRAM %s / %s MiB",
        report.gpu.name if report.gpu else "none",
        report.vram_peak_mb,
        report.vram_total_mb,
    )
    logger.info(
        "extraction %s · %d fields%s",
        "valid" if report.valid else "invalid",
        report.fields,
        f" · {report.error}" if report.error else "",
    )
    return 0 if report.completed else 2


def _seconds(value: float | None) -> str:
    """Render an optional duration for the log line."""
    return "unknown" if value is None else f"{value:.1f}s"


def _rate(value: float | None) -> str:
    """Render an optional token rate for the log line."""
    return "unknown" if value is None else f"{value:.1f}"


if __name__ == "__main__":
    sys.exit(main())
