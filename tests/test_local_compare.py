"""Tests for the FR-05 local-vs-frontier comparison report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cdi.degrade import DegradationConfig
from cdi.eval.cli import build_parser, main
from cdi.eval.local_compare import (
    ComparisonError,
    HardwareProfile,
    build_comparison,
    classify_failure,
    load_hardware,
    measure_run,
    percentile,
    render_markdown,
)

HASH = "a" * 64


def _write_split(tmp_path: Path, ids: tuple[str, ...] = ("syn-es-1",)) -> Path:
    """Write a minimal dev split manifest."""
    split_dir = tmp_path / "split"
    split_dir.mkdir()
    payload = {
        "split": "dev",
        "document_type": "Discharge Summary",
        "generator": "synthea",
        "generator_version": "1.5.0",
        "seed": 1,
        "split_seed": 1,
        "render_seed": 1,
        "degradation_seed": 7,
        "languages": ["es"],
        "degradation": DegradationConfig(seed=7).model_dump(mode="json"),
        "patient_ids": [f"p{index}" for index in range(len(ids))],
        "documents": [
            {
                "document_id": document_id,
                "patient_id": f"p{index}",
                "language": "es",
                "render_seed": 1,
                "clean_sha256": HASH,
                "degraded_sha256": HASH,
                "ground_truth_sha256": HASH,
                "clean_fields_sha256": HASH,
                "degraded_fields_sha256": HASH,
                "artifact": f"documents/{document_id}.json",
                "transforms": [
                    {
                        "kind": "abbreviation",
                        "text_class": "lexical",
                        "start": 0,
                        "end": 1,
                        "original": "x",
                        "replacement": "y",
                        "target": None,
                    }
                ],
            }
            for index, document_id in enumerate(ids)
        ],
    }
    (split_dir / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    return split_dir


def _write_run(
    tmp_path: Path,
    *,
    run_id: str,
    predicted: tuple[str, ...],
    failures: list[dict[str, str]],
    cost_eur: float | None,
    token_rate: bool = True,
    contract_prompt: str = "v1",
) -> Path:
    """Write a minimal prediction run with all FR-05 artifacts."""
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    manifest = {
        "run_id": run_id,
        "split": "dev",
        "regime": "sampling",
        "predictor": f"litellm:{run_id}",
        "variants": ["clean", "degraded"],
        "metadata": {
            "model": run_id,
            "prompt_version": contract_prompt,
            "extractor": "llm-v0",
            "max_retries": "2",
            "self_correction": "on",
        },
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for variant in ("clean", "degraded"):
        (run_dir / variant).mkdir()
    for document_id, variant in predicted:
        (run_dir / variant / f"{document_id}.json").write_text("{}", encoding="utf-8")
    validity = {
        "documents": len(predicted) + len(failures),
        "valid": len(predicted),
        "failures": failures,
    }
    (run_dir / "schema_validity.json").write_text(
        json.dumps(validity), encoding="utf-8"
    )
    (run_dir / "corrections.json").write_text(
        json.dumps(
            {
                "cost": {
                    "calls": len(predicted) + len(failures),
                    "retry_calls": len(failures),
                    "elapsed_seconds": 10.0,
                }
            }
        ),
        encoding="utf-8",
    )
    totals: dict[str, Any] = {
        "calls": 3,
        "live_calls": 2,
        "cache_hit_calls": 1,
        "failed_calls": 1,
        "prompt_tokens": 300,
        "completion_tokens": 1200,
        "tokens_complete": token_rate,
        "cost_eur": cost_eur,
        "milliseconds": 6000.0,
    }
    costs = {"currency": "EUR", "eur_per_usd": 0.92, "totals": totals, "calls": []}
    (run_dir / "costs.json").write_text(json.dumps(costs), encoding="utf-8")
    spans = [
        {
            "document_id": "syn-es-1",
            "variant": "clean",
            "cache_hit": False,
            "spans": [
                {
                    "kind": "document",
                    "document_id": "syn-es-1",
                    "variant": "clean",
                    "started_at": "2026-12-14T10:00:00+00:00",
                    "duration_ms": 10000.0,
                    "cache_hit": False,
                },
                {
                    "kind": "llm_call",
                    "duration_ms": 6000.0,
                    "cache_hit": False,
                },
            ],
        },
        {
            "document_id": "syn-es-1",
            "variant": "degraded",
            "cache_hit": True,
            "spans": [
                {
                    "kind": "document",
                    "document_id": "syn-es-1",
                    "variant": "degraded",
                    "started_at": "2026-12-14T10:00:10+00:00",
                    "duration_ms": 90000.0,
                    "cache_hit": True,
                },
                {
                    "kind": "llm_call",
                    "duration_ms": 0.0,
                    "cache_hit": True,
                },
            ],
        },
    ]
    traces = {"traces": spans}
    (run_dir / "traces.json").write_text(json.dumps(traces), encoding="utf-8")
    return run_dir


def test_percentile_interpolates_and_rejects_bad_fraction() -> None:
    """p95 is reproducible by hand from the sorted samples."""
    values = [10.0, 20.0, 30.0, 40.0]
    assert percentile(values, 0.50) == 25.0
    assert percentile(values, 0.95) == pytest.approx(38.5)
    assert percentile([], 0.95) is None
    with pytest.raises(ValueError):
        percentile(values, 1.5)


def test_classify_failure_maps_the_known_reason_families() -> None:
    """Failure categories stay stable across the two runs."""
    assert classify_failure("field 3 (Condition.code) has no evidence in the note") == (
        "grounding"
    )
    assert (
        classify_failure(
            "MedicationRequest[1].dosageInstruction.timing: 'x' is not canonical timing"
        )
        == "invalid canonical value"
    )
    assert classify_failure("response is not valid JSON: bad") == "invalid JSON"
    assert classify_failure("hosted call failed: boom") == "provider call failed"
    assert classify_failure("something new") == "other validation"


def test_hardware_profile_validates_the_recorded_fields(tmp_path: Path) -> None:
    """The hardware artifact is read as a strict profile."""
    path = tmp_path / "hardware.json"
    path.write_text(
        json.dumps(
            {
                "gpu": "NVIDIA A100",
                "quantization": "4-bit AWQ",
                "vram_total_mb": 40960,
                "vram_peak_mb": 12288,
                "gpu_memory_utilization": 0.3,
                "context_tokens": 8192,
                "concurrency": 8,
            }
        ),
        encoding="utf-8",
    )
    hardware = load_hardware(path)
    assert hardware.gpu == "NVIDIA A100"
    assert hardware.vram_peak_mb == 12288

    path.write_text(json.dumps({"gpu": "x"}), encoding="utf-8")
    with pytest.raises(ComparisonError):
        load_hardware(path)


def test_measure_run_uses_ledger_cost_and_excludes_cache_hit_latency(
    tmp_path: Path,
) -> None:
    """Frontier cost/throughput/p95 come from live rows only."""
    run_dir = _write_run(
        tmp_path,
        run_id="frontier",
        predicted=(("syn-es-1", "clean"),),
        failures=[
            {
                "document_id": "syn-es-1",
                "variant": "degraded",
                "reason": "field 1 (Condition.code) has no evidence in the note",
            }
        ],
        cost_eur=0.5,
    )

    profile = measure_run(run_dir)

    assert profile.documents_expected == 2
    assert profile.documents_valid == 1
    assert profile.documents_failed == 1
    assert profile.valid_rate == 0.5
    assert profile.total_cost_eur == 0.5
    assert profile.euros_per_document == 0.25
    assert profile.cost_basis == "provider_ledger"
    assert profile.measured_documents == 1
    assert profile.document_latency_p95_ms == 10000.0
    assert profile.call_latency_p95_ms == 6000.0
    assert profile.output_tokens_per_second == pytest.approx(1200 / 6.0)
    assert profile.wall_seconds == pytest.approx(100.0)
    assert profile.failure_categories[0].category == "grounding"


def test_measure_run_amortizes_gpu_wall_time_when_cost_is_unpriced(
    tmp_path: Path,
) -> None:
    """A self-hosted run prices its wall time at the stated hourly rate."""
    run_dir = _write_run(
        tmp_path,
        run_id="local",
        predicted=(("syn-es-1", "clean"),),
        failures=[],
        cost_eur=None,
    )

    profile = measure_run(run_dir, gpu_eur_per_hour=3.0)

    assert profile.cost_basis == "amortized_gpu"
    # Envelope is 100 s over the one attempted document at €3/h.
    assert profile.total_cost_eur == pytest.approx(100.0 / 3600.0 * 3.0)
    assert profile.euros_per_document == pytest.approx(100.0 / 3600.0 * 3.0)


def test_build_comparison_checks_contract_and_renders_the_acceptance_rows(
    tmp_path: Path,
) -> None:
    """The comparison report carries same-docs/prompts, cost, p95 and tokens/s."""
    split_dir = _write_split(tmp_path)
    local = _write_run(
        tmp_path,
        run_id="local",
        predicted=(("syn-es-1", "clean"),),
        failures=[
            {
                "document_id": "syn-es-1",
                "variant": "degraded",
                "reason": "field 1 (Condition.code) has no evidence in the note",
            }
        ],
        cost_eur=None,
    )
    frontier = _write_run(
        tmp_path,
        run_id="frontier",
        predicted=(("syn-es-1", "clean"), ("syn-es-1", "degraded")),
        failures=[],
        cost_eur=0.4,
    )
    hardware = HardwareProfile(
        gpu="NVIDIA A100",
        quantization="4-bit AWQ",
        vram_total_mb=40960,
        vram_peak_mb=12288,
        gpu_memory_utilization=0.3,
        context_tokens=8192,
        concurrency=8,
    )

    report = build_comparison(
        split_dir,
        local,
        frontier,
        hardware=hardware,
        gpu_eur_per_hour=3.0,
        include_quality=False,
    )

    assert report.comparable is True
    assert report.contract["matches"] is True
    assert report.local.cost_basis == "amortized_gpu"
    assert report.frontier.cost_basis == "provider_ledger"
    assert report.degradation_classes[0].text_class == "clean"
    markdown = render_markdown(report)
    assert "Same documents and prompts: PASS" in markdown
    assert "p95 document latency (live)" in markdown
    assert "Output tokens/s (live calls)" in markdown
    assert "€ / document" in markdown
    assert "4-bit AWQ" in markdown


def test_build_comparison_flags_a_prompt_mismatch(tmp_path: Path) -> None:
    """Different prompts make the two runs incomparable."""
    split_dir = _write_split(tmp_path)
    local = _write_run(
        tmp_path,
        run_id="local",
        predicted=(("syn-es-1", "clean"), ("syn-es-1", "degraded")),
        failures=[],
        cost_eur=None,
        contract_prompt="v2",
    )
    frontier = _write_run(
        tmp_path,
        run_id="frontier",
        predicted=(("syn-es-1", "clean"), ("syn-es-1", "degraded")),
        failures=[],
        cost_eur=0.4,
    )

    report = build_comparison(split_dir, local, frontier, include_quality=False)

    assert report.comparable is False
    assert report.contract["matches"] is False
    assert "Same documents and prompts: FAIL" in render_markdown(report)


def test_local_compare_command_writes_both_reports(tmp_path: Path) -> None:
    """The CLI wires the comparison and returns non-zero only when incomparable."""
    split_dir = _write_split(tmp_path)
    local = _write_run(
        tmp_path,
        run_id="local",
        predicted=(("syn-es-1", "clean"), ("syn-es-1", "degraded")),
        failures=[],
        cost_eur=None,
    )
    frontier = _write_run(
        tmp_path,
        run_id="frontier",
        predicted=(("syn-es-1", "clean"), ("syn-es-1", "degraded")),
        failures=[],
        cost_eur=0.4,
    )
    hardware_path = tmp_path / "hardware.json"
    hardware_path.write_text(
        json.dumps(
            {
                "gpu": "NVIDIA A100",
                "quantization": "4-bit AWQ",
                "vram_total_mb": 40960,
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "report"

    code = main(
        [
            "local-compare",
            "--split-dir",
            str(split_dir),
            "--local-run",
            str(local),
            "--frontier-run",
            str(frontier),
            "--hardware",
            str(hardware_path),
            "--no-quality",
            "--out",
            str(out),
            "--log-level",
            "ERROR",
        ]
    )

    assert code == 0
    assert (out / "local_vs_frontier.json").is_file()
    assert (out / "local_vs_frontier.md").is_file()
    payload = json.loads((out / "local_vs_frontier.json").read_text(encoding="utf-8"))
    assert payload["comparable"] is True
    assert payload["hardware"]["gpu"] == "NVIDIA A100"


def test_local_compare_parser_defaults_match_the_contract() -> None:
    """Defaults point at the dev split and the committed hardware profile."""
    args = build_parser().parse_args(
        [
            "local-compare",
            "--local-run",
            "local",
            "--frontier-run",
            "frontier",
        ]
    )
    assert args.split_dir == Path("data/splits/dev")
    assert args.gpu_eur_per_hour == 1.5
    assert args.no_quality is False
