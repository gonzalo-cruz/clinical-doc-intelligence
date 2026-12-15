"""Tests for deterministic paper figure and PGFPlots coordinate builder."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "paper_figures.py"


def _load_module():
    """Import ``scripts/paper_figures.py`` without a package on the path."""
    spec = importlib.util.spec_from_file_location("paper_figures", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


paper_figures = _load_module()
build_paper_figures = paper_figures.build_paper_figures


def _write_json(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _sample_conformal(proxy: str, cap_cov: float) -> dict[str, object]:
    classes = [
        "capture",
        "lexical",
        "encoding",
        "negation",
        "layout",
        "structural_loss",
        "redundancy_conflict",
    ]
    return {
        "quality_proxy": proxy,
        "degradation": {
            "clean": {"coverage": 0.998},
            "classes": [
                {
                    "text_class": cls,
                    "coverage": cap_cov if cls == "capture" else 0.87,
                    "coverage_interval": {
                        "low": (cap_cov - 0.03) if cls == "capture" else 0.84,
                        "high": (cap_cov + 0.03) if cls == "capture" else 0.90,
                    },
                    "fields": 500,
                    "meets_floor": cls
                    not in {"capture", "lexical", "encoding", "negation"},
                    "pooled": 0.881,
                }
                for cls in classes
            ],
        },
        "strata": [
            {
                "quality": q,
                "criticality": c,
                "coverage": 0.95 if q == "high" else 0.90,
                "coverage_interval": {"low": 0.93, "high": 0.97}
                if q == "high"
                else {"low": 0.88, "high": 0.92},
                "fields": 1000,
                "meets_threshold": True,
            }
            for q in ("high", "low")
            for c in ("critical", "non_critical")
        ],
    }


def _sample_pareto() -> dict[str, object]:
    return {
        "curves": [
            {
                "label": "calibrated Mondrian CRC (decoupled)",
                "points": [
                    {
                        "review_volume": 0.429,
                        "critical_miss": 0.0154,
                        "parameter": 0.0075,
                        "frontier": True,
                    }
                ],
            }
        ]
    }


def _sample_h2h() -> dict[str, object]:
    return {
        "codiesp": {
            "coverage": {
                "v1_static": {
                    "review_volume": 0.0007,
                    "critical_miss": 0.7976,
                    "coverage": 0.2024,
                    "fields": 2796,
                },
                "v2_alpha_0_10": {
                    "review_volume": 0.7158,
                    "critical_miss": 0.0857,
                    "coverage": 0.9143,
                    "fields": 3184,
                },
                "v2_pareto": {
                    "points": [
                        {
                            "review_volume": 0.7158,
                            "critical_miss": 0.0857,
                            "alpha": 0.10,
                        }
                    ]
                },
                "v2_pareto_sensitivity": [
                    {
                        "reviewer_error_rate": 0.02,
                        "points": [
                            {
                                "review_volume": 0.7362,
                                "critical_miss": 0.0901,
                                "alpha": 0.10,
                            }
                        ],
                    }
                ],
            }
        }
    }


def test_build_paper_figures_creates_deterministic_assets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SVG and coordinate JSON generation from portable eval fixtures."""
    v2_pareto = _write_json(tmp_path / "v2_pareto.json", _sample_pareto())
    leg_pareto = _write_json(tmp_path / "leg_pareto.json", _sample_pareto())
    v2_conf = _write_json(
        tmp_path / "v2_conf.json",
        _sample_conformal("ocr-noise-perplexity-v2", 0.514),
    )
    leg_conf = _write_json(
        tmp_path / "leg_conf.json",
        _sample_conformal("structure-damage-v1", 0.376),
    )
    h2h_path = _write_json(tmp_path / "head-to-head.json", _sample_h2h())

    monkeypatch.setattr(
        paper_figures.HeadToHeadReport,
        "model_validate_json",
        classmethod(lambda cls, raw: SimpleNamespace(codiesp=SimpleNamespace())),
    )
    monkeypatch.setattr(
        paper_figures,
        "render_codesp_pareto_svg",
        lambda section: "<svg><title>CodiEsp dev: V1 vs V2 review cost</title></svg>\n",
    )

    out_dir = tmp_path / "figures"
    outputs = build_paper_figures(
        v2_pareto_path=v2_pareto,
        legacy_pareto_path=leg_pareto,
        v2_conformal_path=v2_conf,
        legacy_conformal_path=leg_conf,
        head_to_head_path=h2h_path,
        out_dir=out_dir,
    )

    assert outputs["architecture"].read_text(encoding="utf-8").startswith("<svg ")
    assert "Capture / OCR truncation" in outputs["class_diagnostic"].read_text(
        encoding="utf-8"
    )
    assert "CodiEsp dev: V1 vs V2 review cost" in outputs["codiesp_pareto"].read_text(
        encoding="utf-8"
    )

    data = json.loads(outputs["figure_data"].read_text(encoding="utf-8"))
    assert (
        data["class_diagnostic"]["ocr_noise_perplexity_v2"]["classes"][0][
            "coverage_pct"
        ]
        == 51.4
    )
    assert (
        data["class_diagnostic"]["structure_damage_v1"]["classes"][0]["coverage_pct"]
        == 37.6
    )
    assert data["codiesp_pareto"]["markers"]["v2_alpha_0_10"]["coverage_pct"] == 91.43
