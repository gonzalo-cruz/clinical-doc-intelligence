"""Generate deterministic paper SVG figures and coordinate tables from eval JSONs.

Reads offline harness artifacts (`pareto.json`, `conformal.json`, `head-to-head.json`,
plus optional legacy `structure-damage-v1` reports) without calling any external
model or modifying repository source logic, and writes:
1. `paper/figures/architecture.svg` (end-to-end extraction, coding, CRC, and ACI flow)
2. `paper/figures/class-diagnostic.svg` (per-class blind spots vs observable strata)
3. `paper/figures/figure_data.json` (exact verified coordinate tables for LaTeX PGFPlots)
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from xml.sax.saxutils import escape

from cdi.eval.head_to_head import HeadToHeadReport, render_codesp_pareto_svg

LOGGER = logging.getLogger(__name__)

CLASS_ORDER: tuple[str, ...] = (
    "capture",
    "lexical",
    "encoding",
    "negation",
    "layout",
    "structural_loss",
    "redundancy_conflict",
)

CLASS_LABELS: dict[str, str] = {
    "capture": "Capture / OCR truncation",
    "lexical": "Lexical noise / typos",
    "encoding": "Encoding / mojibake",
    "negation": "Negation / uncertainty cues",
    "layout": "Layout / multi-column split",
    "structural_loss": "Structural heading loss",
    "redundancy_conflict": "Redundancy / conflicts",
}

STRATUM_LABELS: dict[tuple[str, str], str] = {
    ("high", "critical"): "High qual. / Critical",
    ("high", "non_critical"): "High qual. / Non-crit.",
    ("low", "critical"): "Low qual. / Critical",
    ("low", "non_critical"): "Low qual. / Non-crit.",
}


@dataclass(frozen=True)
class IntervalPoint:
    """Single coverage estimate with 95% clustered bootstrap bounds."""

    label: str
    coverage_pct: float
    ci_low_pct: float
    ci_high_pct: float
    fields: int
    meets_floor: bool | None = None


def _round_pct(value: float, digits: int = 2) -> float:
    return round(value * 100.0, digits)


def _extract_pareto_curves(path: Path) -> dict[str, list[dict[str, float]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    curves: dict[str, list[dict[str, float]]] = {}
    for curve in payload["curves"]:
        label = str(curve["label"])
        curves[label] = [
            {
                "review_pct": _round_pct(float(pt["review_volume"]), 2),
                "miss_pct": _round_pct(float(pt["critical_miss"]), 3),
                "param": float(pt["parameter"]),
                "frontier": bool(pt.get("frontier", True)),
            }
            for pt in curve["points"]
        ]
    return curves


def _extract_codiesp_curves(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cov = payload["codiesp"]["coverage"]
    v2_points = [
        {
            "review_pct": _round_pct(float(pt["review_volume"]), 2),
            "miss_pct": _round_pct(float(pt["critical_miss"]), 2),
            "alpha": float(pt["alpha"]),
        }
        for pt in cov["v2_pareto"]["points"]
    ]
    sensitivity: dict[str, list[dict[str, float]]] = {}
    for entry in cov.get("v2_pareto_sensitivity", []):
        key = f"er_{entry['reviewer_error_rate']:.2f}"
        sensitivity[key] = [
            {
                "review_pct": _round_pct(float(pt["review_volume"]), 2),
                "miss_pct": _round_pct(float(pt["critical_miss"]), 2),
                "alpha": float(pt["alpha"]),
            }
            for pt in entry["points"]
        ]
    markers = {
        k: {
            "review_pct": _round_pct(float(cov[k]["review_volume"]), 2),
            "miss_pct": _round_pct(float(cov[k]["critical_miss"]), 2),
            "coverage_pct": _round_pct(float(cov[k]["coverage"]), 2),
            "fields": int(cov[k]["fields"]),
        }
        for k in (
            "v1_fail_safe",
            "v1_static",
            "v2_alpha_0_10",
            "v2_at_target",
            "v2_coded_only_alpha_0_10",
            "v2_coded_only_deployed_alpha_0_10",
            "v2_coded_only_at_target",
        )
        if k in cov
    }
    return {
        "v2_pareto": v2_points,
        "sensitivity": sensitivity,
        "markers": markers,
    }


def _extract_conformal_diagnostic(
    path: Path,
) -> tuple[list[IntervalPoint], list[IntervalPoint], dict[str, float]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    by_class = {row["text_class"]: row for row in payload["degradation"]["classes"]}
    classes: list[IntervalPoint] = []
    for cls in CLASS_ORDER:
        row = by_class[cls]
        ci = row["coverage_interval"]
        classes.append(
            IntervalPoint(
                label=CLASS_LABELS[cls],
                coverage_pct=_round_pct(float(row["coverage"]), 1),
                ci_low_pct=_round_pct(float(ci["low"]), 1),
                ci_high_pct=_round_pct(float(ci["high"]), 1),
                fields=int(row["fields"]),
                meets_floor=bool(row["meets_floor"]),
            )
        )
    strata: list[IntervalPoint] = []
    for srow in payload["strata"]:
        key = (str(srow["quality"]), str(srow["criticality"]))
        ci = srow["coverage_interval"]
        strata.append(
            IntervalPoint(
                label=STRATUM_LABELS[key],
                coverage_pct=_round_pct(float(srow["coverage"]), 1),
                ci_low_pct=_round_pct(float(ci["low"]), 1),
                ci_high_pct=_round_pct(float(ci["high"]), 1),
                fields=int(srow["fields"]),
                meets_floor=bool(srow["meets_threshold"]),
            )
        )
    summary = {
        "proxy": str(payload.get("quality_proxy", "unknown")),
        "clean_cov_pct": _round_pct(
            float(payload["degradation"]["clean"]["coverage"]), 1
        ),
        "degraded_pooled_cov_pct": _round_pct(
            float(payload["degradation"]["classes"][0].get("pooled", 0.0)), 1
        ),
    }
    return classes, strata, summary


def render_architecture_svg() -> str:
    """Render deterministic end-to-end pipeline architecture SVG (Fig 1)."""
    w, h = 980, 436
    bg = "#fbfaf7"
    ink = "#23211d"
    muted = "#5e5a52"
    navy = "#1d4e6f"
    teal = "#1b786e"
    amber = "#b5532c"
    box_fill = "#ffffff"
    box_border = "#cfc9bc"
    font = "ui-sans-serif, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"

    def box(
        x: int,
        y: int,
        bw: int,
        bh: int,
        title: str,
        lines: tuple[str, ...],
        accent: str,
    ) -> list[str]:
        parts = [
            f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="6"'
            f' fill="{box_fill}" stroke="{accent}" stroke-width="1.6"/>',
            f'<rect x="{x}" y="{y}" width="{bw}" height="6" rx="3" fill="{accent}"/>',
            f'<text x="{x + 12}" y="{y + 26}" font-family="{font}"'
            f' font-size="13" font-weight="700" fill="{ink}">'
            f"{escape(title)}</text>",
        ]
        for idx, line in enumerate(lines):
            parts.append(
                f'<text x="{x + 12}" y="{y + 46 + idx * 17}" font-family="{font}"'
                f' font-size="11" fill="{muted}">{escape(line)}</text>'
            )
        return parts

    def arrow(
        x1: int, y1: int, x2: int, y2: int, color: str, dashed: bool = False
    ) -> str:
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        return (
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"'
            f' stroke="{color}" stroke-width="1.8"{dash}'
            ' marker-end="url(#arrow-head)"/>'
        )

    elems: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}"'
        f' viewBox="0 0 {w} {h}" role="img" aria-labelledby="arch-title">',
        '<title id="arch-title">Grounded Extraction, Coding, Mondrian CRC, and ACI</title>',
        '<defs><marker id="arrow-head" viewBox="0 0 10 10" refX="8" refY="5"'
        ' markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M 0 1 L 10 5 L 0 9 z" fill="{ink}"/></marker></defs>',
        f'<rect width="{w}" height="{h}" fill="{bg}"/>',
        f'<text x="32" y="34" font-family="{font}" font-size="18"'
        f' font-weight="700" fill="{ink}">End-to-End Pipeline: Extraction, '
        "Coding, Decoupled Mondrian CRC, and Per-Stratum ACI</text>",
        f'<text x="32" y="54" font-family="{font}" font-size="11.5" fill="{muted}">'
        "Strict [start:end] provenance -> observable strata -> finite-sample "
        "risk control -> 10% audited online shift recovery</text>",
    ]

    elems.extend(
        box(
            32,
            82,
            190,
            136,
            "1. Clinical Text Input",
            (
                "Synthea ES/EN notes (clean",
                "+ 7 seeded degradations)",
                "CodiEsp ES case reports",
                "Template-free quality proxy",
                "(ocr-noise-perplexity-v2)",
            ),
            box_border,
        )
    )
    elems.extend(
        box(
            262,
            82,
            210,
            136,
            "2. Grounded Extraction",
            (
                "4 FHIR R4B resources (11 paths)",
                "Verbatim [start:end] spans",
                "V2-02 partial grounding drop",
                "Bounded repair (max 2 retries)",
                "Presence: present/absent/negated",
            ),
            navy,
        )
    )
    elems.extend(
        box(
            512,
            82,
            215,
            136,
            "3. Hybrid CIE-10-ES Coding",
            (
                "BM25 + MiniLM dense RRF",
                "Context union pool (<= 40)",
                "2020 <-> 2026 crosswalk (1,726)",
                "Batched constrained LLM selector",
                "Explicit abstention on uncertain",
            ),
            teal,
        )
    )
    elems.extend(
        box(
            767,
            82,
            182,
            136,
            "4. Domain-Agnostic Score",
            (
                "5-fold L2 LR (coder-v2)",
                "Retrieval/rerank margins &",
                "entropy, MiniLM cosine sim",
                "Optional OOD refit on 150",
                "disjoint target notes (V2-04)",
            ),
            navy,
        )
    )
    elems.extend(
        box(
            262,
            258,
            320,
            128,
            "5. Observable Mondrian CRC Gate",
            (
                "4 strata: {high, low} x {critical, non_critical}",
                "Split bound: (wrong + e_r * esc + 1)/(n+1) <= alpha_g",
                "Decoupled budgets: alpha_crit=0.0075, alpha_non=0.10",
                "Zero label leakage; fail-safe escalated above cap",
            ),
            amber,
        )
    )
    elems.extend(
        box(
            628,
            258,
            321,
            128,
            "6. Decision & Per-Stratum ACI",
            (
                "Accept high-confidence predictions; escalate rest",
                "Audit 10% of accepted fields (horizon T=5 epochs)",
                "Inverse-propensity update of alpha_{t,g} per stratum",
                "Prevents silent collapse under OOD or OCR drift",
            ),
            teal,
        )
    )

    elems.append(arrow(222, 150, 260, 150, ink))
    elems.append(arrow(472, 150, 510, 150, ink))
    elems.append(arrow(727, 150, 765, 150, ink))
    elems.append(arrow(858, 218, 422, 256, navy))
    elems.append(arrow(582, 322, 626, 322, amber))
    elems.append(
        f'<path d="M 788 386 L 788 402 L 422 402 L 422 390" fill="none"'
        f' stroke="{teal}" stroke-width="1.8" stroke-dasharray="5 4"'
        ' marker-end="url(#arrow-head)"/>'
    )
    elems.append(
        f'<text x="605" y="420" text-anchor="middle" font-family="{font}"'
        f' font-size="10.5" fill="{teal}">10% sampled acceptance audit -> '
        "alpha_{t+1,g} threshold feedback</text>"
    )
    elems.append("</svg>")
    return "\n".join(elems) + "\n"


def render_class_diagnostic_svg(
    v2_classes: list[IntervalPoint],
    legacy_classes: list[IntervalPoint],
    v2_strata: list[IntervalPoint],
    legacy_strata: list[IntervalPoint],
) -> str:
    """Render deterministic Fig 4 class-blind-spot vs Mondrian strata SVG."""
    w, h = 980, 560
    left, right, top, bottom = 250, 930, 96, 502
    bg = "#fbfaf7"
    panel = "#fdfdfb"
    ink = "#23211d"
    muted = "#6b675f"
    grid = "#e4dfd3"
    v2_col = "#1d4e6f"
    leg_col = "#b5532c"
    stratum_col = "#1b786e"
    font = "ui-sans-serif, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"

    def x_of(pct: float) -> float:
        return left + (max(25.0, min(100.0, pct)) - 25.0) / 75.0 * (right - left)

    rows: list[tuple[str, IntervalPoint, IntervalPoint, str]] = []
    for v2p, legp in zip(v2_classes, legacy_classes, strict=True):
        rows.append(("class", v2p, legp, v2p.label))
    for v2p, legp in zip(v2_strata, legacy_strata, strict=True):
        rows.append(("stratum", v2p, legp, v2p.label))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}"'
        f' viewBox="0 0 {w} {h}" role="img" aria-labelledby="diag-title">',
        '<title id="diag-title">Degradation-class blind spots vs observable strata</title>',
        f'<rect width="{w}" height="{h}" fill="{bg}"/>',
        f'<rect x="{left}" y="{top}" width="{right - left}"'
        f' height="{bottom - top}" fill="{panel}" stroke="{grid}"/>',
        f'<text x="36" y="42" font-family="{font}" font-size="18"'
        f' font-weight="700" fill="{ink}">Degradation-Class Blind Spots '
        "vs. Observable Mondrian Strata</text>",
        f'<text x="36" y="64" font-family="{font}" font-size="11.5" fill="{muted}">'
        "Dev degraded split (alpha=0.10, heuristic-v1, 95% clustered CI): "
        "ocr-noise-perplexity-v2 vs legacy structure-damage-v1</text>",
    ]

    for tick in range(30, 101, 10):
        x = x_of(float(tick))
        parts.append(
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bottom}"'
            f' stroke="{grid}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{bottom + 20}" text-anchor="middle"'
            f' font-family="{font}" font-size="11" fill="{muted}">{tick}%</text>'
        )

    for target_pct, lbl in ((85.0, "85% floor"), (90.0, "90% target")):
        tx = x_of(target_pct)
        parts.append(
            f'<line x1="{tx:.1f}" y1="{top}" x2="{tx:.1f}" y2="{bottom}"'
            f' stroke="{ink}" stroke-width="1.2" stroke-dasharray="5 4"/>'
        )
        parts.append(
            f'<text x="{tx:.1f}" y="{top - 8}" text-anchor="middle"'
            f' font-family="{font}" font-size="10.5" fill="{ink}">{lbl}</text>'
        )

    n_rows = len(rows)
    step = (bottom - top) / (n_rows + 0.8)
    sep_y = top + 7.45 * step
    parts.append(
        f'<line x1="36" y1="{sep_y:.1f}" x2="{right}" y2="{sep_y:.1f}"'
        f' stroke="{grid}" stroke-width="1.4" stroke-dasharray="3 3"/>'
    )

    for idx, (kind, v2p, legp, label) in enumerate(rows):
        yc = top + (idx + 0.7 + (0.35 if kind == "stratum" else 0.0)) * step
        c_main = v2_col if kind == "class" else stratum_col
        parts.append(
            f'<text x="{left - 12}" y="{yc + 4:.1f}" text-anchor="end"'
            f' font-family="{font}" font-size="11.5"'
            f' font-weight="{"600" if kind == "stratum" else "400"}"'
            f' fill="{ink}">{escape(label)}</text>'
        )
        for pt, dy, col, shape in (
            (v2p, -5.0, c_main, "circle"),
            (legp, 5.0, leg_col, "square"),
        ):
            xl = x_of(pt.ci_low_pct)
            xh = x_of(pt.ci_high_pct)
            xm = x_of(pt.coverage_pct)
            yy = yc + dy
            parts.append(
                f'<line x1="{xl:.1f}" y1="{yy:.1f}" x2="{xh:.1f}" y2="{yy:.1f}"'
                f' stroke="{col}" stroke-width="2.0"/>'
            )
            if shape == "circle":
                parts.append(
                    f'<circle cx="{xm:.1f}" cy="{yy:.1f}" r="4.2" fill="{col}"/>'
                )
            else:
                parts.append(
                    f'<rect x="{xm - 3.6:.1f}" y="{yy - 3.6:.1f}"'
                    f' width="7.2" height="7.2" fill="{col}"/>'
                )
        parts.append(
            f'<text x="{x_of(v2p.ci_high_pct) + 8:.1f}" y="{yc + 3:.1f}"'
            f' font-family="{font}" font-size="10" fill="{muted}">'
            f"{v2p.coverage_pct:.1f}% / {legp.coverage_pct:.1f}%</text>"
        )

    parts.append(
        f'<text x="{(left + right) / 2:.1f}" y="{bottom + 42}" text-anchor="middle"'
        f' font-family="{font}" font-size="12" fill="{ink}">'
        "Per-field coverage after Mondrian CRC review (95% clustered CI)</text>"
    )
    parts.append(
        f'<circle cx="56" cy="{bottom + 42}" r="4.2" fill="{v2_col}"/>'
        f'<text x="66" y="{bottom + 46}" font-family="{font}" font-size="10.5"'
        f' fill="{ink}">ocr-noise-v2 (class) / </text>'
        f'<circle cx="195" cy="{bottom + 42}" r="4.2" fill="{stratum_col}"/>'
        f'<text x="205" y="{bottom + 46}" font-family="{font}" font-size="10.5"'
        f' fill="{ink}">stratum   </text>'
        f'<rect x="260" y="{bottom + 38}" width="7" height="7" fill="{leg_col}"/>'
        f'<text x="273" y="{bottom + 46}" font-family="{font}" font-size="10.5"'
        f' fill="{ink}">structure-damage-v1</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--v2-pareto",
        type=Path,
        default=Path("/tmp/fp04-pareto/pareto.json"),
    )
    parser.add_argument(
        "--legacy-pareto",
        type=Path,
        default=Path(
            "/home/gonzalo/code/clinical-doc-intelligence/data/reports/"
            "pareto-llm-dev-deepseek-flash-v1-replay-degraded/pareto.json"
        ),
    )
    parser.add_argument(
        "--v2-conformal",
        type=Path,
        default=Path("/tmp/fp04-conformal/conformal.json"),
    )
    parser.add_argument(
        "--legacy-conformal",
        type=Path,
        default=Path(
            "/home/gonzalo/code/clinical-doc-intelligence/data/reports/"
            "conformal-llm-dev-v1/conformal.json"
        ),
    )
    parser.add_argument(
        "--head-to-head",
        type=Path,
        default=Path(
            "/home/gonzalo/code/clinical-doc-intelligence/data/reports/"
            "head-to-head-dev/head-to-head.json"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("paper/figures"),
    )
    return parser.parse_args(argv)


def build_paper_figures(
    *,
    v2_pareto_path: Path,
    legacy_pareto_path: Path,
    v2_conformal_path: Path,
    legacy_conformal_path: Path,
    head_to_head_path: Path,
    out_dir: Path,
) -> dict[str, Path]:
    """Generate SVG diagrams and verified PGFPlots JSON coordinates."""
    out_dir.mkdir(parents=True, exist_ok=True)
    v2_classes, v2_strata, v2_summary = _extract_conformal_diagnostic(v2_conformal_path)
    leg_classes, leg_strata, leg_summary = _extract_conformal_diagnostic(
        legacy_conformal_path
    )

    arch_path = out_dir / "architecture.svg"
    arch_path.write_text(render_architecture_svg(), encoding="utf-8")

    diag_path = out_dir / "class-diagnostic.svg"
    diag_path.write_text(
        render_class_diagnostic_svg(v2_classes, leg_classes, v2_strata, leg_strata),
        encoding="utf-8",
    )

    data_bundle = {
        "synthetic_pareto": {
            "ocr_noise_perplexity_v2": _extract_pareto_curves(v2_pareto_path),
            "structure_damage_v1": _extract_pareto_curves(legacy_pareto_path),
        },
        "codiesp_pareto": _extract_codiesp_curves(head_to_head_path),
        "class_diagnostic": {
            "ocr_noise_perplexity_v2": {
                "summary": v2_summary,
                "classes": [asdict(c) for c in v2_classes],
                "strata": [asdict(s) for s in v2_strata],
            },
            "structure_damage_v1": {
                "summary": leg_summary,
                "classes": [asdict(c) for c in leg_classes],
                "strata": [asdict(s) for s in leg_strata],
            },
        },
    }
    data_path = out_dir / "figure_data.json"
    data_path.write_text(json.dumps(data_bundle, indent=2) + "\n", encoding="utf-8")
    h2h_report = HeadToHeadReport.model_validate_json(
        head_to_head_path.read_text(encoding="utf-8")
    )
    codiesp_svg_path = out_dir / "pareto-codiesp.svg"
    codiesp_svg_path.write_text(
        render_codesp_pareto_svg(h2h_report.codiesp),
        encoding="utf-8",
    )
    LOGGER.info(
        "Wrote architecture.svg, class-diagnostic.svg, pareto-codiesp.svg, "
        "and figure_data.json to %s",
        out_dir,
    )
    return {
        "architecture": arch_path,
        "class_diagnostic": diag_path,
        "codiesp_pareto": codiesp_svg_path,
        "figure_data": data_path,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for paper figure generation."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _parse_args(argv)
    build_paper_figures(
        v2_pareto_path=args.v2_pareto,
        legacy_pareto_path=args.legacy_pareto,
        v2_conformal_path=args.v2_conformal,
        legacy_conformal_path=args.legacy_conformal,
        head_to_head_path=args.head_to_head,
        out_dir=args.out_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
