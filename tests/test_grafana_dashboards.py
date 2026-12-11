"""Tests for the provisioned Grafana dashboards (FO-07).

A dashboard is code like any other: a typo in a metric name silently renders an
empty panel. These tests read the committed JSON and check every expression
against the families the service actually exposes, so a rename in
``cdi.observe.metrics`` breaks the build instead of the demo.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from cdi.observe.metrics import DECLARED_METRICS

ROOT = Path(__file__).resolve().parents[1]
DASHBOARDS = ROOT / "ops" / "grafana" / "dashboards"
PROVIDER = ROOT / "ops" / "grafana" / "provisioning" / "dashboards" / "dashboards.yml"
COMPOSE = ROOT / "docker-compose.yml"

_METRIC = re.compile(r"\bcdi_[a-z0-9_]+\b")


def _dashboard(path: Path) -> dict[str, Any]:
    """Load one dashboard file."""
    return json.loads(path.read_text(encoding="utf-8"))


def _expressions(panels: list[dict[str, Any]]) -> Iterator[str]:
    """Yield every PromQL expression in a panel list, rows included."""
    for panel in panels:
        for target in panel.get("targets", ()):
            expression = target.get("expr")
            if expression:
                yield expression
        if panel.get("panels"):
            yield from _expressions(panel["panels"])


def _base_metric(name: str) -> str:
    """Return the family behind a histogram bucket/count/sum sample."""
    for suffix in ("_bucket", "_count", "_sum"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def test_both_dashboards_are_provisioned_by_file() -> None:
    """The provider points at the mounted dashboard directory."""
    files = sorted(path.name for path in DASHBOARDS.glob("*.json"))

    assert files == ["cdi-contract.json", "cdi-sre.json"]
    text = PROVIDER.read_text(encoding="utf-8")
    assert "path: /var/lib/grafana/dashboards" in text
    assert "./ops/grafana/dashboards:/var/lib/grafana/dashboards:ro" in (
        COMPOSE.read_text(encoding="utf-8")
    )


def test_dashboards_have_stable_uids_and_titles() -> None:
    """The replay verifier addresses each dashboard by uid."""
    sre = _dashboard(DASHBOARDS / "cdi-sre.json")
    contract = _dashboard(DASHBOARDS / "cdi-contract.json")

    assert (sre["uid"], sre["title"]) == ("cdi-sre", "CDI · SRE & LLM")
    assert (contract["uid"], contract["title"]) == (
        "cdi-contract",
        "CDI · Contract & Review",
    )
    assert sre["refresh"] and contract["refresh"]


def test_every_panel_query_targets_a_declared_metric() -> None:
    """Every PromQL family the panels reference exists in the exposition."""
    declared = set(DECLARED_METRICS)
    seen: set[str] = set()
    for path in sorted(DASHBOARDS.glob("*.json")):
        dashboard = _dashboard(path)
        for expression in _expressions(dashboard["panels"]):
            names = _METRIC.findall(expression)
            assert names, f"{path.name}: expression references no cdi metric"
            for name in names:
                base = _base_metric(name)
                assert base in declared, f"{path.name}: undeclared metric {name}"
                seen.add(base)

    assert {
        "cdi_http_request_duration_seconds",
        "cdi_documents_total",
        "cdi_llm_cost_eur_total",
        "cdi_coverage_fields_covered_total",
        "cdi_aci_alpha_t",
    } <= seen


def test_panels_read_the_provisioned_datasource() -> None:
    """A panel without a datasource would depend on a user click."""
    for path in sorted(DASHBOARDS.glob("*.json")):
        dashboard = _dashboard(path)
        for panel in dashboard["panels"]:
            if "targets" not in panel:
                continue
            assert panel["datasource"] == {"type": "prometheus", "uid": "prometheus"}
            for target in panel["targets"]:
                assert target["datasource"] == {
                    "type": "prometheus",
                    "uid": "prometheus",
                }
