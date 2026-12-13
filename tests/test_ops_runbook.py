"""Keep the FO-12 runbook tied to the alerts and endpoints it documents.

A runbook that drifts from the rule file is worse than no runbook: it sends the
on-call engineer to a query or a threshold that no longer exists. These tests
read the same alert file Prometheus loads and the same public origin the README
advertises, then require the runbook to name them.
"""

from __future__ import annotations

from pathlib import Path

from promql_lite import load_rules

ROOT = Path(__file__).resolve().parents[1]
RUNBOOK = ROOT / "docs" / "11-ops-runbook.md"
ALERTS = ROOT / "ops" / "prometheus" / "alerts.yml"
README = ROOT / "README.md"
ENDPOINTS = (
    "/health/live",
    "/health/ready",
    "/v1/extract",
    "/v1/review",
    "/metrics",
)


def _runbook() -> str:
    """Return the runbook text once, so every test reads the same file."""
    return RUNBOOK.read_text(encoding="utf-8")


def test_every_alert_is_named_with_its_severity() -> None:
    """Each rule in alerts.yml has a section the on-call can find."""
    rules = load_rules(ALERTS)
    text = _runbook()

    assert len(rules) == 4
    for rule in rules:
        assert f"`{rule.name}`" in text, rule.name
        assert rule.severity in text, rule.name


def test_the_public_origin_matches_the_readme() -> None:
    """The runbook quotes the URL the README advertises, not a stale one."""
    text = _runbook()
    readme = README.read_text(encoding="utf-8")
    marker = "**Live demo:** <"
    start = readme.index(marker) + len(marker)
    url = readme[start : readme.index(">", start)]
    assert url.startswith("https://")
    assert url in text


def test_the_incident_endpoints_are_documented() -> None:
    """Every endpoint an incident uses is in the runbook."""
    text = _runbook()
    for endpoint in ENDPOINTS:
        assert endpoint in text, endpoint


def test_bundle_promotion_and_rollback_are_actionable() -> None:
    """The runbook names the gate and both alias moves."""
    text = _runbook()
    for command in (
        "eval gate",
        "bundle show",
        "bundle promote",
        "bundle rollback",
        "docker compose restart api",
    ):
        assert command in text, command


def test_cost_levers_are_named_as_environment_variables() -> None:
    """The caps an operator can change are the variables the service reads."""
    text = _runbook()
    for name in (
        "CDI_DEMO_MODE",
        "CDI_REQUEST_TIMEOUT",
        "CDI_LLM_TIMEOUT",
        "CDI_MAX_DOCUMENT_CHARS",
        "CDI_EUR_PER_USD",
    ):
        assert name in text, name


def test_the_load_baseline_is_logged() -> None:
    """The runbook points at the MLflow experiment and the script."""
    text = _runbook()
    assert "scripts/load_test.py" in text
    assert "cdi-load" in text
    assert "latency_p95_ms" in text or "p95" in text
