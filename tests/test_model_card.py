"""Keep the model card and risk register tied to the project.

The card is a release artifact: its intended-use, limits, mitigations and
EU AI Act framing must stay present, and its risk IDs must map to mitigations
that actually exist. These tests read the same files the README and decisions
log point at.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / "docs" / "15-model-card.md"
DECISIONS = ROOT / "docs" / "03-decisions.md"
README = ROOT / "README.md"

REQUIRED_HEADINGS = (
    "## 1. EU AI Act framing",
    "## 3. Intended use",
    "## 5. Limitations and failure modes",
    "## 6. Mitigations and controls",
    "## 7. Risk register",
)


def _card() -> str:
    """Return the model card text once, so every test reads the same file."""
    return CARD.read_text(encoding="utf-8")


def test_acceptance_sections_are_present() -> None:
    """The card has the required acceptance sections."""
    text = _card()
    for heading in REQUIRED_HEADINGS:
        assert heading in text, heading


def test_eu_ai_act_framing_does_not_claim_compliance() -> None:
    """The card names the Act, high-risk framing and its non-compliance stance."""
    text = " ".join(_card().split())
    for phrase in (
        "EU AI Act",
        "Regulation (EU) 2024/1689",
        "high-risk",
        "not a compliance claim",
        "We do not claim compliance",
        "no CE marking",
    ):
        assert phrase in text, phrase


def test_risk_register_rows_map_to_existing_mitigations() -> None:
    """Every risk row has a mitigation ID and residual risk, all defined."""
    text = _card()
    mitigation_ids = set(re.findall(r"^\| (M-\d+) \|", text, re.MULTILINE))
    limitation_ids = set(re.findall(r"^\| (L-\d+) \|", text, re.MULTILINE))
    risk_rows = re.findall(r"^\| (R-\d+) \| (.+)$", text, re.MULTILINE)

    assert mitigation_ids
    assert limitation_ids
    assert len(risk_rows) >= 10
    risk_ids = [risk_id for risk_id, _ in risk_rows]
    assert len(risk_ids) == len(set(risk_ids))

    for risk_id, row in risk_rows:
        cells = [cell.strip() for cell in row.strip("|").split("|")]
        assert len(cells) == 6, risk_id
        _, _, _, _, mitigations, residual = cells
        referenced = set(re.findall(r"M-\d+", mitigations))
        assert referenced, risk_id
        assert referenced <= mitigation_ids, (risk_id, referenced - mitigation_ids)
        assert residual and residual != "—", risk_id


def test_readme_and_decision_log_point_at_the_card() -> None:
    """The card is discoverable and its framing is recorded as a decision."""
    assert "docs/15-model-card.md" in README.read_text(encoding="utf-8")
    decisions = DECISIONS.read_text(encoding="utf-8")
    assert "## D81" in decisions
    assert "docs/15-model-card.md" in decisions
    assert "designed to be defensible" in decisions
