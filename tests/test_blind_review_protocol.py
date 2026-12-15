"""Keep the blind-review protocol and rubric locked before fields are shown."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs" / "16-blind-review-protocol.md"
RUBRIC = ROOT / "docs" / "17-harm-weight-rubric.md"
LOCK = ROOT / "docs" / "blind-review-lock.json"
DECISIONS = ROOT / "docs" / "03-decisions.md"
README = ROOT / "README.md"


def _text(path: Path) -> str:
    """Return document text with markdown emphasis removed and whitespace collapsed."""
    raw = path.read_text(encoding="utf-8").replace("**", "").replace("`", "")
    return " ".join(raw.split())


def test_protocol_and_rubric_match_the_pre_registration_lock() -> None:
    """The lock records `fields_shown: false` and the exact locked hashes."""
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    assert lock["version"] == "1.0"
    assert lock["fields_shown"] is False
    assert lock["locked_at"].endswith("Z")
    documents = lock["documents"]
    assert set(documents) == {
        "docs/16-blind-review-protocol.md",
        "docs/17-harm-weight-rubric.md",
    }
    for relative_path, expected_hash in documents.items():
        digest = hashlib.sha256((ROOT / relative_path).read_bytes()).hexdigest()
        assert digest == expected_hash, relative_path


def test_protocol_covers_recruitment_blinding_and_analysis() -> None:
    """Protocol fixes recruitment, blinding, sampling and decision rules."""
    text = _text(PROTOCOL)
    for phrase in (
        "pre-registered before any field is shown",
        "fields_shown: false",
        "clinical coder with at least two years",
        "conflict-of-interest",
        "consent",
        "Outreach",
        "must not see",
        "model predictions",
        "ground-truth labels",
        "another reviewer's responses",
        "golden is excluded",
        "44 field instances",
        "four instances for each of the 11 catalogue",
        "20260101",
        "Validated",
        "Corrected",
        "Unresolved split",
        "at least 3 of 4",
        "quadratic weighted kappa",
        "Every disagreement is recorded",
        "protocol deviation",
        "re-run the dev evaluation and CI gate",
        "Unable to judge",
    ):
        assert phrase in text, phrase


def test_rubric_defines_tiers_form_and_does_not_leak_assignments() -> None:
    """Rubric defines the scale and form without listing current field tiers."""
    text = _text(RUBRIC)
    for phrase in (
        "Critical",
        "Important",
        "Contextual",
        "serious patient harm or unsafe care",
        "moderate harm or a meaningful clinical/administrative error",
        "low direct clinical consequence",
        "Unable to judge",
        "High, Medium, or Low",
        "Response form",
        "attest",
        "before any field is shown",
    ):
        assert phrase in text, phrase
    for leaked in (
        "FIELD_SPECS",
        "weight_for",
        "cdi.extract.criticality",
        "critical = 5",
        "dosageInstruction",
        "AllergyIntolerance",
    ):
        assert leaked not in text, leaked


def test_readme_and_decision_log_point_at_the_locked_review() -> None:
    """The protocol, rubric and lock are discoverable and recorded as a decision."""
    assert "docs/16-blind-review-protocol.md" in README.read_text(encoding="utf-8")
    decisions = DECISIONS.read_text(encoding="utf-8")
    assert "## D82" in decisions
    assert "docs/16-blind-review-protocol.md" in decisions
    assert "docs/blind-review-lock.json" in decisions
