"""The blinded packet, locked analysis and proxy rating (FR-08)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cdi.eval.blind_review import (
    INSTANCES_PER_PATH,
    NEUTRAL_DEFINITIONS,
    TIER_ORDER,
    BlindPacket,
    BlindReviewError,
    Confidence,
    Disposition,
    Rating,
    RatingTier,
    ReviewerInfo,
    analyse,
    analysis_markdown,
    build_packet,
    load_rating_file,
    quadratic_weighted_kappa,
    rate_with_client,
    write_analysis,
    write_packet,
)
from cdi.eval.cli import build_parser
from cdi.extract.criticality import FIELD_SPECS, HarmTier, tier_for
from cdi.observe.cost import CallLedger

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "18-blind-review-results.md"

PATH_SPECS = [
    spec for spec in FIELD_SPECS if spec.field_path != "reaction.manifestation"
]


def _write_split(
    root: Path,
    *,
    documents_per_language: int = 2,
    prefix: str = "doc",
) -> Path:
    """Write a minimal split whose notes state every reviewable path once."""
    documents_dir = root / "documents"
    documents_dir.mkdir(parents=True)
    entries = []
    for language in ("es", "en"):
        for index in range(documents_per_language):
            text_parts = ["Informe de alta\n\n"]
            fields = []
            for position, spec in enumerate(PATH_SPECS):
                value = f"valor-{language}-{index}-{position}"
                text_parts.append(f"Campo {position}: {value}\n")
                text = "".join(text_parts)
                start = text.index(value, sum(len(part) for part in text_parts[:-1]))
                fields.append(
                    {
                        "resource_type": spec.resource_type.value,
                        "field_path": spec.field_path,
                        "occurrence_index": 0,
                        "presence": "present",
                        "span": {
                            "start": start,
                            "end": start + len(value),
                            "text": value,
                        },
                    }
                )
            text = "".join(text_parts)
            document_id = f"{prefix}-{language}-{index}"
            artifact = f"documents/{document_id}.json"
            (documents_dir / f"{document_id}.json").write_text(
                json.dumps(
                    {
                        "document_id": document_id,
                        "language": language,
                        "clean_text": text,
                        "clean_fields": fields,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            entries.append(
                {
                    "artifact": artifact,
                    "document_id": document_id,
                    "language": language,
                }
            )
    (root / "manifest.json").write_text(
        json.dumps({"documents": entries}, ensure_ascii=False), encoding="utf-8"
    )
    return root


def _ratings_for(
    packet: BlindPacket,
    *,
    plans: dict[int, list[RatingTier]] | None = None,
) -> list[Rating]:
    """Build one rating per packet item, with optional per-path plans."""
    plans = plans or {}
    ratings: list[Rating] = []
    for index, coverage in enumerate(packet.coverage):
        items = packet.items_for(coverage.key)
        plan = plans.get(index)
        for position, item in enumerate(items):
            if plan is None:
                tier = RatingTier(tier_for(item.resource_type, item.field_path).value)
            else:
                tier = plan[position % len(plan)]
            rationale = ""
            if tier in (RatingTier.CRITICAL, RatingTier.UNABLE_TO_JUDGE):
                rationale = "test rationale"
            ratings.append(
                Rating(
                    instance_id=item.instance_id,
                    tier=tier,
                    confidence=Confidence.MEDIUM,
                    rationale=rationale,
                )
            )
    return ratings


@pytest.fixture
def packet_and_log(tmp_path: Path) -> tuple[BlindPacket, object]:
    """Build the 40-instance packet used by most tests."""
    split = _write_split(tmp_path / "dev")
    packet, log = build_packet([split])
    return packet, log


def test_packet_covers_every_path_with_data_and_skips_the_empty_one(
    packet_and_log: tuple[BlindPacket, object],
) -> None:
    """Four instances per path, 2 ES + 2 EN, and the empty path recorded."""
    packet, _ = packet_and_log
    assert len(packet.instances) == 40
    assert packet.skipped_paths == ["AllergyIntolerance.reaction.manifestation"]
    assert len(packet.coverage) == 11
    for coverage in packet.coverage:
        if coverage.skipped:
            assert coverage.selected == 0
            continue
        assert coverage.selected == INSTANCES_PER_PATH
        assert coverage.languages == {"en": 2, "es": 2}
        assert coverage.documents == 4


def test_packet_is_deterministic_and_shuffled(
    packet_and_log: tuple[BlindPacket, object], tmp_path: Path
) -> None:
    """The same seed and split produce the same packet and neutral order."""
    packet, _ = packet_and_log
    second, _ = build_packet([tmp_path / "dev"])
    assert packet.model_dump() == second.model_dump()
    ids = [item.instance_id for item in packet.instances]
    assert ids == [f"BR-{number:03d}" for number in range(1, 41)]
    # A shuffled packet does not put the four rows of one path together.
    first_path = packet.instances[0].key
    assert [item.key for item in packet.instances[:4]].count(first_path) < 4


def test_reviewer_packet_hides_tiers_documents_and_paths(
    packet_and_log: tuple[BlindPacket, object], tmp_path: Path
) -> None:
    """The reviewer-facing markdown carries no tier, doc id or FHIR path."""
    packet, log = packet_and_log
    paths = write_packet(packet, log, tmp_path / "out")
    markdown = paths["packet_markdown"].read_text(encoding="utf-8")
    for item in packet.instances:
        assert item.value in item.excerpt
        assert item.excerpt in markdown
        if item.value.endswith("-3"):
            assert "Campo 3:" in item.excerpt
    for secret in (
        "doc-es-",
        "doc-en-",
        "dosageInstruction",
        "AllergyIntolerance",
        "FIELD_SPECS",
        "critical",
        "important",
        "contextual",
    ):
        assert secret not in markdown, secret
    coordinator = json.loads(paths["coordinator"].read_text(encoding="utf-8"))
    assert len(coordinator["rows"]) == 40
    assert len(coordinator["packet_sha256"]) == 64


def test_neutral_definitions_cover_every_catalogue_path() -> None:
    """Every scored path has a reviewer definition without a tier hint."""
    assert set(NEUTRAL_DEFINITIONS) == {spec.key for spec in FIELD_SPECS}
    for definition in NEUTRAL_DEFINITIONS.values():
        lowered = definition.lower()
        for tier in ("critical", "important", "contextual", "weight"):
            assert tier not in lowered


def test_analysis_applies_modal_rules_and_records_disagreements(
    packet_and_log: tuple[BlindPacket, object],
) -> None:
    """Validated, corrected, split and unable paths follow the locked rule."""
    packet, _ = packet_and_log
    paths = packet.coverage
    corrected_tier = (
        RatingTier.CRITICAL
        if tier_for(paths[1].resource_type, paths[1].field_path)
        is not HarmTier.CRITICAL
        else RatingTier.CONTEXTUAL
    )
    plans = {
        0: [RatingTier(tier_for(paths[0].resource_type, paths[0].field_path).value)],
        1: [corrected_tier],
        2: [
            RatingTier.CONTEXTUAL,
            RatingTier.IMPORTANT,
            RatingTier.CRITICAL,
            RatingTier.CONTEXTUAL,
        ],
        3: [
            RatingTier.UNABLE_TO_JUDGE,
            RatingTier.UNABLE_TO_JUDGE,
            RatingTier(tier_for(paths[3].resource_type, paths[3].field_path).value),
            RatingTier(tier_for(paths[3].resource_type, paths[3].field_path).value),
        ],
    }
    ratings = _ratings_for(packet, plans=plans)
    analysis = analyse(packet, ratings)

    assert analysis.agreement.unable == 2
    assert analysis.agreement.judged == 38
    assert analysis.dispositions[0].disposition is Disposition.VALIDATED
    assert analysis.dispositions[1].disposition is Disposition.CORRECTED
    assert analysis.dispositions[2].disposition is Disposition.UNRESOLVED_SPLIT
    assert analysis.dispositions[3].disposition is Disposition.UNRESOLVED_SPLIT
    assert analysis.dispositions[-1].disposition is Disposition.NOT_REVIEWABLE
    assert len(analysis.corrections) == 1
    assert analysis.disagreements
    assert analysis.agreement.quadratic_weighted_kappa is not None
    markdown = analysis_markdown(analysis)
    assert "Per-path disposition" in markdown
    assert "Disagreements" in markdown
    assert "current tier kept" in markdown.lower()


def test_proxy_review_is_labelled_and_never_claims_validation(
    packet_and_log: tuple[BlindPacket, object], tmp_path: Path
) -> None:
    """The deviation path writes a non-clinical report with the notes."""
    packet, _ = packet_and_log
    ratings = _ratings_for(packet)
    analysis = analyse(
        packet,
        ratings,
        reviewer=ReviewerInfo(
            kind="llm_proxy",
            model="fake/model",
            note="Non-expert proxy; reviewed, not clinically validated.",
        ),
    )
    assert analysis.reviewer.clinically_validated is False
    markdown = analysis_markdown(analysis)
    assert "LLM proxy (fake/model)" in markdown
    assert "Reviewed, not clinically validated" in markdown
    paths = write_analysis(analysis, tmp_path / "report")
    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert payload["reviewer"]["kind"] == "llm_proxy"
    assert payload["reviewer"]["clinically_validated"] is False


def test_proxy_corrections_are_reported_not_applied(
    packet_and_log: tuple[BlindPacket, object],
) -> None:
    """A non-clinical review records proposals without rewriting the catalogue."""
    packet, _ = packet_and_log
    coverage = packet.coverage[1]
    current = tier_for(coverage.resource_type, coverage.field_path)
    other = (
        RatingTier.CRITICAL
        if current is not HarmTier.CRITICAL
        else RatingTier.CONTEXTUAL
    )
    ratings = _ratings_for(packet, plans={1: [other]})
    analysis = analyse(
        packet,
        ratings,
        reviewer=ReviewerInfo(kind="llm_proxy", model="fake/model"),
    )
    assert analysis.corrections
    markdown = analysis_markdown(analysis)
    assert "catalogue is left unchanged" in markdown
    assert "confirm with a clinical coder" in markdown
    assert "correction proposed" in markdown


def test_rating_file_reads_csv_and_normalises_display_labels(
    tmp_path: Path,
) -> None:
    """A human response form uses display labels and skips blank rows."""
    path = tmp_path / "responses.csv"
    path.write_text(
        "instance_id,tier,confidence,rationale,comment\n"
        "BR-001,Critical,High,changes management,\n"
        "BR-002,Unable to judge,Medium,not enough context,\n"
        ",,,,\n",
        encoding="utf-8",
    )
    result = load_rating_file(path)
    assert [rating.instance_id for rating in result.ratings] == ["BR-001", "BR-002"]
    assert result.ratings[0].tier is RatingTier.CRITICAL
    assert result.ratings[1].tier is RatingTier.UNABLE_TO_JUDGE
    assert result.reviewer.kind == "human"
    assert result.reviewer.clinically_validated is True


def test_rating_file_reads_the_proxy_wrapper_and_a_plain_list(
    tmp_path: Path,
) -> None:
    """Both JSON shapes round-trip; a plain list defaults to a human reviewer."""
    payload = {
        "reviewer": {
            "kind": "llm_proxy",
            "model": "fake/model",
            "clinically_validated": False,
        },
        "prompt_sha256": "a" * 64,
        "ratings": [
            {
                "instance_id": "BR-001",
                "tier": "contextual",
                "confidence": "high",
                "rationale": "",
            }
        ],
    }
    wrapped = tmp_path / "wrapped.json"
    wrapped.write_text(json.dumps(payload), encoding="utf-8")
    result = load_rating_file(wrapped)
    assert result.reviewer.kind == "llm_proxy"
    assert result.prompt_sha256 == "a" * 64

    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps(payload["ratings"]), encoding="utf-8")
    result = load_rating_file(plain)
    assert result.reviewer.kind == "human"
    assert result.reviewer.clinically_validated is True


def test_missing_or_unknown_ratings_are_rejected(
    packet_and_log: tuple[BlindPacket, object],
) -> None:
    """The analysis needs exactly one rating per packet instance."""
    packet, _ = packet_and_log
    ratings = _ratings_for(packet)
    with pytest.raises(BlindReviewError, match="missing ratings"):
        analyse(packet, ratings[:-1])
    with pytest.raises(BlindReviewError, match="duplicate rating"):
        analyse(packet, [*ratings, ratings[0]])
    unknown = Rating(
        instance_id="BR-999",
        tier=RatingTier.CONTEXTUAL,
        confidence=Confidence.HIGH,
    )
    with pytest.raises(BlindReviewError, match="unknown instance"):
        analyse(packet, [*ratings, unknown])


def test_critical_rating_without_rationale_is_rejected() -> None:
    """The rubric requires a reason for critical and low-confidence rows."""
    with pytest.raises(ValueError, match="rationale is required"):
        Rating(
            instance_id="BR-001",
            tier=RatingTier.CRITICAL,
            confidence=Confidence.HIGH,
        )
    with pytest.raises(ValueError, match="rationale is required"):
        Rating(
            instance_id="BR-001",
            tier=RatingTier.CONTEXTUAL,
            confidence=Confidence.LOW,
        )


def test_quadratic_weighted_kappa_is_one_for_perfect_agreement() -> None:
    """The ordinal statistic is defined and bounded."""
    assert quadratic_weighted_kappa([]) is None
    perfect = [(tier, tier) for tier in (HarmTier.CONTEXTUAL, HarmTier.CRITICAL)]
    assert quadratic_weighted_kappa(perfect) == pytest.approx(1.0)
    assert quadratic_weighted_kappa([(HarmTier.CONTEXTUAL,)] * 0) is None


def test_kappa_matches_the_committed_confusion_matrix() -> None:
    """Pin the formula to the FR-08 report's 3x3 matrix (QWK 0.669)."""
    rows = {
        HarmTier.CONTEXTUAL: (8, 0, 0),
        HarmTier.IMPORTANT: (8, 4, 4),
        HarmTier.CRITICAL: (1, 3, 12),
    }
    pairs = [
        (current, reviewer)
        for current, counts in rows.items()
        for reviewer, count in zip(TIER_ORDER, counts, strict=True)
        for _ in range(count)
    ]
    assert quadratic_weighted_kappa(pairs) == pytest.approx(
        0.6689895470383275, rel=1e-12
    )


def test_pool_fills_a_short_dev_split(tmp_path: Path) -> None:
    """The protocol's dev-then-pool fallback is exercised, never golden."""
    dev = _write_split(tmp_path / "dev", documents_per_language=1, prefix="devdoc")
    pool = _write_split(tmp_path / "pool", documents_per_language=2, prefix="pooldoc")
    packet, log = build_packet([dev, pool])
    assert len(packet.instances) == 40
    for coverage in packet.coverage:
        if coverage.skipped:
            continue
        assert coverage.selected == 4
        assert coverage.languages == {"en": 2, "es": 2}
    documents = {row.document_id for row in log.rows}
    assert any(name.startswith("devdoc-") for name in documents)
    assert any(name.startswith("pooldoc-") for name in documents)


def test_a_shortfall_cannot_claim_a_modal_tier(tmp_path: Path) -> None:
    """A path with fewer than the requested instances stays unresolved."""
    split = _write_split(tmp_path / "dev")
    packet, _ = build_packet([split], per_path=5)
    analysis = analyse(packet, _ratings_for(packet))
    reviewable = [item for item in analysis.dispositions if item.instances]
    assert reviewable
    assert all(item.disposition is Disposition.UNRESOLVED_SPLIT for item in reviewable)


class _FakeClient:
    """A scripted structured-output client with no provider call."""

    model = "fake/model"

    def __init__(self, payload: dict) -> None:
        """Store the payload and an empty ledger."""
        self.payload = payload
        self.ledger = CallLedger()
        self.messages: list[dict[str, str]] | None = None
        self.schema_name: str | None = None

    def complete(self, *, messages, response_schema, schema_name):
        """Return the scripted JSON payload."""
        self.messages = list(messages)
        self.schema_name = schema_name
        return json.dumps(self.payload)


def test_proxy_client_gets_a_blind_packet_and_returns_ratings(
    packet_and_log: tuple[BlindPacket, object],
) -> None:
    """The proxy prompt contains no paths, tiers or document ids."""
    packet, _ = packet_and_log
    payload = {
        "ratings": [
            {
                "instance_id": item.instance_id,
                "tier": "contextual",
                "confidence": "medium",
                "rationale": "",
            }
            for item in packet.instances
        ]
    }
    client = _FakeClient(payload)
    result = rate_with_client(packet, client)
    assert result.model == "fake/model"
    assert len(result.ratings) == len(packet.instances)
    assert len(result.prompt_sha256) == 64
    assert client.schema_name == "blind_harm_review"
    assert client.messages is not None
    prompt = "\n".join(message["content"] for message in client.messages)
    for secret in (
        "doc-es-",
        "doc-en-",
        "dosageInstruction",
        "field_path",
        "resource_type",
    ):
        assert secret not in prompt, secret
    assert "unable_to_judge" in prompt


def test_committed_report_is_disclaimed_and_records_the_data_gap() -> None:
    """The FR-08 report names its deviation and the unapplied corrections."""
    text = " ".join(REPORT.read_text(encoding="utf-8").split())
    for phrase in (
        "Reviewed, not clinically validated",
        "catalogue is left unchanged",
        "AllergyIntolerance.reaction.manifestation",
        "confirm with a clinical coder",
        "deepseek/deepseek-chat",
    ):
        assert phrase in text, phrase


def test_cli_exposes_the_blind_review_subcommands() -> None:
    """The eval command reaches packet, rate and analyse."""
    parser = build_parser()
    assert (
        parser.parse_args(["blind-review", "packet"]).blind_review_command == "packet"
    )
    parsed = parser.parse_args(
        ["blind-review", "analyse", "--responses", "responses.csv"]
    )
    assert parsed.blind_review_command == "analyse"
    assert parsed.responses == Path("responses.csv")
