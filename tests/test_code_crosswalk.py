"""Tests for the retired-code CIE-10-ES crosswalk."""

from __future__ import annotations

from cdi.code import CodeEntry, TableSource, Terminology
from cdi.code.crosswalk import (
    DEFAULT_CROSSWALK_PATH,
    Crosswalk,
    CrosswalkSource,
    load_crosswalk,
)

SOURCE = TableSource(
    name="test table",
    edition="test",
    url="https://example.test/table.xlsx",
    sha256="0" * 64,
    sheet="test",
    license="test fixture",
)

CROSSWALK_SOURCE = CrosswalkSource(
    name="test conversion",
    edition="test",
    url="https://example.test/conversion.xlsx",
    sha256="1" * 64,
    license="test fixture",
)

ENTRIES = [
    CodeEntry("R51.0", "Cefalea"),
    CodeEntry("R51.9", "Cefalea, no especificada"),
    CodeEntry("C50.911", "Neoplasia maligna de mama derecha"),
    CodeEntry("C50.919", "Neoplasia maligna de mama no especificada"),
    CodeEntry("T81.40XA", "Infección tras procedimiento, inicial"),
    CodeEntry("T81.40XD", "Infección tras procedimiento, sucesivo"),
]


def _crosswalk(mappings: dict[str, list[str]] | None = None) -> Crosswalk:
    active = Terminology(ENTRIES, SOURCE)
    return Crosswalk(
        mappings
        if mappings is not None
        else {
            "R51": ["R51.0", "R51.9"],
            "OLD.1": ["MID.1"],
            "MID.1": ["R51.9"],
        },
        CROSSWALK_SOURCE,
        active.codes,
    )


def test_active_code_resolves_to_itself() -> None:
    """An assignable code is never rewritten by the crosswalk."""
    assert _crosswalk().resolve("R51.9") == ("R51.9",)


def test_official_mapping_resolves_and_sorts_successors() -> None:
    """A retired code resolves to its active successors, sorted."""
    assert _crosswalk().resolve("R51") == ("R51.0", "R51.9")


def test_chain_follows_intermediate_codes() -> None:
    """A two-hop conversion reaches the active target."""
    assert _crosswalk().resolve("OLD.1") == ("R51.9",)


def test_prefix_expansion_recovers_split_codes() -> None:
    """A retired stem maps to every active code extending it."""
    assert _crosswalk().resolve("C50.9") == ("C50.911", "C50.919")


def test_trailing_placeholder_trims_to_active_prefix() -> None:
    """A truncated external-cause code falls back to its active prefix."""
    assert _crosswalk().resolve("T81.4XX") == ("T81.40XA", "T81.40XD")


def test_unknown_or_invalid_code_has_no_successors() -> None:
    """Unmappable strings stay unmappable instead of inventing a code."""
    crosswalk = _crosswalk()
    assert crosswalk.resolve("ZZZ.9") == ()
    assert crosswalk.resolve("not a code") == ()
    assert crosswalk.equivalents("ZZZ.9") == frozenset({"ZZZ.9"})


def test_committed_artifact_loads_and_maps_headers() -> None:
    """The committed artifact parses and maps a classic retired code."""
    terminology = Terminology(ENTRIES, SOURCE)
    crosswalk = load_crosswalk(terminology, DEFAULT_CROSSWALK_PATH)
    assert crosswalk.retired_count > 100
    assert "R51.9" in crosswalk.resolve("R51")
