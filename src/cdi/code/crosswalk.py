"""CIE-10-ES retired-code crosswalk between the 2020 and 2026 vintages.

CodiEsp carries ICD-10/CIE-10 2020 codes while the official reference table is
the 6th edition (January 2026). Roughly 8 % of annotated codes in the real
corpus no longer exist in the 2026 table: some were split into more specific
codes, others gained a 7th character or a laterality suffix. Without a
crosswalk those gold diagnoses are unreachable by construction, no matter how
good the retriever is.

The committed artifact stores the official conversion relationships
(``new_code <- old_code``) reversed into ``retired -> active successors``. It
is generated from the Ministerio de Sanidad conversion workbook by
``scripts/build_crosswalk.py`` and keeps only code pairs plus provenance; the
workbook itself is never redistributed (D27).

Two structural rules handle retired codes that predate the conversion workbook:

- **Prefix expansion.** A retired stem such as ``C50.9`` maps to every active
  2026 code that starts with it (``C50.911``, ``C50.919``, ...).
- **Trailing placeholder trim.** A truncated external-cause/encounter code such
  as ``T81.4XX`` falls back to its active prefix ``T81.4`` when no exact prefix
  exists.

Every successor is an active code in the loaded :class:`Terminology`; the
crosswalk therefore widens equivalence between vintages without ever allowing a
fabricated code into a prediction.
"""

from __future__ import annotations

import json
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

from cdi.code.terminology import (
    InvalidCodeError,
    Terminology,
    canonical_code,
)

ARTIFACT_VERSION: Final = 1
DEFAULT_CROSSWALK_PATH: Final = Path(__file__).with_name("cie10es-crosswalk.json")
DEFAULT_SOURCE_PATH: Final = Path(
    "data/external/cie10es/"
    "08_Tabla_Conversion_FY_2023_1_Abr_FY2024_1Oct_1Abr_Fy_2025_1Oct_"
    "CIE10ES_2026.xlsx"
)
CONVERSION_URL: Final = (
    "https://www.sanidad.gob.es/estadEstudios/estadisticas/normalizacion/CIE10/"
    "2026/08_Tabla_Conversion_FY_2023_1_Abr_FY2024_1Oct_1Abr_Fy_2025_1Oct_"
    "CIE10ES_2026.xlsx"
)


class CrosswalkError(RuntimeError):
    """The crosswalk artifact is missing or malformed."""


@dataclass(frozen=True, slots=True)
class CrosswalkSource:
    """Provenance of the official conversion workbook."""

    name: str
    edition: str
    url: str
    sha256: str
    license: str


class Crosswalk:
    """Resolve retired CIE-10-ES codes to their active 2026 equivalents."""

    __slots__ = (
        "_active",
        "_active_sorted",
        "_cache",
        "_mappings",
        "_source",
    )

    def __init__(
        self,
        mappings: Mapping[str, Sequence[str]],
        source: CrosswalkSource,
        active_codes: Iterable[str],
    ) -> None:
        """Build a resolver over an official retired-code mapping.

        Args:
            mappings: Old code -> newer code(s) as written in the conversion
                workbook. Values may themselves be retired; resolution follows
                the chain.
            source: Provenance of the conversion workbook.
            active_codes: Codes assignable in the target table. Every resolved
                successor is guaranteed to belong to this set.
        """
        active = frozenset(active_codes)
        if not active:
            raise CrosswalkError("active code table must not be empty")
        self._active = active
        self._active_sorted = tuple(sorted(active))
        self._mappings: Mapping[str, tuple[str, ...]] = MappingProxyType(
            {
                canonical_code(old): tuple(
                    dict.fromkeys(canonical_code(new) for new in news)
                )
                for old, news in mappings.items()
            }
        )
        self._source = source
        self._cache: dict[str, tuple[str, ...]] = {}

    @property
    def source(self) -> CrosswalkSource:
        """Return the provenance of the conversion workbook."""
        return self._source

    @property
    def retired_count(self) -> int:
        """Return how many retired codes the artifact knows."""
        return len(self._mappings)

    def is_active(self, code: str) -> bool:
        """Return whether a code exists in the target table."""
        try:
            canonical = canonical_code(code)
        except InvalidCodeError:
            return False
        return canonical in self._active

    def resolve(self, code: str) -> tuple[str, ...]:
        """Return the active successor codes for ``code``.

        An active code resolves to itself. A retired code resolves through the
        official conversion chain first, then structural prefix expansion and
        trailing-X placeholder trimming. Unknown/unmappable strings return an
        empty tuple.

        Args:
            code: Canonical or raw CIE-10-ES code from either vintage.

        Returns:
            Sorted active codes, empty when the code cannot be mapped.
        """
        try:
            canonical = canonical_code(code)
        except InvalidCodeError:
            return ()
        if canonical in self._active:
            return (canonical,)
        cached = self._cache.get(canonical)
        if cached is not None:
            return cached
        successors = self._resolve_chain(canonical, frozenset())
        if not successors:
            successors = self._prefix(canonical)
        if not successors and "X" in canonical:
            trimmed = canonical.rstrip("X")
            if len(trimmed) >= 3 and trimmed != canonical:
                successors = self._prefix(trimmed)
        result = tuple(sorted(successors))
        self._cache[canonical] = result
        return result

    def equivalents(self, code: str) -> frozenset[str]:
        """Return the active codes that count as ``code`` for evaluation."""
        resolved = self.resolve(code)
        return frozenset(resolved) if resolved else frozenset({code})

    def successors(self, code: str) -> tuple[str, ...]:
        """Return only mapped active successors (empty for active codes)."""
        if self.is_active(code):
            return ()
        return self.resolve(code)

    def _resolve_chain(self, code: str, seen: frozenset[str]) -> set[str]:
        if code in self._active:
            return {code}
        if code in seen:
            return set()
        direct = self._mappings.get(code, ())
        found: set[str] = set()
        for new in direct:
            if new in self._active:
                found.add(new)
            else:
                found |= self._resolve_chain(new, seen | {code})
        return found

    def _prefix(self, prefix: str) -> set[str]:
        start = bisect_left(self._active_sorted, prefix)
        end = bisect_right(self._active_sorted, prefix + "\uffff")
        return set(self._active_sorted[start:end])


def load_crosswalk(
    terminology: Terminology,
    path: Path = DEFAULT_CROSSWALK_PATH,
) -> Crosswalk:
    """Load and validate the committed crosswalk artifact.

    Args:
        terminology: Target table every successor must belong to.
        path: JSON artifact built by ``scripts/build_crosswalk.py``.

    Returns:
        A ready resolver over the target table.

    Raises:
        CrosswalkError: If the artifact is missing or malformed.
    """
    if not path.is_file():
        raise CrosswalkError(
            f"crosswalk artifact not found: {path}; run "
            "`uv run python scripts/build_crosswalk.py --download`"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CrosswalkError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(payload, dict):
        raise CrosswalkError(f"{path} does not hold a JSON object")
    if payload.get("version") != ARTIFACT_VERSION:
        raise CrosswalkError(
            f"{path} has version {payload.get('version')!r}; "
            f"expected {ARTIFACT_VERSION}"
        )
    raw_source = payload.get("source")
    source_fields = ("name", "edition", "url", "sha256", "license")
    if not isinstance(raw_source, dict) or any(
        not isinstance(raw_source.get(field), str) or not raw_source[field]
        for field in source_fields
    ):
        raise CrosswalkError(f"{path} has an incomplete source block")
    raw_mappings = payload.get("mappings")
    if not isinstance(raw_mappings, dict):
        raise CrosswalkError(f"{path} has no mappings object")
    mappings: dict[str, tuple[str, ...]] = {}
    for old, news in raw_mappings.items():
        if not isinstance(old, str) or not isinstance(news, list):
            raise CrosswalkError(f"{path} has a malformed mapping entry")
        if any(not isinstance(new, str) for new in news):
            raise CrosswalkError(f"{path} has a non-string successor for {old}")
        mappings[old] = tuple(news)
    try:
        return Crosswalk(
            mappings,
            CrosswalkSource(**{field: raw_source[field] for field in source_fields}),
            terminology.codes,
        )
    except (InvalidCodeError, ValueError) as error:
        raise CrosswalkError(f"{path}: {error}") from error


__all__ = [
    "ARTIFACT_VERSION",
    "CONVERSION_URL",
    "DEFAULT_CROSSWALK_PATH",
    "DEFAULT_SOURCE_PATH",
    "Crosswalk",
    "CrosswalkError",
    "CrosswalkSource",
    "load_crosswalk",
]
