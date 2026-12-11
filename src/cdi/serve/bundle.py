"""Resolve the active pipeline bundle by alias for the serving layer (FO-03).

The service never hardcodes a bundle version. It asks the registry for the
``@production`` alias, keeps the returned bundle for its decision path, and
stamps ``bundle_version`` on every response. Moving the alias to another
version is therefore an operational action, not a code change.

FO-04's FastAPI application imports :class:`BundleLoader`. The cache is
deliberate: a registry round trip and artifact download per request would add
latency and a new failure mode. ``refresh()`` picks up a promotion or rollback
and is what a reload endpoint should call.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from cdi.observe.registry import (
    ALIASES,
    BUNDLE_ALIAS_ENV,
    DEFAULT_MODEL_NAME,
    PRODUCTION_ALIAS,
    BundleError,
    BundleRegistry,
    LoadedBundle,
)


class BundleLoader:
    """Load and cache the bundle named by one registry alias."""

    def __init__(
        self,
        *,
        alias: str | None = None,
        tracking_uri: str | None = None,
        model_name: str = DEFAULT_MODEL_NAME,
        registry: BundleRegistry | None = None,
    ) -> None:
        """Configure the alias and its registry.

        Args:
            alias: Alias to resolve. Defaults to ``$CDI_BUNDLE_ALIAS``, then
                ``production``.
            tracking_uri: MLflow tracking URI; ignored when ``registry`` is
                given.
            model_name: Registered-model name; ignored when ``registry`` is
                given.
            registry: Pre-built registry, useful in tests and for callers that
                already resolved the store.

        Raises:
            BundleError: If the alias is not part of the documented contract,
                or both a registry and registry settings are supplied.
        """
        resolved = alias or os.environ.get(BUNDLE_ALIAS_ENV, PRODUCTION_ALIAS)
        if resolved not in ALIASES:
            raise BundleError(
                f"unknown alias {resolved!r}; expected one of {', '.join(ALIASES)}"
            )
        if registry is not None and (
            tracking_uri is not None or model_name != DEFAULT_MODEL_NAME
        ):
            raise BundleError(
                "pass either registry or tracking_uri/model_name, not both"
            )
        self.alias = resolved
        self.registry = registry or BundleRegistry(
            tracking_uri=tracking_uri,
            model_name=model_name,
        )
        self._cached: LoadedBundle | None = None

    def load(self, *, refresh: bool = False) -> LoadedBundle:
        """Return the active bundle, fetching it on first use or on refresh.

        Args:
            refresh: Re-resolve the alias even when a bundle is cached. A
                promotion or rollback becomes visible on the next call.

        Returns:
            The active bundle.
        """
        if refresh or self._cached is None:
            self._cached = self.registry.load(self.alias)
        return self._cached

    def refresh(self) -> LoadedBundle:
        """Re-resolve the alias, discarding the cached bundle."""
        return self.load(refresh=True)

    def stamp(self, response: Mapping[str, Any]) -> dict[str, Any]:
        """Return a response body stamped with the cached bundle version.

        Args:
            response: JSON-ready response body.

        Returns:
            A copy of the body with ``bundle_version`` set.
        """
        return self.load().stamp(response)


__all__ = ["BundleLoader"]
