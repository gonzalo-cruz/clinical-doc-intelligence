"""Errors the conformal layer raises when its inputs cannot be trusted."""

from __future__ import annotations


class ConformalError(RuntimeError):
    """The runs or predictions cannot be calibrated or evaluated as given."""
