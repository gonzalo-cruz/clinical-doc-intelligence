"""Clinical Document Intelligence: documents to validated FHIR with coding."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("clinical-doc-intelligence")
except PackageNotFoundError:  # pragma: no cover - running from an uninstalled tree
    __version__ = "0.0.0"
