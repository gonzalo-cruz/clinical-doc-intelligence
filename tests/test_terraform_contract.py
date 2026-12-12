"""Contract between the FO-09 deploy manifest and the FO-11 Terraform module.

Both paths deploy the same image and runtime; the environment variables are the
part that silently breaks a deploy when they drift. Terraform cannot read the
YAML at plan time, so the two files are compared here instead of trusted to stay
in sync by hand.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "infra/azure/containerapp.yaml"
TERRAFORM = ROOT / "infra/terraform/main.tf"


def _manifest_environment() -> dict[str, str]:
    """The container environment variables from the deploy manifest."""
    data: dict[str, Any] = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    env = data["properties"]["template"]["containers"][0]["env"]
    return {item["name"]: item["value"] for item in env}


def _terraform_environment() -> dict[str, str]:
    """The environment_variables locals block from the Terraform root module."""
    text = TERRAFORM.read_text(encoding="utf-8")
    block = text.split("environment_variables = {", 1)[1].split("}", 1)[0]
    pairs = re.findall(r'^\s*([A-Z0-9_]+)\s*=\s*"([^"]*)"', block, re.MULTILINE)
    return dict(pairs)


def test_terraform_carries_the_same_runtime_environment() -> None:
    """A new CDI_* variable must land in both deployment paths."""
    assert _terraform_environment() == _manifest_environment()
