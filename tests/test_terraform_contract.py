"""Contract between the FO-09 deploy manifest and the FO-11 Terraform module.

Both paths deploy the same image and runtime; the environment variables are the
part that silently breaks a deploy when they drift. Terraform cannot read the
YAML at plan time, so the two files are compared here instead of trusted to stay
in sync by hand.

The apply script gets the same treatment: azurerm 4.x ignores the Azure CLI's
own subscription, so a missing export only shows up as a hard failure on the
first real plan — in Cloud Shell, minutes into the acceptance cycle.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "infra/azure/containerapp.yaml"
TERRAFORM = ROOT / "infra/terraform/main.tf"
VERIFY = ROOT / "infra/terraform/verify.sh"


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


def test_apply_exports_the_subscription_the_provider_requires() -> None:
    """The apply script sets the subscription azurerm 4.x no longer infers."""
    script = VERIFY.read_text(encoding="utf-8")
    expected = 'export ARM_SUBSCRIPTION_ID="$(az account show --query id -o tsv)"'
    assert expected in script


def test_offline_checks_ignore_the_apply_credentials() -> None:
    """TF_VAR_* exported for --apply must not reach the mocked plan tests."""
    script = VERIFY.read_text(encoding="utf-8")
    assert 'for name in "${!TF_VAR_@}"' in script
    assert '( unset_tf_vars; terraform -chdir="${TF_DIR}" test' in script
