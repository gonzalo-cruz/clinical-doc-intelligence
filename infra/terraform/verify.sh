#!/usr/bin/env bash
# Terraform acceptance for FO-11.
#
# Default (no Azure credentials needed): format, init without a backend,
# validate, and plan-only contract tests against a mocked AzureRM provider.
#
# --apply runs the real cycle the task asks for: apply an isolated test
# resource group, smoke the public URL, then destroy it. It needs an
# authenticated `az` session (Azure Cloud Shell works when local `az login` is
# blocked by the university tenant) and the uv dependencies for the smoke.
#
# Usage:
#   infra/terraform/verify.sh
#   TF_VAR_image="ghcr.io/<owner>/<repo>:$(git rev-parse HEAD)" \
#     infra/terraform/verify.sh --apply
#
# Environment:
#   TF_VAR_image              immutable image reference (required for --apply)
#   TF_VAR_resource_group_name test RG (default cdi-tf-verify-rg; cdi-demo-rg is refused)
#   CDI_TF_KEEP=1             keep the test RG after a successful smoke
#
# The destroy runs from an EXIT trap, so a failed smoke still cleans up.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
TF_DIR="${SCRIPT_DIR}"
MODE="${1:-check}"

usage() {
  sed -n '2,/^$/p' "${BASH_SOURCE[0]}" |
    sed -e 's/^# \{0,1\}//' -e '${/^$/d;}'
  exit 2
}

case "${MODE}" in
  check | --check) ;;
  apply | --apply) ;;
  -h | --help) usage ;;
  *) usage ;;
esac

command -v terraform >/dev/null || {
  echo "terraform is required (>= 1.7, for mock_provider): https://developer.hashicorp.com/terraform/install" >&2
  exit 1
}

echo "==> terraform fmt -check"
terraform -chdir="${TF_DIR}" fmt -recursive -check

echo "==> terraform init (no backend)"
terraform -chdir="${TF_DIR}" init -backend=false -input=false >/dev/null

echo "==> terraform validate"
terraform -chdir="${TF_DIR}" validate -no-color

echo "==> terraform test (mocked provider, plan only)"
# `terraform test` also reads TF_VAR_* from the caller's shell. An --apply run
# exports the image and, for a private package, the GHCR credentials; scrubbing
# them keeps the mocked plan on the defaults the assertions describe.
unset_tf_vars() {
  local name
  for name in "${!TF_VAR_@}"; do
    unset "${name}"
  done
}
( unset_tf_vars; terraform -chdir="${TF_DIR}" test -no-color )

if [ "${MODE}" != "apply" ] && [ "${MODE}" != "--apply" ]; then
  echo
  echo "Offline checks passed. No Azure resources were read or written."
  echo "For the real cycle: TF_VAR_image=... ${0} --apply"
  exit 0
fi

# ---------------------------------------------------------------------------
# Real apply -> smoke -> destroy. Only against an isolated test resource group.
# ---------------------------------------------------------------------------
command -v az >/dev/null || {
  echo "az CLI is required for --apply; run this in Azure Cloud Shell" >&2
  exit 1
}
command -v uv >/dev/null || {
  echo "uv is required for the smoke; install it: https://docs.astral.sh/uv/" >&2
  exit 1
}
az account show >/dev/null 2>&1 || {
  echo "az is not logged in; run 'az login' (or use https://shell.azure.com)" >&2
  exit 1
}

# azurerm 4.x requires the subscription even when it authenticates through the
# Azure CLI session, so take it from the account `az` already knows about.
export ARM_SUBSCRIPTION_ID="$(az account show --query id -o tsv)"
: "${ARM_SUBSCRIPTION_ID:?no subscription in the az session}"

: "${TF_VAR_image:?set TF_VAR_image to the immutable GHCR image CI published}"
TEST_RG="${TF_VAR_resource_group_name:-cdi-tf-verify-rg}"
if [ "${TEST_RG}" = "cdi-demo-rg" ]; then
  echo "refusing --apply on cdi-demo-rg: run the cycle in an isolated test RG" >&2
  exit 2
fi

export TF_VAR_resource_group_name="${TEST_RG}"
export TF_VAR_create_resource_group=true

cleanup() {
  local status=$?
  if [ "${CDI_TF_KEEP:-0}" = "1" ]; then
    echo "CDI_TF_KEEP=1: leaving ${TEST_RG} in place" >&2
    return
  fi
  echo "==> destroy ${TEST_RG}"
  terraform -chdir="${TF_DIR}" destroy -auto-approve -input=false -no-color || {
    echo "destroy failed; inspect the RG before abandoning it" >&2
    status=1
  }
  exit "${status}"
}
trap cleanup EXIT

echo "==> apply into ${TEST_RG} (subscription: $(az account show --query name -o tsv))"
PLAN_FILE="${TF_DIR}/cdi.tfplan"
terraform -chdir="${TF_DIR}" plan -input=false -no-color -out="${PLAN_FILE}"
terraform -chdir="${TF_DIR}" apply -input=false -no-color "${PLAN_FILE}"

APP_URL="$(terraform -chdir="${TF_DIR}" output -raw app_url)"
echo "==> smoke ${APP_URL}"
cd "${ROOT_DIR}"
uv run python scripts/smoke_deploy.py --base-url "${APP_URL}"

echo "==> smoke passed; destroying the test resource group next"
