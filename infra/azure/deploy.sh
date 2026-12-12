#!/usr/bin/env bash
# Deploy the CDI demo image to Azure Container Apps (FO-09).
#
# Run from a shell where `az login` succeeded (Azure Cloud Shell works even when
# the university tenant blocks local `az login`). The script creates a
# consumption-plan environment with no Log Analytics workspace, so an idle app
# scales to zero and stays inside the Container Apps free grant.
#
# Required environment:
#   IMAGE       ghcr.io/<owner>/<repo>:<commit-sha> from the CI publish job
#   GHCR_USER   GitHub user that owns the package
#   GHCR_TOKEN  fine-grained PAT with read:packages (stored as an app secret)
#
# Optional environment:
#   RESOURCE_GROUP (default cdi-demo-rg)
#   LOCATION       (default westeurope)
#   ENVIRONMENT    (default cdi-demo-env)
#   APP_NAME       (default cdi-demo)
#
# The script is idempotent: re-running it updates the existing app in place.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEMPLATE="${SCRIPT_DIR}/containerapp.yaml"

: "${IMAGE:?set IMAGE=ghcr.io/<owner>/<repo>:<commit-sha>}"
: "${GHCR_USER:?set GHCR_USER to the GitHub user that owns the GHCR package}"
: "${GHCR_TOKEN:?set GHCR_TOKEN to a PAT with read:packages}"

RESOURCE_GROUP="${RESOURCE_GROUP:-cdi-demo-rg}"
LOCATION="${LOCATION:-westeurope}"
ENVIRONMENT="${ENVIRONMENT:-cdi-demo-env}"
APP_NAME="${APP_NAME:-cdi-demo}"

command -v az >/dev/null || {
  echo "az CLI is required; run this in Azure Cloud Shell" >&2
  exit 1
}
command -v envsubst >/dev/null || {
  echo "envsubst is required (apt install gettext-base)" >&2
  exit 1
}

az extension add --name containerapp --upgrade --only-show-errors

az group create \
  --name "${RESOURCE_GROUP}" \
  --location "${LOCATION}" \
  --only-show-errors >/dev/null

if ! az containerapp env show \
  --name "${ENVIRONMENT}" \
  --resource-group "${RESOURCE_GROUP}" \
  --only-show-errors >/dev/null 2>&1; then
  # No Log Analytics destination: the demo logs to the replica only, so there is
  # no workspace to pay for and no ingestion bill.
  az containerapp env create \
    --name "${ENVIRONMENT}" \
    --resource-group "${RESOURCE_GROUP}" \
    --location "${LOCATION}" \
    --logs-destination none \
    --only-show-errors
fi

ENVIRONMENT_ID="$(
  az containerapp env show \
    --name "${ENVIRONMENT}" \
    --resource-group "${RESOURCE_GROUP}" \
    --query id \
    --output tsv
)"

export APP_NAME LOCATION ENVIRONMENT_ID IMAGE GHCR_USER GHCR_TOKEN
RENDERED="$(mktemp)"
trap 'rm -f "${RENDERED}"' EXIT
envsubst \
  '${APP_NAME} ${LOCATION} ${ENVIRONMENT_ID} ${IMAGE} ${GHCR_USER} ${GHCR_TOKEN}' \
  < "${TEMPLATE}" > "${RENDERED}"

if az containerapp show \
  --name "${APP_NAME}" \
  --resource-group "${RESOURCE_GROUP}" \
  --only-show-errors >/dev/null 2>&1; then
  az containerapp update \
    --name "${APP_NAME}" \
    --resource-group "${RESOURCE_GROUP}" \
    --yaml "${RENDERED}" \
    --only-show-errors
else
  az containerapp create \
    --name "${APP_NAME}" \
    --resource-group "${RESOURCE_GROUP}" \
    --yaml "${RENDERED}" \
    --only-show-errors
fi

FQDN="$(
  az containerapp show \
    --name "${APP_NAME}" \
    --resource-group "${RESOURCE_GROUP}" \
    --query properties.configuration.ingress.fqdn \
    --output tsv
)"

echo
echo "Public HTTPS origin: https://${FQDN}"
echo "Smoke test:"
echo "  CDI_DEPLOY_URL=https://${FQDN} uv run python scripts/smoke_deploy.py"
