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
#
# Optional environment:
#   GHCR_USER   GitHub user that owns the package (required for a private package)
#   GHCR_TOKEN  fine-grained PAT with read:packages, stored as an app secret
#   RESOURCE_GROUP (default cdi-demo-rg)
#   LOCATION       (default westeurope)
#   ENVIRONMENT    (default cdi-demo-env)
#   APP_NAME       (default cdi-demo)
#
# If GHCR_TOKEN is empty, the script assumes the GHCR package is public and
# strips the registry credentials, so Azure pulls anonymously.
#
# The script is idempotent: re-running it updates the existing app in place.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEMPLATE="${SCRIPT_DIR}/containerapp.yaml"

: "${IMAGE:?set IMAGE=ghcr.io/<owner>/<repo>:<commit-sha>}"
GHCR_USER="${GHCR_USER:-}"
GHCR_TOKEN="${GHCR_TOKEN:-}"
if [ -n "${GHCR_TOKEN}" ] && [ -z "${GHCR_USER}" ]; then
  echo "GHCR_USER is required when GHCR_TOKEN is set" >&2
  exit 1
fi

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

if az group show \
  --name "${RESOURCE_GROUP}" \
  --only-show-errors >/dev/null 2>&1; then
  # A resource group's location is metadata; resources can live in another
  # allowed region. Re-running with a different LOCATION must not fail here.
  :
else
  az group create \
    --name "${RESOURCE_GROUP}" \
    --location "${LOCATION}" \
    --only-show-errors >/dev/null
fi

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
if [ -n "${GHCR_TOKEN}" ]; then
  envsubst \
    '${APP_NAME} ${LOCATION} ${ENVIRONMENT_ID} ${IMAGE} ${GHCR_USER} ${GHCR_TOKEN}' \
    < "${TEMPLATE}" > "${RENDERED}"
else
  # Public package: drop the secret and registry block so Azure pulls without
  # credentials. The marker comments make the public/private switch one sed.
  envsubst \
    '${APP_NAME} ${LOCATION} ${ENVIRONMENT_ID} ${IMAGE} ${GHCR_USER} ${GHCR_TOKEN}' \
    < "${TEMPLATE}" \
    | sed '/^    # registry-start$/,/^    # registry-end$/d' > "${RENDERED}"
  echo "GHCR_TOKEN is empty; assuming the package is public and pulling anonymously."
fi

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

if [ -n "${CDI_DATABASE_URL:-}" ]; then
  az containerapp update \
    --name "${APP_NAME}" \
    --resource-group "${RESOURCE_GROUP}" \
    --set-env-vars "CDI_DATABASE_URL=${CDI_DATABASE_URL}" \
    --only-show-errors >/dev/null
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
