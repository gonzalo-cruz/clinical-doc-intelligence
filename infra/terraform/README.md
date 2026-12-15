# Terraform for the Azure demo (FO-11)

Provisions the same scale-to-zero Azure Container App that `FO-09` deployed by
hand, plus the Log Analytics workspace `FO-11` adds. `infra/azure/deploy.sh`
stays as the no-Terraform path; both read the same runtime contract
(`infra/azure/containerapp.yaml`), so the image, probes, port and `CDI_*`
environment variables cannot drift.

## What it creates

| Resource | Default | Notes |
|---|---|---|
| Resource group | reuse `cdi-demo-rg` | set `create_resource_group=true` for an isolated test group |
| Log Analytics workspace | `<environment>-logs` | `PerGB2018`, 30-day retention, 0.1 GB/day cap |
| Container Apps environment | `cdi-demo-env` | `logs_destination = log-analytics`; stream-only when disabled |
| Container App | `cdi-demo` | external HTTPS on 8000, readiness `/health/ready`, liveness `/health/live`, 0.25 CPU / 0.5 GiB |
| Scale | `min_replicas = 0`, `max_replicas = 1` | scales to zero by default; raise `max_replicas` with `database_url` set for shared-state replicas |
| Shared state | `database_url = ""` | optional Postgres URL; empty keeps the container-local SQLite fallback (ephemeral across scale-to-zero) |
| GHCR wiring | public by default | with `ghcr_token` set, the PAT becomes the `ghcr-token` app secret and a `ghcr.io` registry block |

**Idle cost is EUR 0/month on the Container Apps consumption plan:** no replica
runs at zero, the managed environment has no fixed fee, and the Log Analytics
workspace has no fixed fee either. Ingestion is capped at 0.1 GB/day (~3 GB per
month, inside the Azure Monitor free grant). A smoke run costs a few
vCPU-seconds. Set `enable_log_analytics = false` to return to `FO-09`'s
stream-only logs.

## Offline checks (what CI runs)

```bash
infra/terraform/verify.sh
```

This needs no Azure subscription and no credentials. It runs:

1. `terraform fmt -recursive -check`
2. `terraform init -backend=false`
3. `terraform validate`
4. `terraform test` — five plan-only runs against a mocked AzureRM provider.
   The tests assert scale-to-zero, the probe paths, image propagation, the
   GHCR secret/registry wiring, the Log Analytics daily cap, and that disabling
   the workspace really creates nothing.

The `terraform-validate` job in `.github/workflows/ci.yml` runs the same steps
and gates the image publish. The mocked plan tests run against the module
defaults: `TF_VAR_*` exported for `--apply` (the image, GHCR credentials) are
scrubbed for the test step, so a private package cannot flip the public-package
assertion. A separate `terraform-plan` job is **off by
default**: set the repository variable `TF_PLAN_ENABLED=true` and configure
GitHub OIDC federation to an Azure app (`AZURE_CLIENT_ID`,
`AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`) to plan against the real
subscription on pushes to `main`. It never applies, and it skips pull requests
because fork PRs cannot read those secrets.

## Real apply → smoke → destroy

The university Entra tenant blocks local `az login` (`AADSTS50105`), so run the
cycle in [Azure Cloud Shell](https://shell.azure.com). From a fresh clone:

```bash
export TF_VAR_image="ghcr.io/gonzalo-cruz/clinical-doc-intelligence:$(git rev-parse HEAD)"
infra/terraform/verify.sh --apply
```

`--apply` is guarded:

- it refuses `cdi-demo-rg`, so it cannot touch the live `FO-09` demo;
- it uses `cdi-tf-verify-rg` by default and creates it;
- it exports `ARM_SUBSCRIPTION_ID` from the signed-in `az` account (azurerm 4.x
  needs it even with Azure CLI auth);
- it applies, waits for the public origin, runs `scripts/smoke_deploy.py`
  against it, and destroys the group from an `EXIT` trap (a failed smoke still
  cleans up). The plan is written to `infra/terraform/cdi.tfplan` (gitignored)
  and applied exactly as saved;
- `CDI_TF_KEEP=1` keeps the group for inspection instead of destroying it.

The smoke needs `uv` for the repo dependencies. Install it first if Cloud Shell
does not have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

To inspect the plan before applying:

```bash
export ARM_SUBSCRIPTION_ID="$(az account show --query id -o tsv)"
terraform -chdir=infra/terraform init
terraform -chdir=infra/terraform plan \
  -var "image=${TF_VAR_image}" \
  -var "resource_group_name=cdi-tf-plan-rg" \
  -var "create_resource_group=true"
```

## Adopting the existing FO-09 app

`create_resource_group=false` reuses `cdi-demo-rg`. Terraform does not read the
existing app: either let it manage a different `app_name`/`environment_name`, or
import both resources before the first apply:

```bash
terraform -chdir=infra/terraform import \
  module.environment.azurerm_container_app_environment.this \
  /subscriptions/<sub>/resourceGroups/cdi-demo-rg/providers/Microsoft.App/managedEnvironments/cdi-demo-env
terraform -chdir=infra/terraform import \
  module.app.azurerm_container_app.this \
  /subscriptions/<sub>/resourceGroups/cdi-demo-rg/providers/Microsoft.App/containerApps/cdi-demo
```

The FO-09 environment was created with `--logs-destination none`; importing it
with `enable_log_analytics = true` plans an update. Leave the flag false to
keep the stream-only posture, or accept the workspace.

## Private GHCR package

The package is public by default, which needs no credentials. For a private
package, pass the token through the environment; do not write it to a tfvars
file that git tracks:

```bash
read -rp "GitHub user: " TF_VAR_ghcr_username
read -rsp "PAT with read:packages: " TF_VAR_ghcr_token; echo
export TF_VAR_ghcr_username TF_VAR_ghcr_token
```

The token is stored in the Container App secret and, inevitably, in Terraform
state. Local state is the default here because the demo is disposable. For a
shared or long-lived deployment, configure an encrypted remote backend
(`azurerm` backend on a Storage Account) before the first apply.

## Gotchas

- Terraform **1.7+** is required for `mock_provider` in `terraform test`; CI
  pins 1.10.5.
- `:latest` is rejected: the image must be the commit-SHA tag CI published.
- The provider declares only `Microsoft.App` and `Microsoft.OperationalInsights`
  for registration. Extend that list before adding resources from other
  services.- The first request after idle pays a cold start (the readiness probe allows
  up to six 10-second attempts).
- A resource group's location is metadata. If `cdi-demo-rg` already exists in
  another region, reusing it with a different `location` is allowed.
