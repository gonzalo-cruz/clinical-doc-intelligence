# Azure Container Apps deploy (FO-09)

The public demo runs the same image Compose runs, with two differences:

- the image is self-contained: `evals/deploy/` carries a benchmark-calibrated
  bundle and the replay cache for one visibly degraded Spanish and one English
  discharge summary;
- `scripts/start_deploy.py` seeds `@production` into a container-local SQLite
  registry before uvicorn starts, so no MLflow server is deployed.

`CDI_DEMO_MODE=replay` is the default. A miss in the recorded cache is a 503,
never a provider call, which keeps the public URL free and quota-safe.

## Deploy from Azure Cloud Shell

The university tenant blocks local `az login` (`AADSTS50105`), but
`https://shell.azure.com` authenticates with the student account directly.

1. Commit and push the FO-09 files to `main`, then wait for the
   **publish-image** job in GitHub Actions. The image tag is the pushed commit
   SHA, so `git rev-parse HEAD` in Cloud Shell names the same image.
2. Optional, private package only: create a fine-grained GitHub PAT with
   **read:packages**. For a public package, skip the PAT entirely:
   GitHub → **Packages** → the image package → **Package settings** →
   **Change visibility** → **Public**. `deploy.sh` strips the registry block
   when `GHCR_TOKEN` is empty and Azure pulls anonymously.
3. In Cloud Shell, clone the repo and run:

```bash
git clone https://github.com/gonzalo-cruz/clinical-doc-intelligence.git
cd clinical-doc-intelligence
export IMAGE="ghcr.io/gonzalo-cruz/clinical-doc-intelligence:$(git rev-parse HEAD)"
# Private package only:
read -rp "GitHub user: " GHCR_USER
read -rsp "GitHub PAT with read:packages: " GHCR_TOKEN; echo
export GHCR_USER GHCR_TOKEN
bash infra/azure/deploy.sh
```

Do not paste the angle-bracket forms (`<commit-sha>`, `<pat>`): bash treats `<`
as input redirection.

The script creates, in the active subscription:

| Resource | Value |
|---|---|
| Resource group | `cdi-demo-rg` |
| Region | `westeurope` |
| Container Apps environment | `cdi-demo-env` (`--logs-destination none`) |
| Container App | `cdi-demo` |
| Ingress | external, managed HTTPS, target port `8000` |
| Scale | `minReplicas: 0`, `maxReplicas: 1`, 0.25 CPU / 0.5 GiB |
| Probes | readiness `/health/ready`, liveness `/health/live` |
| Secret | `ghcr-token` (the PAT is never written to the repo) |

A resource group's location is only metadata. If `cdi-demo-rg` already exists in
another region, the script reuses it and creates the environment in `LOCATION`;
it does not try to move or recreate the group.

The final line prints the public `https://<app>.<region>.azurecontainerapps.io`
origin and the smoke command.

## Verify the live URL

```bash
read -rp "Public https origin: " CDI_DEPLOY_URL
export CDI_DEPLOY_URL
uv run python scripts/smoke_deploy.py
```

The smoke drives both preloaded notes through:

1. `POST /v1/extract` in replay mode;
2. evidence spans that map back to the note text;
3. FHIR `Patient` + clinical resources;
4. a flagged review ticket with escalated fields;
5. accepted verdicts plus audited auto-accepted fields that move `alpha_t`.

## Cost

The consumption plan scales to zero when idle. Azure for Students includes the
Container Apps monthly free grant (180,000 vCPU-seconds, 360,000 GiB-seconds and
2 million requests). With `minReplicas: 0` and no Log Analytics workspace, an
idle demo costs EUR 0/month; a smoke run consumes a few vCPU-seconds.

The container-local SQLite fallback is ephemeral: scaling to zero discards
pending reviews and `alpha_t` unless you set `CDI_DATABASE_URL` to a managed
Postgres (`postgresql+psycopg://user:password@host:5432/cdi`). With that URL the
review queue and online ACI budget survive scale-to-zero restarts and replicas
can share them; `deploy.sh` substitutes the optional variable into the
manifest and Terraform exposes the same `database_url` input.

## Terraform path

`infra/terraform/` provisions the same app and environment (plus a capped Log
Analytics workspace) with `min_replicas = 0`. Use it when you want the
declarative path; this script remains the no-Terraform fallback. See
`infra/terraform/README.md` for the offline checks and the guarded
`verify.sh --apply` cycle in an isolated test resource group.

## Portal fallback

If Cloud Shell is unavailable, create the Container App in `portal.azure.com`
with the same values from `containerapp.yaml`: image and registry credentials,
external ingress on 8000, readiness `/health/ready`, liveness `/health/live`,
`min replicas 0`, `max replicas 1`, and the environment variables listed there.
The deployment is not considered verified until the smoke command above passes.
