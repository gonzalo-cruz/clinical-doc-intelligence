# CDI Helm chart (FO-10)

Deploys the clinical document intelligence API on Kubernetes: the same image
Compose and Azure Container Apps run, with readiness/liveness probes, resource
limits, a ConfigMap and optional provider Secret, an HPA, a Prometheus Operator
`ServiceMonitor`, and an Ingress.

## What it creates

| Object | Default | Notes |
|---|---|---|
| Deployment | 1 replica fallback | non-root uid 10001, read-only root FS, `RuntimeDefault` seccomp |
| Service | ClusterIP :8000 | named port `http` |
| ConfigMap | yes | `CDI_*` runtime settings, checksum-annotated so config changes roll pods |
| Secret | no | only with `secrets.create=true`; replay mode needs no provider keys |
| Postgres | yes | shared transactional review queue and `alpha_t`; emptyDir unless persistence is enabled |
| ServiceAccount | yes | token automount off; the API does not call the API server |
| HPA | yes | scales the API now that state is shared (V2-05) |
| ServiceMonitor | no | needs the Prometheus Operator CRDs |
| Ingress | no | enable on a cluster with an ingress controller |

## Install

```bash
# Production-ish: registry image published by CI, immutable SHA tag.
helm upgrade --install cdi infra/helm/cdi -n cdi --create-namespace \
  --set image.tag="$(git rev-parse HEAD)" --wait

kubectl -n cdi port-forward svc/cdi 8000:8000
curl -fsS http://127.0.0.1:8000/health/ready
curl -fsS http://127.0.0.1:8000/metrics
```

The image runs `scripts/start_deploy.py`, which seeds the committed deploy
bundle into a container-local SQLite registry and then starts uvicorn. Replay
mode is the default: `/v1/extract` serves the recorded cache and never calls a
provider. Pending review tickets and `alpha_t` live in the chart-managed
Postgres (or `config.databaseUrl`), so replicas share the queue and the budget.
Set `postgres.persistence.enabled=true` or point `config.databaseUrl` at a
managed Postgres for durable state across Postgres pod restarts.

The GHCR package is private by default. Create a pull secret and pass it as
`imagePullSecrets`, or make the package public:

```bash
kubectl -n cdi create secret docker-registry ghcr-pull \
  --docker-server=ghcr.io --docker-username=<user> --docker-password=<token>
helm upgrade cdi infra/helm/cdi -n cdi --reuse-values \
  --set 'imagePullSecrets[0].name=ghcr-pull'
```

Provider keys are only for `config.demoMode: live`. Do not put them in a values
file that git tracks; use `--set-string secrets.providerKeys.GEMINI_API_KEY=...`
or, better, `secrets.existingSecret` pointing at a Secret managed outside the
chart.

```bash
kubectl -n cdi create secret generic cdi-provider-keys \
  --from-literal=GEMINI_API_KEY="$GEMINI_API_KEY"
helm upgrade cdi infra/helm/cdi -n cdi \
  --reuse-values --set secrets.existingSecret=cdi-provider-keys
```

## Upgrade and rollback

```bash
helm history cdi -n cdi
helm upgrade cdi infra/helm/cdi -n cdi --reuse-values \
  --set image.tag="<new-sha>" --wait
helm rollback cdi <revision> -n cdi --wait
```

`revisionHistoryLimit: 3` keeps the last three ReplicaSets so a rollback is a
real pod-level rollback, not just a manifest edit.

## Local kind cluster

`infra/kind/verify.sh` is the executable acceptance check:

```bash
infra/kind/verify.sh              # build image, create/reuse cluster, verify
CDI_SKIP_BUILD=1 infra/kind/verify.sh
CDI_INSTALL_INGRESS=0 infra/kind/verify.sh
kind delete cluster --name cdi
```

It installs the chart with `values-kind.yaml`, waits for readiness, checks
`/health/ready` and the `cdi_*` metric families through a port-forward, verifies
the Ingress through ingress-nginx on `http://127.0.0.1:18080` (`Host:
cdi.localhost`), upgrades to `config.logLevel=DEBUG`, rolls back to revision 1,
and asserts the ConfigMap reverted. The kind config maps host ports
18080/18443 to the controller's 80/443.

## Values

The full set is in [`values.yaml`](values.yaml). The ones that matter:

| Key | Default | Why |
|---|---|---|
| `replicaCount` | `1` | fallback when HPA is disabled; pending tickets and `alpha_t` live in the shared store |
| `image.repository` / `image.tag` | GHCR repo / chart appVersion | CI publishes commit-SHA tags |
| `config.demoMode` | `replay` | safe demo: cache hits, never a provider call |
| `config.*` | paths under `/app` and `/var/lib/cdi` | matches the image's deploy entrypoint |
| `config.databaseUrl` | `""` | explicit Postgres/SQLite URL; empty uses the chart-managed Postgres |
| `postgres.enabled` | `true` | shared transactional store for multi-replica API pods |
| `secrets.existingSecret` | `""` | read credentials from a pre-existing Secret |
| `resources` | 100m/256Mi requests, 1 CPU/1Gi limits | replay serving is light |
| `autoscaling.enabled` | `true` | HPA scales the API; state is shared through `CDI_DATABASE_URL` |
| `serviceMonitor.enabled` | `false` | requires the operator CRDs |
| `ingress.enabled` | `false` | `values-kind.yaml` turns it on with nginx |

## Validation in CI

The `helm-validate` job runs on every push and pull request:

```bash
helm lint infra/helm/cdi --strict
helm template ... | kubeconform -strict -summary
```

It renders the defaults and a full feature set (`autoscaling`, `ServiceMonitor`,
`Ingress`, `Secret` enabled) and validates both against Kubernetes 1.31 schemas
plus the CRDs catalog for `ServiceMonitor`. The kind run is manual/local: it
bootstraps a Docker-backed cluster and pulls a node image, which is minutes of
setup that do not belong on every pull request.
