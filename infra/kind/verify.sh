#!/usr/bin/env bash
# Verify the CDI Helm chart on a local kind cluster (FO-10).
#
#   infra/kind/verify.sh                 # create/reuse the cluster and verify
#   CDI_SKIP_BUILD=1 infra/kind/verify.sh  # reuse cdi-api:kind
#   CDI_INSTALL_INGRESS=0 infra/kind/verify.sh  # skip the ingress controller
#
# What it proves, in order:
#   1. the chart installs and the Deployment becomes ready with its probes;
#   2. /health/ready reports ready and /metrics exposes the cdi_* families;
#   3. an upgrade rolls the pod and a rollback restores the previous config;
#   4. the Ingress serves /health/ready through ingress-nginx (when installed).
#
# The cluster is left running for inspection. Remove it with:
#   kind delete cluster --name cdi
#
# Requirements: docker, kind, kubectl, helm, curl.

set -euo pipefail

CLUSTER="${CDI_CLUSTER:-cdi}"
RELEASE="${CDI_RELEASE:-cdi}"
NAMESPACE="${CDI_NAMESPACE:-cdi}"
IMAGE="${CDI_IMAGE:-cdi-api:kind}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CHART="${ROOT}/infra/helm/cdi"
VALUES="${CHART}/values-kind.yaml"
KIND_CONFIG="${SCRIPT_DIR}/kind-config.yaml"

for tool in docker kind kubectl helm curl; do
  command -v "${tool}" >/dev/null || {
    echo "${tool} is required" >&2
    exit 1
  }
done

echo "==> Cluster ${CLUSTER}"
if ! kind get clusters | grep -qx "${CLUSTER}"; then
  kind create cluster --name "${CLUSTER}" --config "${KIND_CONFIG}" --wait 180s
fi

if [[ "${CDI_SKIP_BUILD:-0}" != "1" ]]; then
  echo "==> Build ${IMAGE}"
  docker build --target runtime -t "${IMAGE}" "${ROOT}"
fi

echo "==> Load ${IMAGE} into ${CLUSTER}"
kind load docker-image "${IMAGE}" --name "${CLUSTER}"

# Parse repository:tag without requiring a registry-aware tool.
IMAGE_REPOSITORY="${IMAGE%:*}"
IMAGE_TAG="${IMAGE##*:}"

echo "==> Install revision 1"
# A clean install makes the rollback target deterministic across reruns.
helm uninstall "${RELEASE}" --namespace "${NAMESPACE}" --ignore-not-found >/dev/null 2>&1 || true
helm upgrade --install "${RELEASE}" "${CHART}" \
  --namespace "${NAMESPACE}" --create-namespace \
  --values "${VALUES}" \
  --set-string "image.repository=${IMAGE_REPOSITORY}" \
  --set-string "image.tag=${IMAGE_TAG}" \
  --wait --timeout 5m

kubectl -n "${NAMESPACE}" rollout status "deployment/${RELEASE}" --timeout=180s

if [[ "${CDI_INSTALL_INGRESS:-1}" == "1" ]]; then
  echo "==> ingress-nginx"
  # Pinned to the kind flavour of the controller: host ports 80/443 land on
  # kind's 18080/18443 mapping from infra/kind/kind-config.yaml.
  kubectl apply -f https://raw.githubusercontent.com/kubernetes/ingress-nginx/controller-v1.12.0/deploy/static/provider/kind/deploy.yaml
  kubectl -n ingress-nginx wait \
    --for=condition=Available deployment/ingress-nginx-controller --timeout=180s
fi

echo "==> Readiness and metrics through the Service"
PORT_FORWARD_PID=""

start_port_forward() {
  if [[ -n "${PORT_FORWARD_PID}" ]]; then
    kill "${PORT_FORWARD_PID}" 2>/dev/null || true
    wait "${PORT_FORWARD_PID}" 2>/dev/null || true
  fi
  kubectl -n "${NAMESPACE}" port-forward "svc/${RELEASE}" 18000:8000 \
    >/tmp/cdi-kind-port-forward.log 2>&1 &
  PORT_FORWARD_PID=$!
  for _ in $(seq 1 30); do
    if curl -fsS http://127.0.0.1:18000/health/ready >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  echo "port-forward did not become ready; see /tmp/cdi-kind-port-forward.log" >&2
  return 1
}

trap '[[ -n "${PORT_FORWARD_PID}" ]] && kill "${PORT_FORWARD_PID}" 2>/dev/null || true' EXIT

start_port_forward

READY="$(curl -fsS http://127.0.0.1:18000/health/ready)"
echo "${READY}"
case "${READY}" in
  *'"status":"ready"'*) ;;
  *)
    echo "readiness did not report ready" >&2
    exit 1
    ;;
esac

METRICS="$(curl -fsS http://127.0.0.1:18000/metrics)"
for family in cdi_policy_info cdi_aci_alpha_t cdi_review_pending; do
  grep -q "^${family}" <<<"${METRICS}" || {
    echo "metrics missing ${family}" >&2
    exit 1
  }
done
echo "metrics OK ($(grep -c '^cdi_' <<<"${METRICS}") cdi_* lines)"

if [[ "${CDI_INSTALL_INGRESS:-1}" == "1" ]]; then
  echo "==> Readiness through the Ingress"
  # The controller may answer 503 until its endpoints and webhook settle.
  for _ in $(seq 1 90); do
    if curl -fsS -H 'Host: cdi.localhost' http://127.0.0.1:18080/health/ready; then
      echo
      break
    fi
    sleep 2
  done
  curl -fsS -H 'Host: cdi.localhost' http://127.0.0.1:18080/health/ready >/dev/null
fi

echo "==> Upgrade revision 2 (DEBUG logging)"
helm upgrade "${RELEASE}" "${CHART}" \
  --namespace "${NAMESPACE}" \
  --reuse-values \
  --set-string config.logLevel=DEBUG \
  --wait --timeout 5m
kubectl -n "${NAMESPACE}" rollout status "deployment/${RELEASE}" --timeout=180s
[[ "$(kubectl -n "${NAMESPACE}" get configmap "${RELEASE}" -o jsonpath='{.data.CDI_LOG_LEVEL}')" == "DEBUG" ]]
start_port_forward
curl -fsS http://127.0.0.1:18000/health/ready >/dev/null

echo "==> Rollback to revision 1"
helm rollback "${RELEASE}" 1 --namespace "${NAMESPACE}" --wait --timeout 5m
kubectl -n "${NAMESPACE}" rollout status "deployment/${RELEASE}" --timeout=180s
[[ "$(kubectl -n "${NAMESPACE}" get configmap "${RELEASE}" -o jsonpath='{.data.CDI_LOG_LEVEL}')" == "INFO" ]]
start_port_forward
curl -fsS http://127.0.0.1:18000/health/ready

echo
echo "FO-10 verification passed."
