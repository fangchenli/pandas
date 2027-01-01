#!/usr/bin/env bash
# Creates the cluster, the storage and the image. COSTS MONEY until ./down.sh.
#
#     ./up.sh COMMIT           # of the fork, already pushed
#     DAFT=1 ./up.sh COMMIT    # also the image for ./job.sh --daft
source "$(dirname "$0")/names.sh"
COMMIT=${1:?the commit of the fork to build}
WORKERS=${WORKERS:-3}

azure group create -n "$GROUP" -l "$LOCATION" --tags project=lazy-pandas -o none
azure deployment group create -g "$GROUP" -n cluster -f cluster.bicep \
    -p mostWorkers="$WORKERS" -o none
registry=$(output registry)
# (with the group, or az looks in the default one of this machine, if it has one)
build() {
    local name=$1
    shift
    azure acr build -g "$GROUP" --registry "$registry" --image "pipeline:$name" \
        --build-arg COMMIT="$COMMIT" "$@" -f Dockerfile . -o none
}
if [[ -n ${DAFT:-} ]]; then
    # (Daft writes to Blob storage with adlfs, and imports pyiceberg for it)
    build "$COMMIT-daft" --build-arg RAY="$DAFT_RAY" --build-arg ARROW=25.0.1 \
        --build-arg OTHERS="daft==0.7.26,adlfs==2026.8.0,pyiceberg==0.12.0" &
    daft=$!
fi
build "$COMMIT"
[[ -z ${DAFT:-} ]] || wait "$daft"

azure aks get-credentials -g "$GROUP" -n "$(output cluster)" --file "$KUBECONFIG" \
    --overwrite-existing
kubectl apply --server-side \
    -k "https://github.com/ray-project/kuberay/ray-operator/config/default?ref=$KUBERAY"
kubectl apply -f - <<YAML
apiVersion: v1
kind: ServiceAccount
metadata:
  name: pipeline
  annotations: {azure.workload.identity/client-id: $(output identity)}
YAML
kubectl rollout status deployment/kuberay-operator --timeout 5m
echo "$registry.azurecr.io/pipeline:$COMMIT" > .image
echo "raw:     abfss://raw@$(output account).dfs.core.windows.net"
echo "curated: abfss://curated@$(output account).dfs.core.windows.net"
