#!/usr/bin/env bash
# Creates the cluster, the storage and the image. COSTS MONEY until ./down.sh.
#
#     ./up.sh COMMIT      # of the fork, already pushed
source "$(dirname "$0")/names.sh"
COMMIT=${1:?the commit of the fork to build}
WORKERS=${WORKERS:-3}

azure group create -n "$GROUP" -l "$LOCATION" --tags project=lazy-pandas -o none
azure deployment group create -g "$GROUP" -n cluster -f cluster.bicep \
    -p mostWorkers="$WORKERS" -o none
registry=$(output registry)
# (with the group, or az looks in the default one of this machine, if it has one)
azure acr build -g "$GROUP" --registry "$registry" --image "pipeline:$COMMIT" \
    --build-arg COMMIT="$COMMIT" -f Dockerfile . -o none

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
