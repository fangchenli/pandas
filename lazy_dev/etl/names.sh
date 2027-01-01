# Read by the other scripts. Everything is in one resource group of its own.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
SUBSCRIPTION=${SUBSCRIPTION:-pandas}
GROUP=${GROUP:-lazy-pandas-cluster}
LOCATION=${LOCATION:-westus3}
RAY=2.61.0 DAFT_RAY=2.59.0
KUBERAY=${KUBERAY:-v1.7.0}

azure() { az "$@" --subscription "$SUBSCRIPTION" --only-show-errors; }
output() {
    azure deployment group show -g "$GROUP" -n cluster --query "properties.outputs.$1.value" -o tsv
}
# never the cluster that kubectl happens to use
export KUBECONFIG=${KUBECONFIG_FOR_PIPELINE:-$PWD/.kubeconfig}
