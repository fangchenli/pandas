#!/usr/bin/env bash
# Deletes the resource group with everything in it, the data too.
source "$(dirname "$0")/names.sh"
azure resource list -g "$GROUP" --query "[].{name:name, type:type}" -o table
azure group delete -n "$GROUP" --yes
rm -f .image .kubeconfig
echo "gone: $(azure group exists -n "$GROUP" | sed 's/false/yes/; s/true/NO, STILL THERE/')"
