#!/bin/bash
# Delete benchmark machines that a cancelled or failed run left behind.
set -euo pipefail

: "${AZURE_RESOURCE_GROUP:?}"
# shellcheck source=login.sh
source "$(dirname "$(readlink -f "$0")")/login.sh"
azure_login

before=$(date --utc --date '-4 hours' +%Y-%m-%dT%H:%M:%S)
az vm list --resource-group "$AZURE_RESOURCE_GROUP" --output tsv --query \
    "[?tags.purpose=='pull-request-benchmark' && timeCreated<'$before'].name" |
    while read -r name; do
        echo "::warning::Deleting $name, which was left running"
        az vm delete --resource-group "$AZURE_RESOURCE_GROUP" --name "$name" --yes \
            </dev/null
    done
