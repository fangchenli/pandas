#!/bin/bash
# Start a machine, wait for its results, and delete it.
#
# This runs on a GitHub runner that is signed in to Azure. It must never check
# out or run pull request code.
set -euo pipefail

: "${REPOSITORY:?}" "${PULL_REQUEST:?}" "${BASE:?}" "${HEAD:?}" "${TOOLS:?}"
: "${AZURE_RESOURCE_GROUP:?}" "${AZURE_STORAGE_ACCOUNT:?}" "${RUN_NAME:?}"
size=${MACHINE_SIZE:-Standard_D8as_v5}
minutes=${MINUTES:-120}
# The machine stops by itself after this long, with whatever it has. Building and
# finding the benchmarks come out of the 50 minutes on top of the timings.
limit=$((minutes + 50))
here=$(dirname "$(readlink -f "$0")")
# shellcheck source=login.sh
source "$here/login.sh"

work=$(mktemp -d)
name="bench-$RUN_NAME"
blob="$RUN_NAME.json"

delete_machine() {
    azure_login || true
    az vm delete --resource-group "$AZURE_RESOURCE_GROUP" --name "$name" --yes ||
        echo "::warning::Could not delete $name. The scheduled cleanup will."
    rm -rf "$work"
}

azure_login

# The machine may create this one file, and nothing else.
expiry=$(date --utc --date "+$((limit + 40)) minutes" +%Y-%m-%dT%H:%MZ)
upload_url=$(az storage blob generate-sas --account-name "$AZURE_STORAGE_ACCOUNT" \
    --container-name results --name "$blob" --permissions c --expiry "$expiry" \
    --auth-mode login --as-user --https-only --full-uri --output tsv)
echo "::add-mask::$upload_url"

{
    echo '#!/bin/bash'
    for variable in REPOSITORY PULL_REQUEST BASE HEAD TOOLS PATTERN; do
        printf 'export %s=%q\n' "$variable" "${!variable-}"
    done
    printf 'export UPLOAD_URL=%q MINUTES=%q LIMIT=%q MACHINE=%q\n' \
        "$upload_url" "$minutes" "$limit" "$size"
    tail -n +2 "$here/machine.sh"
} >"$work/script"
ssh-keygen -q -t ed25519 -N '' -f "$work/key"

trap delete_machine EXIT
az deployment group create --resource-group "$AZURE_RESOURCE_GROUP" --name "$name" \
    --template-file "$here/machine.bicep" --output none --parameters \
    name="$name" size="$size" publicKey="$(cat "$work/key.pub")" \
    script="$(base64 --wrap 0 "$work/script")"
echo "Started $name ($size)"

deadline=$((SECONDS + (limit + 10) * 60))
signed_in=$SECONDS
until [ "$(az storage blob exists --account-name "$AZURE_STORAGE_ACCOUNT" \
    --container-name results --name "$blob" --auth-mode login \
    --query exists --output tsv)" = true ]; do
    if ((SECONDS > deadline)); then
        echo "::error::The machine sent no results in time."
        exit 1
    fi
    if ((SECONDS - signed_in > 1500)); then
        # The old sign-in still works for a while, so a failure can wait.
        if azure_login; then
            signed_in=$SECONDS
        else
            echo "::warning::Could not renew the sign-in. Trying again."
        fi
    fi
    sleep 30
done
az storage blob download --account-name "$AZURE_STORAGE_ACCOUNT" \
    --container-name results --name "$blob" --auth-mode login \
    --file results.json --output none
echo "Received $(stat --format %s results.json) bytes"
