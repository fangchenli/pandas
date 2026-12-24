# shellcheck shell=bash
# Sign in to Azure with a token that GitHub issues to this job.
#
# The sign-in lasts about an hour and cannot renew itself, so long jobs call
# this again.
azure_login() {
    local token
    token=$(curl --fail --silent --show-error --retry 3 \
        --header "Authorization: bearer $ACTIONS_ID_TOKEN_REQUEST_TOKEN" \
        "$ACTIONS_ID_TOKEN_REQUEST_URL&audience=api://AzureADTokenExchange" |
        jq --raw-output .value)
    echo "::add-mask::$token"
    az login --service-principal --username "$AZURE_CLIENT_ID" \
        --tenant "$AZURE_TENANT_ID" --federated-token "$token" --output none
    az account set --subscription "$AZURE_SUBSCRIPTION_ID"
}
