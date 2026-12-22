#!/usr/bin/env bash
# Starts the cluster of aws.yaml, from a machine that is signed in to AWS.
#
#     ./up.sh [REGION] [ZONE] [HOURS]
#
# Every machine ends itself after HOURS, in case nobody runs ``ray down``.
set -euo pipefail

region=${1:-us-east-1}
zone=${2:-${region}a}
hours=${3:-6}
here=$(cd "$(dirname "$0")" && pwd)
commit=$(git -C "$here" rev-parse HEAD)
config=$here/aws.filled.yaml

if [ -z "$(git -C "$here" branch -r --contains "$commit")" ]; then
    echo "commit $commit is not pushed, so the machines cannot build it" >&2
    exit 1
fi

aws ec2 describe-placement-groups --region "$region" --group-names lazy-pandas \
    > /dev/null 2>&1 ||
    aws ec2 create-placement-group --region "$region" --group-name lazy-pandas \
        --strategy cluster > /dev/null

image=$(aws ssm get-parameter --region "$region" --query Parameter.Value --output text \
    --name /aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id)

sed -e "s|@REGION@|$region|" -e "s|@ZONE@|$zone|" -e "s|@IMAGE@|$image|" \
    -e "s|@HERE@|$here|" -e "s|@COMMIT@|$commit|" -e "s|@HOURS@|$hours|" \
    "$here/aws.yaml" > "$config"
ray up "$config" "${@:4}"
echo "config: $config"
