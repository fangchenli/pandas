#!/usr/bin/env bash
# Runs a command on the cluster and shows its output. RAW and CURATED stand for the two
# containers.
#
#     ./job.sh daily 'python pipeline.py --raw RAW/tpch-100 --curated CURATED/tpch-100'
#     ./job.sh --alone engine 'python queries.py --on engine --data RAW/clean-100 --out CURATED/queries'
#
# --daft, always first: with the image of Daft. --alone: on one of the workers' machines,
# without Ray. WORKERS and MINUTES are the machines and the time limit. RETRIES is how
# often a failed job on the cluster runs again (1). DRY=1 only prints what would be sent.
source "$(dirname "$0")/names.sh"
template=job.yaml kind=rayjob daft=
if [[ ${1:-} == --daft ]]; then
    daft=-daft RAY=$DAFT_RAY
    shift
fi
if [[ ${1:-} == --alone ]]; then
    template=alone.yaml kind=job
    shift
fi
name=${1:?a name} command=${2:?a command}
name=$name-$(date +%H%M%S)
image=${IMAGE:-$(cat .image)}$daft account=${ACCOUNT:-$(output account)}
command=${command//RAW\//abfss://raw@$account.dfs.core.windows.net/}
command=${command//CURATED\//abfss://curated@$account.dfs.core.windows.net/}

filled=$(NAME=$name IMAGE=$image COMMAND=$command WORKERS=${WORKERS:-3} RETRIES=${RETRIES:-1} RAY=$RAY \
    SECONDS_MOST=$((${MINUTES:-60} * 60)) python3 - "$template" <<'PYTHON'
import json, os, sys

text = open(sys.argv[1]).read()
for name in ("NAME", "IMAGE", "WORKERS", "RETRIES", "RAY"):
    text = text.replace(f"@{name}@", os.environ[name])
text = text.replace("@SECONDS@", os.environ["SECONDS_MOST"])
print(text.replace("@COMMAND@", json.dumps(os.environ["COMMAND"])))
PYTHON
)
if [[ -n ${DRY:-} ]]; then
    echo "$filled"
    exit
fi
kubectl apply -f - <<< "$filled"
echo "waiting for machines (a new one takes some minutes)"
until pod=$(kubectl get pods -l "job-name=$name" -o name) && [[ -n $pod ]] \
    && kubectl wait "$pod" --for=jsonpath='{.status.phase}'=Running --timeout 5s \
        > /dev/null 2>&1; do
    state=$(kubectl get "$kind" "$name" -o jsonpath='{.status}')
    phase=$(kubectl get pods -l "job-name=$name" -o jsonpath='{.items[*].status.phase}')
    [[ $phase == Succeeded || $phase == Failed ]] && break
    [[ $state == *Failed* ]] && { echo "$state"; exit 1; }
    sleep 5
done
# (the connection ends when nothing is printed for some minutes)
since=()
while true; do
    at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    kubectl logs -f "job/$name" ${since[@]+"${since[@]}"} || true
    running=$(kubectl get job "$name" -o jsonpath='{.status.active}' 2> /dev/null) || true
    [[ -n $running && $running != 0 ]] || break
    since=(--since-time "$at")
done
if [[ $kind == job ]]; then
    kubectl wait "job/$name" --for=condition=complete --timeout 60s
else
    kubectl wait "rayjob/$name" --for=jsonpath='{.status.jobStatus}'=SUCCEEDED --timeout 60s
fi
