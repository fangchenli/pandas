#!/bin/bash
# Build both versions of pandas and time the benchmarks on them.
#
# This is the start-up script of the benchmark machine. It runs pull request
# code, and the only thing it is trusted with is UPLOAD_URL, which can create
# one file. run.sh sets the variables.
set -uo pipefail

export HOME=/root WORK=${WORK:-/work}
mkdir -p "$WORK"
cd "$WORK" || exit 1

send_results() {
    # Always send something, so that the waiting job can stop early.
    python3 - "$WORK" <<'PYTHON'
import json, pathlib, sys

work = pathlib.Path(sys.argv[1])
results = {}
if (work / "results.json").exists():
    results = json.loads((work / "results.json").read_text())
log = (work / "log.txt").read_text(errors="replace")
results["log"] = log[-200_000:]
(work / "upload.json").write_text(json.dumps(results))
PYTHON
    if [ -n "${UPLOAD_URL:-}" ]; then
        curl --fail --silent --show-error --retry 5 --request PUT \
            --header 'x-ms-blob-type: BlockBlob' \
            --upload-file upload.json "$UPLOAD_URL"
    fi
}
trap send_results EXIT

build() {
    (
        cd "$1" || exit 1
        # Not the build-pandas task: that is an editable install, which checks
        # for changed files on every import and would add to the timings.
        pixi run --environment asv bash -c '
            python -m pip uninstall --yes pandas
            python -m pip install . --no-build-isolation --no-deps --no-cache-dir'
    )
}

main() {
    PS4='+ $(date +%T) '
    set -ex
    # Ubuntu updates itself in the background, which would disturb the timings and
    # can hold the lock that apt-get needs.
    systemctl disable --now apt-daily.timer apt-daily-upgrade.timer \
        unattended-upgrades || true
    systemctl stop apt-daily.service apt-daily-upgrade.service || true
    export DEBIAN_FRONTEND=noninteractive
    for attempt in {1..10}; do
        if apt-get update -q && apt-get install -qy git curl ca-certificates; then
            break
        fi
        [ "$attempt" -lt 10 ]
        sleep 15
    done

    git clone --quiet "https://github.com/$REPOSITORY" clone
    # The version number comes from the tags, which a fork may not have.
    git -C clone fetch --quiet --tags https://github.com/pandas-dev/pandas
    # The commit itself, because the author may have pushed again since.
    git -C clone fetch --quiet origin "$HEAD"
    for tree in tools:"$TOOLS" base:"$BASE" head:"$HEAD"; do
        git -C clone worktree add --quiet --detach "$WORK/${tree%%:*}" "${tree#*:}"
    done
    git -C clone checkout --quiet --detach "$HEAD"
    # asv refuses to start without this branch
    git -C clone branch --force main "$BASE"
    if ! command -v pixi; then
        # The version that the other workflows use
        version=$(sed -n '/^  pixi-version:/,/default:/s/.*default: *//p' \
            tools/.github/actions/setup-pixi/action.yml)
        curl -fsSL https://pixi.sh/install.sh |
            PIXI_VERSION=$version PIXI_HOME=/usr/local PIXI_NO_PATH_UPDATE=1 bash
    fi
    build base
    build head

    python=.pixi/envs/asv/bin/python
    if [ -n "${PATTERN:-}" ]; then
        which=(--pattern="$PATTERN")
    else
        "head/$python" tools/scripts/pr_benchmarks/changed_code.py --repo clone \
            --base "$BASE" --head "$HEAD" --out changed.json
        which=(--changed changed.json)
    fi
    "head/$python" tools/scripts/pr_benchmarks/related.py --repo clone \
        "${which[@]}" --out related.json
    # What is left of the time limit, less a few minutes to stop and upload.
    left=$((LIMIT - SECONDS / 60 - 5))
    "head/$python" tools/scripts/pr_benchmarks/measure.py --related related.json \
        --bench-dir clone/asv_bench --base "$BASE" --head "$HEAD" \
        --base-python "base/$python" --head-python "head/$python" \
        --minutes "$((left < MINUTES ? left : MINUTES))" --machine "$MACHINE" --out results.json
}
# A separate process group, so that everything in it can be stopped at the limit and
# a failure still reaches send_results.
set -m
(main) >log.txt 2>&1 &
job=$!
(
    sleep "$((LIMIT * 60))"
    echo "Stopped after $LIMIT minutes" >>log.txt
    kill -- "-$job"
) &
timer=$!
wait "$job"
kill -- "-$timer" || true
