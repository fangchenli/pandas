# allch.sh PD THREADS SECONDS OUTDIR [QUERIES]: chronon on every query; one summary (cores.py) each in OUTDIR
[ -n "$1" ] && export PD=$1; T=$2; S=$3; O=$4; shift 4; mkdir -p $O; cd /tmp; P=${PY:-/w/v/bin}
[ $# = 0 ] && set -- $($P/python -c "import json;print(*json.load(open('/tmp/tpcds/sf1/queries.json')))")
for q in "$@"; do m=$($P/chronon run -r 1k -f gecko -o /tmp/g.json -- $P/python /tmp/pq/chron.py $T $S $q 2>&1 | grep threads: | sed 's/.*threads: //;s/ ms//')
$P/python /tmp/pq/cores.py /tmp/g.json $T 3 14 $m $O/$q.json > /dev/null 2>$O/$q.err || echo bad $q; done; echo ALL DONE
