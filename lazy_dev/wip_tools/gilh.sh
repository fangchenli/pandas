# gilh.sh THREADS SECONDS OUTDIR QUERIES..: chronon --mode gil (who holds the lock)
T=$1; S=$2; O=$3; shift 3; mkdir -p $O; cd /tmp; P=${PY:-/w/v/bin}
for q in "$@"; do $P/chronon run --native --mode gil -r 500 -f stackcollapse -o $O/$q.f -- $P/python /tmp/pq/chron.py $T $S $q 2>&1 | grep threads: | tee $O/$q.ms; grep "main_loop\|lazy" $O/$q.f | gzip > $O/$q.gz; rm $O/$q.f; done; echo ALL DONE
