# gilall.sh THREADS SECONDS OUTDIR QUERIES..: chronon wall+native for each query; gilw summary kept as folded files of worker stacks
T=$1; S=$2; O=$3; shift 3; mkdir -p $O; cd /tmp; P=${PY:-/w/v/bin}
for q in "$@"; do $P/chronon run --native --mode wall -r 250 -f stackcollapse -o $O/$q.f -- $P/python /tmp/pq/chron.py $T $S $q 2>&1 | grep threads: | tee $O/$q.ms; $P/python /tmp/pq/gilw.py $O/$q.f 0; grep -v "csv.py" $O/$q.f | grep "main_loop\|lazy" | gzip > $O/$q.gz; rm $O/$q.f; done; echo ALL DONE
