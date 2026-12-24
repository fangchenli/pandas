#!/bin/bash
# The whole measurement on a box made by setup_box.sh: builds take turns, so
# a slow spell of the host hits both. REPEATS (default 3) passes.
cd /ft/src/lazy_dev/benchmarks/freethreading
O=/ft/out
for r in $(seq ${REPEATS:-3}); do
  for v in 3.14 3.14t; do
    P=/ft/v$v/bin/python
    $P -W ignore tpch.py /ft/data1 $O/sf1/tpch.$v.$r.json 1,4,8,16 7
    $P -W ignore tpch.py /ft/data10 $O/sf10/tpch.$v.$r.json 4,8,16 5
    JOIN_MORSEL=131072 $P -W ignore tpch.py /ft/data10 $O/sf10m/tpch.$v.$r.json 4,8,16 5
    $P -W ignore eager.py /ft/data1 $O/sf1/eager.$v.$r.json 4,16
    $P -W ignore tpch_users.py /ft/data1 $O/sf1/users.$v.$r.json 1,4,8,16 1,8
    echo "$r $v done $(date -u +%T) load $(cut -d' ' -f1 /proc/loadavg)"
  done
done
echo RUN DONE
