"""usage: cmp_eager.py OUT_DIR"""

from glob import glob
import json
import statistics as st
import sys

runs = {}
for f in sorted(glob(sys.argv[1] + "/eager.*.json")):
    r = json.load(open(f))
    runs.setdefault(r["build"], []).append(r)


def med(b, part, k):
    return st.median(r[part][k] for r in runs[b])


ns = sorted({k.split("/")[0] for k in runs["gil"][0]["together"]}, key=int)
print(f"{'operation':26}{'gil ms':>8}{'ft ms':>8}{'ft/gil':>7} | speedup of N calls together, gil / ft")
for k in runs["gil"][0]["one"]:
    g, f = med("gil", "one", k), med("ft", "one", k)
    line = f"{k:26}{g:8.1f}{f:8.1f}{f / g:7.2f} |"
    for n in ns:
        a = int(n) * g / med("gil", "together", f"{n}/{k}")
        b = int(n) * f / med("ft", "together", f"{n}/{k}")
        line += f"  N={n}: {a:4.2f} / {b:4.2f}"
    print(line)
for b in runs:
    print(b, len(runs[b]))
