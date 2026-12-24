"""usage: cmp_tpch.py OUT_DIR: medians over repeats of the best times."""

from glob import glob
import json
import math
import statistics as st
import sys

runs = {}
for f in sorted(glob(sys.argv[1] + "/tpch.*.json")):
    r = json.load(open(f))
    runs.setdefault(r["build"], []).append(r["times"])
    if r["bad"]:
        print(f, "WRONG", r["bad"])
med = {b: {k: st.median(x[k] for x in rs) for k in rs[0]} for b, rs in runs.items()}
for n in sorted({k.split("/")[0] for k in med["gil"]}, key=int):
    keys = [k for k in med["gil"] if k.startswith(n + "/")]
    for b in med:
        v = [med[b][k] for k in keys]
        each = [
            round(math.exp(st.mean(math.log(r[k]) for k in keys)), 1) for r in runs[b]
        ]
        print(f"{n} threads {b:7} total {sum(v):7.0f}  "
              f"geomean {math.exp(st.mean(map(math.log, v))):6.1f}  repeats {each}")
top = max({k.split("/")[0] for k in med["gil"]}, key=int)
print("ratio ft/gil by query at", top, "threads:", {k.split("/")[1]: round(med["ft"][k] / med["gil"][k], 2)
      for k in med["gil"] if k.startswith(top + "/")})
print("ratio at 1 thread:", {k.split("/")[1]: round(med["ft"][k] / med["gil"][k], 2) for k in med["gil"] if k.startswith("1/")})
