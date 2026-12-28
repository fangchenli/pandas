"""sumch.py DIR TOP DEPTH [idle]: ms with one thread running, over all queries, by the DEPTH innermost functions; which queries"""
import sys,json,collections,re; from pathlib import Path
D,TOP,K=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); kind="idle" if "idle" in sys.argv else "alone"; tot=collections.Counter(); by=collections.defaultdict(collections.Counter); H=collections.Counter(); W=0; F=collections.Counter()
for p in Path(D).glob("*.json"):
    r=json.load(open(p)); W+=r["ms"]; F.update(r.get("phase",{}))
    for k,v in r["hist"].items(): H[int(k)]+=v*r["ms"]
    if "incl" in sys.argv:
        for l,v in r[kind].items():
            for x in {re.sub(r":\d+$|:None$","",y) for y in l.split(" < ")}: tot[x]+=v; by[x][p.stem]+=v
        continue
    for l,v in r[kind].items(): x=" < ".join(l.split(" < ")[:K]); tot[x]+=v; by[x][p.stem]+=v
print(f"{W:.0f} ms in all; ms with so many threads on a core: "+" ".join(f"{k}:{H[k]:.0f}" for k in sorted(H)))
print("one thread, by phase: "+" ".join(f"{k}:{v:.0f}" for k,v in F.most_common()))
for l,v in tot.most_common(TOP): print(f"{v:6.0f} {l}   "+" ".join(f"q{q}:{x:.0f}" for q,x in by[l].most_common(5)))
