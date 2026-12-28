"""gilhsum.py DIR TOP S HZ: ms the lock is held per run, by function and by native leaf (gilh.sh)"""
import sys,re,gzip,collections; from pathlib import Path
S,HZ=float(sys.argv[3]),float(sys.argv[4]); W=collections.Counter(); N=collections.Counter(); by=collections.defaultdict(collections.Counter); T=M=0
for p in Path(sys.argv[1]).glob("*.gz"):
    ms=float(re.search(r": (\d+) ms",open(p.with_suffix(".ms")).read())[1]); M+=ms; k=1000/HZ*ms/(S*1000)
    for l in gzip.open(p,"rt"):
        s,c=l.rsplit(" ",1); f=s.split(";"); c=int(c)*k; py=[x for x in f if ".py:" in x]
        if not py or "sql (" in s and "main_loop" not in s: continue
        if "<import" in s or "<frozen importlib" in s or "<module> (__init__" in s: continue
        if "main_loop" not in s and "lazy" not in f[0] and "scheduler" not in s and "_worker" not in s: continue
        T+=c; own=[re.sub(r":\d+\)",")",x) for x in py if re.search(r"\((_methods|fromnumeric|_ufunc_config|contextlib|numeric|function_base|threads|functools|_arraysetops_impl)\.py",x) is None][::-1]
        n=" < ".join(own[:2]); W[n]+=c; by[n][p.stem]+=c; N[re.sub(r":\d+\]","]",f[-1])[:80]]+=c
print(f"{M:.0f} ms, lock held {T:.0f}")
for n,v in W.most_common(int(sys.argv[2])): print(f"{v:6.0f} {n[:150]}  "+" ".join(f"q{q}:{x:.0f}" for q,x in by[n].most_common(3)))
print("-- native"); [print(f"{v:6.0f} {n}") for n,v in N.most_common(30)]
