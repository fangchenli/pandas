"""gilsum.py DIR TOP: thread-ms waiting for the GIL per run, by the innermost Python function, over the queries of gilall.sh"""
import sys,re,gzip,collections; from pathlib import Path
W=collections.Counter(); by=collections.defaultdict(collections.Counter); tot=collections.Counter()
for p in Path(sys.argv[1]).glob("*.gz"):
    ms=float(re.search(r": (\d+) ms",open(p.with_suffix(".ms")).read())[1]); rows=[]; main=0
    for l in gzip.open(p,"rt"):
        s,c=l.rsplit(" ",1); f=s.split(";"); c=int(c); rows.append((f,c)); main+=c*("main_loop" in s)
    k=ms/max(main,1); tot["ms"]+=ms
    for f,c in rows:
        tail=" ".join(f[-8:]); py=[x for x in f if ".py" in x]
        if not py: continue
        if any(x in tail for x in("futex","lll_lock","cond_")):
            if "_new_sem_wait" in tail or re.search(r"(_worker \(thread|threading\.py|_base\.py|queue)",py[-1]): tot["idle or waiting for others"]+=c*k; continue
            n=re.sub(r":\d+\)",")",py[-1]); own=[re.sub(r":\d+\)",")",x) for x in py if re.search(r"\((_methods|fromnumeric|_ufunc_config|contextlib|_linalg|numeric|function_base|threads|_arraysetops_impl)\.py",x) is None]
            n=" < ".join([n]+[x for x in own[::-1][:2] if x!=n]); W[n]+=c*k; by[n][p.stem]+=c*k; tot["GIL"]+=c*k
        else: tot["computes"]+=c*k
print({k:round(v) for k,v in tot.items()})
for n,v in W.most_common(int(sys.argv[2])): print(f"{v:7.0f} {n[:170]}   "+" ".join(f"q{q}:{x:.0f}" for q,x in by[n].most_common(4)))
