"""gilslice.py THREADS,..: whole-column steps in slices (a GIL turn for each) and the same work in one call for each thread"""
import sys,time,numpy as np,pandas as pd
from pandas.lazy import threads as T
from pandas.lazy.backends.numpy import slices as S
from pandas._libs.lazy_words import ends
n=16_000_000; r=np.random.default_rng(0); f=r.normal(size=n); f[::9]=np.nan; i=r.integers(0,1<<40,n); c=f>0
C=time.perf_counter
def best(fn,k=7):
    b=9
    for _ in range(k): t=C(); fn(); b=min(b,C()-t)
    return b*1e3
ops={"isnan":lambda: S.by_slices(n,bool,lambda lo,hi:np.isnan(f[lo:hi])),
 "minus":lambda: S.by_slices(n,np.int64,lambda lo,hi:i[lo:hi]-5),
 "where":lambda: S.where(c,f,0.0),
 "minmax":lambda: S.min_max(i),
 "radix":lambda: S.mixed_radix([(i,1<<41),(i,3),(i,7)],n)}
for th in map(int,sys.argv[1].split(",")):
    pd.set_option("compute.lazy.threads",th); out=[]
    for name,fn in ops.items():
        r=[]
        for size in (1<<14,1<<16,1<<18,1<<30): T.SLICE_ROWS=size; r.append(f"{best(fn):.1f}")
        out.append(f"{name} "+"/".join(r))
    print(th,"threads; ms at 16k/64k/256k/whole a slice:  ","  ".join(out),flush=True)
