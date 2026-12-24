import sys, threading, time, collections
import numpy as np, pandas as pd
R=int(sys.argv[1]) if len(sys.argv)>1 else 40
T=8
fails=collections.Counter(); ex={}
rng=np.random.default_rng(0)
N=200_000
perm=rng.permutation(N)
mk={
 "int unsorted":lambda: (pd.Index(perm.copy()), int(perm[N-7])),
 "float unsorted":lambda: (pd.Index(perm.astype('f8')), float(perm[N-7])),
 "object":lambda: (pd.Index([f"a{i}" for i in perm[:50000]],dtype=object), f"a{perm[49990]}"),
 "str":lambda: (pd.Index([f"a{i}" for i in perm[:50000]],dtype="str"), f"a{perm[49990]}"),
 "Int64 masked":lambda: (pd.Index(pd.array(perm.copy(),dtype="Int64")), int(perm[N-7])),
 "datetime":lambda: (pd.DatetimeIndex(perm.astype('M8[s]')), pd.Timestamp(int(perm[N-7]),unit='s')),
 "multi":lambda: (pd.MultiIndex.from_arrays([perm[:50000]//10,perm[:50000]]), (int(perm[49990])//10,int(perm[49990]))),
 "categorical":lambda: (pd.CategoricalIndex(np.array([f"a{i}" for i in perm[:20000]],dtype=object)), f"a{perm[19990]}"),
 "interval":lambda: (pd.IntervalIndex.from_breaks(np.arange(20000.)), 19000.5),
 "sorted big int":lambda: (pd.Index(np.arange(1_500_000)*2), 2_999_000),
}
acts={"get_loc":lambda ix,k: ix.get_loc(k),
 "contains":lambda ix,k: k in ix,
 "get_indexer":lambda ix,k: ix.get_indexer([k,k]).tolist() if ix.is_unique else None,
 "flags":lambda ix,k:(ix.is_unique,ix.is_monotonic_increasing,None if isinstance(ix,pd.MultiIndex) else ix.hasnans)}
for name,m in mk.items():
    ix,k=m(); want={a:f(ix,k) for a,f in acts.items()}
    for a,f in acts.items():
        end=time.time()+1.2
        r=0
        while r<R and time.time()<end:
            r+=1
            ix2=ix._view() if False else type(ix)(ix.copy(deep=True)) if name not in("multi",) else m()[0]
            ix2=ix.copy(deep=True) if name=="multi" else ix2
            if hasattr(ix2,'_cache'): ix2._cache={}
            g=threading.Barrier(T); 
            def w(j):
                g.wait()
                t=time.perf_counter()+j*0.0004
                while time.perf_counter()<t: pass
                try: got=f(ix2,k)
                except Exception as e: got=repr(e)[:100]
                if got!=want[a]: fails[name,a]+=1; ex[name,a]=(got,want[a])
            ts=[threading.Thread(target=w,args=(j,)) for j in range(T)]
            [t.start() for t in ts];[t.join() for t in ts]
print("gil",sys._is_gil_enabled(),"failures",sum(fails.values()))
for x,n in fails.items(): print(" ",x,n,ex[x])
