"""s10.py K QUERY[,..] [duck] [prof]: queries at scale 10 in memory (only their columns), least ms; prof: cProfile of the main thread; steps: pipelines"""
import sys,json,time,re,gc,warnings; warnings.simplefilter("ignore"); sys.path.insert(0,"/tmp/pq"); import which
import pandas as pd,pyarrow.parquet as pq; from pandas.lazy import sql; from pathlib import Path
pd.set_option("compute.lazy.threads",4); C=time.perf_counter
D=Path("/tmp/tpcds/sf10"); import os; Q=json.load(open("/tmp/pq/qb.json" if os.path.exists("/tmp/pq/qb.json") else "/tmp/tpcds/sf1/queries.json")); K=int(sys.argv[1])
def tables(q):
    w=set(re.findall(r"[a-z_0-9]+",q.lower())); T={}
    for p in D.glob("*.parquet"):
        if p.stem in w:
            c=[n for n in pq.ParquetFile(p).schema_arrow.names if n in w]
            if c: T[p.stem]=pd.read_parquet(p,columns=c)
    return T
V={}
import os
if os.environ.get("G"):
    import pandas.lazy.optimize.early_groups as EG; EG._TEXTS_MIN_ROWS=int(os.environ["G"])
if os.environ.get("RG"):
    import pandas.lazy.optimize.early_groups as EG; EG._ROWS_PER_GROUP=float(os.environ["RG"])
if "early" in sys.argv:
    exec(open("/tmp/pq/hv.py").read().split("V={}")[1]); Q.update({k:v[1] for k,v in V.items()})
for q in sys.argv[2].split(","):
    s=Q[q]; T=tables(s); sql(s,T).collect(); b=9e9; out=""
    if "steps" in sys.argv:
        import pandas.lazy.engine.pipeline as P,threading; rec=[]; o=P.run_pipeline
        def w(*a,**k):
            x=C(); c=time.thread_time(); r=o(*a,**k); rec.append((x-t0,C()-x,time.thread_time()-c,threading.current_thread().name[-16:],a[0].describe().split("\n")[0].replace("Physical","")[:130])); return r
        P.run_pipeline=w
    best=None; cpu=0
    for _ in range(K):
        rec=[]; t0=C(); c0=time.process_time(); sql(s,T).collect(); d=C()-t0
        if d<b: b=d; best=rec; cpu=time.process_time()-c0
    if "duck" in sys.argv:
        import duckdb; con=duckdb.connect(); con.execute("set threads=4"); [con.register(k,v) for k,v in T.items()]
        x=9e9
        for _ in range(K): t0=C(); con.execute(s).df(); x=min(x,C()-t0)
        out=f"duckdb {x*1e3:.0f}"
    print(f"q{q} {b*1e3:.0f} ms cpu {cpu*1e3:.0f} {out}",flush=True)
    if "steps" in sys.argv:
        P.run_pipeline=o
        for x in sorted(best):
            if x[1]>.02: print(f"{x[0]*1e3:7.0f} {x[1]*1e3:6.0f} {x[2]*1e3:6.0f} {x[3]:>16} {x[4]}")
    if "prof" in sys.argv:
        import cProfile,pstats; p=cProfile.Profile(); p.runcall(lambda:sql(s,T).collect()); pstats.Stats(p).sort_stats("tottime").print_stats(int(sys.argv[-1]) if sys.argv[-1].isdigit() else 22)
    if "calls" in sys.argv:
        import traceback; import pandas.core.algorithms as A; o=A.factorize_array
        def fa(v,*a,**k):
            t=C(); r=o(v,*a,**k); d=C()-t
            if d>.008: print(round(d*1e3),len(v),v.dtype,len(r[1]),[f"{f.name}:{f.lineno}" for f in traceback.extract_stack()[-9:-1]],flush=True)
            return r
        A.factorize_array=fa; sql(s,T).collect(); A.factorize_array=o
    del T; gc.collect()
