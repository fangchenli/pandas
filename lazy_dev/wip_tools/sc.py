"""sc.py OUT.json THREADS REP QUERIES|all [duck] [parquet]: scale 10, best ms (wall, cpu) at each number of threads, in one process"""
import sys,json,time,re,gc,warnings,os; warnings.simplefilter("ignore"); sys.path.insert(0,"/tmp/pq"); import which
import pandas as pd,pyarrow as pa,pyarrow.parquet as pq,duckdb; from pandas.lazy import sql; from pathlib import Path
D=Path("/tmp/tpcds/sf10"); Q=json.load(open("/tmp/tpcds/sf1/queries.json")); C=time.perf_counter; P=time.process_time
OUT=sys.argv[1]; TH=[int(x) for x in sys.argv[2].split(",")]; R=int(sys.argv[3]); qs=list(Q) if sys.argv[4]=="all" else sys.argv[4].split(",")
cache={}
def table(n,cols):
    c=cache.setdefault(n,{}); new=[x for x in cols if x not in c]
    if new:
        f=pd.read_parquet(D/f"{n}.parquet",columns=new)
        for x in new: c[x]=f[x]
    return pd.DataFrame({x:c[x] for x in cols},copy=False)
names={p.stem:pq.ParquetFile(p).schema_arrow.names for p in D.glob("*.parquet")}
def tables(q):
    w=set(re.findall(r"[a-z_0-9]+",q.lower())); return {t:table(t,[n for n in c if n in w]) for t,c in names.items() if t in w and any(n in w for n in c)}
con=duckdb.connect() if "duck" in sys.argv else None
if con: con.execute("set enable_progress_bar=false"); [con.execute(f"create table {n} as from '{D}/{n}.parquet'") for n in names]
res={}; print(pd.__version__,pd.__file__,flush=True)
for q in qs:
    s=Q[q]; T=tables(s); r=res[q]={}
    for t in TH:
        pd.set_option("compute.lazy.threads",t)
        def best(run):
            run(); b=[]
            for _ in range(R): c=P(); x=C(); run(); b.append(((C()-x)*1e3,(P()-c)*1e3))
            return [round(v,1) for v in min(b)]
        r[f"l{t}"]=best(lambda: sql(s,T).collect())
        if con: con.execute(f"set threads={t}"); r[f"d{t}"]=best(lambda: con.execute(s).df())
    print(q," ".join(f"{k}:{v[0]:.0f}/{v[1]:.0f}" for k,v in r.items()),flush=True); json.dump(res,open(OUT,"w")); del T; gc.collect()
print("DONE",{k:round(sum(r[k][0] for r in res.values())) for k in next(iter(res.values()))})
