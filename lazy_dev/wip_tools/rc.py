"""rc.py QUERY [THREADS]: for each morsel's compiled run: wall, wall-cpu (waiting), rows"""
import sys; q=sys.argv[1]; TH=int(sys.argv[2]) if len(sys.argv)>2 else 4; sys.argv=["x","1","1"]
exec(open("/tmp/pq/s10.py").read().split("V={}")[0]); pd.set_option("compute.lazy.threads",TH)
import pandas.lazy.engine.morsel.table_pipeline as TP, threading, numpy as np
rec=[]; o=TP.TablePipeline._run_compiled; tt=time.thread_time
def f(self,prog,st,lo,hi):
    a=C(); c=tt(); r=o(self,prog,st,lo,hi); c2=tt(); b=C(); rec.append((b-a,b-a-(c2-c),hi-lo,r[0],len(r[3]),a,threading.get_ident())); return r
TP.TablePipeline._run_compiled=f
T=tables(Q[q]); sql(Q[q],T).collect(); sql(Q[q],T).collect(); rec.clear(); t0=C(); sql(Q[q],T).collect(); el=C()-t0
a=np.array([r[:5] for r in rec]); w=a[:,1]*1e3
print(f"q{q} {TH} threads {el*1e3:.0f} ms, {len(a)} runs, wall {a[:,0].sum()*1e3:.0f}, waiting {w.sum():.0f}; waits ms p50 {np.percentile(w,50):.3f} p90 {np.percentile(w,90):.3f} p99 {np.percentile(w,99):.3f} max {w.max():.2f}; median rows {np.median(a[:,2]):.0f} kept {np.median(a[:,3]):.0f}, median wall {np.median(a[:,0])*1e3:.3f}")
h=np.histogram(w,[0,.02,.05,.1,.2,.5,1,2,4,8,100]); print(" ".join(f"<{e}:{c}/{w[(w<e)&(w>=l)].sum():.0f}ms" for l,e,c in zip(h[1][:-1],h[1][1:],h[0])))
