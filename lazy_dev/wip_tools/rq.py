"""rq.py QUERIES [THREADS]: per query elapsed, cpu, and time that ready threads waited for a core (schedstat)"""
import sys; qs=sys.argv[1].split(","); TH=int(sys.argv[2]) if len(sys.argv)>2 else 4; sys.argv=["x","1","1"]
exec(open("/tmp/pq/s10.py").read().split("V={}")[0]); pd.set_option("compute.lazy.threads",TH); import glob
def st():
    a=b=c=0
    for p in glob.glob("/proc/self/task/*/schedstat"):
        try: x=open(p).read().split(); a+=int(x[0]); b+=int(x[1]); c+=int(x[2])
        except OSError: pass
    return a/1e6,b/1e6,c
for q in qs:
    T=None; gc.collect(); T=tables(Q[q]); sql(Q[q],T).collect(); sql(Q[q],T).collect(); s=st(); t=C()
    for _ in range(3): sql(Q[q],T).collect()
    e=st(); print(f"q{q} {TH}t {(C()-t)/3e-3:.0f} ms cpu {(e[0]-s[0])/3:.0f} ready but no core {(e[1]-s[1])/3:.0f} switches {(e[2]-s[2])/3:.0f}",flush=True)
