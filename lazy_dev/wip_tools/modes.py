"""modes.py QUERIES THREADS,.. REP [MODES]: variants of the engine in turn in one process: now, noturns, inturn (inputs of a join one after the other), noparts"""
import sys; qs=sys.argv[1].split(","); TH=[int(x) for x in sys.argv[2].split(",")]; R=int(sys.argv[3]); MODES=sys.argv[4].split(",") if len(sys.argv)>4 else ["now","noturns","inturn","noparts"]; sys.argv=["x","1","1"]
exec(open("/tmp/pq/s10.py").read().split("V={}")[0]); import glob
import pandas.lazy.engine.pipeline as P, pandas.lazy.threads as TT
def st():
    b=0
    for p in glob.glob("/proc/self/task/*/schedstat"):
        try: b+=int(open(p).read().split()[1])
        except OSError: pass
    return b/1e6
M=P._CONCURRENT_INPUT_MIN_ROWS; KP=getattr(P,"with_key_parts",None); L=TT._LONGEST_WAIT
def mode(m):
    TT._LONGEST_WAIT=0 if m=="noturns" else L; P._CONCURRENT_INPUT_MIN_ROWS=1<<60 if m=="inturn" else M; P.with_key_parts=(lambda plan,*a:plan) if m=="noparts" else KP
tot={}
for q in qs:
    T=None; gc.collect(); T=tables(Q[q]); out=[]
    for th in TH:
        pd.set_option("compute.lazy.threads",th); mode("now"); sql(Q[q],T).collect(); best={m:(9e9,) for m in MODES}
        for k in range(R):
            for m in (MODES if k%2 else MODES[::-1]):
                mode(m); w=st(); c=time.process_time(); t=C(); sql(Q[q],T).collect(); e=C()-t; best[m]=min(best[m],(round(e*1e3),round((time.process_time()-c)*1e3),round(st()-w)))
        for m in MODES: tot[th,m]=tot.get((th,m),0)+best[m][0]
        out.append(f"{th}t "+" ".join(f"{m} {'/'.join(map(str,best[m]))}" for m in MODES))
    print(f"q{q}  "+"  |  ".join(out),flush=True)
print("total",{f"{a}t {b}":c for (a,b),c in tot.items()},"DONE")
