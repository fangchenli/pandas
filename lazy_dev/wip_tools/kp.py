"""kp.py QUERIES K: with key parts and without, in turn; regions, ties, answers"""
import sys; qs=sys.argv[1].split(","); K=int(sys.argv[2]); sys.argv=["x","1","1"]
exec(open("/tmp/pq/s10.py").read().split("V={}")[0])
import faulthandler; faulthandler.dump_traceback_later(int(__import__("os").environ.get("LIM","100")),exit=True)
import pandas.lazy.engine.pipeline as P, pandas.lazy.physical.key_parts as KP, traceback
from pandas.lazy.backends.types import n_rows
orig=P.with_key_parts; ON=[1]; LOG=[]
def wkp(plan,g,c,r): 
    if not ON[0]: return plan
    return orig(plan,g,c,r)
P.with_key_parts=wkp
o=KP.PhysicalKeyParts
rw,rp=o._run_whole,o._run_parts
def w(s,t,c): e=sys.exc_info()[1]; LOG.append(f"WHOLE {[n_rows(x) for x in t]} {repr(e)[:150] if e else ''}"); return rw(s,t,c)
def pt(s,t,rows,c):
    a=C(); r=rp(s,t,rows,c); LOG.append(f"parts={len(rows[0])} rows={[n_rows(x) for x in t]} keys={s.keys[0]} {1e3*(C()-a):.0f}ms out={n_rows(r)}"); return r
o._run_whole,o._run_parts=w,pt
tr=KP.TiesSeen
oe=P._keep_orders
def ko(p): LOG.append("TIES"); return oe(p)
P._keep_orders=ko
T=None
for q in qs:
    T=None; gc.collect(); T=tables(Q[q]); res={}; best={0:9,1:9}; logs=[]
    for k in range(2*K+1):
        for on in ((1,0) if k%2 else (0,1)):
            ON[0]=on; LOG.clear(); t=C()
            try: res[on]=sql(Q[q],T).collect()
            except Exception as e: print(q,on,"ERR",repr(e)[:300]); res[on]=None; break
            d=C()-t
            if k: best[on]=min(best[on],d)
            if on: logs=list(LOG)
            if on and not LOG: break
        if not logs and k>=0 and on: break
    if not logs: print(q,"none"); continue
    a,b=res.get(1),res.get(0)
    try: pd.testing.assert_frame_equal(a,b); s="same"
    except Exception as e: s="DIFF "+str(e)[:300]
    print(q,f"whole {best[0]*1e3:.0f} parts {best[1]*1e3:.0f}",s,*logs,sep="\n    ")
