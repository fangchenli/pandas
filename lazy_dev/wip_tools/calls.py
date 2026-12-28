"""calls.py QUERY MODULE:FUNC[,MODULE:FUNC..]: each call in one run: ms, shapes"""
import sys,importlib; q,fs=sys.argv[1],sys.argv[2].split(","); sys.argv=["x","1","1"]
exec(open("/tmp/pq/s10.py").read().split("V={}")[0]); import collections
def sh(x,d=0):
    if hasattr(x,"source"): return f"{type(x).__name__}({sh(x.source)}@{id(x.source)%99991},{len(x.rows)})"
    if isinstance(x,pd.DataFrame): return "DF"
    if type(x).__name__ in("ndarray","Array","ChunkedArray") or "Array" in type(x).__name__: return f"{getattr(x,'type',getattr(x,'dtype',''))}[{len(x)}]"
    if isinstance(x,(list,tuple)) and d<2: return "["+",".join(sh(y,d+1) for y in x[:9])+"]"
    return repr(x)[:40] if isinstance(x,(int,str,float,bool,type(None))) else type(x).__name__
rec=[]
for f in fs:
    m,n=f.split(":"); mod=importlib.import_module("pandas.lazy."+m); o=getattr(mod,n)
    def w(*a,_o=o,_n=n,**k):
        t=C(); r=_o(*a,**k); rec.append((_n,(C()-t)*1e3,[sh(x) for x in a],sh(r))); return r
    for M in list(sys.modules.values()):
        if getattr(M,"__name__","").startswith("pandas.lazy") and getattr(M,n,None) is o: setattr(M,n,w)
pd.set_option("compute.lazy.threads",int(__import__("os").environ.get("TH","4")))
T=tables(Q[q]); sql(Q[q],T).collect(); sql(Q[q],T).collect(); rec.clear(); t=C(); sql(Q[q],T).collect(); print(f"q{q} {(C()-t)*1e3:.0f} ms")
S=collections.Counter(); N=collections.Counter()
for n,ms,a,r in rec: S[n]+=ms; N[n]+=1
print({n:(round(S[n],1),N[n]) for n in S})
MINMS=float(__import__("os").environ.get("MINMS","0.7"))
for n,ms,a,r in rec:
    if ms>MINMS: print(f"{ms:6.1f} {n} {' '.join(a)[:230]} -> {r[:110]}")
