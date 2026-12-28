"""gilw.py FOLDED MSPERITER..: from chronon --native --mode wall -f stackcollapse of chron.py: share of worker time computing, waiting for the GIL (by caller) and for work"""
import sys,collections,re
D=int(sys.argv[2]) if len(sys.argv)>2 else 14
C=collections.Counter(); P=collections.Counter()
for l in open(sys.argv[1]):
    s,c=l.rsplit(" ",1); c=int(c); f=s.split(";")
    if not("main_loop" in s or "/lazy/" in s or "scheduler.py" in s or "threads.py" in s or "lazy" in f[0]): continue
    tail=" ".join(f[-8:]); py=[x for x in f if ".py" in x and "csv.py" not in x]
    waits="futex" in tail or "lll_lock" in tail or "sem_wait" in tail or "cond_" in tail
    if waits:
        if "_new_sem_wait" in tail or "PyThread_acquire_lock" in tail or "_PySemaphore" in tail: C["waits for work or others"]+=c; continue
        if py and re.search(r"(_worker \(thread|Condition.wait|threading\.py|result_or_cancel|_base\.py|queue)",py[-1]) : C["waits for work or others"]+=c; continue
        C["waits for the GIL"]+=c; P[re.sub(r":\d+\)",")",py[-1])[:90] if py else "?"]+=c
    else: C["computes"]+=c
n=C["computes"]+C["waits for the GIL"]; print({k:v for k,v in C.items()},f"GIL waits {C['waits for the GIL']/max(n,1):.0%} of busy time")
for k,v in P.most_common(D): print(f"  {v/n:5.1%} {k}")
