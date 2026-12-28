"""cores.py GECKO.json THREADS TOP [DEPTH]: from chronon's Firefox profile of chron.py: for how long so many threads were on a core, and
which code left cores idle: (THREADS - running) * time, shared by what ran"""
import sys,json,gzip,collections,bisect
b=open(sys.argv[1],"rb").read(); d=json.loads(gzip.decompress(b) if b[:2]==b"\x1f\x8b" else b); TH,TOP=int(sys.argv[2]),int(sys.argv[3]); DEPTH=int(sys.argv[4]) if len(sys.argv)>4 else 3
S=d["shared"].get("stringArray") or d["shared"]["stringTable"]; memo={}
def frames(i,t):
    st,ft,fn=t["stackTable"],t["frameTable"],t["funcTable"]; out=[]
    while i is not None and i>=0:
        f=ft["func"][st["frame"][i]]; file=S[fn["fileName"][f]] if fn.get("fileName") and fn["fileName"][f] is not None else ""; out.append((S[fn["name"][f]],file or "",ft["line"][st["frame"][i]])); i=st["prefix"][i]
    return out
def label(i,t,k):
    if (k,i) not in memo:
        fr=frames(i,t); own=[f"{n.split('.')[-1] if '<locals>' not in n else n.replace('.<locals>','')}:{l}" for n,file,l in fr if "threads.py" not in file and "threading.py" not in file and "thread.py" not in file and ("/lazy/" in file or file.count("/")==0)]
        memo[k,i]=(" < ".join(own[:DEPTH]) or "? "+" < ".join(f"{n}:{f.split(chr(47))[-1]}:{l}" for n,f,l in fr[:4]), any(n.endswith("main_loop") for n,*_ in fr))
    return memo[k,i]
PH=(("execute_physical_plan","run"),("_get_optimized_plan","optimize"),("with_arrow_dates","optimize"),("_collect_physical","plan"),("sql","sql"),("main_loop","other")); mp={}
def phase(i,t,k):
    if (k,i) not in mp:
        n={x.split(".")[-1] for x,*_ in frames(i,t)}; mp[k,i]=next((p for f,p in PH if f in n),"run")
    return mp[k,i]
tr=[]; win=[9e18,0]
for k,t in enumerate(d["threads"]):
    s=t["samples"]; now=0; times=[]; labs=[]
    if "time" in s: times=s["time"]
    else:
        for x in s["timeDeltas"]: now+=x; times.append(now)
    labs=[label(i,t,k) for i in s["stack"]]
    for x,(l,m) in zip(times,labs):
        if m: win[0]=min(win[0],x); win[1]=max(win[1],x)
    m=t["markers"]; iv={"OnCPU":[],"HasGIL":[],"WaitingForGIL":[]}
    for i in range(m["length"]):
        y=(m["data"][i] or {}).get("type")
        if y in iv: iv[y].append((m["startTime"][i],m["endTime"][i]))
    tr.append((times,[l for l,_ in labs],iv,s["stack"],t,k))
lo,hi=win; step=.25; hist=collections.Counter(); idle=collections.Counter(); alone=collections.Counter(); ph=collections.Counter(); gil=0; wait=0; n=0
pos=[{y:0 for y in t[2]} for t in tr]
def at(k,y,x):
    v=tr[k][2][y]; p=pos[k][y]
    while p<len(v) and v[p][1]<x: p+=1
    pos[k][y]=p; return p<len(v) and v[p][0]<=x
x=lo
while x<hi:
    run=[]
    for k in range(len(tr)):
        if at(k,"OnCPU",x):
            t=tr[k][0]; i=bisect.bisect_right(t,x+.5)-1
            # (a thread that rests has no samples, or some of its pool's queue)
            if i>=0 and x-t[i]<2 and not tr[k][1][i].startswith("? _worker"): run.append(k)
    c=len(run); hist[min(c,TH)]+=1; n+=1; gil+=any(at(k,"HasGIL",x) for k in run); wait+=sum(at(k,"WaitingForGIL",x) for k in range(len(tr)))
    if c<TH:
        for k in run:
            t,l,*_=tr[k]; i=bisect.bisect_right(t,x)-1; idle[l[max(i,0)]]+=(TH-c)/c
            if c==1: alone[l[max(i,0)]]+=1; ph[phase(tr[k][3][max(i,0)],tr[k][4],tr[k][5])]+=1
    x+=step
print(f"window {hi-lo:.0f} ms; share of time with 0..{TH} threads on a core: "+" ".join(f"{k}:{hist[k]/n:.0%}" for k in range(TH+1) if hist[k])+f"; average {sum(k*v for k,v in hist.items())/n:.1f}; GIL held {gil/n:.0%}, threads waiting for it {wait/n:.2f}")
if len(sys.argv)>5:
    ms=float(sys.argv[5]); json.dump({"ms":ms,"phase":{k:v/n*ms for k,v in ph.items()},"hist":{k:v/n for k,v in hist.items()},"alone":{l:v/n*ms for l,v in alone.items() if v/n*ms>.02},"idle":{l:v/n/TH*ms for l,v in idle.items() if v/n/TH*ms>.2}},open(sys.argv[6],"w"))
tot=sum(idle.values()); print("alone by phase: "+" ".join(f"{k}:{v/n:.0%}" for k,v in ph.most_common())); print(f"idle cores: {tot/n/TH:.0%} of all")
for l,v in idle.most_common(TOP): print(f"  {v/n/TH:5.1%} alone {alone[l]/n:5.1%}  {l}")
