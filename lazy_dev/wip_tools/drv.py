"""drv.py THREADS GECKO.json..: by what the query's own thread does (operator, and expression or not): its time and the cores idle meanwhile, ms per run of all queries. MS=ms,.. gives each query's time"""
import sys,json,gzip,collections,bisect,os,re
TH=int(sys.argv[1]); DEEP=os.environ.get('DEEP'); W=collections.Counter(); BQ=collections.defaultdict(collections.Counter); I=collections.Counter(); ms=[float(x) for x in os.environ["MS"].split(",")]; tot=0
def names_main(S,t):
    fn=t['funcTable']; return (S[x].endswith('main_loop') for x in fn['name'])
for path,qms in zip(sys.argv[2:],ms):
    b=open(path,"rb").read(); d=json.loads(gzip.decompress(b) if b[:2]==b"\x1f\x8b" else b); S=d["shared"].get("stringArray") or d["shared"]["stringTable"]
    def frames(i,t):
        st,ft,fn=t["stackTable"],t["frameTable"],t["funcTable"]; out=[]
        while i is not None and i>=0:
            f=ft["func"][st["frame"][i]]; out.append((S[fn["name"][f]],S[fn["fileName"][f]] if fn["fileName"][f] is not None else "")); i=st["prefix"][i]
        return out
    drvs=[]; on=[]; lab={}
    for t in d["threads"]:
        s=t["samples"]; times=s.get("time")
        if times is None:
            now=0; times=[]
            for x in s["timeDeltas"]: now+=x; times.append(now)
        cache={}; ls=[]
        for i in s["stack"]:
            if i not in cache:
                fr=frames(i,t); names=[n for n,_ in fr]
                if not any(n.endswith("main_loop") or n.endswith("run_subtree") for n in names): cache[i]=None
                else:
                    if any("execute_physical_plan" in n or n.endswith("run_subtree") for n in names):
                        ev=any("ArrayEvaluator" in n for n in names); j=next((j for j,n in enumerate(names) if re.match(r"_?Physical\w+\.|TablePipeline|_Run\.|NodeSink|PipelineExecutor|MorselPipeline",n)),None)
                        if ev: j2=max(k for k,n in enumerate(names) if "ArrayEvaluator" in n); cache[i]="EXPR "+(names[j] if j is not None else "?")
                        else: cache[i]=((names[j]+" > "+" > ".join(names[max(0,j-2):j][::-1])) if j is not None else "? "+" < ".join(names[:4])).replace(".<locals>","")
                        if DEEP and re.search(DEEP,cache[i]):
                            k=[f"{n.split('.')[-1]}:{f.split('/')[-1]}" for n,f in fr if f.split("/")[-1] not in ("threads.py","slices.py","_base.py","threading.py","thread.py","_vector_dispatch_impl.py")]; cache[i]="  "+" < ".join(k[:7])
                    else: cache[i]="plan" if any(re.search(r"optimi|_collect_physical|physical_plan",n) for n in names) else "sql or other"
            ls.append(cache[i])
        if any(ls): drvs.append((times,ls,'main' if any(names_main(S,t)) else ''))
        m=t["markers"]; a=m["startTime"]; z=m["endTime"]
        on.append(sorted((a[j],z[j]) for j in range(m["length"]) if (m["data"][j] or {}).get("type")=="OnCPU" and z[j] is not None))
    M=next(d for d in drvs if d[2]); lo=next(x for x,l in zip(*M[:2]) if l); hi=max(x for x,l in zip(*M[:2]) if l); runs=(hi-lo)/qms; tot+=qms
    ev=[]
    for iv in on:
        for a,z in iv: ev.append((a,1)); ev.append((z,-1))
    ev.sort(); at=[0.0]; cum=[0.0]; n=0; p=0
    for x,s in ev: cum.append(cum[-1]+n*(x-at[-1])); at.append(x); n+=s
    def busy(x): j=bisect.bisect(at,x)-1; return cum[j]+(0 if j+1>=len(at) else (cum[j+1]-cum[j])*(x-at[j])/max(at[j+1]-at[j],1e-9))
    x=lo; pos=[0]*len(drvs)
    while x<hi:
        act=[]
        for k,(tt,ls,m) in enumerate(drvs):
            j=pos[k]
            while j+1<len(tt) and tt[j+1]<=x: j+=1
            pos[k]=j
            if ls[j] and 0<=x-tt[j]<1.6: act.append(ls[j])
        act=act or ["(no driver on a core)"]
        idle=max(0,TH*.5-(busy(x+.5)-busy(x)))/runs
        for l in act: W[l]+=.5/runs/len(act); I[l]+=idle/len(act); BQ[l][path]+=idle/len(act)
        x+=.5
print(f"total {tot:.0f} ms, idle core-ms {sum(I.values()):.0f}")
for l,v in collections.Counter({l:v for l,v in I.items() if not DEEP or l[0]==' '}).most_common(int(os.environ.get('TOP',45))): print(f"{W[l]:6.0f} ms  busy {TH-v/max(W[l],1e-9):4.1f}  idle {v:6.0f}  {l[:230]}  "+' '.join(f'{q[1:-5]}:{x:.0f}' for q,x in BQ[l].most_common(3)))
