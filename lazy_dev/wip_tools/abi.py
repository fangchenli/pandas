"""abi.py OUTDIR THREADS REP NAMES [QUERIES]: package copies timed in turn, some queries at a time, the order turned each time"""
import sys,json,os,subprocess
O,T,R,N=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4].split(","); Q=sys.argv[5].split(",") if len(sys.argv)>5 else list(json.load(open("/tmp/tpcds/sf1/queries.json")))
G=int(os.environ.get("GROUP",12)); os.makedirs(O,exist_ok=True); res={n:{} for n in N}
for k,at in enumerate(range(0,len(Q),G)):
    for n in (N if k%2 else N[::-1]):
        subprocess.run([sys.executable,"/tmp/pq/sc.py",f"{O}/part.json",T,R,",".join(Q[at:at+G])],env={**os.environ,"PD":n},cwd="/tmp",capture_output=True)
        res[n].update(json.load(open(f"{O}/part.json"))); json.dump(res[n],open(f"{O}/{n}.json","w"))
    print(at,{n:{t:round(sum(r[t][0] for r in res[n].values())) for t in next(iter(res[n].values()))} for n in N},flush=True)
print("FIN",flush=True)
