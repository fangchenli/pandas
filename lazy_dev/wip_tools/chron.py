"""chron.py THREADS SECONDS QUERY: one TPC-DS query in a loop at scale 10, for chronon"""
import sys; TH,S,q=int(sys.argv[1]),float(sys.argv[2]),sys.argv[3]; sys.argv=["x","1","1"]
exec(open("/tmp/pq/s10.py").read().split("V={}")[0]); pd.set_option("compute.lazy.threads",TH)
T=tables(Q[q]); sql(Q[q],T).collect()
def main_loop():
    t=C(); n=0
    while C()-t<S: sql(Q[q],T).collect(); n+=1
    print(f"q{q} {TH} threads: {(C()-t)/n*1e3:.0f} ms",flush=True)
main_loop()
