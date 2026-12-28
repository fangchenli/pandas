import sys,os
if os.environ.get("PD"):
    sys.meta_path[:]=[m for m in sys.meta_path if "ditable" not in type(m).__name__+type(m).__module__]; sys.path.insert(0,"/tmp/pq/"+os.environ["PD"])
