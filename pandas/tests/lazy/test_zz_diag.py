import sys, subprocess
import numpy as np, pandas as pd
from pandas.lazy import col
from pandas.tests.lazy.test_correctness_review import _predicate_frame
def test_diag():
    t = pd.Timestamp("1600-01-01").as_unit("s"); d = _predicate_frame(12); s = d["dns"]; out = [sys.version, np.__version__]
    out.append(("eager", (s < t).tolist(), np.asarray(s < t, dtype=bool).tolist()))
    for t2 in (t, pd.Timestamp("1600-01-01").as_unit("us"), pd.Timestamp("1600-01-01").as_unit("ms"), np.datetime64("1600-01-01", "s")):
        try: out.append(("eager2", str(getattr(t2, "unit", "np")), (s < t2).sum()))
        except Exception as e: out.append(repr(e))
        q = d.lazy().filter(col("dns") < t2)
        for name, kw in dict(opt={}, noopt=dict(optimize=False), ref=dict(optimize=False, use_physical_planner=False)).items():
            for what, z in dict(rows=q.select("v"), group=q.group_by("one").agg(col("v").sum().alias("s")), tot=q.select(col("v").sum().alias("s")), mask=d.lazy().select((col("dns") < t2).alias("s"))).items():
                try: r = z.collect(**kw); out.append((name, what, len(r), r.iloc[:, 0].tolist()))
                except Exception as e: out.append((name, what, repr(e)[:200]))
    a = s.to_numpy()
    for f in (lambda: np.datetime64("1600-01-01", "s").astype("M8[ns]"), lambda: a < np.datetime64("1600-01-01", "s"), lambda: np.array([1], "M8[s]").astype("M8[ns]")):
        try: out.append(f())
        except Exception as e: out.append(repr(e))
    raise AssertionError("\n".join(map(str, out)))
