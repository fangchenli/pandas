"""The order of the rows, which the other checks leave out: sorts by a unique last key."""

import random
import sys
import duckdb
import numpy as np
import pyarrow as pa
import check_random as R
from exporter import to_sql

same = other = 0
failed = []
for seed in range(int(sys.argv[1]), int(sys.argv[2])):
    r, rng = random.Random(seed), np.random.default_rng(seed)
    x, y = R.table(rng, 30, "x", "numpy"), R.table(rng, 20, "y", "numpy")
    q = x.lazy().sort(
        r.choice(["xf", "xs", "xt", "xi"]),
        "xid",
        descending=[r.random() < 0.5, r.random() < 0.5],
    )
    for _ in range(r.randrange(4)):
        q = r.choice(
            [
                lambda: q.filter(R.test(r, "x")),
                lambda: q.with_columns(R.number(r, "x").alias("n")),
                lambda: q.sort(
                    r.choice(["xi", "xm", "xs"]), descending=r.random() < 0.5
                ),
                lambda: q.head(20),
            ]
        )()
    con = duckdb.connect()
    con.register("x", pa.Table.from_pandas(x))
    try:
        want = q.collect()
    except Exception as err:
        print(seed, "lazy itself:", type(err).__name__, err)
        failed.append(q)
        continue
    got = con.execute(to_sql(q, {"x": x})).df()
    ok = got["xid"].tolist() == want["xid"].tolist()
    same += ok
    other += not ok
    if not ok and other < 3:
        print(seed, to_sql(q, {"x": x}))
print(same, "in the same order,", other, "not")
