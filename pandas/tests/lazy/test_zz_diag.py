import gc
import sys
import weakref

import numpy as np
import pytest

from pandas.lazy import (
    col,
    scan,
)

pa = pytest.importorskip("pyarrow")

from pandas.lazy.distributed import LocalWorkers
from pandas.tests.lazy.test_distributed_kept import (  # noqa: F401
    FIRST,
    _source,
    _staged,
    data,
    path,
    rows_stay_divided,
)


def test_diag(path, tmp_path):  # noqa: F811
    out = [sys.version, np.__version__, pa.__version__]
    rows = FIRST["groups"](scan(path))
    for steps in ("keep", "keep query", "keep expected", "keep query expected"):
        with LocalWorkers(2, threads=1, directory=tmp_path) as workers:
            kept = workers.keep(_staged(rows))
            if "query" in steps:
                query = _source(kept).group_by("s").agg(col("x").max().alias("m"))
                query.collect(workers=workers)
                del query
            if "expected" in steps:
                expected = (
                    kept.frame().lazy().group_by("s").agg(col("x").max().alias("m"))
                )
                expected.collect(use_physical_planner=False)
                del expected
            ref = weakref.ref(kept)
            del kept
            workers.last_plan = None
            out.append((steps, "collected", gc.collect(), gc.collect()))
            k = ref()
            out.append(("alive", k is not None, [p.name for p in tmp_path.iterdir()]))
            if k is not None:
                for r in gc.get_referrers(k):
                    out.append(("referrer", type(r).__name__, repr(r)[:300]))
                    for r2 in gc.get_referrers(r)[:6]:
                        out.append(("  by", type(r2).__name__, repr(r2)[:200]))
                        for r3 in gc.get_referrers(r2)[:4]:
                            out.append(("    by", type(r3).__name__, repr(r3)[:160]))
            del k
    raise AssertionError("\n".join(map(str, out)))
