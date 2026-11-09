"""
Concurrent callers of the parallel join driver; asserts bit-identical results.

16 callers on an 8-thread outer pool, each running 10 rounds of the driver on
duplicate-heavy sorted keys and of Index.join on unique monotonic indexes, so
the driver's own pools run nested.  Meant for the free-threaded build.

Requires a pandas checkout on branch perf-parallel-join-driver.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import sys

import numpy as np

from pandas._libs import join as libjoin

import pandas as pd
from pandas.core.array_algos import join as pjoin

rng = np.random.default_rng(1)
DUP = []
UNIQ = []
for _ in range(8):
    n = int(rng.integers(1_000_000, 3_000_000))
    lkeys = np.sort(rng.integers(0, n, n))
    rkeys = np.sort(rng.integers(0, n, n))
    DUP.append((lkeys, rkeys, libjoin.inner_join_indexer(lkeys, rkeys)))
    lidx = pd.Index(np.unique(rng.integers(0, 2 * n, n)))
    ridx = pd.Index(np.unique(rng.integers(0, 2 * n, n)))
    with pd.option_context("mode.max_threads", 1):
        UNIQ.append((lidx, ridx, lidx.join(ridx, how="inner", return_indexers=True)))


def work(i: int) -> int:
    lkeys, rkeys, expected = DUP[i % 8]
    lidx, ridx, (ejoined, elidx, eridx) = UNIQ[i % 8]
    for _ in range(10):
        got = pjoin.inner_join_indexer(lkeys, rkeys)
        assert all(np.array_equal(a, b) for a, b in zip(got, expected, strict=True))
        joined, li, ri = lidx.join(ridx, how="inner", return_indexers=True)
        assert joined.equals(ejoined)
        assert np.array_equal(li, elidx)
        assert np.array_equal(ri, eridx)
    return i


if __name__ == "__main__":
    print("gil_enabled", getattr(sys, "_is_gil_enabled", lambda: True)())
    with ThreadPoolExecutor(8) as ex:
        done = len(list(ex.map(work, range(16))))
    print("ok", done, "callers x 10 rounds x 2 paths, all bit-identical")
