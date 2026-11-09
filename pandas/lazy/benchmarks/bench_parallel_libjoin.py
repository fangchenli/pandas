"""Serial vs parallel monotonic inner join indexer, by worker count.

Run once per interpreter (GIL and free-threaded); prints a version header and
one CSV row per (shape, n, workers).  Correctness is asserted against the
serial kernel on every configuration before it is timed.

Requires a pandas checkout on branch perf-parallel-join-driver.
"""

import argparse
import os
import platform
import sys
import time

import numpy as np

from pandas._libs import join as libjoin

import pandas as pd
from pandas.core.array_algos import join as pjoin


def shapes(
    n: int, rng: np.random.Generator
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    base = np.arange(n, dtype=np.int64)
    return {
        # every second left key is present on the right
        "half_match": (base * 2, np.arange(n, dtype=np.int64) * 4),
        # identical key sets
        "all_match": (base, base.copy()),
        # runs of 10 equal keys on the left, unique on the right
        "runs_10": (np.repeat(np.arange(n // 10, dtype=np.int64), 10), base // 1),
        # disjoint interleaved: evens vs odds
        "no_match": (base * 2, base * 2 + 1),
        # random sorted keys drawn from 2n
        "random": (
            np.sort(rng.integers(0, 2 * n, n)),
            np.sort(rng.integers(0, 2 * n, n)),
        ),
    }


def best_of(fn, reps: int) -> float:
    fn()  # warm
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="1000000,10000000,30000000")
    ap.add_argument("--workers", default="2,4,8")
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()

    gil = getattr(sys, "_is_gil_enabled", lambda: True)()
    print(
        f"# python={platform.python_version()} gil_enabled={gil} "
        f"pandas={pd.__version__} numpy={np.__version__} "
        f"machine={platform.machine()} cpus={os.cpu_count()}"
    )
    print("interp,shape,n,workers,serial_s,parallel_s,speedup,n_out")
    interp = "gil" if gil else "ft"
    rng = np.random.default_rng(0)
    for n in map(int, args.sizes.split(",")):
        for name, (left, right) in shapes(n, rng).items():
            expected = libjoin.inner_join_indexer(left, right)
            serial = best_of(lambda: libjoin.inner_join_indexer(left, right), args.reps)
            for w in map(int, args.workers.split(",")):
                with pd.option_context("mode.max_threads", w):
                    got = pjoin.inner_join_indexer(left, right)
                    for a, b in zip(got, expected, strict=True):
                        assert np.array_equal(a, b), (name, n, w)
                    par = best_of(
                        lambda: pjoin.inner_join_indexer(left, right), args.reps
                    )
                print(
                    f"{interp},{name},{n},{w},{serial:.4f},{par:.4f},"
                    f"{serial / par:.2f},{len(expected[0])}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
