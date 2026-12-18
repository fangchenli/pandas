"""
Interleaved serial vs parallel trials at the parallel-join threshold.

Best-of-N is unreliable near 1M rows (first-touch page faults on the fresh
outputs dominate and are noisy), so this alternates serial and parallel calls
and reports the median per-trial ratio and the share of trials that lost.

Requires a pandas checkout on branch perf-parallel-join-driver.
"""

from __future__ import annotations

import sys
import time

import numpy as np

from pandas._libs import join as libjoin

from pandas.core.array_algos import join as pjoin

TRIALS = 300
WARMUP = 20


def timed(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def main() -> None:
    gil = getattr(sys, "_is_gil_enabled", lambda: True)()
    print("gil_enabled", gil)
    for n in (1_000_000, 2_000_000):
        base = np.arange(n, dtype=np.int64)
        cases = {
            "all_match": (base, base.copy()),
            "runs_10": (np.repeat(np.arange(n // 10, dtype=np.int64), 10), base.copy()),
            "half_match": (base * 2, base * 4),
        }
        for name, (left, right) in cases.items():
            serial, parallel = [], []
            for _ in range(TRIALS):  # alternate so drift hits both equally
                serial.append(timed(lambda: libjoin.inner_join_indexer(left, right)))
                parallel.append(timed(lambda: pjoin.inner_join_indexer(left, right)))
            s = np.array(serial[WARMUP:]) * 1e3
            p = np.array(parallel[WARMUP:]) * 1e3
            ratio = s / p
            print(
                f"{name:10s} {n // 10**6}M "
                f"serial med {np.median(s):.2f}ms  parallel med {np.median(p):.2f}ms  "
                f"speedup med {np.median(ratio):.2f} "
                f"p10 {np.percentile(ratio, 10):.2f} "
                f"p90 {np.percentile(ratio, 90):.2f}  "
                f"frac_slower {np.mean(ratio < 1):.2f}"
            )


if __name__ == "__main__":
    main()
