"""Shared pieces of the free-threading benchmarks.

DuckDB and Polars have no free-threaded wheels, and ``bench_tpch`` imports
both at the top; the lazy queries need neither, so they are stubbed when
missing. Tables come from pickles that ``prepare.py`` writes once with the
regular build, so both builds read identical frames.
"""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
import sys
import sysconfig
import threading
import time
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
for _name in ("duckdb", "polars"):
    if find_spec(_name) is None:
        sys.modules[_name] = mock.MagicMock()

import pandas as pd

TABLES = "customer lineitem nation orders part partsupp region supplier".split()


def build_name() -> str:
    if not sysconfig.get_config_var("Py_GIL_DISABLED"):
        return "gil"
    return "ft+gil" if sys._is_gil_enabled() else "ft"


def load(data: str) -> dict[str, pd.DataFrame]:
    return {n: pd.read_pickle(Path(data) / f"{n}.pkl") for n in TABLES}


def best_of(fn, runs: int, warm: int = 1, budget: float = 4.0) -> float:
    """Best wall time in ms: at least 2 runs, at most ``runs`` or ``budget``
    seconds."""
    for _ in range(warm):
        fn()
    best, began = float("inf"), time.perf_counter()
    for i in range(runs):
        s = time.perf_counter()
        fn()
        e = time.perf_counter()
        best = min(best, e - s)
        if i and e - began > budget:
            break
    return best * 1000


def together(fn, threads: int) -> float:
    """Wall time in ms for ``threads`` threads to run ``fn(i)`` once each,
    released together."""
    gate = threading.Barrier(threads + 1)
    errors = []

    def work(i):
        gate.wait()
        try:
            fn(i)
        except BaseException as err:
            errors.append(err)

    ts = [threading.Thread(target=work, args=(i,)) for i in range(threads)]
    for t in ts:
        t.start()
    gate.wait()
    s = time.perf_counter()
    for t in ts:
        t.join()
    took = (time.perf_counter() - s) * 1000
    if errors:
        raise errors[0]
    return took
