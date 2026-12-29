"""Kernels of running statistics of a column held in Arrow.

(Arrow has no rolling windows: eager pandas computes them.)
"""

import math

import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends import register_kernel
from pandas.lazy.backends.types import PyArrowArray


def _register_running(name: str) -> None:
    kernel = getattr(pc, f"cumulative_{name}")
    # (before version 26 Arrow began with the largest or smallest finite float)
    start = {"max": -math.inf, "min": math.inf}.get(name)

    def skipping_nulls(arr: PyArrowArray) -> PyArrowArray:
        if start is not None and pa.types.is_floating(arr.type):
            return kernel(arr, start=pa.scalar(start, arr.type), skip_nulls=True)
        return kernel(arr, skip_nulls=True)

    register_kernel(f"cumulative_{name}", "arrow")(skipping_nulls)


for _name in ("sum", "prod", "max", "min", "mean"):
    _register_running(_name)
