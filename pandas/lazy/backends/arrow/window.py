"""Kernels of running statistics of a column held in Arrow.

(Arrow has no rolling windows: eager pandas computes them.)
"""

import pyarrow.compute as pc

from pandas.lazy.backends import register_kernel
from pandas.lazy.backends.types import PyArrowArray


def _register_running(name: str) -> None:
    kernel = getattr(pc, f"cumulative_{name}")

    def skipping_nulls(arr: PyArrowArray) -> PyArrowArray:
        return kernel(arr, skip_nulls=True)

    register_kernel(f"cumulative_{name}", "arrow")(skipping_nulls)


for _name in ("sum", "prod", "max", "min", "mean"):
    _register_running(_name)
