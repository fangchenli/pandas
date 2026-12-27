"""Totals of a whole column held in Arrow (missing values skipped)."""

from __future__ import annotations

from functools import partial
from typing import (
    TYPE_CHECKING,
    Any,
)

import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends import (
    KernelUnavailable,
    register_kernel,
)
from pandas.lazy.backends.convert import mask_nan_to_null

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.backends.types import PyArrowArray


# Arrow's total of a column without its NaN, for each kernel
_TOTALS = {
    "sum": partial(pc.sum, min_count=0),
    "mean": pc.mean,
    "min": pc.min,
    "max": pc.max,
    "count": pc.count,
    "std": partial(pc.stddev, ddof=1),
    "var": partial(pc.variance, ddof=1),
    "product": pc.product,
    # (eager's answers without a value: False and True)
    "any": partial(pc.any, min_count=0),
    "all": partial(pc.all, min_count=0),
}


def _register_total(name: str, total: Callable[..., pa.Scalar]) -> None:
    def kernel(arr: PyArrowArray, **options: int) -> Any:
        if name in ("min", "max") and pa.types.is_dictionary(arr.type):
            # eager takes an ordered categorical's extreme in category order (and
            # raises for an unordered one); Arrow has none for dictionaries
            raise KernelUnavailable(f"categorical {name}")
        return total(mask_nan_to_null(arr), **options).as_py()

    register_kernel(name, "arrow")(kernel)


for _name, _total in _TOTALS.items():
    _register_total(_name, _total)


@register_kernel("n_unique", "arrow")
def arrow_n_unique(arr: PyArrowArray) -> int:
    """Count unique values, excluding nulls (pandas nunique dropna=True)."""
    # len(pc.unique(arr)) counts null (and NaN) as a distinct value, which is
    # an off-by-one vs pandas nunique.
    if pa.types.is_floating(arr.type):
        arr = pc.add(arr, pa.scalar(0.0, arr.type))  # -0.0 is 0.0
        found = pc.count_distinct(arr, mode="only_valid").as_py()
        return found - bool(pc.any(pc.is_nan(arr)).as_py())  # (NaN is missing)
    if pa.types.is_dictionary(arr.type):
        return pc.count_distinct(arr, mode="only_valid").as_py()
    # (no NaN outside floats) unique, less the null, is about twice as fast
    # as count_distinct (20K strings: 0.6 against 1.0 ms)
    return len(pc.unique(arr)) - (1 if arr.null_count else 0)


@register_kernel("median", "arrow")
def arrow_median(arr: PyArrowArray) -> float:
    """Median of array elements (exact, skipping nulls/NaN)."""
    # pc.approximate_median is a t-digest approximation; pandas median is
    # exact. pc.quantile is exact and skips nulls and NaN, so the column stays
    # in Arrow.
    result = pc.quantile(arr, q=0.5, interpolation="linear").to_pylist()
    if not result or result[0] is None:
        return float("nan")
    return float(result[0])


@register_kernel("quantile", "arrow")
def arrow_quantile(
    arr: PyArrowArray, q: float = 0.5, interpolation: str = "linear"
) -> Any:
    return pc.quantile(arr, q=q, interpolation=interpolation)[0].as_py()


@register_kernel("first", "arrow")
def arrow_first(arr: PyArrowArray) -> Any:
    return next((value.as_py() for value in arr if value.is_valid), None)


@register_kernel("last", "arrow")
def arrow_last(arr: PyArrowArray) -> Any:
    rows = range(len(arr) - 1, -1, -1)
    return next((arr[row].as_py() for row in rows if arr[row].is_valid), None)
