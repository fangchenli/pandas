"""
How many rows of a small filtered table have a key in some range, counted.

The dates of a year are next to one another: of 73,049 days those of a year are 365,
and all of them may be days on which something was sold. Statistics of single columns
do not tell that ``d_year`` and ``d_date_sk`` go together. A table with few rows can be
asked in half a millisecond.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pandas.lazy.backends.array_eval import ArrayEvaluator
from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import is_cheap
from pandas.lazy.ir import (
    Alias,
    Cast,
    FieldRef,
)
from pandas.lazy.naming import extract_output_name
from pandas.lazy.optimize.utils import (
    get_referenced_columns,
    replace_columns,
)
from pandas.lazy.plan import (
    DataFrameSource,
    Filter,
    Project,
    is_number_cast,
    kept_of_frame,
)

if TYPE_CHECKING:
    import pandas as pd
    from pandas.lazy.ir import IRNode
    from pandas.lazy.plan import LogicalPlan
    from pandas.lazy.types import LazyDtype

# The most rows of a table that is asked: they take less than a millisecond
_MOST_ROWS = 200_000
# The most counts remembered for some columns of a frame
_MOST_KEPT = 256


def rows_in_range(plan: LogicalPlan, key: str, low: float, high: float) -> int | None:
    """The rows of ``plan`` whose ``key`` is from ``low`` to ``high``. None if it is not
    a small table with filters on numbers."""
    known = plan._cached_in_range
    if known is None:
        known = plan._cached_in_range = {}
    asked = key, low, high
    if asked not in known:
        known[asked] = _in_range(plan, key, low, high)
    return known[asked]


def _in_range(plan: LogicalPlan, key: str, low: float, high: float) -> int | None:
    tests: list[IRNode] = []
    node: IRNode = FieldRef(key)
    while isinstance(plan, (Filter, Project)):
        if isinstance(plan, Filter):
            tests.append(plan.predicate._ir)
        else:
            exprs = {extract_output_name(e): _unnamed(e._ir) for e in plan.exprs}
            node = _unnamed(replace_columns(node, exprs))
            if isinstance(node, Cast) and is_number_cast(node, plan.input):
                node = node.arg
            tests = [replace_columns(test, exprs) for test in tests]
        plan = plan.input
    if (
        not tests
        or not isinstance(node, FieldRef)
        or not isinstance(plan, DataFrameSource)
        or len(plan.df) > _MOST_ROWS
        or not all(map(is_cheap, tests))
    ):
        return None
    df, name = plan.df, node.name
    read = set().union(*(get_referenced_columns(Expr(test)) for test in tests))
    columns = tuple(sorted(read | {name}))
    schema = plan.resolve_schema()
    if not all(_is_plain_number(schema[column]) for column in columns):
        return None
    counts: dict[object, int] = kept_of_frame(df, ("in range", columns), columns, dict)
    asked = name, tuple(map(str, tests)), low, high
    if asked not in counts:
        if len(counts) >= _MOST_KEPT:
            counts.clear()
        keys = _keys(df, name, tests, columns)
        counts[asked] = int(np.count_nonzero((keys >= low) & (keys <= high)))
    return counts[asked]


def _unnamed(node: IRNode) -> IRNode:
    return node.arg if isinstance(node, Alias) else node


def _is_plain_number(dtype: LazyDtype) -> bool:
    if dtype.numpy_dtype is None or dtype.na_semantics == "na":
        return False
    return np.dtype(dtype.numpy_dtype).kind in "iuf"


def _keys(
    df: pd.DataFrame, key: str, tests: list[IRNode], columns: tuple[str, ...]
) -> np.ndarray:
    """The values of ``key`` in the rows that pass all ``tests``."""
    arrays = {name: df[name].to_numpy() for name in columns}
    evaluator = ArrayEvaluator(arrays, use_numexpr=False)
    keep = np.ones(len(df), dtype=bool)
    for test in tests:
        keep &= np.asarray(evaluator.evaluate(test), dtype=bool)
    return arrays[key][keep]
