"""
Numbers computed from several columns that conditions test, made a column.

``sum(CASE WHEN shipped - sold <= 30 THEN 1 ELSE 0 END)``, the same up to 60 days, and
so on: the conditions read two columns with thousands of days each, but only their
difference, which has a hundred values. ``EarlyGroups`` groups by it, as it does by a
column that conditions test (TPC-DS q50, q62, q99).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from pandas.lazy.expr import (
    Expr,
    coalesce,
    col,
    lit,
    when,
)
from pandas.lazy.expr_props import (
    child_nodes,
    with_child_nodes,
)
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
    IRNode,
    Literal,
)
from pandas.lazy.naming import (
    extract_output_name,
    fresh_name,
)
from pandas.lazy.optimize.cardinality import distinct_of_sample
from pandas.lazy.optimize.key_sets import never_missing
from pandas.lazy.optimize.utils import (
    build_join_column_mapping,
    get_referenced_columns,
    replace_columns,
    substitute_columns,
)
from pandas.lazy.plan import (
    DataFrameSource,
    Filter,
    Join,
    Project,
    kept_of_frame,
)
from pandas.lazy.type_inference import infer_expr_dtype

if TYPE_CHECKING:
    import pandas as pd
    from pandas.lazy.plan import LogicalPlan
    from pandas.lazy.types import LazyDtype

_ARITHMETIC = {"add": np.add, "subtract": np.subtract, "multiply": np.multiply}

# Rows of a table whose computed values are counted
_SAMPLE_ROWS = 4_096


def tested_value(
    below: LogicalPlan, conditions: list[IRNode], kept: set[str]
) -> tuple[LogicalPlan, list[IRNode]] | None:
    """``below`` with its columns ``kept`` and the number that all ``conditions`` test
    in place of those it is computed from, and the conditions on that number. None if
    there is no such number."""
    found: list[IRNode] = []
    for condition in conditions:
        _collect(condition, found)
        if len(found) != 1:
            return None
    value = found[0]
    if not _is_number(infer_expr_dtype(value, below.resolve_schema())):
        return None

    names = below.resolve_schema().names
    name = fresh_name("tested", names)
    exprs = [col(n) for n in names if n in kept]
    tested = col(name)
    if all(never_missing(below, n) for n in get_referenced_columns(Expr(value))):
        exprs.append(Expr(Alias(value, name)))
    else:
        # (the rows of a missing key would be left out)
        flag = fresh_name("tested is missing", names)
        exprs.append(coalesce(Expr(value), 0).alias(name))
        exprs.append(Expr(value).is_null().alias(flag))
        tested = when(col(flag)).then(lit(None)).otherwise(tested)
    by_number = [_with_value(c, value, tested._ir) for c in conditions]
    return Project(below, tuple(exprs)), by_number


def _collect(node: IRNode, found: list[IRNode]) -> None:
    """Add the largest numbers in ``node`` that several columns make to ``found``, and
    its other columns."""
    several = len(get_referenced_columns(Expr(node))) > 1
    if isinstance(node, FieldRef) or (
        several and isinstance(node, Call) and node.function in _ARITHMETIC
    ):
        if node not in found:
            found.append(node)
        return
    for child in child_nodes(node) or ():
        _collect(child, found)


def _with_value(node: IRNode, value: IRNode, new: IRNode) -> IRNode:
    if node == value:
        return new
    return with_child_nodes(node, lambda child: _with_value(child, value, new))


def _is_number(dtype: LazyDtype) -> bool:
    """Whole numbers, and floats of NumPy: those of Arrow may be NaN or missing."""
    if dtype.arrow_type is not None:
        return pa.types.is_integer(dtype.arrow_type)
    if dtype.numpy_dtype is None or dtype.na_semantics == "na":
        return False
    return np.dtype(dtype.numpy_dtype).kind in "iuf"


def distinct_values(plan: LogicalPlan, value: IRNode) -> int | None:
    """About how many values the number ``value`` has, computed from columns of
    ``plan``; None if they are not all of one frame."""
    while not isinstance(plan, DataFrameSource):
        names = get_referenced_columns(Expr(value))
        if isinstance(plan, Filter):
            plan = plan.input
        elif isinstance(plan, Project):
            exprs = {extract_output_name(e): e._ir for e in plan.exprs}
            exprs = {n: _unnamed(e) for n, e in exprs.items() if n in names}
            value = replace_columns(value, exprs)
            plan = plan.input
        elif isinstance(plan, Join) and plan.how == "inner":
            origin = build_join_column_mapping(plan)
            if names <= origin.left_columns.keys():
                plan, columns = plan.left, origin.left_columns
            elif names <= origin.right_columns.keys():
                plan, columns = plan.right, origin.right_columns
            else:
                return None
            value = substitute_columns(value, columns)
        else:
            return None
    columns_read = tuple(sorted(get_referenced_columns(Expr(value))))
    df, what = plan.df, ("distinct", str(value))
    return kept_of_frame(df, what, columns_read, lambda: _count(df, value))


def _unnamed(node: IRNode) -> IRNode:
    return node.arg if isinstance(node, Alias) else node


def _count(df: pd.DataFrame, value: IRNode) -> int | None:
    rows = np.random.default_rng(0).integers(0, max(len(df), 1), _SAMPLE_ROWS)
    if len(df) <= _SAMPLE_ROWS:
        rows = np.arange(len(df))
    try:
        numbers = _computed(value, df, rows)
    except (TypeError, ValueError):
        return None
    if numbers is None:
        return None
    present = numbers[~np.isnan(numbers)]
    if not len(present):
        return 1
    return distinct_of_sample(len(np.unique(present)), len(present), len(df))


def _computed(node: IRNode, df: pd.DataFrame, rows: np.ndarray) -> np.ndarray | None:
    """``node`` at ``rows`` of ``df``, if it is made of numbers by arithmetic."""
    if isinstance(node, FieldRef):
        return df[node.name].array.take(rows).to_numpy(np.float64, na_value=np.nan)
    if isinstance(node, Literal) and isinstance(node.value, (int, float)):
        return np.full(len(rows), float(node.value))
    if not isinstance(node, Call) or node.function not in _ARITHMETIC:
        return None
    left, right = (_computed(arg, df, rows) for arg in node.args)
    if left is None or right is None:
        return None
    return _ARITHMETIC[node.function](left, right)
