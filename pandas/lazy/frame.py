"""
LazyDataFrame - the core lazy query object.

This module provides the LazyDataFrame class which represents a lazy
query that can be optimized and executed.
"""

from __future__ import annotations

from contextlib import contextmanager
from numbers import Integral
import os
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    NoReturn,
    cast,
)
import warnings

from pandas.util._exceptions import find_stack_level

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
        Mapping,
    )

    import pyarrow as pa

    from pandas import (
        DataFrame,
        Timedelta,
    )
    from pandas.lazy.backends.types import (
        AggSpec,
        ArrayDict,
    )
    from pandas.lazy.distributed.output import Output
    from pandas.lazy.distributed.run import Workers
    from pandas.lazy.ir import IRNode
    from pandas.lazy.parquet_sink import ParquetSink
    from pandas.lazy.physical.base import PhysicalPlan
    from pandas.lazy.types import (
        LazyDtype,
        Schema,
    )

import glob
from itertools import count
import json

from pandas.lazy.backends.asof import (
    AsofSpec,
    AsofStrategy,
)
from pandas.lazy.backends.budget import MemoryBudget
from pandas.lazy.backends.convert import (
    FallbackEvent,
    LazyFallbackWarning,
    StrictModeError,
    active_ledgers,
    conversion_ledger,
    fallback_warnings,
    record_fallback,
)
from pandas.lazy.backends.csv_reader import (
    OtherTypes,
    remember_types,
)
from pandas.lazy.backends.parquet_files import footer
from pandas.lazy.backends.rolling_time import (
    ROLLING_FUNCTIONS,
    RollingClosed,
    TimeRollingSpec,
)
from pandas.lazy.engine import render_pipelines
from pandas.lazy.eval_plan import evaluate_plan
from pandas.lazy.expr import (
    Expr,
    col,
    extract_output_name,
    given_exprs,
    lit,
    normalize_exprs,
)
from pandas.lazy.files import (
    files_at,
    is_pattern,
    is_url,
)
from pandas.lazy.index_keys import with_group_keys_as_index
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
    Literal as Constant,
    Total,
    unaliased,
)
from pandas.lazy.naming import renamed_column
from pandas.lazy.optimize import Optimizer
from pandas.lazy.optimize.find_missing import WithTypes
from pandas.lazy.optimize.held_in_arrow import held_in_arrow
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.physical import PhysicalMaterialize
from pandas.lazy.physical.batching import given_by
from pandas.lazy.plan import (
    Aggregate,
    AsofJoin,
    Concat,
    CSVSource,
    DataFrameSource,
    Distinct,
    Filter,
    GroupByHead,
    Join,
    JoinHow,
    Limit,
    LogicalPlan,
    ParquetSource,
    Project,
    ResetIndex,
    SetIndex,
    Sort,
    TimeRolling,
    join_key_pairs,
    number_type_of_both,
)
from pandas.lazy.planning import (
    PhysicalPlanner,
    execute_physical_plan,
    stream_physical_plan,
    write_physical_plan,
)
from pandas.lazy.planning.first_groups import FirstGroups
from pandas.lazy.totals import (
    with_names,
    with_values,
)
from pandas.lazy.type_inference import infer_expr_dtype
from pandas.lazy.walk import each_node


def _as_lazy(frame: DataFrame) -> LazyDataFrame:
    """An eager frame given as the other side of a join, as a lazy one."""
    plan = Project(DataFrameSource(frame), tuple(col(c) for c in frame.columns))
    return LazyDataFrame(plan, plan.resolve_schema())


def _whole(name: str, value: object) -> int:
    """``value`` as a whole number of rows (a count or a position)."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a whole number of rows, got {value!r}")
    return int(value)


def _row_count(name: str, value: object) -> int:
    """``value`` as a number of rows."""
    count = _whole(name, value)
    if count < 0:
        raise ValueError(f"{name} must be non-negative, got {count}")
    return count


_JOIN_KINDS = ("inner", "left", "right", "outer", "cross", "semi", "anti")


def _key_names(argument: str, given: object) -> tuple[str, ...]:
    """The key columns of a join, given as one name or a list of names."""
    names = (given,) if isinstance(given, str) else given
    if (
        not isinstance(names, (list, tuple))
        or not names
        or not all(isinstance(name, str) for name in names)
    ):
        raise TypeError(
            f"{argument} takes a column name or a list of names, got {given!r}"
        )
    return tuple(names)


# what a method of eager pandas is called here
_EAGER_NAMES = {
    "merge": "join",
    "groupby": "group_by",
    "sort_values": "sort",
    "drop_duplicates": "distinct",
    "dropna": "drop_nulls",
    "fillna": "fill_null",
    "assign": "with_columns",
    "astype": "cast",
    "query": "filter",
    "nlargest": "top_k",
    "nsmallest": "bottom_k",
    "compute": "collect",
    "to_pandas": "collect",
    "to_parquet": "sink_parquet",
}


def _names(given: str | list[str] | None) -> tuple[str, ...]:
    """Column names given as one name, a list or nothing."""
    if given is None:
        return ()
    return (given,) if isinstance(given, str) else tuple(given)


# the temporary row index of the operations that choose rows by position
_POSITION = "__position__"


def _is_bare_group_key(g: Expr) -> bool:
    """True if ``g`` is a plain column reference whose output name is that
    column (so both engines can group by it directly, no projection needed)."""
    ir = g._ir.arg if isinstance(g._ir, Alias) else g._ir
    return isinstance(ir, FieldRef) and ir.name == extract_output_name(g)


@contextmanager
def _strict_scope(strict: bool) -> Iterator[None]:
    """Raise ``StrictModeError`` for any eager fallback the enclosed execution
    makes (``collect(strict=True)``)."""
    if not strict:
        yield
        return

    with conversion_ledger(raise_on_fallback=True) as ledger:
        yield
    # The first fallback raises; this catches one a kernel path swallowed.
    if ledger.fallbacks:
        op, reason = ledger.fallbacks[0]
        raise StrictModeError(f"lazy: {op!r} evaluated by eager pandas ({reason})")


# How many DataFrames ``collect(streaming=True)`` makes before they are asked for
_FRAMES_AHEAD = 2

# The rows on their way to a Parquet file take at most this share of the budget
_SINK_SHARE = 0.15


def _with_keys_of_one_type(
    left: LazyDataFrame, right: LazyDataFrame, names: list[str]
) -> tuple[LazyDataFrame, LazyDataFrame]:
    """The sides of an outer join, with the numbers and booleans that
    are keys on both in a type that holds those of either side."""
    for name in names:
        if name in left.schema and name in right.schema:
            common = number_type_of_both(left.schema[name], right.schema[name])
            if common is not None:
                key = col(name).cast(common).alias(name)
                left, right = left.with_columns(key), right.with_columns(key)
    return left, right


class LazyDataFrame:
    """
    Lazy representation of a DataFrame query.

    This object builds an expression graph that is optimized and executed
    only when collect() is called. It supports method chaining for building
    complex queries.

    LazyDataFrame should not be instantiated directly. Use DataFrame.lazy()
    to enter lazy mode.

    Examples
    --------
    >>> import pandas as pd
    >>> from pandas.lazy import col
    >>> df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    >>> ldf = df.lazy()  # Enter lazy mode
    >>> ldf.columns
    ['a', 'b']
    >>> result = ldf.collect()  # Execute and return DataFrame
    """

    __slots__ = ("_optimized_plan", "_plan", "_schema")

    def __init__(self, plan: LogicalPlan, schema: Schema) -> None:
        """
        Initialize a LazyDataFrame.

        This constructor is internal. Use DataFrame.lazy() to create
        LazyDataFrame instances.

        Parameters
        ----------
        plan : LogicalPlan
            The logical plan representing the query.
        schema : Schema
            The output schema of the query.
        """
        self._plan = plan
        self._schema = schema
        self._optimized_plan: LogicalPlan | None = None

    def _get_optimized_plan(self) -> LogicalPlan:
        """
        Get the optimized plan, caching the result.

        Returns
        -------
        LogicalPlan
            The optimized logical plan.
        """
        if self._optimized_plan is None:
            # Source dtypes can change after the plan was built (a mutated
            # DataFrame column gains a NaN). Drop stale schema caches so the
            # optimizer's nullability-dependent rewrites see current dtypes.
            self._plan.refresh_schema_cache()
            self._optimized_plan = Optimizer().optimize(self._plan)
        return self._optimized_plan

    def _plan_with_index(self, optimize: bool) -> LogicalPlan:
        """The plan for a collect that preserves the index."""
        plan = with_group_keys_as_index(self._plan)
        if not optimize:
            return plan
        if plan is self._plan:
            return self._get_optimized_plan()
        plan.refresh_schema_cache()
        return Optimizer().optimize(plan)

    @classmethod
    def _from_dataframe(
        cls,
        df: DataFrame,
        exprs: tuple[Expr, ...],
    ) -> LazyDataFrame:
        """
        Create LazyDataFrame from eager DataFrame with projection.

        Parameters
        ----------
        df : DataFrame
            The source DataFrame.
        exprs : tuple of Expr
            The projection expressions.

        Returns
        -------
        LazyDataFrame
            A new lazy query object.
        """

        source = DataFrameSource(df)
        plan = Project(source, exprs)
        schema = plan.resolve_schema()
        return cls(plan, schema)

    # --- Properties ---

    @property
    def schema(self) -> Schema:
        """
        Return the output schema (column names and types).

        Returns
        -------
        Schema
            The schema describing output columns and their types.
        """
        return self._schema

    @property
    def columns(self) -> list[str]:
        """
        Return column names in output.

        Returns
        -------
        list of str
            The names of columns that will be in the output.
        """
        return self._schema.names

    # --- Chainable Operations ---

    def select(self, *exprs: Expr | str, **named: Expr) -> LazyDataFrame:
        """
        Add projection of columns/expressions.

        Parameters
        ----------
        *exprs : Expr or str
            Column references or expressions to select, one by one or as
            one list.
        **named : Expr
            Expressions by the name of their column:
            ``select(total=col("a") + col("b"))``.

        Returns
        -------
        LazyDataFrame
            A new LazyDataFrame with the projection applied.

        Examples
        --------
        >>> ldf.select("a", "b")
        >>> ldf.select(col("a"), col("b"))
        """

        exprs = given_exprs(exprs, named)
        if not exprs:
            raise ValueError("select() requires at least one expression")

        exprs = normalize_exprs(exprs)
        self._check_columns(*exprs)
        new_plan = Project(self._plan, exprs)
        return LazyDataFrame(new_plan, new_plan.resolve_schema())

    def _check_columns(self, *exprs: Expr | str) -> None:
        """Raise the KeyError of the schema for a column that ``exprs`` name
        and this frame lacks (a source may still have a column that a select
        left out, so the plan alone would not tell)."""
        for e in exprs:
            names = [e] if isinstance(e, str) else sorted(get_referenced_columns(e))
            for name in names:
                if name not in self._schema.index_fields:
                    self._schema[name]

    def _check_names(self, names: Iterable[object]) -> None:
        """Raise for a name in ``names`` that is no column of this frame."""
        for name in names:
            if not isinstance(name, str):
                raise TypeError(
                    f"Expected a column name, got {type(name).__name__}: {name!r}"
                )
            if name not in self._schema.names:
                raise KeyError(
                    f"Column {name!r} not found in schema. "
                    f"Available: {self._schema.names}"
                )

    def filter(self, predicate: Expr) -> LazyDataFrame:
        """
        Filter rows by boolean predicate.

        Parameters
        ----------
        predicate : Expr
            A boolean expression to filter rows.

        Returns
        -------
        LazyDataFrame
            A new LazyDataFrame with the filter applied.

        Examples
        --------
        >>> from pandas.lazy import col
        >>> ldf.filter(col("a") > 0)
        """

        if not isinstance(predicate, Expr):
            raise TypeError(
                f"predicate must be an Expr, got {type(predicate).__name__}"
            )

        self._check_columns(predicate)

        # The predicate must be a boolean mask. A non-boolean expression (e.g.
        # a bare integer column) is reordered by eager pandas via label-based
        # .loc but truthiness-masked by the physical engine, so the two paths
        # silently disagree. Reject an unambiguously non-boolean predicate.

        try:
            pred_dtype = infer_expr_dtype(predicate._ir, self._schema)
        except (KeyError, TypeError):
            pred_dtype = None
        if pred_dtype is not None and pred_dtype.category in (
            "numeric",
            "datetime",
            "string",
        ):
            raise TypeError(
                "filter predicate must be a boolean expression, got a "
                f"{pred_dtype.category} expression"
            )

        new_plan = Filter(self._plan, predicate)
        return LazyDataFrame(new_plan, self._schema)

    def with_columns(self, *exprs: Expr, **named: Expr) -> LazyDataFrame:
        """
        Add or replace columns with computed expressions.

        Parameters
        ----------
        *exprs : Expr
            Expressions to add as columns. Each expression must have
            an alias (use .alias("name")) to specify the output column name.
        **named : Expr
            Expressions by the name of their column:
            ``with_columns(total=col("a") + col("b"))``.

        Returns
        -------
        LazyDataFrame
            A new LazyDataFrame with the new columns at the end. A column that is
            replaced keeps its place.

        Examples
        --------
        >>> from pandas.lazy import col
        >>> ldf.with_columns((col("a") + col("b")).alias("sum"))
        >>> ldf.with_columns(
        ...     (col("price") * col("qty")).alias("total"),
        ...     (col("a") > 0).alias("is_positive"),
        ... )
        """

        exprs = given_exprs(exprs, named)
        if not exprs:
            raise ValueError("with_columns() requires at least one expression")

        for e in exprs:
            if not isinstance(e, Expr):
                raise TypeError(
                    f"Expected Expr, got {type(e).__name__}. "
                    f"Use col('name') or (expr).alias('name')."
                )

        # a column that is there is replaced in its place, as ``assign`` does
        self._check_columns(*exprs)
        outputs = [(extract_output_name(e), e) for e in exprs]
        new = dict(outputs)
        existing = self._schema.names
        all_exprs = [new[name] if name in new else col(name) for name in existing]
        # (one name twice is an error of the plan)
        all_exprs += [
            e for name, e in outputs if name not in existing or new[name] is not e
        ]

        new_plan = Project(self._plan, tuple(all_exprs))
        return LazyDataFrame(new_plan, new_plan.resolve_schema())

    def with_row_index(self, name: str = "index", offset: int = 0) -> LazyDataFrame:
        """
        Add a row index column.

        This method adds a column containing row numbers (starting from offset).
        The row numbers are computed based on the position of rows in the
        DataFrame at execution time.

        Parameters
        ----------
        name : str, default "index"
            Name for the new row index column.
        offset : int, default 0
            Start counting from this value.

        Returns
        -------
        LazyDataFrame
            A new LazyDataFrame with the row index column added.

        Examples
        --------
        >>> df.lazy().with_row_index().collect()
           index  a  b
        0      0  1  4
        1      1  2  5
        2      2  3  6

        >>> df.lazy().with_row_index("row_num", offset=1).collect()
           row_num  a  b
        0        1  1  4
        1        2  2  5
        2        3  3  6

        See Also
        --------
        LazyDataFrame.with_columns : Add computed columns.
        """

        # Create row_index expression
        row_index_ir = Call("row_index", (), {"offset": offset})
        row_index_expr = Expr(row_index_ir).alias(name)

        return self.with_columns(row_index_expr)

    def set_index(self, keys: str | list[str], drop: bool = True) -> LazyDataFrame:
        """
        Set column(s) as the DataFrame index.

        This is a lazy operation that always takes effect when .collect() is
        called. If drop=True (default), the columns used as index are removed
        from the result.

        Note: The ``preserve_index`` parameter in ``.collect()`` controls
        whether the *source DataFrame's original index* is preserved through
        operations, not whether ``set_index()`` takes effect. An explicit
        ``set_index()`` call always sets the index.

        Parameters
        ----------
        keys : str or list of str
            Column name(s) to use as index.
        drop : bool, default True
            If True, delete columns to be used as the new index.

        Returns
        -------
        LazyDataFrame
            A new LazyDataFrame with the index set.

        Examples
        --------
        >>> df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        >>> df.lazy().set_index("a").collect()
           b
        a
        1  4
        2  5
        3  6

        See Also
        --------
        LazyDataFrame.reset_index : Reset index to default RangeIndex.
        """

        if isinstance(keys, str):
            keys = [keys]

        new_plan = SetIndex(input=self._plan, keys=tuple(keys), drop=drop)
        return LazyDataFrame(new_plan, new_plan.resolve_schema())

    def reset_index(self, drop: bool = False) -> LazyDataFrame:
        """
        Reset the index to default RangeIndex.

        This is a lazy operation. When collected, the result will have
        a fresh RangeIndex. If drop=False (default), the current index
        is inserted as a column in the result.

        Parameters
        ----------
        drop : bool, default False
            If False, insert index into DataFrame columns.
            If True, discard the index entirely.

        Returns
        -------
        LazyDataFrame
            A new LazyDataFrame with the index reset.

        Examples
        --------
        >>> df = pd.DataFrame(
        ...     {"a": [1, 2, 3]}, index=pd.Index([10, 20, 30], name="idx")
        ... )
        >>> df.lazy().reset_index().collect()
           idx  a
        0   10  1
        1   20  2
        2   30  3

        >>> df.lazy().reset_index(drop=True).collect()
           a
        0  1
        1  2
        2  3

        See Also
        --------
        LazyDataFrame.set_index : Set column(s) as index.
        """

        new_plan = ResetIndex(input=self._plan, drop=drop)
        return LazyDataFrame(new_plan, new_plan.resolve_schema())

    def group_by(self, *by: Expr | str) -> LazyGroupBy:
        """
        Group by one or more columns for aggregation.

        Parameters
        ----------
        *by : Expr or str
            Columns to group by. Can be column names or expressions, one by
            one or as one list.

        Returns
        -------
        LazyGroupBy
            A grouped lazy dataframe for aggregation operations.

        Examples
        --------
        >>> from pandas.lazy import col
        >>> ldf.group_by("category").agg(col("value").sum().alias("total"))
        >>> ldf.group_by(col("a"), col("b")).agg(
        ...     col("x").mean().alias("avg_x"),
        ...     col("y").max().alias("max_y"),
        ... )
        """

        by = given_exprs(by)
        if not by:
            raise ValueError("group_by() requires at least one column")

        group_exprs = normalize_exprs(by)
        self._check_columns(*group_exprs)
        return LazyGroupBy(self._plan, group_exprs, self._schema)

    def group_by_dynamic(
        self,
        index_column: str,
        *,
        every: str,
        by: str | list[str] | None = None,
        closed: Literal["left", "right"] = "left",
        label: Literal["left", "right"] = "left",
    ) -> LazyGroupBy:
        """
        Group rows into time windows of a fixed length.

        Parameters
        ----------
        index_column : str
            The datetime column the windows are cut from.
        every : str
            Length of a window, as a fixed frequency (``"15min"``, ``"1h"``,
            ``"7D"``). Windows are aligned to the epoch, as ``dt.floor`` is:
            hourly windows start on the hour.
        by : str or list of str, optional
            Columns to group by as well; they come first in the result.
        closed : {"left", "right"}, default "left"
            The end a window includes: ``[start, end)`` or ``(start, end]``.
        label : {"left", "right"}, default "left"
            Whether a window is named by its start or its end.

        Returns
        -------
        LazyGroupBy
            Call ``.agg()`` on it. The result has one row per window that
            holds rows (and per ``by`` group), with the window's label in
            ``index_column``. Equal to grouping by
            ``pd.Grouper(key=index_column, freq=every, closed=closed,
            label=label, origin="epoch")`` without its empty windows.

        Examples
        --------
        >>> ldf.group_by_dynamic("time", every="1h").agg(col("v").mean().alias("mean"))
        >>> ldf.group_by_dynamic("time", every="15min", by="ticker").agg(
        ...     col("price").max().alias("high")
        ... )
        """
        from pandas import Timedelta

        if closed not in ("left", "right"):
            raise ValueError(f"closed must be 'left' or 'right', got {closed!r}")
        if label not in ("left", "right"):
            raise ValueError(f"label must be 'left' or 'right', got {label!r}")
        if index_column not in self.columns:
            raise KeyError(f"group_by_dynamic: no column {index_column!r}")
        kind = self._schema.fields[index_column].to_pandas_dtype().kind
        if kind != "M":
            raise TypeError(
                f"group_by_dynamic: {index_column!r} must be a datetime column"
            )
        keys = _names(by)
        if index_column in keys:
            raise ValueError(f"{index_column!r} cannot also be a 'by' column")
        try:
            length = Timedelta(every)
        except ValueError as err:
            raise ValueError(
                f"every must be a window of fixed length such as '1h', got {every!r}"
            ) from err
        time = col(index_column)
        if closed == "left":
            window = time.dt.floor(every)
            if label == "right":
                window = window + length
        else:
            window = time.dt.ceil(every)
            if label == "left":
                window = window - length
        return self.with_columns(window.alias(index_column)).group_by(
            *keys, index_column
        )

    def rolling(
        self,
        index_column: str,
        *,
        period: str | None = None,
        between: tuple[str | None, str | None] | None = None,
        by: str | list[str] | None = None,
        closed: RollingClosed | None = None,
    ) -> LazyRolling:
        """
        For each row, a window of time: one of a fixed length that ends at that
        row, or one from and to any time.

        Parameters
        ----------
        index_column : str
            The datetime column, sorted (within each ``by`` group) for a ``period``.
        period : str, optional
            Length of the window, as a fixed frequency (``"1h"``, ``"7D"``).
        between : tuple of two str or None, optional
            Instead of a ``period``, the datetime columns with the first and the last
            time of each row's window, for windows whose length differs, such as
            months, or that look ahead. None, or a missing value in the column:
            the window has no such end.
        by : str or list of str, optional
            Columns to group by: a window holds rows of its own group only.
        closed : {"right", "left", "both", "neither"}, optional
            The ends the window includes: by default the right one of
            ``(time - period, time]``, and both of ``between``.

        Returns
        -------
        LazyRolling
            Call ``.agg()`` on it with statistics of columns
            (``col("v").sum().alias("total")``; sum, mean, min, max, count, std, var,
            median). The result has one row per input row, in the input
            order: the ``by`` columns, ``index_column`` and the statistics,
            equal to ``df.rolling(period, on=index_column)`` (to
            ``df.groupby(by).rolling(...)`` put back in the input order).
            A statistic is a float64 in its column's storage.

        Examples
        --------
        >>> ldf.rolling("time", period="1h").agg(col("v").mean().alias("mean"))
        >>> ldf.rolling("time", period="7D", by="ticker").agg(
        ...     col("price").max().alias("high")
        ... )
        >>> ldf.rolling("time", between=("month_start", "time")).agg(
        ...     col("v").sum().alias("month_to_date")
        ... )
        """
        from pandas import Timedelta

        if (period is None) == (between is None):
            raise ValueError("pass either 'period' or 'between'")
        if closed is None:
            closed = "right" if between is None else "both"
        if closed not in ("right", "left", "both", "neither"):
            raise ValueError(f"unknown closed {closed!r}")
        for name in (index_column, *(between or ())):
            if name is None:
                continue
            if name not in self.columns:
                raise KeyError(f"rolling: no column {name!r}")
            if self._schema.fields[name].to_pandas_dtype().kind != "M":
                raise TypeError(f"rolling: {name!r} must be a datetime column")
        keys = _names(by)
        unknown = [name for name in keys if name not in self.columns]
        if unknown:
            raise KeyError(f"rolling: no columns {unknown}")
        if index_column in keys:
            raise ValueError(f"{index_column!r} cannot also be a 'by' column")
        if period is not None:
            try:
                Timedelta(period)
            except ValueError as err:
                raise ValueError(
                    "period must be a window of fixed length such as '1h', got "
                    f"{period!r}"
                ) from err
        return LazyRolling(self, index_column, period, keys, closed, between)

    def sort(
        self,
        *by: Expr | str,
        descending: bool | list[bool] = False,
    ) -> LazyDataFrame:
        """
        Sort by one or more columns.

        Parameters
        ----------
        *by : Expr or str
            Columns to sort by. Can be column names or expressions.
        descending : bool or list of bool, default False
            Sort descending. If a list, must match the number of sort keys.

        Returns
        -------
        LazyDataFrame
            A new LazyDataFrame with sort applied.

        Examples
        --------
        >>> from pandas.lazy import col
        >>> ldf.sort("a")
        >>> ldf.sort("a", descending=True)
        >>> ldf.sort("a", "b", descending=[True, False])
        >>> ldf.sort(col("a") + col("b"))
        """

        by = given_exprs(by)
        if not by:
            raise ValueError("sort() requires at least one column")

        sort_exprs = normalize_exprs(by)
        self._check_columns(*sort_exprs)

        # Normalize descending to tuple
        if isinstance(descending, bool):
            desc_tuple = tuple(descending for _ in sort_exprs)
        else:
            if len(descending) != len(sort_exprs):
                raise ValueError(
                    f"Length of descending ({len(descending)}) must match "
                    f"number of sort keys ({len(sort_exprs)})"
                )
            desc_tuple = tuple(descending)

        new_plan = Sort(self._plan, sort_exprs, desc_tuple)
        return LazyDataFrame(new_plan, self._schema)

    def head(self, n: int = 5) -> LazyDataFrame:
        """
        Get the first n rows.

        Parameters
        ----------
        n : int, default 5
            Number of rows to return.

        Returns
        -------
        LazyDataFrame
            A new LazyDataFrame limited to first n rows.

        Examples
        --------
        >>> ldf.head()
        >>> ldf.head(10)
        """

        new_plan = Limit(self._plan, _row_count("n", n))
        return LazyDataFrame(new_plan, self._schema)

    def tail(self, n: int = 5) -> LazyDataFrame:
        """
        Get the last n rows.

        Note: This operation requires materializing the input to determine
        the total row count, which may be expensive for large datasets.

        Parameters
        ----------
        n : int, default 5
            Number of rows to return.

        Returns
        -------
        LazyDataFrame
            A new LazyDataFrame limited to last n rows.

        Examples
        --------
        >>> ldf.tail()
        >>> ldf.tail(10)
        """

        n = _row_count("n", n)

        # Use negative offset to indicate "from end"
        # The evaluator will handle this specially
        new_plan = Limit(self._plan, n, offset=-1)
        return LazyDataFrame(new_plan, self._schema)

    def limit(self, n: int) -> LazyDataFrame:
        """
        Limit to at most n rows.

        Alias for head(n).

        Parameters
        ----------
        n : int
            Maximum number of rows to return.

        Returns
        -------
        LazyDataFrame
            A new LazyDataFrame limited to at most n rows.

        Examples
        --------
        >>> ldf.limit(100)
        """
        return self.head(n)

    def _by_position(
        self, keep: Callable[[Expr], Expr] | None = None, reverse: bool = False
    ) -> LazyDataFrame:
        """Rows chosen (``keep``, a test of the row position) or reordered
        (``reverse``) by their position, through a temporary row index."""
        if _POSITION in self.columns:
            raise ValueError(f"the column name {_POSITION!r} is reserved")
        indexed = self.with_row_index(_POSITION)
        if keep is not None:
            indexed = indexed.filter(keep(col(_POSITION)))
        if reverse:
            indexed = indexed.sort(_POSITION, descending=True)
        return indexed.drop(_POSITION)

    def slice(self, offset: int, length: int | None = None) -> LazyDataFrame:
        """
        Rows ``offset`` to ``offset + length``, by position.

        Parameters
        ----------
        offset : int
            Position of the first row. A negative value counts from the end
            (``-3`` is the third row from the end).
        length : int, optional
            Number of rows. All remaining rows when None.

        Returns
        -------
        LazyDataFrame
            The rows, in their order. Equal to
            ``df.iloc[offset : offset + length]`` (to ``df.iloc[offset:]``
            without a length, or when a negative offset plus the length
            reaches the end), also where the frame has fewer rows than the
            offset asks for.

        Examples
        --------
        >>> ldf.slice(10, 5)
        >>> ldf.slice(-3)
        """
        offset = _whole("offset", offset)
        if length is not None and _whole("length", length) < 0:
            raise ValueError(f"length must be non-negative, got {length}")
        if offset < 0:
            rows = self.tail(-offset)
            if length is None or length >= -offset:
                return rows
            # all but the last ``-offset - length`` of them: counted from
            # the end, because the frame may have fewer than ``-offset`` rows
            return rows.reverse().slice(-offset - length).reverse()
        if length is None:
            if offset == 0:
                return self
            return self._by_position(lambda position: position >= offset)
        if offset == 0:
            return self.head(length)
        return self.head(offset + length)._by_position(
            lambda position: position >= offset
        )

    def reverse(self) -> LazyDataFrame:
        """
        The rows in reverse order.

        Returns
        -------
        LazyDataFrame
            Equal to ``df.iloc[::-1]``.

        Examples
        --------
        >>> ldf.reverse()
        """
        return self._by_position(reverse=True)

    def gather_every(self, n: int, offset: int = 0) -> LazyDataFrame:
        """
        Every ``n``-th row, starting at ``offset``.

        Parameters
        ----------
        n : int
            Step between the rows kept; at least 1.
        offset : int, default 0
            Position of the first row kept; not negative.

        Returns
        -------
        LazyDataFrame
            Equal to ``df.iloc[offset::n]``.

        Examples
        --------
        >>> ldf.gather_every(10)
        >>> ldf.gather_every(10, offset=3)
        """
        n, offset = _whole("n", n), _whole("offset", offset)
        if n < 1:
            raise ValueError(f"n must be at least 1, got {n}")
        if offset < 0:
            raise ValueError(f"offset must be non-negative, got {offset}")
        if n == 1:
            return self.slice(offset)
        return self._by_position(
            lambda position: (position >= offset) & ((position - offset) % n == 0)
        )

    def top_k(
        self,
        k: int,
        *,
        by: Expr | str | list[Expr | str],
        descending: bool | list[bool] = False,
    ) -> LazyDataFrame:
        """
        The ``k`` rows with the largest values of ``by``, largest first.

        Parameters
        ----------
        k : int
            Number of rows.
        by : Expr, str or list of them
            What to order the rows by.
        descending : bool or list of bool, default False
            True for a key turns that key around (its smallest values
            count as the largest).

        Returns
        -------
        LazyDataFrame
            Equal to ``sort(by, descending=True).head(k)``: rows with equal
            keys come in their input order, missing values last.

        Examples
        --------
        >>> ldf.top_k(10, by="amount")
        >>> ldf.top_k(10, by=["region", "amount"], descending=[True, False])
        """
        keys = by if isinstance(by, list) else [by]
        if isinstance(descending, bool):
            descending = [descending] * len(keys)
        return self.sort(*keys, descending=[not d for d in descending]).head(k)

    def bottom_k(
        self,
        k: int,
        *,
        by: Expr | str | list[Expr | str],
        descending: bool | list[bool] = False,
    ) -> LazyDataFrame:
        """
        The ``k`` rows with the smallest values of ``by``, smallest first.

        Parameters
        ----------
        k : int
            Number of rows.
        by : Expr, str or list of them
            What to order the rows by.
        descending : bool or list of bool, default False
            True for a key turns that key around.

        Returns
        -------
        LazyDataFrame
            Equal to ``sort(by).head(k)``: rows with equal keys come in
            their input order, missing values last.

        Examples
        --------
        >>> ldf.bottom_k(10, by="amount")
        """
        keys = by if isinstance(by, list) else [by]
        return self.sort(*keys, descending=descending).head(k)

    def distinct(self, *subset: str) -> LazyDataFrame:
        """
        Remove duplicate rows.

        Parameters
        ----------
        *subset : str
            Column names to consider for identifying duplicates, one by one
            or as one list. If not provided, all columns are used.

        Returns
        -------
        LazyDataFrame
            A new LazyDataFrame with duplicate rows removed.

        Examples
        --------
        >>> ldf.distinct()  # All columns
        >>> ldf.distinct("a", "b")  # Only consider columns a and b
        """

        subset = given_exprs(subset)
        self._check_names(subset)
        subset_tuple = subset if subset else None
        new_plan = Distinct(self._plan, subset_tuple)
        return LazyDataFrame(new_plan, self._schema)

    def rename(self, mapping: dict[str, str] | Callable[[str], str]) -> LazyDataFrame:
        """
        Rename columns.

        Parameters
        ----------
        mapping : dict of str to str, or function
            Maps existing column names to new names; a function is called
            with each name.

        Examples
        --------
        >>> ldf.rename({"a": "x", "b": "y"})
        >>> ldf.rename(str.upper)
        """

        if callable(mapping):
            mapping = {name: mapping(name) for name in self._schema.names}
        if not isinstance(mapping, dict):
            raise TypeError(
                "rename takes a dict of old names to new names, or a function "
                f"of a name; got {type(mapping).__name__}"
            )
        self._check_names(mapping)
        exprs = tuple(
            col(name).alias(mapping[name]) if name in mapping else col(name)
            for name in self._schema.names
        )
        new_plan = Project(self._plan, exprs)
        return LazyDataFrame(new_plan, new_plan.resolve_schema())

    def drop(self, *columns: str) -> LazyDataFrame:
        """
        Drop one or more columns.

        Parameters
        ----------
        *columns : str
            Names of columns to remove, one by one or as one list.

        Examples
        --------
        >>> ldf.drop("a", "b")
        """

        columns = given_exprs(columns)
        self._check_names(columns)
        drop_set = set(columns)
        keep = [name for name in self._schema.names if name not in drop_set]
        if not keep:
            raise ValueError("drop: cannot drop all columns")

        new_plan = Project(self._plan, tuple(col(name) for name in keep))
        return LazyDataFrame(new_plan, new_plan.resolve_schema())

    def drop_nulls(self, *subset: str) -> LazyDataFrame:
        """
        Drop rows containing nulls (in ``subset`` columns, or any column).

        Examples
        --------
        >>> ldf.drop_nulls()  # any null
        >>> ldf.drop_nulls("a", "b")  # null in a or b
        """

        subset = given_exprs(subset)
        self._check_names(subset)
        cols = list(subset) if subset else self._schema.names

        predicate = None
        for name in cols:
            not_null = col(name).is_not_null()
            predicate = not_null if predicate is None else (predicate & not_null)
        if predicate is None:
            return self
        new_plan = Filter(self._plan, predicate)
        return LazyDataFrame(new_plan, self._schema)

    def fill_null(self, value: Any) -> LazyDataFrame:
        """
        Fill null values in every column with ``value``.

        For per-column control, use ``with_columns(col("x").fill_null(...))``.

        Examples
        --------
        >>> ldf.fill_null(0)
        """

        exprs = tuple(
            col(name).fill_null(value).alias(name) for name in self._schema.names
        )
        new_plan = Project(self._plan, exprs)
        return LazyDataFrame(new_plan, new_plan.resolve_schema())

    def cast(self, dtypes: dict[str, str]) -> LazyDataFrame:
        """
        Cast columns to new dtypes.

        Parameters
        ----------
        dtypes : dict of str to dtype
            Maps column names to target dtypes.

        Examples
        --------
        >>> ldf.cast({"a": "float64", "b": "int32"})
        """

        if not isinstance(dtypes, dict):
            raise TypeError(
                "cast takes a dict of column names to dtypes, got "
                f"{type(dtypes).__name__}"
            )
        self._check_names(dtypes)

        exprs = tuple(
            col(name).cast(dtypes[name]).alias(name) if name in dtypes else col(name)
            for name in self._schema.names
        )
        new_plan = Project(self._plan, exprs)
        return LazyDataFrame(new_plan, new_plan.resolve_schema())

    def pipe(
        self, func: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> LazyDataFrame:
        """
        Apply ``func(self, *args, **kwargs)`` — functional chaining.

        Examples
        --------
        >>> ldf.pipe(lambda df: df.filter(col("a") > 0))
        """
        return func(self, *args, **kwargs)

    def sql(
        self,
        query: str,
        /,
        *,
        dialect: str = "duckdb",
        **frames: DataFrame | LazyDataFrame,
    ) -> LazyDataFrame:
        """
        Run a SQL query on this frame, which the query calls ``self``.

        Parameters
        ----------
        query : str
            One ``SELECT`` statement.
        dialect : str, default "duckdb"
            The dialect the query is written in; see ``pandas.lazy.sql``.
        **frames : DataFrame or LazyDataFrame
            Other tables of the query, by name.

        Returns
        -------
        LazyDataFrame
            The query, which other lazy operations can go on with.

        See Also
        --------
        pandas.lazy.sql : The same for any number of tables, and the rules.

        Examples
        --------
        >>> ldf.sql("SELECT a, count(*) AS n FROM self GROUP BY a").sort("n")
        """
        from pandas.lazy.sql_frontend.api import sql

        return sql(query, {**frames, "self": self}, dialect=dialect)

    def to_query(
        self,
        tables: Mapping[str, DataFrame | LazyDataFrame] | None = None,
        /,
        *,
        dialect: str = "duckdb",
        not_null: Literal["data"] | Mapping[str, str | list[str]] | None = None,
        row_order: Mapping[str, str | list[str]] | None = None,
        **frames: DataFrame | LazyDataFrame,
    ) -> str:
        """
        Write this query as SQL, for a database that holds the same tables.

        Nothing is run. The text gives the rows and values of ``collect()``, with
        a missing value as NULL. A step without SQL of the same meaning raises.

        Parameters
        ----------
        tables : mapping of str to DataFrame or LazyDataFrame, optional
            The frames that the query was made of (or ``scan`` of a file), by the
            name of their table in the database. A query of one frame needs none:
            its table is called ``self``.
        dialect : str, default "duckdb"
            The SQL to write, as ``sqlglot`` names it (``"postgres"``,
            ``"snowflake"``, ...). DuckDB and PostgreSQL are tested.
        not_null : "data" or mapping of str to str or list of str, optional
            Columns without missing values, by table. By default any column may
            hold one, and the text says what pandas does with it, such as
            ``COALESCE(SUM(x), 0)``. ``"data"`` looks at the frames instead: the
            text is shorter, and right for tables that miss no other values.
        row_order : mapping of str to str or list of str, optional
            The columns that give the rows of a table their order. A table in a
            database has none, so ``head``, ``shift`` or ``cum_sum`` need this, or
            a ``sort`` before them. The columns should tell all rows apart.
        **frames : DataFrame or LazyDataFrame
            More tables, by keyword.

        Returns
        -------
        str
            One ``SELECT`` statement.

        Raises
        ------
        pandas.lazy.SQLWriteError
            If a step has no SQL with the same meaning, or none yet.

        See Also
        --------
        pandas.lazy.sql : Make a lazy query from SQL.

        Notes
        -----
        Needs the ``sqlglot`` package.

        The rows come in the order of the last ``sort``, and those that tie in any
        order. A division by zero gives NULL, where pandas gives infinity.

        Examples
        --------
        >>> import pandas as pd
        >>> from pandas.lazy import col
        >>> orders = pd.DataFrame({"city": ["Rome", "Oslo"], "price": [3.0, 5.0]})
        >>> query = orders.lazy().filter(col("price") > 3).sort("city")
        >>> print(query.to_query(orders=orders))
        SELECT
          orders.city,
          orders.price
        FROM orders
        WHERE
          orders.price > 3
        ORDER BY
          orders.city ASC
        """
        from pandas.lazy.sql_writer.api import to_query

        given = {**(tables or {}), **frames}
        return to_query(self, given, dialect, not_null, row_order)

    def agg(self, *aggs: Expr, **named: Expr) -> LazyDataFrame:
        """
        Aggregate the whole frame to one row.

        ``select`` of an aggregate repeats its value on every row, as
        ``assign`` does in pandas; this gives the one row a SQL query
        without ``GROUP BY`` gives, also for a frame with no rows.

        Parameters
        ----------
        *aggs : Expr
            Aggregate expressions, each with an ``alias``.

        Returns
        -------
        LazyDataFrame
            One row with a column per aggregate.

        Examples
        --------
        >>> ldf.agg(col("a").sum().alias("total"), col("a").count().alias("n"))
        """
        aggs = given_exprs(aggs, named)
        if not aggs:
            raise ValueError("agg needs at least one aggregate expression")
        return LazyGroupBy(self._plan, (), self._schema).agg(*aggs)

    def _frame_agg(self, method: str, numeric_only: bool) -> LazyDataFrame:

        names = [
            name
            for name in self._schema.names
            if not numeric_only or self._schema[name].is_numeric()
        ]
        exprs = tuple(getattr(col(name), method)().alias(name) for name in names)
        if not exprs:
            raise ValueError(f"{method}() found no applicable columns")
        new_plan = Aggregate(self._plan, (), exprs)
        return LazyDataFrame(new_plan, new_plan.resolve_schema())

    def sum(self) -> LazyDataFrame:
        """
        Sum of each numeric column, as one row.

        Examples
        --------
        >>> ldf.sum()
        """
        return self._frame_agg("sum", numeric_only=True)

    def mean(self) -> LazyDataFrame:
        """
        Mean of each numeric column, as one row.

        Examples
        --------
        >>> ldf.mean()
        """
        return self._frame_agg("mean", numeric_only=True)

    def min(self) -> LazyDataFrame:
        """
        Minimum of each column, as one row.

        Examples
        --------
        >>> ldf.min()
        """
        return self._frame_agg("min", numeric_only=False)

    def max(self) -> LazyDataFrame:
        """
        Maximum of each column, as one row.

        Examples
        --------
        >>> ldf.max()
        """
        return self._frame_agg("max", numeric_only=False)

    def std(self) -> LazyDataFrame:
        """
        Standard deviation of each numeric column, as one row.

        Examples
        --------
        >>> ldf.std()
        """
        return self._frame_agg("std", numeric_only=True)

    def var(self) -> LazyDataFrame:
        """
        Variance of each numeric column, as one row.

        Examples
        --------
        >>> ldf.var()
        """
        return self._frame_agg("var", numeric_only=True)

    def median(self) -> LazyDataFrame:
        """
        Median of each numeric column, as one row.

        Examples
        --------
        >>> ldf.median()
        """
        return self._frame_agg("median", numeric_only=True)

    def count(self) -> LazyDataFrame:
        """
        Number of values that are not missing in each column, as one row.

        Examples
        --------
        >>> ldf.count()
        """
        return self._frame_agg("count", numeric_only=False)

    def unpivot(
        self,
        on: str | list[str] | None = None,
        *,
        index: str | list[str] | None = None,
        variable_name: str = "variable",
        value_name: str = "value",
    ) -> LazyDataFrame:
        """
        Unpivot (melt) wide columns into long ``variable``/``value`` rows.

        Parameters
        ----------
        on : str or list of str, optional
            Columns to unpivot. Defaults to every column not in ``index``.
        index : str or list of str, optional
            Identifier columns to keep on each row.
        variable_name, value_name : str
            Output column names for the melted names and values.

        Examples
        --------
        >>> ldf.unpivot(on=["q1", "q2"], index=["id"])
        """

        names = self._schema.names
        index_cols = _names(index)
        if on is not None:
            on_cols = _names(on)
        else:
            on_cols = tuple(name for name in names if name not in set(index_cols))
        unknown = (set(index_cols) | set(on_cols)) - set(names)
        if unknown:
            raise KeyError(
                f"Column {sorted(unknown)[0]!r} not found in schema. "
                f"Available: {self._schema.names}"
            )
        if not on_cols:
            raise ValueError("unpivot: no columns to unpivot")

        parts = [
            self.select(
                *[col(c) for c in index_cols],
                lit(name).alias(variable_name),
                col(name).alias(value_name),
            )
            for name in on_cols
        ]
        return concat(parts)

    # Polars-compatible alias.
    melt = unpivot

    def join(
        self,
        other: LazyDataFrame | DataFrame,
        on: str | list[str] | None = None,
        left_on: str | list[str] | None = None,
        right_on: str | list[str] | None = None,
        how: JoinHow = "inner",
        suffix: tuple[str, str] = ("_x", "_y"),
    ) -> LazyDataFrame:
        """
        Join with another LazyDataFrame or DataFrame.

        Parameters
        ----------
        other : LazyDataFrame or DataFrame
            The right DataFrame to join with. If a regular DataFrame is
            provided, it will be automatically converted to a LazyDataFrame.
        on : str or list of str, optional
            Column(s) to join on. Must exist in both DataFrames.
        left_on : str or list of str, optional
            Column(s) from the left DataFrame to join on.
        right_on : str or list of str, optional
            Column(s) from the right DataFrame to join on.
        how : {"inner", "left", "right", "outer", "cross", "semi", "anti"}
            Type of join to perform, "inner" by default. "semi" keeps the
            rows of this frame that have a match in ``other`` and "anti"
            those that have none; both give the columns of this frame only.
        suffix : tuple of str, default ("_x", "_y")
            Suffixes to apply to overlapping column names.

        Returns
        -------
        LazyDataFrame
            A new LazyDataFrame with the join result.

        Examples
        --------
        >>> ldf1.join(ldf2, on="id")
        >>> ldf1.join(df2, on="id")  # Also accepts regular DataFrame
        >>> ldf1.join(ldf2, left_on="id1", right_on="id2")
        >>> ldf1.join(ldf2, on="id", how="left")
        """
        from pandas import DataFrame

        if isinstance(other, DataFrame):
            other = _as_lazy(other)
        if not isinstance(other, LazyDataFrame):
            raise TypeError(
                f"join takes a LazyDataFrame or a DataFrame, got {type(other).__name__}"
            )
        if how not in _JOIN_KINDS:
            raise ValueError(f"how must be one of {_JOIN_KINDS}, got {how!r}")
        if not (
            isinstance(suffix, (tuple, list))
            and len(suffix) == 2
            and all(isinstance(part, str) for part in suffix)
        ):
            raise TypeError(
                f"suffix takes two texts, such as ('_x', '_y'); got {suffix!r}"
            )
        suffix = (suffix[0], suffix[1])
        if on is not None and (left_on is not None or right_on is not None):
            raise ValueError("Pass either 'on', or 'left_on' and 'right_on', not both")

        # A cross join takes no keys; passing on/left_on/right_on is
        # contradictory. pandas raises MergeError, but the ``on`` branch below
        # would otherwise silently win and drop the cross semantics.
        if how == "cross" and (
            on is not None or left_on is not None or right_on is not None
        ):
            from pandas.errors import MergeError

            raise MergeError("Can not pass on OR left_on + right_on with how='cross'")

        # Normalize on/left_on/right_on to tuples
        if on is not None:
            on_tuple = _key_names("on", on)
            left_on_tuple = None
            right_on_tuple = None
        elif left_on is not None and right_on is not None:
            on_tuple = None
            left_on_tuple = _key_names("left_on", left_on)
            right_on_tuple = _key_names("right_on", right_on)
            if len(left_on_tuple) != len(right_on_tuple):
                raise ValueError(
                    f"left_on and right_on must have same length, "
                    f"got {len(left_on_tuple)} and {len(right_on_tuple)}"
                )
            if left_on_tuple == right_on_tuple:
                # the same names on both sides: pandas.merge collapses each
                # key to one column, as an ``on`` join does
                on_tuple, left_on_tuple, right_on_tuple = left_on_tuple, None, None
        elif how == "cross":
            on_tuple = None
            left_on_tuple = None
            right_on_tuple = None
        else:
            raise ValueError(
                "Must provide either 'on' or both 'left_on' and 'right_on' "
                "(unless how='cross')"
            )

        self._check_columns(*(on_tuple or left_on_tuple or ()))
        other._check_columns(*(on_tuple or right_on_tuple or ()))
        left, right = self, other
        if how == "outer":
            pairs = join_key_pairs(on_tuple, left_on_tuple, right_on_tuple)
            both = [name for name, other_name in pairs if name == other_name]
            left, right = _with_keys_of_one_type(left, right, both)
        new_plan = Join(
            left._plan,
            right._plan,
            on=on_tuple,
            left_on=left_on_tuple,
            right_on=right_on_tuple,
            how=how,
            suffix=suffix,
        )
        new_schema = new_plan.resolve_schema()
        return LazyDataFrame(new_plan, new_schema)

    def join_asof(
        self,
        other: LazyDataFrame | DataFrame,
        *,
        on: str | None = None,
        left_on: str | None = None,
        right_on: str | None = None,
        by: str | list[str] | None = None,
        by_left: str | list[str] | None = None,
        by_right: str | list[str] | None = None,
        strategy: AsofStrategy = "backward",
        tolerance: float | Timedelta | None = None,
        allow_exact_matches: bool = True,
        suffix: tuple[str, str] = ("_x", "_y"),
    ) -> LazyDataFrame:
        """
        Join each row to the nearest row of ``other`` by an ordered key.

        A left join on the nearest key instead of an equal one: every row of
        this frame is kept, in order, with the columns of the matching row
        of ``other``, or missing values when there is none. Both frames must
        be sorted by the key.

        Parameters
        ----------
        other : LazyDataFrame or DataFrame
            The frame to look rows up in.
        on : str, optional
            Key column of that name in both frames (a number or a datetime).
        left_on, right_on : str, optional
            Key columns, when they are named differently.
        by : str or list of str, optional
            Columns that must be equal for a row to match (for example a
            ticker); the nearest key is looked for among those rows only.
        by_left, by_right : str or list of str, optional
            The same, when the columns are named differently.
        strategy : {"backward", "forward", "nearest"}, default "backward"
            The last row at or before the key, the first at or after it, or
            the closest.
        tolerance : number or Timedelta, optional
            The furthest a matching key may be.
        allow_exact_matches : bool, default True
            Whether a row with the same key matches.
        suffix : tuple of str, default ("_x", "_y")
            Added to column names both frames have.

        Returns
        -------
        LazyDataFrame
            Equal to ``pandas.merge_asof``, except that a column of
            ``other`` always has the type that can hold a missing row
            (a NumPy integer column comes back as float64 whether or not
            every row found a match).

        Examples
        --------
        >>> trades.join_asof(quotes, on="time", by="ticker")
        >>> trades.join_asof(quotes, on="time", strategy="nearest", tolerance=5)
        """
        from pandas import DataFrame

        if isinstance(other, DataFrame):
            other = _as_lazy(other)
        if on is not None:
            if left_on is not None or right_on is not None:
                raise ValueError("pass either 'on' or 'left_on' and 'right_on'")
            left_on = right_on = on
        if left_on is None or right_on is None:
            raise ValueError(
                "Must provide either 'on' or both 'left_on' and 'right_on'"
            )
        if by is not None:
            if by_left is not None or by_right is not None:
                raise ValueError("pass either 'by' or 'by_left' and 'by_right'")
            by_left = by_right = by
        if (by_left is None) != (by_right is None):
            raise ValueError("'by_left' and 'by_right' must be given together")
        left_by = _names(by_left)
        right_by = _names(by_right)
        if len(left_by) != len(right_by):
            raise ValueError(
                f"by_left and by_right must have same length, "
                f"got {len(left_by)} and {len(right_by)}"
            )
        if strategy not in ("backward", "forward", "nearest"):
            raise ValueError(f"unknown strategy {strategy!r}")
        for side, frame, names in (
            ("left", self, (left_on, *left_by)),
            ("right", other, (right_on, *right_by)),
        ):
            unknown = [name for name in names if name not in frame.columns]
            if unknown:
                raise KeyError(f"join_asof: {side} frame has no columns {unknown}")
        spec = AsofSpec(
            left_on=left_on,
            right_on=right_on,
            left_by=left_by,
            right_by=right_by,
            strategy=strategy,
            tolerance=tolerance,
            allow_exact_matches=allow_exact_matches,
            suffix=suffix,
        )
        new_plan = AsofJoin(self._plan, other._plan, spec)
        return LazyDataFrame(new_plan, new_plan.resolve_schema())

    # --- Terminal Operations ---

    def collect(
        self,
        *,
        optimize: bool = True,
        strict: bool = False,
        use_physical_planner: bool | None = None,
        streaming: bool = False,
        batch_size: int = 65536,
        preserve_index: bool = False,
        order: Literal["stable", "relaxed"] = "stable",
        workers: Workers | None = None,
        memory_budget: int | str | MemoryBudget | None = None,
    ) -> DataFrame | Iterator[DataFrame]:
        """
        Execute the query and return a pandas DataFrame.

        Parameters
        ----------
        optimize : bool, default True
            If True, apply query optimization passes before execution.
            Set to False for debugging or when optimization causes issues.
        strict : bool, default False
            If True, raise ``StrictModeError`` when an operation has no kernel
            for its inputs' storage (an eager pandas fallback: otherwise
            recorded, and a ``LazyFallbackWarning`` when the option
            ``compute.lazy.fallback_warnings`` is on) or a column would
            change between NumPy and Arrow. With use_physical_planner=False
            everything is eager pandas, so nothing raises.
        use_physical_planner : bool or None, default None
            The physical planner (None or True, the default) converts the
            logical plan to a physical plan with concrete execution
            strategies (algorithm selection, backend choice) and runs it on
            the lazy engine's kernels, handing an operation without a kernel
            to eager pandas (recorded; see ``strict``). False evaluates the
            plan node by node with eager pandas calls (the reference the
            engine is tested against); it cannot stream, spill or relax the
            row order, and reads files through the physical planner anyway.
        streaming : bool, default False
            If True, return an iterator over the rows of the result as
            DataFrames, for a result that does not fit in memory. The query
            runs a little ahead of the caller, and stops when the iterator is
            closed. A result without rows is one DataFrame without rows. With
            a RangeIndex, that of each DataFrame starts at 0. Not with
            use_physical_planner=False.
        batch_size : int, default 65536
            With ``streaming``, the most rows of a DataFrame.
        preserve_index : bool, default False
            If True, reconstruct the original DataFrame index from the
            source data. If False (default), return DataFrame with
            RangeIndex. The default matches Polars-style behavior where
            lazy execution returns positional indexes.
        order : {"stable", "relaxed"}, default "stable"
            Output row-order contract. ``"stable"`` (default) matches the
            eager pandas row order exactly. ``"relaxed"`` leaves the final
            row order unspecified, which spares joins, group-bys and
            distincts putting their rows back in order (and lets some run
            within a memory budget). Intermediate order-dependent values
            (``shift``/``cum_*``) are still computed over a well-defined
            order — only the terminal output order is relaxed. A sort or
            top-k that ends the query may then also place rows with equal
            keys in any order (a top-k may keep any of the rows that tie at
            its cut-off). Not with use_physical_planner=False; ignored when
            preserve_index=True.
        workers : LocalWorkers or RayWorkers, optional
            Run the query on several processes of this machine, or on a Ray
            cluster (both in ``pandas.lazy.distributed``). The result is the
            same. Only the reading of files is divided among workers,
            so a query over DataFrames in memory alone runs in this process,
            and so does one that cannot be distributed (recorded; a
            ``LazyFallbackWarning`` under ``compute.lazy.fallback_warnings``,
            ``StrictModeError`` if strict=True).
            ``explain(distributed=True)`` shows which steps need every row on
            one worker. Always uses the physical planner. Cannot be combined
            with ``streaming``, ``preserve_index`` or
            ``memory_budget``, which the workers take themselves.
        memory_budget : int, str or None, default None
            The memory the query's operators may hold at once, in bytes or
            as a size such as ``"2GB"`` or ``"512MiB"``. A group-by over a
            file scan takes the file batch by batch and, past its share of
            the budget, writes its groups to temporary files split by key
            and finishes them one file at a time, so it can work on more
            data than fits in memory; the result is the same. None (the
            default) takes the option ``compute.lazy.memory_budget``, whose
            default is 60% of the memory free when the query starts. The
            result itself has to fit in memory. Arrays are counted by their
            buffers, so the process can peak somewhat above the budget. A
            chain of joins below a group-by, a sort or a distinct streams its
            largest table, and writes others that would not fit to temporary
            files to join them part by part. So does a left, right, outer,
            semi or anti join, but when the result shows the row order, a
            left or right join holds the table that is matched, and an outer
            join both. An inner join whose row order the result shows
            streams its left table only. Any other table of a join is held in
            memory: when the Parquet footers show that these take more than
            the budget, a ``MemoryBudgetWarning`` says so before anything is
            read.

        Returns
        -------
        DataFrame or Iterator[DataFrame]
            If streaming=False, returns the materialized result as a
            single DataFrame. If streaming=True, returns an iterator
            over DataFrames.

        Raises
        ------
        StrictModeError
            If strict=True and an eager fallback was required.
        ValueError
            If streaming=True or order="relaxed" is given with
            use_physical_planner=False, or batch_size is not positive.
            If workers is combined with an option it does not support.

        Examples
        --------
        >>> result = ldf.collect()
        >>> result = ldf.collect(optimize=False)  # Skip optimization
        >>> result = ldf.collect(use_physical_planner=False)  # Eager pandas calls

        >>> # Streaming execution for large datasets
        >>> for batch_df in ldf.collect(streaming=True):
        ...     process(batch_df)

        >>> # Early termination with head()
        >>> result = ldf.head(100).collect()

        >>> # Preserve original index
        >>> result = ldf.collect(preserve_index=True)

        >>> # At most about 2 GB for the query's operators; the rest goes to disk
        >>> result = ldf.collect(memory_budget="2GB")

        >>> # On four processes, which can run any number of queries
        >>> from pandas.lazy.distributed import LocalWorkers
        >>> with LocalWorkers(4) as workers:
        ...     result = ldf.collect(workers=workers)
        """
        if workers is not None:
            refused = {
                "streaming": streaming,
                "preserve_index": preserve_index,
                "memory_budget (they take one themselves)": memory_budget is not None,
            }
            if names := [name for name, given in refused.items() if given]:
                raise ValueError(f"workers cannot be combined with {', '.join(names)}")
            use_physical_planner = True
        if use_physical_planner is None:
            use_physical_planner = True

        if order not in ("stable", "relaxed"):
            raise ValueError(f"order must be 'stable' or 'relaxed', got {order!r}")
        if order == "relaxed" and not use_physical_planner:
            raise ValueError('order="relaxed" needs the physical planner')

        self = self._with_totals(
            optimize=optimize,
            strict=strict,
            use_physical_planner=use_physical_planner,
            workers=workers,
            memory_budget=memory_budget,
        )
        if streaming:
            if not use_physical_planner:
                raise ValueError("streaming=True needs the physical planner")
            if batch_size < 1:
                raise ValueError("batch_size must be positive")
            return self._collect_streaming(
                optimize=optimize,
                strict=strict,
                batch_size=batch_size,
                preserve_index=preserve_index,
                order_relaxed=order == "relaxed",
                memory_budget=memory_budget,
            )

        # Trivial-plan fast path: head()/tail()/slice over pure column
        # selections of an in-memory DataFrame slices the source directly
        # (microseconds) instead of running the planner and engine
        # (milliseconds). Polars answers head(10) in ~10us; without this
        # short-circuit we paid full pipeline cost for it.
        fast = self._try_trivial_slice(preserve_index)
        if fast is not None:
            return fast

        # The eager evaluator cannot read file sources (Parquet/CSV); only the
        # physical planner has scan operators. Route such plans there so a bare
        # ``scan(...).collect()`` works instead of raising NotImplementedError.
        if not use_physical_planner and _plan_has_file_source(self._plan):
            use_physical_planner = True
        elif use_physical_planner and _plan_reads_pandas_categories(self._plan):
            # the physical engine stores categoricals as Arrow dictionaries
            with _strict_scope(strict):
                record_fallback(
                    "collect", "categories Arrow cannot hold", kind="coercion"
                )
            use_physical_planner = False

        if workers is not None:
            result = self._collect_on(
                workers, optimize=optimize, strict=strict, ordered=order == "stable"
            )
            if result is not None:
                return result
            from pandas.lazy.distributed.kept import with_rows_here

            self = with_rows_here(self)

        if use_physical_planner:
            return self._collect_physical(
                optimize=optimize,
                strict=strict,
                preserve_index=preserve_index,
                order_relaxed=order == "relaxed",
                memory_budget=memory_budget,
            )
        else:
            return self._collect_eager(optimize=optimize, preserve_index=preserve_index)

    def _with_totals(self, **options: Any) -> LazyDataFrame:
        """The query with the values of other queries that it uses (``as_scalar``),
        and without the steps that only ``to_query`` knows.
        ``options``: how to ``collect`` them."""

        def run(plan: LogicalPlan) -> DataFrame:
            return LazyDataFrame(plan, plan.resolve_schema()).collect(**options)

        from pandas.lazy.lowering import lowered

        plan = lowered(with_values(self._plan, run))
        if plan is self._plan:
            return self
        return LazyDataFrame(plan, plan.resolve_schema())

    def _collect_on(
        self, workers: Workers, optimize: bool, strict: bool, ordered: bool
    ) -> DataFrame | None:
        """The result computed by ``workers``, None if this process has to."""
        from pandas.lazy.distributed.run import collect_on

        plan = self._get_optimized_plan() if optimize else self._plan
        return self._unless_impossible(
            lambda: collect_on(workers, plan, ordered, strict), strict
        )

    @staticmethod
    def _unless_impossible[T](run: Callable[[], T | None], strict: bool) -> T | None:
        """``run`` of a query on workers; None, noted as a fallback, if they cannot."""
        try:
            return run()
        except NotImplementedError as error:
            message = f"lazy: the query cannot run on workers ({error})"
            if strict:
                raise StrictModeError(message) from error
            for ledger in active_ledgers():
                ledger.fallback_events.append(
                    FallbackEvent("workers", str(error), "coverage")
                )
            if not fallback_warnings():
                return None
            warnings.warn(
                f"{message}, so it runs in this process",
                LazyFallbackWarning,
                stacklevel=find_stack_level(),
            )
            return None

    def _try_trivial_slice(self, preserve_index: bool) -> DataFrame | None:
        """
        Fast path for ``Limit`` over pure column selections over an
        in-memory ``DataFrameSource``: slice the source directly.

        Returns None when the plan is anything more than that (filters,
        computed expressions, file scans, joins, ...), in which case the
        normal execution paths run. Safe under Copy-on-Write: returned
        slices share buffers with the source and copy lazily on mutation.
        """

        plan = self._plan
        if not isinstance(plan, Limit):
            return None

        # Walk down through projections that only reference/rename
        # columns, composing output-name -> source-column mapping.
        # None mapping means identity (all source columns, source order).
        mapping: dict[str, str] | None = None
        node = plan.input
        while isinstance(node, Project):
            this_map: dict[str, str] = {}
            for expr in node.exprs:
                pair = renamed_column(expr)
                if pair is None:
                    return None  # computed expression - not trivial
                this_map[pair[0]] = pair[1]
            if mapping is None:
                mapping = this_map
            else:
                try:
                    mapping = {out: this_map[src] for out, src in mapping.items()}
                except KeyError:
                    return None
            node = node.input

        if not isinstance(node, DataFrameSource):
            return None

        df = node.frame()
        n, offset = plan.n, plan.offset
        if offset == -1:
            sliced = df.tail(n)
        elif offset > 0:
            sliced = df.iloc[offset : offset + n]
        else:
            sliced = df.head(n)

        if mapping is not None:
            sliced = sliced[list(mapping.values())]
            if list(mapping.keys()) != list(mapping.values()):
                sliced = sliced.set_axis(list(mapping.keys()), axis=1)

        if not preserve_index:
            sliced = sliced.reset_index(drop=True)
        return sliced

    def _collect_eager(
        self, optimize: bool = True, preserve_index: bool = False
    ) -> DataFrame:
        """
        Eager execution that evaluates the plan with pandas operations.

        Parameters
        ----------
        optimize : bool, default True
            If True, apply query optimization passes before execution.
        preserve_index : bool, default False
            If True, preserve the original DataFrame index.
        """

        if preserve_index:
            plan = self._plan_with_index(optimize)
        else:
            plan = self._get_optimized_plan() if optimize else self._plan
        return evaluate_plan(plan, preserve_index=preserve_index)

    def _collect_physical(
        self,
        optimize: bool = True,
        strict: bool = False,
        preserve_index: bool = False,
        order_relaxed: bool = False,
        memory_budget: int | str | MemoryBudget | None = None,
    ) -> DataFrame:
        """
        Execute the query using the physical planner.

        This method converts the logical plan to a physical plan and
        executes it. The physical planner picks each operator's algorithm;
        storage decides which kernels run (lazy_dev/docs/STORAGE_DECIDES.md).

        Parameters
        ----------
        optimize : bool, default True
            If True, apply query optimization passes before execution.
        strict : bool, default False
            If True, fail on backend fallbacks.
        preserve_index : bool, default False
            If True, preserve the original DataFrame index.
        order_relaxed : bool, default False
            If True, leave the final output row order unspecified so
            no operator has to put its rows back in order (see ``collect``).
        memory_budget : int, str, MemoryBudget or None, default None
            The bytes the query's operators may hold (see ``collect``).

        Returns
        -------
        DataFrame
            The execution result.
        """

        # Apply optimization if requested
        plan = self._plan
        types: dict[str, LazyDtype] = {}
        if preserve_index:
            plan = self._plan_with_index(optimize)
        elif optimize:
            plan, types = held_in_arrow(self._get_optimized_plan())
            plan = FirstGroups().optimize(plan)
        # Convert logical plan to physical plan
        planner = PhysicalPlanner(
            memory_budget=memory_budget,
            preserve_index=preserve_index,
        )
        physical_plan = planner.plan(plan)

        # Execute physical plan
        try:
            with _strict_scope(strict):
                return execute_physical_plan(
                    physical_plan,
                    strict=strict,
                    preserve_index=preserve_index,
                    order_relaxed=order_relaxed,
                    memory_budget=memory_budget,
                    types=types,
                )
        except OtherTypes as error:
            other = error
        return self._with_types_of(other)._collect_physical(
            optimize=optimize,
            strict=strict,
            preserve_index=preserve_index,
            order_relaxed=order_relaxed,
            memory_budget=memory_budget,
        )

    def _with_types_of(self, error: OtherTypes) -> LazyDataFrame:
        """The query with types for the columns of a CSV source that later rows of it
        showed to be needed."""
        remember_types(error.key, error.types)
        plan = WithTypes(error.key, error.types).optimize(self._plan)
        return LazyDataFrame(plan, plan.resolve_schema())

    def as_scalar(self) -> Expr:
        """
        Use the one value of this query inside another query.

        Nothing runs now. Before the other query runs, this one does, with others that
        it uses, and its value takes the place of the expression.

        Returns
        -------
        Expr
            The value. It is missing if the query gives no row.

        Raises
        ------
        ValueError
            If the query has more than one column, or, when it runs, more than one row.

        See Also
        --------
        LazyDataFrame.agg : Totals of all rows, which give such a query.

        Examples
        --------
        >>> from pandas.lazy import col
        >>> orders = pd.DataFrame({"price": [1.0, 2.0, 6.0]}).lazy()
        >>> average = orders.agg(col("price").mean().alias("average")).as_scalar()
        >>> orders.filter(col("price") > average).collect()
           price
        0    6.0
        """
        names = self._schema.names
        if len(names) != 1:
            raise ValueError(f"as_scalar needs a query of one column, not {len(names)}")
        return Expr(Constant(Total(self._plan), self._schema[names[0]]))

    def sink_parquet(
        self,
        path: str | os.PathLike[str],
        *,
        compression: str | None = "snappy",
        row_group_size: int = 1 << 20,
        memory_budget: int | str | MemoryBudget | None = None,
        optimize: bool = True,
        strict: bool = False,
        workers: Workers | None = None,
        overwrite: bool = False,
    ) -> None:
        """
        Run the query and write its result to a Parquet file, batch by batch.

        The result need not fit in memory: rows from a file scan, a join
        chain whose largest table streams, or a sort that merged spilled
        runs are written as they come. The row index is not written.

        An integer column computed with ``//`` or ``%`` holds floats once a
        divisor is zero. When a later batch is the first with one, the query
        is run again and the file written anew.

        Parameters
        ----------
        path : str or path-like
            The file to write, or with ``workers`` the folder. May be a URL.
        compression : str or None, default "snappy"
            Parquet compression codec (as ``pyarrow.parquet.ParquetWriter``).
        row_group_size : int, default 1,048,576
            Most rows in one row group.
        memory_budget : int, str, MemoryBudget or None, default None
            The bytes the query's operators may hold (see ``collect``).
        optimize : bool, default True
            If True, apply query optimization passes before execution.
        strict : bool, default False
            If True, fail on backend fallbacks.
        workers : LocalWorkers or RayWorkers, optional
            Run the query on several processes or machines (see ``collect``),
            each of which writes the rows it has to a file of its own in the
            folder ``path``. After a sort, the files in the order of their
            names have the rows in order. The files appear in the folder when
            all are complete, and then an empty file ``_SUCCESS``. A query
            that fails leaves the folder as it was. Cannot be combined with
            ``memory_budget``.
        overwrite : bool, default False
            With ``workers``, replace the Parquet files in the folder. By
            default a folder with files is an error.

        See Also
        --------
        LazyFrame.collect : Run the query and return a DataFrame.

        Examples
        --------
        >>> import tempfile, os
        >>> from pandas.lazy import scan, col
        >>> folder = tempfile.mkdtemp()
        >>> source = os.path.join(folder, "in.parquet")
        >>> pd.DataFrame({"a": [3, 1, 2]}).to_parquet(source)
        >>> target = os.path.join(folder, "out.parquet")
        >>> scan(source).sort("a").sink_parquet(target)
        >>> pd.read_parquet(target)
           a
        0  1
        1  2
        2  3
        """
        if row_group_size < 1:
            raise ValueError("row_group_size must be positive")
        self = self._with_totals(
            optimize=optimize,
            strict=strict,
            workers=workers,
            memory_budget=memory_budget,
        )
        if workers is None:
            if overwrite:
                raise ValueError("overwrite needs workers, which write a folder")
            self._write_parquet(
                path,
                compression=compression,
                row_group_size=row_group_size,
                memory_budget=memory_budget,
                optimize=optimize,
                strict=strict,
            )
            return
        if memory_budget is not None:
            raise ValueError(
                "workers cannot be combined with memory_budget, which they take "
                "themselves"
            )
        if hasattr(path, "write"):
            raise ValueError("workers write a folder, not a file object")
        from pandas.lazy.distributed.output import Output

        output = Output(os.fspath(path), compression, row_group_size, overwrite)
        self._write_on(workers, output, optimize=optimize, strict=strict)

    def _write_on(
        self, workers: Workers, output: Output, optimize: bool, strict: bool
    ) -> None:
        """Write the folder ``output``, by this process if ``workers`` cannot."""
        from pandas.lazy.distributed.kept import with_rows_here
        from pandas.lazy.distributed.output import Written
        from pandas.lazy.distributed.run import write_on

        plan = self._get_optimized_plan() if optimize else self._plan
        output.begin()
        try:
            written = self._unless_impossible(
                lambda: write_on(workers, plan, output, strict), strict
            )
            if written is None:
                path = output.path(0)
                file = with_rows_here(self)._write_parquet(
                    path,
                    compression=output.compression,
                    row_group_size=output.row_group_size,
                    optimize=optimize,
                    strict=strict,
                )
                written = [Written(path, file.rows, 0.0, file.schema)]
            output.commit(written)
        except BaseException:
            output.discard()
            raise

    def _write_parquet(
        self,
        path: str | os.PathLike[str],
        *,
        compression: str | None,
        row_group_size: int,
        memory_budget: int | str | MemoryBudget | None = None,
        optimize: bool = False,
        strict: bool = False,
        types: pa.Schema | None = None,
    ) -> ParquetSink:
        """``sink_parquet`` to a file, in ``types`` or else those of the first rows.
        Returns the finished sink."""
        from pandas.lazy.parquet_sink import WiderTypes

        query, wanted = self, types
        plan = self._get_optimized_plan() if optimize else self._plan
        while True:
            budget = MemoryBudget.from_setting(memory_budget)
            try:
                with _strict_scope(strict):
                    return _write_parquet(
                        plan,
                        path,
                        compression,
                        row_group_size,
                        budget,
                        strict,
                        types,
                    )
            except WiderTypes as wider:
                # the types of the first rows do not hold a later one
                if hasattr(path, "write"):
                    raise
                types = wider.schema
            except OtherTypes as error:
                if hasattr(path, "write"):
                    raise ValueError(
                        f"later rows of {error.key.path} do not have the types of the "
                        "first ones, and a file object cannot be written anew. Write "
                        "to a path."
                    ) from error
                query = query._with_types_of(error)
                plan = query._get_optimized_plan() if optimize else query._plan
                types = wanted
            finally:
                if budget is not None and budget is not memory_budget:
                    budget.close()

    def _collect_streaming(
        self,
        optimize: bool,
        strict: bool,
        batch_size: int,
        preserve_index: bool,
        order_relaxed: bool,
        memory_budget: int | str | MemoryBudget | None,
        skip: int = 0,
    ) -> Iterator[DataFrame]:
        """``collect(streaming=True)``. ``skip``: the first rows not to yield, which
        came before a later one did not fit the types of a CSV file, and the query
        began anew."""
        if _plan_reads_pandas_categories(self._plan):
            whole = cast(
                "DataFrame",
                self.collect(
                    optimize=optimize, strict=strict, preserve_index=preserve_index
                ),
            )
            for start in range(0, max(len(whole), 1), batch_size):
                part = whole.iloc[start : start + batch_size]
                yield part if preserve_index else part.reset_index(drop=True)
            return

        plan = self._plan
        types: dict[str, LazyDtype] = {}
        if preserve_index:
            plan = self._plan_with_index(optimize)
        elif optimize:
            plan, types = held_in_arrow(self._get_optimized_plan())
            plan = FirstGroups().optimize(plan)
        budget = MemoryBudget.from_setting(memory_budget)
        planner = PhysicalPlanner(memory_budget=budget, preserve_index=preserve_index)
        physical_plan = planner.plan(plan)

        def run(give: Callable[[DataFrame], None]) -> None:
            with _strict_scope(strict):
                stream_physical_plan(
                    physical_plan,
                    give,
                    batch_size,
                    strict=strict,
                    preserve_index=preserve_index,
                    order_relaxed=order_relaxed,
                    memory_budget=budget,
                    types=types,
                )

        done = 0
        batches = given_by(run, _FRAMES_AHEAD)
        try:
            for batch in batches:
                done += len(batch)
                if done > skip or not len(batch):
                    new = min(done - skip, len(batch))
                    yield batch if new == len(batch) else batch.iloc[-new:]
            return
        except OtherTypes as error:
            other = error
        finally:
            batches.close()
            if budget is not None and budget is not memory_budget:
                budget.close()
        yield from self._with_types_of(other)._collect_streaming(
            optimize=optimize,
            strict=strict,
            batch_size=batch_size,
            preserve_index=preserve_index,
            order_relaxed=order_relaxed,
            memory_budget=memory_budget,
            skip=max(done, skip),
        )

    def explain(
        self,
        *,
        optimized: bool = True,
        physical: bool = False,
        distributed: bool = False,
        format: Literal["text", "tree", "json"] = "text",
    ) -> str:
        """
        Show the query plan.

        Parameters
        ----------
        optimized : bool, default True
            Show optimized plan. If False, shows raw logical plan.
        physical : bool, default False
            Show physical execution plan instead of logical plan.
            Physical plans show explicit materialization boundaries,
            backend choices, and algorithm selection.
        distributed : bool, default False
            Show the plan cut into stages for several workers: what runs on
            every worker, and which rows move between the stages.
            ``collect(workers=...)`` runs it, and changes the plan when the
            real sizes of its stages are known.
        format : {"text", "tree", "json"}, default "text"
            Output format. A distributed plan has "text" and "json".

        Returns
        -------
        str
            Human-readable plan representation.

        Examples
        --------
        >>> print(ldf.explain())  # Show optimized logical plan
        >>> print(ldf.explain(optimized=False))  # Show unoptimized plan
        >>> print(ldf.explain(physical=True))  # Show physical plan
        >>> print(ldf.explain(distributed=True))  # Show stages for workers
        """
        from pandas.lazy.lowering import lowered

        plan, totals = with_names(self._plan)
        if totals:
            queries = [
                LazyDataFrame(each, each.resolve_schema()) for each in (*totals, plan)
            ]
            texts = [
                each.explain(
                    optimized=optimized,
                    physical=physical,
                    distributed=distributed,
                    format=format,
                )
                for each in queries
            ]
            if format == "json":
                *first, last = map(json.loads, texts)
                return json.dumps({"totals": first, **last}, indent=2)
            return "\n\n".join(
                [
                    f"Total {n}, computed before the query:\n{text}"
                    for n, text in enumerate(texts[:-1], 1)
                ]
                + texts[-1:]
            )
        known = lowered(plan)
        if known is not plan:
            query = LazyDataFrame(known, known.resolve_schema())
            return query.explain(
                optimized=optimized,
                physical=physical,
                distributed=distributed,
                format=format,
            )
        if distributed:
            if physical:
                raise ValueError("physical and distributed cannot both be True")
            return self._explain_distributed(optimized=optimized, format=format)
        if physical:
            return self._explain_physical(format=format)
        elif format == "text":
            return self._explain_text(optimized=optimized)
        elif format == "tree":
            return self._explain_tree(optimized=optimized)
        elif format == "json":
            return self._explain_json(optimized=optimized)
        else:
            raise ValueError(
                f"Unknown format: {format!r}. Use 'text', 'tree', or 'json'."
            )

    def _explain_distributed(self, optimized: bool, format: str) -> str:
        """The stages a query would run in on several workers."""
        from pandas.lazy.distributed import plan_distributed

        if format not in ("text", "json"):
            raise ValueError(
                f"Unknown format for a distributed plan: {format!r}. "
                "Use 'text' or 'json'."
            )
        plan, _ = self._get_plan_for_explain(optimized)
        staged = plan_distributed(plan)
        if format == "text":
            return staged.to_text()

        return json.dumps(staged.to_dict(), indent=2, default=str)

    def _get_plan_for_explain(
        self, optimized: bool
    ) -> tuple[LogicalPlan, Literal["optimized", "unoptimized"]]:
        """Get the plan to explain, optionally optimized."""
        if optimized:
            return self._get_optimized_plan(), "optimized"
        return self._plan, "unoptimized"

    def _explain_text(self, optimized: bool = True) -> str:
        """Text format explain output with simple indentation."""
        plan, plan_type = self._get_plan_for_explain(optimized)

        lines = []
        lines.append("=" * 50)
        lines.append(f"LAZY PANDAS QUERY PLAN ({plan_type})")
        lines.append("=" * 50)
        lines.append("")
        lines.append(f"Output columns: {self.columns}")
        lines.append("")
        lines.append("Plan tree:")
        lines.append("-" * 30)

        def format_plan(plan_node: LogicalPlan, indent: int = 0) -> None:
            prefix = "  " * indent
            lines.append(f"{prefix}{plan_node!r}")
            for child in plan_node.children():
                format_plan(child, indent + 1)

        format_plan(plan)

        lines.append("")
        lines.append("=" * 50)
        return "\n".join(lines)

    def _explain_tree(self, optimized: bool = True) -> str:
        """Tree format explain output with box-drawing characters."""
        plan, plan_type = self._get_plan_for_explain(optimized)

        lines = []
        lines.append(f"LAZY PANDAS QUERY PLAN ({plan_type})")
        lines.append(f"Output columns: {self.columns}")
        lines.append("")

        def format_tree(
            plan_node: LogicalPlan, prefix: str = "", is_last: bool = True
        ) -> None:
            # Current node connector
            connector = "└─ " if is_last else "├─ "
            lines.append(f"{prefix}{connector}{plan_node!r}")

            # Prepare prefix for children
            child_prefix = prefix + ("   " if is_last else "│  ")

            children = plan_node.children()
            for i, child in enumerate(children):
                is_last_child = i == len(children) - 1
                format_tree(child, child_prefix, is_last_child)

        # Start with root (no prefix, always "last" since it's root)
        lines.append(f"┌─ {plan!r}")
        children = plan.children()
        for i, child in enumerate(children):
            is_last_child = i == len(children) - 1
            format_tree(child, "", is_last_child)

        return "\n".join(lines)

    def _explain_json(self, optimized: bool = True) -> str:
        """JSON format explain output for programmatic use."""
        plan, plan_type = self._get_plan_for_explain(optimized)

        def plan_to_dict(
            plan_node: LogicalPlan,
        ) -> dict[str, str | list[str] | dict[str, str]]:
            node_dict: dict[Any, Any] = {
                "type": type(plan_node).__name__,
            }

            # Add node-specific attributes based on type
            if hasattr(plan_node, "exprs") and plan_node.exprs:
                node_dict["expressions"] = [repr(e) for e in plan_node.exprs]
            if hasattr(plan_node, "predicate") and plan_node.predicate is not None:
                node_dict["predicate"] = repr(plan_node.predicate)
            if hasattr(plan_node, "keys") and plan_node.keys:
                node_dict["keys"] = list(plan_node.keys)
            if hasattr(plan_node, "group_by") and plan_node.group_by:
                node_dict["group_by"] = [repr(g) for g in plan_node.group_by]
            if hasattr(plan_node, "agg_exprs") and plan_node.agg_exprs:
                node_dict["aggregations"] = [repr(a) for a in plan_node.agg_exprs]
            if hasattr(plan_node, "by") and plan_node.by:
                node_dict["sort_by"] = [repr(b) for b in plan_node.by]
            if hasattr(plan_node, "source"):
                node_dict["source"] = repr(plan_node.source)
            if hasattr(plan_node, "left") and hasattr(plan_node, "right"):
                node_dict["left"] = plan_to_dict(plan_node.left)
                node_dict["right"] = plan_to_dict(plan_node.right)
                if hasattr(plan_node, "on"):
                    node_dict["on"] = list(plan_node.on) if plan_node.on else None
                if hasattr(plan_node, "how"):
                    node_dict["how"] = plan_node.how

            # Process children (except join which has left/right)
            children = plan_node.children()
            if children and not (
                hasattr(plan_node, "left") and hasattr(plan_node, "right")
            ):
                if len(children) == 1:
                    node_dict["input"] = plan_to_dict(children[0])
                else:
                    node_dict["inputs"] = [plan_to_dict(c) for c in children]

            return node_dict

        result = {
            "plan_type": plan_type,
            "output_columns": list(self.columns),
            "plan": plan_to_dict(plan),
        }

        return json.dumps(result, indent=2)

    def _explain_physical(
        self, format: Literal["text", "tree", "json"] = "text"
    ) -> str:
        """
        Explain the physical execution plan.

        Shows the physical plan with explicit materialization boundaries,
        backend choices, and algorithm selection.
        """

        # Get optimized logical plan and convert to physical
        plan = self._get_optimized_plan()
        planner = PhysicalPlanner()
        physical_plan = planner.plan(plan)

        lines = []
        lines.append("=" * 60)
        lines.append("LAZY PANDAS PHYSICAL PLAN")
        lines.append("=" * 60)
        lines.append("")
        lines.append(f"Output columns: {self.columns}")
        lines.append("")
        lines.append("Physical plan tree:")
        lines.append("  [BREAKER] = pipeline breaker (materializes input)")
        lines.append("-" * 40)

        def format_node(node: PhysicalPlan, indent: int = 0) -> None:
            prefix = "  " * indent

            # Build node description
            node_name = type(node).__name__

            # Special handling for PhysicalMaterialize to show boundary
            if isinstance(node, PhysicalMaterialize):
                lines.append(f"{prefix}[BREAKER] Materialize (reason={node.reason})")
            elif node.is_pipeline_breaker:
                lines.append(f"{prefix}[BREAKER] {node_name}")
            else:
                # Add streaming indicator for nodes that support it
                streaming = " [streaming]" if node.supports_streaming else ""
                lines.append(f"{prefix}{node_name}{streaming}")

            # Recurse to children
            for child in node.children():
                format_node(child, indent + 1)

        format_node(physical_plan)

        # Pipeline graph: how this plan actually executes (ENGINE_DESIGN.md)

        lines.append("")
        lines.append(render_pipelines(physical_plan))

        lines.append("")
        lines.append("=" * 60)
        return "\n".join(lines)

    def row_group_stats(self) -> DataFrame | None:
        """
        Get row group statistics for the underlying Parquet file(s).

        This method returns metadata about row groups in Parquet files,
        including min/max values for each column. This information helps
        understand how predicate pushdown will filter row groups.

        Returns
        -------
        DataFrame or None
            DataFrame with columns: file, row_group, column, min, max,
            null_count, num_rows. Returns None if the source is not a
            Parquet file or glob pattern.

        Notes
        -----
        Row group statistics are used by PyArrow to skip reading row
        groups that cannot match filter predicates. Understanding these
        statistics helps write efficient queries.

        Examples
        --------
        >>> ldf = pd.lazy.scan("data.parquet")
        >>> stats = ldf.row_group_stats()
        >>> print(stats)  # Shows min/max for each column per row group
        """

        # Find the source node
        source = self._find_source_node(self._plan)
        if source is None or not isinstance(source, ParquetSource):
            return None

        return _get_parquet_row_group_stats(source.path)

    def _find_source_node(self, plan: LogicalPlan) -> ParquetSource | None:
        """Recursively find the source node in the plan tree."""

        if isinstance(plan, ParquetSource):
            return plan

        children = plan.children()
        if children:
            return self._find_source_node(children[0])
        return None

    def __repr__(self) -> str:
        return f"LazyDataFrame(columns={self.columns})"

    if not TYPE_CHECKING:

        def __getattr__(self, name: str) -> NoReturn:
            # (only reached for a name the class lacks)
            if name.startswith("_"):
                raise AttributeError(name)
            if name in _EAGER_NAMES:
                hint = f"; it is called {_EAGER_NAMES[name]} here"
            elif name in self._schema.names:
                hint = f"; name the column with col({name!r}) or select({name!r})"
            else:
                hint = "; collect() gives the pandas DataFrame"
            raise AttributeError(
                f"'LazyDataFrame' object has no attribute {name!r}{hint}"
            )

    def __getitem__(self, key: object) -> NoReturn:
        raise TypeError(
            "a LazyDataFrame is not indexed: choose columns with select(...), "
            "rows with filter(...), and name a column in an expression with col(...)"
        )


def _write_parquet(
    plan: LogicalPlan,
    path: str | os.PathLike[str],
    compression: str | None,
    row_group_size: int,
    budget: MemoryBudget | None,
    strict: bool,
    types: pa.Schema | None,
) -> ParquetSink:
    """Run ``plan`` and write its result to ``path`` (``sink_parquet``), in
    ``types`` or else those of its first rows."""
    import pyarrow as pa

    from pandas.lazy.parquet_sink import (
        ParquetSink,
        with_types_of,
    )

    plan, eager_types = held_in_arrow(plan)
    physical_plan = PhysicalPlanner(memory_budget=budget).plan(plan)
    with ParquetSink(
        path,
        compression=compression,
        row_group_size=row_group_size,
        limit=budget.share(_SINK_SHARE) if budget is not None else None,
        schema=types,
    ) as sink:

        def write(frame: DataFrame, coded: ArrayDict, whole: DataFrame | None) -> None:
            schema = None
            n = max([len(frame), *map(len, coded.values())])
            for start in range(0, max(n, 1), row_group_size):
                rows = frame.iloc[start : start + row_group_size]
                table = pa.Table.from_pandas(rows, preserve_index=False)
                if whole is not None:
                    schema = pa.Schema.from_pandas(whole, preserve_index=False)
                    held = {
                        name: arr.type
                        for name, arr in coded.items()
                        if name in eager_types
                        and isinstance(arr, (pa.Array, pa.ChunkedArray))
                    }
                    schema = with_types_of(table.schema, schema, held)
                    table = pa.table(
                        {
                            name: coded[name][start : start + row_group_size]
                            if name in coded
                            else table.column(name)
                            for name in schema.names
                        }
                    )
                sink.write(table, schema)

        writes_to = os.fspath(path) if isinstance(path, (str, os.PathLike)) else ""
        write_physical_plan(
            physical_plan,
            write,
            writes_to,
            strict=strict,
            memory_budget=budget,
            types=eager_types,
        )
    return sink


def _get_parquet_row_group_stats(path: str) -> DataFrame:
    """
    Extract row group statistics from a Parquet file.

    Parameters
    ----------
    path : str
        Path to Parquet file or glob pattern.

    Returns
    -------
    DataFrame
        Statistics for each row group and column.
    """
    from pandas import DataFrame as PdDataFrame

    records: list[dict[Any, Any]] = []

    # Resolve glob patterns
    if is_url(path):
        files = files_at(path)
    elif is_pattern(path):
        files = sorted(glob.glob(path))
    else:
        files = [path]

    for file_path in files:
        metadata = footer(file_path)

        for rg_idx in range(metadata.num_row_groups):
            rg = metadata.row_group(rg_idx)

            for col_idx in range(rg.num_columns):
                col = rg.column(col_idx)
                col_path = col.path_in_schema

                stats = col.statistics
                if stats is not None:
                    records.append(
                        {
                            "file": file_path,
                            "row_group": rg_idx,
                            "column": col_path,
                            "min": stats.min if stats.has_min_max else None,
                            "max": stats.max if stats.has_min_max else None,
                            "null_count": stats.null_count,
                            "num_rows": rg.num_rows,
                        }
                    )
                else:
                    records.append(
                        {
                            "file": file_path,
                            "row_group": rg_idx,
                            "column": col_path,
                            "min": None,
                            "max": None,
                            "null_count": None,
                            "num_rows": rg.num_rows,
                        }
                    )

    return PdDataFrame(records)


def _plan_has_file_source(plan: LogicalPlan) -> bool:
    """True if the plan tree contains a Parquet/CSV file source.

    The eager evaluator has no scan operator, so such plans must run through
    the physical planner.
    """
    return any(isinstance(n, (ParquetSource, CSVSource)) for n in each_node(plan))


def _plan_reads_pandas_categories(plan: LogicalPlan) -> bool:
    """True if a frame source of the plan has a categorical whose categories
    Arrow cannot hold (see ``LazyDtype.categories_outside_arrow``)."""
    return any(
        dtype.categories_outside_arrow
        for node in each_node(plan)
        if isinstance(node, DataFrameSource)
        for dtype in node.resolve_schema().fields.values()
    )


def _is_trivial_agg(ir: IRNode) -> bool:
    """True if ``ir`` is an aggregate over bare column refs (optionally aliased).

    These need no rewrite - the Aggregate node handles them directly. Anything
    else (arithmetic over aggregates, or an aggregate of a computed expression
    such as ``sum(x * y)``) is decomposed into pre-projection / aggregate /
    post-projection.
    """
    base = ir.arg if isinstance(ir, Alias) else ir
    return (
        isinstance(base, Call)
        and base.is_aggregate
        and all(isinstance(a, FieldRef) for a in base.args)
    )


def _expr_contains_aggregate(ir: IRNode) -> bool:
    """True if any aggregate call appears anywhere in the expression tree
    (keyword operands too: a case_when's branches)."""
    from pandas.lazy.expr_props import child_nodes

    if isinstance(ir, Call) and ir.is_aggregate:
        return True
    return any(_expr_contains_aggregate(a) for a in child_nodes(ir) or ())


def _extract_agg_leaves(
    ir: IRNode, counter: Any, leaves: list[tuple[str, Call]], pre: dict[str, Expr]
) -> IRNode:
    """Replace each aggregate-call subtree with a FieldRef to a temp column.

    Returns the rewritten (aggregate-free) expression. ``leaves`` collects
    ``(temp_name, aggregate_call)`` pairs to compute in the inner Aggregate;
    ``pre`` collects ``temp_name -> Expr`` for any aggregate whose argument is
    a computed expression (e.g. ``sum(x * y)``), which must be materialized as
    a column *before* aggregation.
    """
    if isinstance(ir, Call):
        if ir.is_aggregate:
            if ir.args and not isinstance(ir.args[0], FieldRef):
                pre_name = f"__pre_{next(counter)}__"
                pre[pre_name] = Expr(ir.args[0])
                agg_call = Call(
                    ir.function,
                    (FieldRef(pre_name), *ir.args[1:]),
                    ir.kwargs,
                    True,
                )
            else:
                agg_call = ir
            out_name = f"__agg_{next(counter)}__"
            leaves.append((out_name, agg_call))
            return FieldRef(out_name)
    from pandas.lazy.expr_props import with_child_nodes

    # every operand, keyword ones too (a case_when's branches)
    return with_child_nodes(
        ir, lambda child: _extract_agg_leaves(child, counter, leaves, pre)
    )


class LazyRolling:
    """A rolling time window awaiting its statistics (``LazyDataFrame.rolling``)."""

    def __init__(
        self,
        frame: LazyDataFrame,
        index_column: str,
        period: str | None,
        by: tuple[str, ...],
        closed: RollingClosed,
        between: tuple[str | None, str | None] | None,
    ) -> None:
        self._frame = frame
        self._index_column = index_column
        self._period = period
        self._by = by
        self._closed = closed
        self._between = between

    def agg(self, *aggs: Expr) -> LazyDataFrame:
        """
        Statistics over each row's window.

        Parameters
        ----------
        *aggs : Expr
            A statistic of a column each, named:
            ``col("v").sum().alias("total")``.

        Returns
        -------
        LazyDataFrame
            The ``by`` columns, the time column and one column per statistic.
        """
        if not aggs:
            raise ValueError("agg() requires at least one aggregation")
        taken = {*self._by, self._index_column}
        specs: list[AggSpec] = []
        for expr in aggs:
            node = expr._ir
            name = extract_output_name(expr)
            node = unaliased(node)
            if not (
                isinstance(node, Call)
                and node.is_aggregate
                and node.function in ROLLING_FUNCTIONS
                and len(node.args) == 1
                and isinstance(node.args[0], FieldRef)
                and node.kwargs in ({}, {"ddof": 1})
            ):
                raise NotImplementedError(
                    "rolling().agg() takes statistics of a column "
                    f"({sorted(ROLLING_FUNCTIONS)}), got {expr!r}"
                )
            column = node.args[0].name
            if column not in self._frame.columns:
                raise KeyError(f"rolling: no column {column!r}")
            dtype = self._frame._schema.fields[column].to_pandas_dtype()
            if dtype.kind not in "iufb":
                raise TypeError(
                    f"rolling: {node.function} of {column!r} ({dtype}) is not "
                    "a statistic of numbers"
                )
            if name in taken:
                raise ValueError(f"rolling: duplicate output name {name!r}")
            taken.add(name)
            specs.append((name, column, node.function))
        spec = TimeRollingSpec(
            index_column=self._index_column,
            period=self._period,
            aggregates=tuple(specs),
            by=self._by,
            closed=self._closed,
            between=self._between,
        )
        new_plan = TimeRolling(self._frame._plan, spec)
        return LazyDataFrame(new_plan, new_plan.resolve_schema())


class LazyGroupBy:
    """
    Grouped LazyDataFrame for aggregation operations.

    This class is returned by LazyDataFrame.group_by() and provides
    the agg() method for specifying aggregation expressions.

    Examples
    --------
    >>> from pandas.lazy import col
    >>> ldf.group_by("category").agg(col("value").sum().alias("total"))
    """

    __slots__ = ("_group_by", "_plan", "_schema")

    def __init__(
        self,
        plan: LogicalPlan,
        group_by: tuple[Expr, ...],
        schema: Schema,
    ) -> None:
        self._plan = plan
        self._group_by = group_by
        self._schema = schema

    def _materialize_computed_keys(self) -> Any:
        """Return ``(base_plan, group_by, schema)`` with any computed group key
        projected into a real column so both engines can group by name.

        A bare column key needs nothing; a computed key (e.g.
        ``(col("a") % 2).alias("parity")``) must exist as a column first, or the
        physical group-by kernel looks up a name the input never materialized.
        """
        if all(_is_bare_group_key(g) for g in self._group_by):
            return self._plan, self._group_by, self._schema

        key_exprs = tuple(
            Expr(Alias(g._ir.arg if isinstance(g._ir, Alias) else g._ir, name))
            for g in self._group_by
            for name in (extract_output_name(g),)
            if not _is_bare_group_key(g)
        )
        passthrough = tuple(col(c) for c in self._schema.names)
        base_plan = Project(self._plan, passthrough + key_exprs)
        group_by = tuple(col(extract_output_name(g)) for g in self._group_by)
        return base_plan, group_by, base_plan.resolve_schema()

    def agg(self, *exprs: Expr, **named: Expr) -> LazyDataFrame:
        """
        Specify aggregation expressions.

        Parameters
        ----------
        *exprs : Expr
            Aggregation expressions. Each expression should be an
            aggregation (sum, mean, etc.) with an alias for the output
            column name.

        Returns
        -------
        LazyDataFrame
            A LazyDataFrame with the aggregation results.

        Examples
        --------
        >>> from pandas.lazy import col
        >>> ldf.group_by("category").agg(
        ...     col("value").sum().alias("total"),
        ...     col("value").mean().alias("average"),
        ... )
        """

        exprs = given_exprs(exprs, named)
        if not exprs:
            raise ValueError("agg() requires at least one expression")
        for e in exprs:
            if not isinstance(e, Expr):
                raise TypeError(
                    f"Expected Expr, got {type(e).__name__}. "
                    f"Use col('name').sum().alias('result_name')."
                )

        # Materialize computed group keys (e.g. (col("a") % 2).alias("parity"))
        # into real columns via a pre-projection, then group by their names.
        base_plan, group_by, schema = self._materialize_computed_keys()

        # Fast path: every expression is an aggregate over bare columns - the
        # Aggregate node handles it directly.
        if all(_is_trivial_agg(e._ir) for e in exprs):
            new_plan = Aggregate(base_plan, group_by, exprs)
            return LazyDataFrame(new_plan, new_plan.resolve_schema())

        # Otherwise some expression applies arithmetic *over* aggregates
        # (e.g. max(v1) - min(v2), or a composed correlation), or aggregates a
        # computed expression (sum(x * y)). Decompose into the standard
        # pre-project -> aggregate -> post-project pipeline, reusing existing
        # nodes: materialize computed aggregate inputs, aggregate the leaves,
        # then evaluate the surrounding expression on the grouped result.
        # numbers for the helper columns ``__pre_N__`` / ``__agg_N__`` of
        # the decomposition, skipping any an input column, key or output
        # already has as its label
        taken = {
            *schema.names,
            *(extract_output_name(g) for g in group_by),
            *(extract_output_name(e) for e in exprs),
        }
        counter = (
            i
            for i in count()
            if f"__pre_{i}__" not in taken and f"__agg_{i}__" not in taken
        )
        pre: dict[str, Expr] = {}
        leaf_exprs: list[Expr] = []
        post_exprs: list[Expr] = []
        for e in exprs:
            name = extract_output_name(e)
            base = e._ir.arg if isinstance(e._ir, Alias) else e._ir
            if not _expr_contains_aggregate(base):
                raise ValueError(f"agg() expression {name!r} contains no aggregation")
            leaves: list[tuple[str, Call]] = []
            rewritten = _extract_agg_leaves(base, counter, leaves, pre)
            for leaf_name, leaf_call in leaves:
                leaf_exprs.append(Expr(Alias(leaf_call, leaf_name)))
            post_exprs.append(Expr(Alias(rewritten, name)))

        source = base_plan
        if pre:
            # Pass through every input column (group keys + aggregate inputs)
            # and add the computed columns the leaf aggregates consume.
            pre_exprs = tuple(col(c) for c in schema.names) + tuple(
                Expr(Alias(expr._ir, pre_name)) for pre_name, expr in pre.items()
            )
            source = Project(base_plan, pre_exprs)

        agg_node = Aggregate(source, group_by, tuple(leaf_exprs))
        group_cols = tuple(col(extract_output_name(g)) for g in group_by)
        projected = Project(agg_node, group_cols + tuple(post_exprs))
        return LazyDataFrame(projected, projected.resolve_schema())

    def head(self, n: int = 5) -> LazyDataFrame:
        """
        Keep the first ``n`` rows of each group, preserving input order.

        Combined with a preceding ``sort`` this expresses "top-k rows per
        group" without list columns or an explode step - e.g. the two largest
        ``value`` rows per ``key``:

        >>> ldf.sort("value", descending=True).group_by("key").head(2)
        """
        # Materialize computed group keys so both engines can group by name
        # (the physical kernel otherwise looks up an unmaterialized key).
        base_plan, group_by, _ = self._materialize_computed_keys()
        new_plan = GroupByHead(base_plan, group_by, _row_count("n", n))
        return LazyDataFrame(new_plan, new_plan.resolve_schema())

    def __repr__(self) -> str:

        try:
            group_names = [extract_output_name(e) for e in self._group_by]
        except ValueError:
            group_names = [repr(e) for e in self._group_by]
        return f"LazyGroupBy(by={group_names})"


def concat(dfs: list[LazyDataFrame] | tuple[LazyDataFrame, ...]) -> LazyDataFrame:
    """
    Concatenate multiple LazyDataFrames vertically (union all).

    This creates a lazy Concat plan node that will stream batches
    from each input sequentially during execution.

    Parameters
    ----------
    dfs : list of LazyDataFrame or tuple of LazyDataFrame
        The LazyDataFrames to concatenate. All must have compatible schemas
        (same column names).

    Returns
    -------
    LazyDataFrame
        A new LazyDataFrame representing the concatenation of all inputs.

    Raises
    ------
    ValueError
        If the inputs do not all have the same column names, or if
        ``dfs`` is empty.
    TypeError
        If any input is not a LazyDataFrame.

    Examples
    --------
    >>> import pandas as pd
    >>> df1 = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    >>> df2 = pd.DataFrame({"a": [5, 6], "b": [7, 8]})
    >>> from pandas.lazy import concat
    >>> lf = concat([df1.lazy(), df2.lazy()])
    >>> result = lf.collect()
    >>> result
       a  b
    0  1  3
    1  2  4
    2  5  7
    3  6  8

    Works with Parquet scans for multi-file processing:

    >>> from pandas.lazy import scan, concat
    >>> lf1 = scan("data/part1.parquet")
    >>> lf2 = scan("data/part2.parquet")
    >>> combined = concat([lf1, lf2])
    >>> result = combined.filter(col("value") > 100).collect()
    """

    if not dfs:
        raise ValueError("concat requires at least one LazyDataFrame")

    if not all(isinstance(df, LazyDataFrame) for df in dfs):
        raise TypeError("All inputs to concat must be LazyDataFrame instances")

    plans = tuple(df._plan for df in dfs)
    concat_plan = Concat(plans)
    # Use schema from first input (all should be compatible)
    schema = concat_plan.resolve_schema()
    return LazyDataFrame(concat_plan, schema)
