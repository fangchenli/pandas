"""
The default evaluator's plan interpreter.

``LazyDataFrame.collect()`` without the physical planner walks the logical
plan here, one pandas operation per node (expressions go through
``pandas.lazy.eval.Evaluator``). The physical engine does not use this
module; its calls that have no kernel run single expressions through the
same ``Evaluator``.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas._libs import lib

from pandas.lazy.backends.asof import asof_join_in_pandas
from pandas.lazy.backends.convert import (
    needs_room_for_missing,
    planned_numpy_scalar,
    scalar_column,
)
from pandas.lazy.backends.grouped import (
    NamedAggregates,
    Quantiles,
    grouped_in_pandas,
    one_zero,
    quantile_arguments,
)
from pandas.lazy.backends.numpy.join import members_in_pandas
from pandas.lazy.backends.rolling_time import rolling_in_pandas
from pandas.lazy.eval import (
    Evaluator,
    in_zone,
)
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
)
from pandas.lazy.naming import (
    extract_output_name,
    fresh_name,
    fresh_names,
)
from pandas.lazy.plan import (
    Aggregate,
    AsofJoin,
    Concat,
    DataFrameSource,
    Distinct,
    Filter,
    GroupByHead,
    Join,
    Limit,
    LogicalPlan,
    Project,
    ResetIndex,
    SetIndex,
    Sort,
    TimeRolling,
    TopK,
)
from pandas.lazy.type_inference import zone_of_type

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas import DataFrame
    from pandas.lazy.types import Schema


def evaluate_plan(
    plan: LogicalPlan,
    *,
    preserve_index: bool = False,
    keys_as_columns: frozenset[int] = frozenset(),
) -> DataFrame:
    """
    The plan's result, computed with pandas operations.

    An explicit ``set_index`` is always kept; otherwise ``preserve_index``
    keeps the source's index labels and the default is a RangeIndex (as the
    physical planner returns).
    """
    interpreter = _PlanInterpreter(preserve_index, keys_as_columns)
    result = interpreter.evaluate(plan)
    if not interpreter.user_set_index and not preserve_index:
        result = result.reset_index(drop=True)
    if len(result) == 0:
        result = _empty_as_planned(result, plan.resolve_schema())
    return result


def _empty_as_planned(result: DataFrame, schema: Schema) -> DataFrame:
    """A result with no rows in the plan's types: a value computed from no
    rows (the ``min`` of an empty integer column is NaN, a ``last`` None)
    changes a type only through its values."""
    changed = {}
    for name in result.columns:
        planned = schema.fields.get(name)
        if planned is None or planned.categorical is not None:
            continue
        try:
            target = planned.to_pandas_dtype()
        except (TypeError, ValueError):
            continue
        if result[name].dtype != target:
            try:
                changed[name] = result[name].astype(target)
            except (TypeError, ValueError):
                continue
    if not changed:
        return result
    result = result.copy(deep=False)
    for name, column in changed.items():
        result[name] = column
    return result


class _PlanInterpreter:
    """One evaluation of a logical plan."""

    def __init__(
        self, preserve_index: bool, keys_as_columns: frozenset[int] = frozenset()
    ) -> None:
        self.preserve_index = preserve_index
        # ids of the Aggregate nodes whose keys stay columns when the index
        # is preserved (pandas/lazy/index_keys.py)
        self.keys_as_columns = keys_as_columns
        # whether the plan's last index operation was an explicit set_index
        # (mirrors ExecutionContext.user_set_index in the physical planner)
        self.user_set_index = False

    def evaluate(self, plan: LogicalPlan) -> DataFrame:
        for kind, rule in _NODE_RULES.items():
            if isinstance(plan, kind):
                return rule(self, plan)
        raise NotImplementedError(f"Unknown plan type: {type(plan)}")

    def _source(self, plan: DataFrameSource) -> DataFrame:
        return plan.frame().copy()

    def _project(self, plan: Project) -> DataFrame:
        from pandas import (
            DataFrame as PdDataFrame,
            Series,
        )

        input_df = self.evaluate(plan.input)
        evaluator = Evaluator(input_df)
        fields = plan.resolve_schema().fields
        result = {}
        for expr in plan.exprs:
            name = extract_output_name(expr)
            value = evaluator.evaluate(expr._ir)
            if isinstance(value, Series) and not value.index.equals(input_df.index):
                # Expression results are positional; realign to the input
                # index so DataFrame construction does not misalign rows
                # (e.g. row_index on non-RangeIndex).
                value = value.set_axis(input_df.index)
            elif lib.is_scalar(value):
                # a whole-column aggregate keeps its column's storage
                planned = fields.get(name)
                column = scalar_column(value, len(input_df), planned)
                value = value if column is None else column
                if column is None:
                    value = planned_numpy_scalar(value, planned)
                if isinstance(value, (np.datetime64, np.timedelta64)):
                    # pandas broadcasts a NaT scalar in nanoseconds,
                    # whatever its unit
                    value = np.full(len(input_df), value)
            result[name] = value
        # Pass the input index explicitly so all-scalar projections
        # broadcast to the input length instead of raising.
        return PdDataFrame(result, index=input_df.index)

    def _filter(self, plan: Filter) -> DataFrame:
        input_df = self.evaluate(plan.input)
        mask = Evaluator(input_df).evaluate(plan.predicate._ir)
        # a scalar mask: lit(True) or lit(False)
        if isinstance(mask, (bool, np.bool_)):
            return input_df.copy() if mask else input_df.iloc[:0].copy()
        # Keep the input index labels; the final index policy (RangeIndex
        # vs preserved) is applied once at the end.
        return input_df.loc[mask]

    def _aggregate(self, plan: Aggregate) -> DataFrame:
        return _evaluate_aggregate(
            self.evaluate(plan.input),
            plan,
            preserve_index=self.preserve_index and id(plan) not in self.keys_as_columns,
        )

    def _sort(self, plan: Sort) -> DataFrame:
        return _evaluate_sort(self.evaluate(plan.input), plan)

    def _limit(self, plan: Limit) -> DataFrame:
        return _evaluate_limit(self.evaluate(plan.input), plan)

    def _distinct(self, plan: Distinct) -> DataFrame:
        return _evaluate_distinct(self.evaluate(plan.input), plan)

    def _topk(self, plan: TopK) -> DataFrame:
        return _evaluate_topk(self.evaluate(plan.input), plan)

    def _join(self, plan: Join) -> DataFrame:
        left = self.evaluate(plan.left)
        right = self.evaluate(plan.right)
        return _evaluate_join(left, right, plan, preserve_index=self.preserve_index)

    def _asof_join(self, plan: AsofJoin) -> DataFrame:
        left = self.evaluate(plan.left)
        right = self.evaluate(plan.right)
        planned = {
            name: field.to_pandas_dtype()
            for name, field in plan.resolve_schema().fields.items()
        }
        return asof_join_in_pandas(left, right, plan.spec, planned)

    def _time_rolling(self, plan: TimeRolling) -> DataFrame:
        planned = {
            name: field.to_pandas_dtype()
            for name, field in plan.resolve_schema().fields.items()
        }
        return rolling_in_pandas(self.evaluate(plan.input), plan.spec, planned)

    def _concat(self, plan: Concat) -> DataFrame:
        import pandas as pd

        frames = [self.evaluate(part) for part in plan.inputs]
        fields = plan.resolve_schema().fields
        for name, dtype in fields.items():
            zone = zone_of_type(dtype)
            if zone is not None:
                # (eager makes objects of times in different zones)
                frames = [
                    f.assign(**{name: in_zone(f[name], zone)}) if name in f else f
                    for f in frames
                ]
        result = pd.concat(frames, ignore_index=not self.preserve_index)
        # categoricals of different categories become one plain column,
        # which eager types from the values (int64 without a missing one)
        for name in result.columns:
            if name in fields and needs_room_for_missing(
                result[name].dtype, fields[name]
            ):
                result[name] = result[name].astype(fields[name].to_pandas_dtype())
        return result

    def _set_index(self, plan: SetIndex) -> DataFrame:
        input_df = self.evaluate(plan.input)
        self.user_set_index = True
        keys = list(plan.keys)
        return input_df.set_index(keys[0] if len(keys) == 1 else keys, drop=plan.drop)

    def _reset_index(self, plan: ResetIndex) -> DataFrame:
        input_df = self.evaluate(plan.input)
        self.user_set_index = False
        return input_df.reset_index(drop=plan.drop)

    def _group_head(self, plan: GroupByHead) -> DataFrame:
        input_df = self.evaluate(plan.input)
        keys = [extract_output_name(g) for g in plan.group_by]
        # sort=False / group_keys=False keeps the original row order and
        # does not add the group keys to the index, so the result stays a
        # plain row selection (matching the physical kernel).
        return input_df.groupby(keys, sort=False, group_keys=False).head(plan.n)


# In the order the nodes were tested before (a node type that subclasses
# another must come first).
_NODE_RULES: dict[type, Callable[[_PlanInterpreter, Any], DataFrame]] = {
    DataFrameSource: _PlanInterpreter._source,
    Project: _PlanInterpreter._project,
    Filter: _PlanInterpreter._filter,
    Aggregate: _PlanInterpreter._aggregate,
    Sort: _PlanInterpreter._sort,
    Limit: _PlanInterpreter._limit,
    Distinct: _PlanInterpreter._distinct,
    Join: _PlanInterpreter._join,
    Concat: _PlanInterpreter._concat,
    TopK: _PlanInterpreter._topk,
    SetIndex: _PlanInterpreter._set_index,
    ResetIndex: _PlanInterpreter._reset_index,
    GroupByHead: _PlanInterpreter._group_head,
    AsofJoin: _PlanInterpreter._asof_join,
    TimeRolling: _PlanInterpreter._time_rolling,
}


def _evaluate_aggregate(
    df: DataFrame, plan: Aggregate, *, preserve_index: bool = False
) -> DataFrame:
    """
    Evaluate an Aggregate plan node.

    Parameters
    ----------
    df : DataFrame
        The input DataFrame.
    plan : Aggregate
        The aggregation plan.
    preserve_index : bool, default False
        If True, group keys become the result index instead of columns.

    Returns
    -------
    DataFrame
        The aggregated result.
    """

    # Get group-by column names
    group_names = [extract_output_name(e) for e in plan.group_by]

    if not group_names:
        # Global aggregation (no group-by)
        evaluator = Evaluator(df)
        fields = plan.resolve_schema().fields
        result: dict[str, Any] = {}
        for expr in plan.agg_exprs:
            name = extract_output_name(expr)
            value = evaluator.evaluate(expr._ir)
            # one row, in the planned masked or Arrow storage (a reduction
            # hands back a scalar, which alone would make a NumPy column)
            field = fields.get(name)
            column = scalar_column(value, 1, field)
            if column is None:
                result[name] = [planned_numpy_scalar(value, field)]
            else:
                result[name] = column
        import pandas as pd

        return pd.DataFrame(result)

    # Group-by aggregation using pandas native groupby for performance
    # Build aggregation spec: {input_col: [(pandas_func, output_name), ...]}
    agg_spec: dict[str, list[tuple[str | Callable[..., Any], str]]] = {}
    result_names: list[tuple[str, str]] = []  # (input_col, output_name)
    quantiles: Quantiles = {}

    for expr in plan.agg_exprs:
        output_name = extract_output_name(expr)
        ir = expr._ir

        # Unwrap Alias if present
        if isinstance(ir, Alias):
            ir = ir.arg

        if isinstance(ir, Call) and ir.is_aggregate:
            # Get the column being aggregated
            if ir.args and isinstance(ir.args[0], FieldRef):
                col_name = ir.args[0].name
            else:
                raise ValueError(f"Aggregation must be on a column, got: {ir.args[0]}")

            # Map function name to pandas agg function
            func_map = {
                "sum": "sum",
                "mean": "mean",
                "min": "min",
                "max": "max",
                "count": "count",
                "std": "std",
                "var": "var",
                "first": "first",
                "last": "last",
                "n_unique": "nunique",
                "median": "median",
                "any": "any",
                "all": "all",
                "product": "prod",
            }

            if ir.function == "quantile":
                quantiles[output_name] = (col_name, *quantile_arguments(ir))
                result_names.append((col_name, output_name))
                continue
            if ir.function not in func_map:
                raise NotImplementedError(
                    f"Aggregation function not supported: {ir.function}"
                )

            pandas_func: str | Callable[..., Any] = func_map[ir.function]

            # Handle ddof for std/var
            if ir.function in ("std", "var") and ir.kwargs.get("ddof", 1) != 1:
                ddof = ir.kwargs["ddof"]
                # Use lambda to capture ddof
                if ir.function == "std":
                    pandas_func = lambda x, d=ddof: x.std(ddof=d)
                else:
                    pandas_func = lambda x, d=ddof: x.var(ddof=d)

            if col_name not in agg_spec:
                agg_spec[col_name] = []
            agg_spec[col_name].append((pandas_func, output_name))
            result_names.append((col_name, output_name))
        else:
            raise ValueError(f"Expected aggregation expression, got: {ir}")

    # Use pandas named aggregation for clean output names
    # Format: output_name=(col, func)
    named_agg: NamedAggregates = {}
    for col_name, aggs in agg_spec.items():
        for pandas_func, output_name in aggs:
            named_agg[output_name] = (col_name, pandas_func)

    # Perform the aggregation with named output columns
    planned = {
        name: field.to_pandas_dtype()
        for name, field in plan.resolve_schema().fields.items()
    }
    aggregated = grouped_in_pandas(df, group_names, named_agg, quantiles, planned)
    for name, field in plan.resolve_schema().fields.items():
        # any / all of an Arrow duration: pandas hands back a NumPy bool
        if (
            name in named_agg
            and field.arrow_type is not None
            and aggregated[name].dtype == bool
        ):
            aggregated[name] = aggregated[name].astype(field.to_pandas_dtype())

    if preserve_index:
        # Group keys become the index (pandas-style, matches physical planner)
        return aggregated[[name for _, name in result_names]]

    # Reset index to get group columns as regular columns
    aggregated = aggregated.reset_index()

    # Ensure correct column order
    ordered_cols = group_names + [name for _, name in result_names]
    return aggregated[ordered_cols]


def _evaluate_sort(df: DataFrame, plan: Sort) -> DataFrame:
    """
    Evaluate a Sort plan node.

    Parameters
    ----------
    df : DataFrame
        The input DataFrame.
    plan : Sort
        The sort plan.

    Returns
    -------
    DataFrame
        The sorted result.
    """

    # For simple column references, use column names directly
    # For complex expressions, evaluate them first
    sort_keys = []
    temp_cols = []

    evaluator = Evaluator(df)

    for i, expr in enumerate(plan.by):
        ir = expr._ir
        if isinstance(ir, FieldRef):
            # Simple column reference
            sort_keys.append(ir.name)
        else:
            # Complex expression - evaluate and add as temp column
            temp_name = fresh_name(f"__sort_key_{i}__", set(df.columns))
            df = df.copy()
            df[temp_name] = evaluator.evaluate(ir)
            sort_keys.append(temp_name)
            temp_cols.append(temp_name)

    # Perform sort. Index labels are kept; the final index policy is
    # applied once at the end of _collect_eager.
    ascending = [not d for d in plan.descending]
    # kind="stable" so tie order matches the physical engine, whose
    # NumPy and Arrow sort paths are both stable
    # (key: -0.0 is 0.0 in an Arrow float key; eager's multi-key sort of
    # one holding both raises "Categorical categories must be unique")
    result = df.sort_values(
        by=sort_keys, ascending=ascending, kind="stable", key=one_zero
    )

    # Remove temporary columns
    if temp_cols:
        result = result.drop(columns=temp_cols)

    return result


def _evaluate_limit(df: DataFrame, plan: Limit) -> DataFrame:
    """
    Evaluate a Limit plan node.

    Parameters
    ----------
    df : DataFrame
        The input DataFrame.
    plan : Limit
        The limit plan.

    Returns
    -------
    DataFrame
        The limited result.
    """
    if plan.offset == -1:
        # Tail operation
        return df.tail(plan.n)
    elif plan.offset > 0:
        # Skip + limit
        return df.iloc[plan.offset : plan.offset + plan.n]
    else:
        # Simple head/limit
        return df.head(plan.n)


def _evaluate_distinct(df: DataFrame, plan: Distinct) -> DataFrame:
    """
    Evaluate a Distinct plan node.

    Parameters
    ----------
    df : DataFrame
        The input DataFrame.
    plan : Distinct
        The distinct plan.

    Returns
    -------
    DataFrame
        The deduplicated result.
    """
    subset = list(plan.subset) if plan.subset else list(df.columns)
    # -0.0 and 0.0 are one value on every storage: eager's multi-column
    # drop_duplicates tells them apart in an Arrow float column
    zeros = {c: one_zero(df[c]) for c in subset}
    read = {c: z for c, z in zeros.items() if z is not df[c]}
    if not read:
        return df.drop_duplicates(subset=plan.subset or None)
    return df[~df.assign(**read).duplicated(subset=subset)]


def _evaluate_topk(df: DataFrame, plan: TopK) -> DataFrame:
    """
    Evaluate a TopK plan node.

    TopK is an optimization of Sort + Limit that uses nsmallest/nlargest
    for efficient partial sorting when k is small relative to n.

    Parameters
    ----------
    df : DataFrame
        The input DataFrame.
    plan : TopK
        The TopK plan.

    Returns
    -------
    DataFrame
        The top K rows by sort criteria.
    """

    # For simple column references, use column names directly
    # For complex expressions, evaluate them first
    sort_keys = []
    temp_cols = []

    evaluator = Evaluator(df)

    for i, expr in enumerate(plan.by):
        ir = expr._ir
        if isinstance(ir, FieldRef):
            # Simple column reference
            sort_keys.append(ir.name)
        else:
            # Complex expression - evaluate and add as temp column
            temp_name = fresh_name(f"__sort_key_{i}__", set(df.columns))
            df = df.copy()
            df[temp_name] = evaluator.evaluate(ir)
            sort_keys.append(temp_name)
            temp_cols.append(temp_name)

    # Use nlargest/nsmallest for efficiency when possible
    # This is more efficient than full sort + head for small k
    k = min(plan.k, len(df))

    if k == 0:
        # Return empty DataFrame with same columns
        result = df.head(0)
    elif len(sort_keys) == 1 and len(plan.descending) == 1:
        # Single sort key - can use nlargest/nsmallest
        key = sort_keys[0]
        if plan.descending[0]:
            result = df.nlargest(k, key)
        else:
            result = df.nsmallest(k, key)
    else:
        # Multiple keys or mixed directions - fall back to sort + head
        ascending = [not d for d in plan.descending]
        result = df.sort_values(
            by=sort_keys, ascending=ascending, kind="stable", key=one_zero
        ).head(k)

    # Remove temporary columns
    if temp_cols:
        result = result.drop(columns=temp_cols)

    return result


def _evaluate_join(
    left_df: DataFrame, right_df: DataFrame, plan: Join, *, preserve_index: bool = False
) -> DataFrame:
    """
    Evaluate a Join plan node.

    Parameters
    ----------
    left_df : DataFrame
        The left input DataFrame.
    right_df : DataFrame
        The right input DataFrame.
    plan : Join
        The join plan.
    preserve_index : bool, default False
        If True, the left side's index is carried through the join
        (matching the physical planner).

    Returns
    -------
    DataFrame
        The joined result.
    """
    index_cols: list[str] = []
    index_names: list[str] = []
    if preserve_index:
        # pd.merge discards the index, so carry the left index through
        # the merge as temporary columns and restore it afterwards.
        index_names = list(left_df.index.names)
        index_cols = fresh_names(
            [f"__left_index_{i}__" for i in range(left_df.index.nlevels)],
            {*map(str, left_df.columns), *map(str, right_df.columns)},
        )
        left_df = left_df.copy()
        for i, tmp_name in enumerate(index_cols):
            left_df[tmp_name] = left_df.index._get_level_values(i)

    if plan.how == "semi" or plan.how == "anti":  # noqa: PLR1714 (narrows the type)
        # the left rows with (semi) / without (anti) a match, left columns
        # only; pd.merge has no such join, so test key membership
        left_keys = list(plan.on if plan.on is not None else plan.left_on or ())
        right_keys = list(plan.on if plan.on is not None else plan.right_on or ())
        member = members_in_pandas(
            [left_df[key] for key in left_keys], [right_df[key] for key in right_keys]
        )
        keep = member if plan.how == "semi" else ~member
        result = left_df[keep].reset_index(drop=True)
    elif plan.on is not None:
        # Same column name(s) in both DataFrames
        result = left_df.merge(
            right_df,
            on=list(plan.on),
            how=plan.how,
            suffixes=plan.suffix,
        )
    elif plan.left_on is not None and plan.right_on is not None:
        # Different column names
        result = left_df.merge(
            right_df,
            left_on=list(plan.left_on),
            right_on=list(plan.right_on),
            how=plan.how,
            suffixes=plan.suffix,
        )
    elif plan.how == "cross":
        # Cross join
        result = left_df.merge(right_df, how="cross", suffixes=plan.suffix)
    else:
        raise ValueError("Invalid join parameters")

    if plan.how in ("left", "right", "outer"):
        fields = plan.resolve_schema().fields
        for name in result.columns:
            if name in fields and needs_room_for_missing(
                result[name].dtype, fields[name]
            ):
                result[name] = result[name].astype(fields[name].to_pandas_dtype())

    if preserve_index:
        from pandas import (
            Index,
            MultiIndex,
        )

        if len(index_cols) == 1:
            # (the values, not the Series: a name of None would take the
            # Series' temporary name)
            result.index = Index(result[index_cols[0]].array, name=index_names[0])
        else:
            result.index = MultiIndex.from_arrays(
                [result[c] for c in index_cols], names=index_names
            )
        result = result.drop(columns=index_cols)
        return result

    return result.reset_index(drop=True)
