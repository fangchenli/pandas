"""
Expression evaluation for lazy pandas.

This module provides the Evaluator class that executes IR nodes
against pandas DataFrames.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas import (
        DataFrame,
        Series,
    )
    from pandas.lazy.ir import (
        Call,
        IRNode,
    )


def _convert_series_to_nullable(series: Series, original_dtype: Any = None) -> Any:
    """
    Convert a Series with NaN to nullable dtype (using pd.NA).

    This ensures operations like lag/lead that introduce null values
    use pd.NA instead of np.nan, preserving the original dtype category
    (integer stays integer, float stays float).

    Parameters
    ----------
    series : Series
        The input Series, typically from a shift operation.
    original_dtype : dtype, optional
        The original dtype before the operation that introduced NaN.
        If provided, uses this to determine the appropriate nullable type.

    Returns
    -------
    Series
        Series with nullable dtype if it contains NaN values.
    """
    import pandas as pd

    if not series.isna().any():
        return series

    # Determine the appropriate nullable dtype
    if original_dtype is not None:
        # Use the original dtype to pick the right nullable variant
        if original_dtype.kind == "i":  # signed integer
            # Map to appropriate nullable int dtype
            if original_dtype == np.dtype("int8"):
                return pd.array(series, dtype=pd.Int8Dtype())
            elif original_dtype == np.dtype("int16"):
                return pd.array(series, dtype=pd.Int16Dtype())
            elif original_dtype == np.dtype("int32"):
                return pd.array(series, dtype=pd.Int32Dtype())
            else:  # int64 or default
                return pd.array(series, dtype=pd.Int64Dtype())
        elif original_dtype.kind == "u":  # unsigned integer
            if original_dtype == np.dtype("uint8"):
                return pd.array(series, dtype=pd.UInt8Dtype())
            elif original_dtype == np.dtype("uint16"):
                return pd.array(series, dtype=pd.UInt16Dtype())
            elif original_dtype == np.dtype("uint32"):
                return pd.array(series, dtype=pd.UInt32Dtype())
            else:  # uint64 or default
                return pd.array(series, dtype=pd.UInt64Dtype())
        elif original_dtype.kind == "f":  # float
            if original_dtype == np.dtype("float32"):
                return pd.array(series, dtype=pd.Float32Dtype())
            else:  # float64 or default
                return pd.array(series, dtype=pd.Float64Dtype())

    # Fallback: if series is float (due to NaN promotion), use Float64
    if series.dtype.kind == "f":
        return pd.array(series, dtype=pd.Float64Dtype())

    return series


class Evaluator:
    """
    Evaluates IR expressions against a DataFrame context.

    The evaluator takes an IR node and a DataFrame, and produces
    the result (Series or scalar) by recursively evaluating the
    expression tree.
    """

    def __init__(self, df: DataFrame) -> None:
        """
        Initialize evaluator with a DataFrame context.

        Parameters
        ----------
        df : DataFrame
            The DataFrame to evaluate expressions against.
        """
        self._df = df

    def evaluate(self, node: IRNode) -> Series | Any:
        """
        Evaluate an IR node and return the result.

        Parameters
        ----------
        node : IRNode
            The IR node to evaluate.

        Returns
        -------
        Series or scalar
            The result of the evaluation.
        """
        from pandas.lazy.ir import (
            Alias,
            Call,
            Cast,
            FieldRef,
            Literal,
        )

        if isinstance(node, FieldRef):
            return self._df[node.name]

        elif isinstance(node, Literal):
            return node.value

        elif isinstance(node, Alias):
            # Alias just wraps an expression, evaluate the inner
            return self.evaluate(node.arg)

        elif isinstance(node, Call):
            return self._evaluate_call(node)

        elif isinstance(node, Cast):
            result = self.evaluate(node.arg)
            return result.astype(node.target_dtype)

        else:
            raise NotImplementedError(f"Unknown IR node type: {type(node)}")

    def _evaluate_call(self, node: Any) -> Any:
        """Evaluate a Call node."""
        args = [self.evaluate(arg) for arg in node.args]
        rule = _CALLS.get(node.function)
        if rule is None:
            raise NotImplementedError(f"Function not implemented: {node.function}")
        return rule(self, node, args)

    def _evaluate_case_when(self, node: Any) -> Any:
        """Evaluate a case_when (when/then/otherwise) expression."""

        cases = node.kwargs.get("cases", ())
        otherwise_node = node.kwargs.get("otherwise")

        # Evaluate the otherwise value first to get the base result
        otherwise_value = self.evaluate(otherwise_node)

        # If otherwise is a scalar, we need to broadcast it
        from pandas import Series

        if not hasattr(otherwise_value, "__len__") or isinstance(otherwise_value, str):
            result = Series([otherwise_value] * len(self._df), index=self._df.index)
        else:
            result = otherwise_value.copy()

        # Apply cases in reverse order (last case has lowest priority)
        for condition_node, value_node in reversed(cases):
            condition = self.evaluate(condition_node)
            # A null in the condition must fall through to the otherwise branch
            # (treat NA as False), matching pandas/physical when/then semantics;
            # otherwise Series.mask/where would propagate or mistreat the NA.
            if hasattr(condition, "fillna"):
                condition = condition.fillna(False).astype(bool)
            value = self.evaluate(value_node)

            # Use np.where or Series.where to apply the condition
            if hasattr(value, "__len__") and not isinstance(value, str):
                # value is a Series
                result = result.where(~condition, value)
            else:
                # value is a scalar
                result = result.mask(condition, value)

        return result

    def _evaluate_window(self, node: Any) -> Any:
        """Evaluate a window function (aggregation with .over())."""
        from pandas import Series
        from pandas.lazy.ir import (
            Call,
            FieldRef,
        )

        inner_node = node.args[0]
        partition_by = node.kwargs.get("partition_by", ())

        # Get the inner function to apply
        if not isinstance(inner_node, Call):
            raise ValueError("Window function requires an aggregation or window op")

        func_name = inner_node.function

        # Evaluate the column we're aggregating
        col_series: Any
        if inner_node.args:
            col_series = self.evaluate(inner_node.args[0])
        else:
            # For row_number, we don't have a column
            col_series = None

        # No partition - global window
        if not partition_by:
            if func_name in {"sum", "mean", "min", "max", "count", "std", "var"}:
                agg_value = getattr(col_series, func_name)()
                return Series([agg_value] * len(self._df), index=self._df.index)
            elif func_name == "rank":
                return col_series.rank(method="min")
            elif func_name == "dense_rank":
                return col_series.rank(method="dense")
            elif func_name == "row_number":
                return Series(range(1, len(self._df) + 1), index=self._df.index)
            elif func_name == "lag":
                n = inner_node.kwargs.get("n", 1)
                default_node = inner_node.kwargs.get("default")
                original_dtype = col_series.dtype
                result = col_series.shift(n)
                if default_node is not None:
                    default_val = self.evaluate(default_node)
                    result = result.fillna(default_val)
                else:
                    result = _convert_series_to_nullable(result, original_dtype)
                return result
            elif func_name == "lead":
                n = inner_node.kwargs.get("n", 1)
                default_node = inner_node.kwargs.get("default")
                original_dtype = col_series.dtype
                result = col_series.shift(-n)
                if default_node is not None:
                    default_val = self.evaluate(default_node)
                    result = result.fillna(default_val)
                else:
                    result = _convert_series_to_nullable(result, original_dtype)
                return result
            elif func_name == "cum_sum":
                return col_series.cumsum()
            elif func_name == "cum_min":
                return col_series.cummin()
            elif func_name == "cum_max":
                return col_series.cummax()
            elif func_name == "cum_mean":
                from pandas import Series

                cumsum = col_series.cumsum()
                counts = Series(range(1, len(col_series) + 1), index=col_series.index)
                return cumsum / counts
            elif func_name == "cum_prod":
                return col_series.cumprod()
            else:
                raise NotImplementedError(f"Window function not supported: {func_name}")

        # With partitions - group by then transform
        partition_cols: list[Any] = []
        for p in partition_by:
            if isinstance(p, FieldRef):
                partition_cols.append(p.name)
            else:
                # Evaluate the expression
                partition_cols.append(self.evaluate(p))

        grouped = self._df.groupby(partition_cols, sort=False)

        if func_name in {"sum", "mean", "min", "max", "count", "std", "var"}:
            # Use transform to broadcast aggregate back to each row
            col_name = None
            if isinstance(inner_node.args[0], FieldRef):
                col_name = inner_node.args[0].name

            if col_name:
                return grouped[col_name].transform(func_name)  # type: ignore[no-untyped-call]
            else:
                # If it's a computed column, we need a different approach
                return col_series.groupby(
                    [self._df[c] if isinstance(c, str) else c for c in partition_cols],
                    sort=False,
                ).transform(func_name)

        elif func_name == "rank":
            col_name = (
                inner_node.args[0].name
                if isinstance(inner_node.args[0], FieldRef)
                else None
            )
            if col_name:
                return grouped[col_name].rank(method="min")
            return col_series.groupby(
                [self._df[c] if isinstance(c, str) else c for c in partition_cols],
                sort=False,
            ).rank(method="min")

        elif func_name == "dense_rank":
            col_name = (
                inner_node.args[0].name
                if isinstance(inner_node.args[0], FieldRef)
                else None
            )
            if col_name:
                return grouped[col_name].rank(method="dense")
            return col_series.groupby(
                [self._df[c] if isinstance(c, str) else c for c in partition_cols],
                sort=False,
            ).rank(method="dense")

        elif func_name == "row_number":
            # Row number within each group
            return grouped.cumcount() + 1

        elif func_name in {"lag", "lead"}:
            n = inner_node.kwargs.get("n", 1)
            if func_name == "lead":
                n = -n
            default_node = inner_node.kwargs.get("default")
            original_dtype = col_series.dtype

            col_name = (
                inner_node.args[0].name
                if isinstance(inner_node.args[0], FieldRef)
                else None
            )
            if col_name:
                result = grouped[col_name].shift(n)
            else:
                result = col_series.groupby(
                    [self._df[c] if isinstance(c, str) else c for c in partition_cols],
                    sort=False,
                ).shift(n)

            if default_node is not None:
                default_val = self.evaluate(default_node)
                result = result.fillna(default_val)
            else:
                result = _convert_series_to_nullable(result, original_dtype)
            return result

        elif func_name == "cum_sum":
            col_name = (
                inner_node.args[0].name
                if isinstance(inner_node.args[0], FieldRef)
                else None
            )
            if col_name:
                return grouped[col_name].cumsum()
            return col_series.groupby(
                [self._df[c] if isinstance(c, str) else c for c in partition_cols],
                sort=False,
            ).cumsum()

        elif func_name == "cum_min":
            col_name = (
                inner_node.args[0].name
                if isinstance(inner_node.args[0], FieldRef)
                else None
            )
            if col_name:
                return grouped[col_name].cummin()
            return col_series.groupby(
                [self._df[c] if isinstance(c, str) else c for c in partition_cols],
                sort=False,
            ).cummin()

        elif func_name == "cum_max":
            col_name = (
                inner_node.args[0].name
                if isinstance(inner_node.args[0], FieldRef)
                else None
            )
            if col_name:
                return grouped[col_name].cummax()
            return col_series.groupby(
                [self._df[c] if isinstance(c, str) else c for c in partition_cols],
                sort=False,
            ).cummax()

        elif func_name == "cum_mean":
            col_name = (
                inner_node.args[0].name
                if isinstance(inner_node.args[0], FieldRef)
                else None
            )
            if col_name:
                # GroupBy cumulative mean - compute from cumsum and cumcount
                cumsum = grouped[col_name].cumsum()
                cumcount = grouped[col_name].cumcount() + 1
                return cumsum / cumcount
            series_grouped = col_series.groupby(
                [self._df[c] if isinstance(c, str) else c for c in partition_cols],
                sort=False,
            )
            cumsum = series_grouped.cumsum()
            cumcount = series_grouped.cumcount() + 1
            return cumsum / cumcount

        elif func_name == "cum_prod":
            col_name = (
                inner_node.args[0].name
                if isinstance(inner_node.args[0], FieldRef)
                else None
            )
            if col_name:
                return grouped[col_name].cumprod()
            return col_series.groupby(
                [self._df[c] if isinstance(c, str) else c for c in partition_cols],
                sort=False,
            ).cumprod()

        else:
            raise NotImplementedError(f"Window function not supported: {func_name}")

    def _evaluate_fill_null(self, series: Any, fill_value: Any) -> Any:
        """Evaluate fill_null operation."""
        import pandas as pd

        if hasattr(fill_value, "__len__") and not isinstance(fill_value, str):
            # fill_value is a Series - use combine_first or where
            return series.where(pd.notna(series), fill_value)
        else:
            # fill_value is a scalar
            return series.fillna(fill_value)

    def _evaluate_coalesce(self, args: list[Any]) -> Any:
        """Evaluate coalesce operation - return first non-null value."""
        import pandas as pd
        from pandas import Series

        if not args:
            raise ValueError("coalesce requires at least one argument")

        # Start with the first argument
        result = args[0]
        if not hasattr(result, "__len__") or isinstance(result, str):
            # First arg is a scalar, broadcast it
            result = Series([result] * len(self._df), index=self._df.index)
        else:
            result = result.copy()

        # Fill nulls from subsequent arguments
        for arg in args[1:]:
            if hasattr(arg, "__len__") and not isinstance(arg, str):
                # arg is a Series
                result = result.where(pd.notna(result), arg)
            else:
                # arg is a scalar
                result = result.fillna(arg)

        return result


def _call_is_null(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    import pandas as pd

    return pd.isna(args[0])


def _call_is_not_null(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    import pandas as pd

    return pd.notna(args[0])


def _call_isin(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    values = node.kwargs.get("values", [])
    return args[0].isin(values)


def _call_str_contains(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    pattern = args[1]
    regex = node.kwargs.get("regex", True)
    return args[0].str.contains(pattern, regex=regex)


def _call_str_startswith(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    pattern = args[1]
    return args[0].str.startswith(pattern)


def _call_str_endswith(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    pattern = args[1]
    return args[0].str.endswith(pattern)


def _call_str_replace(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    pat = args[1]
    repl = args[2]
    regex = node.kwargs.get("regex", True)
    return args[0].str.replace(pat, repl, regex=regex)


def _call_str_slice(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    start = node.kwargs.get("start")
    stop = node.kwargs.get("stop")
    return args[0].str.slice(start=start, stop=stop)


def _call_str_center(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    width = args[1]
    fillchar = args[2] if len(args) > 2 else " "
    return args[0].str.center(width, fillchar)


def _call_str_pad(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    width = args[1]
    side = node.kwargs.get("side", "left")
    fillchar = node.kwargs.get("fillchar", " ")
    return args[0].str.pad(width, side=side, fillchar=fillchar)


def _call_str_zfill(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    width = args[1]
    return args[0].str.zfill(width)


def _call_str_count(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    pattern = args[1]
    return args[0].str.count(pattern)


def _call_str_find(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    sub = args[1]
    start = node.kwargs.get("start", 0)
    end = node.kwargs.get("end")
    return args[0].str.find(sub, start=start, end=end)


def _call_str_match(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    pattern = args[1]
    return args[0].str.match(pattern)


def _call_str_split(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    pattern = args[1]
    n = args[2] if len(args) > 2 else -1
    regex = node.kwargs.get("regex", False)
    return args[0].str.split(pattern, n=n, regex=regex)


def _call_str_rsplit(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    pattern = args[1]
    n = args[2] if len(args) > 2 else -1
    return args[0].str.rsplit(pattern, n=n)


def _call_std(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    ddof = node.kwargs.get("ddof", 1)
    return args[0].std(ddof=ddof)


def _call_var(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    ddof = node.kwargs.get("ddof", 1)
    return args[0].var(ddof=ddof)


def _call_ffill(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    func = node.function
    return getattr(args[0], func)(limit=node.kwargs.get("limit"))


def _call_row_number(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    # Row number is 1-based
    from pandas import Series

    return Series(range(1, len(args[0]) + 1), index=args[0].index)


def _call_row_index(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    # Row index is 0-based by default, with optional offset.
    # Align to the input index so downstream DataFrame construction
    # does not misalign rows for non-RangeIndex inputs.
    from pandas import Series

    offset = node.kwargs.get("offset", 0)
    return Series(range(offset, offset + len(ev._df)), index=ev._df.index)


def _call_lag(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    n = node.kwargs.get("n", 1)
    default_node = node.kwargs.get("default")
    original_dtype = args[0].dtype
    result = args[0].shift(n)
    if default_node is not None:
        default_val = ev.evaluate(default_node)
        result = result.fillna(default_val)
    else:
        # Convert to nullable dtype, preserving original type
        result = _convert_series_to_nullable(result, original_dtype)
    return result


def _call_lead(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    n = node.kwargs.get("n", 1)
    default_node = node.kwargs.get("default")
    original_dtype = args[0].dtype
    result = args[0].shift(-n)
    if default_node is not None:
        default_val = ev.evaluate(default_node)
        result = result.fillna(default_val)
    else:
        # Convert to nullable dtype, preserving original type
        result = _convert_series_to_nullable(result, original_dtype)
    return result


def _call_shift(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    # Parity with the physical evaluator's shift (was unimplemented in
    # the eager path). pandas Series.shift handles positive/negative
    # periods and the optional fill value directly.
    periods = node.kwargs.get("periods", 1)
    fill_value = node.kwargs.get("fill_value")
    # Pass fill_value to shift() so only the shifted-in gap is filled;
    # a trailing fillna() would also overwrite pre-existing nulls.
    if fill_value is not None:
        result = args[0].shift(periods, fill_value=fill_value)
    else:
        result = args[0].shift(periods)
    return result


def _call_clip(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    # Parity with the physical evaluator (was eager-unimplemented).
    return args[0].clip(node.kwargs.get("lower"), node.kwargs.get("upper"))


def _call_diff(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    # Parity with the physical evaluator (was eager-unimplemented).
    return args[0].diff(node.kwargs.get("periods", 1))


def _call_pct_change(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    # fill_method=None: no implicit forward-fill (pandas' default
    # going forward, and what the NumPy kernel computes)
    return args[0].pct_change(node.kwargs.get("periods", 1), fill_method=None)


def _call_cum_mean(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    # pandas doesn't have cummean, compute manually
    from pandas import Series

    cumsum = args[0].cumsum()
    counts = Series(range(1, len(args[0]) + 1), index=args[0].index)
    return cumsum / counts


def _call_rolling_sum(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    window = node.kwargs.get("window")
    min_periods = node.kwargs.get("min_periods")
    original_dtype = args[0].dtype
    result = args[0].rolling(window, min_periods=min_periods).sum()
    return _convert_series_to_nullable(result, original_dtype)


def _call_rolling_mean(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    window = node.kwargs.get("window")
    min_periods = node.kwargs.get("min_periods")
    result = args[0].rolling(window, min_periods=min_periods).mean()
    # mean always produces floats
    return _convert_series_to_nullable(result)


def _call_rolling_min(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    window = node.kwargs.get("window")
    min_periods = node.kwargs.get("min_periods")
    original_dtype = args[0].dtype
    result = args[0].rolling(window, min_periods=min_periods).min()
    return _convert_series_to_nullable(result, original_dtype)


def _call_rolling_max(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    window = node.kwargs.get("window")
    min_periods = node.kwargs.get("min_periods")
    original_dtype = args[0].dtype
    result = args[0].rolling(window, min_periods=min_periods).max()
    return _convert_series_to_nullable(result, original_dtype)


def _call_rolling_std(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    window = node.kwargs.get("window")
    min_periods = node.kwargs.get("min_periods")
    ddof = node.kwargs.get("ddof", 1)
    result = args[0].rolling(window, min_periods=min_periods).std(ddof=ddof)
    # std always produces floats
    return _convert_series_to_nullable(result)


def _call_rolling_var(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    window = node.kwargs.get("window")
    min_periods = node.kwargs.get("min_periods")
    ddof = node.kwargs.get("ddof", 1)
    result = args[0].rolling(window, min_periods=min_periods).var(ddof=ddof)
    # var always produces floats
    return _convert_series_to_nullable(result)


def _call_rolling_median(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    window = node.kwargs.get("window")
    min_periods = node.kwargs.get("min_periods")
    result = args[0].rolling(window, min_periods=min_periods).median()
    # median always produces floats
    return _convert_series_to_nullable(result)


def _call_rolling_argmax(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    window: Any = node.kwargs.get("window")
    min_periods = node.kwargs.get("min_periods")

    def rolling_argmax_func(x: Any) -> Any:
        if len(x.dropna()) < (min_periods or window):
            return np.nan
        return x.values.argmax()

    result = (
        args[0]
        .rolling(window, min_periods=min_periods)
        .apply(rolling_argmax_func, raw=False)
    )
    return _convert_series_to_nullable(result)


def _call_rolling_argmin(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    window: Any = node.kwargs.get("window")
    min_periods = node.kwargs.get("min_periods")

    def rolling_argmin_func(x: Any) -> Any:
        if len(x.dropna()) < (min_periods or window):
            return np.nan
        return x.values.argmin()

    result = (
        args[0]
        .rolling(window, min_periods=min_periods)
        .apply(rolling_argmin_func, raw=False)
    )
    return _convert_series_to_nullable(result)


def _call_rolling_rank(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    window: Any = node.kwargs.get("window")
    min_periods = node.kwargs.get("min_periods")
    pct = node.kwargs.get("pct", False)

    def rolling_rank_func(x: Any) -> Any:
        if len(x.dropna()) < (min_periods or window):
            return np.nan
        # Rank of the last element within the window
        rank = (x.values < x.values[-1]).sum() + 1
        if pct:
            return rank / len(x)
        return rank

    result = (
        args[0]
        .rolling(window, min_periods=min_periods)
        .apply(rolling_rank_func, raw=False)
    )
    return _convert_series_to_nullable(result)


# How the pandas evaluator computes each function: ``rule(evaluator, node,
# args)`` with ``args`` the evaluated arguments.
_CALLS: dict[str, Callable[..., Any]] = {
    # Arithmetic operations
    "add": lambda ev, node, args: args[0] + args[1],
    "subtract": lambda ev, node, args: args[0] - args[1],
    "multiply": lambda ev, node, args: args[0] * args[1],
    "divide": lambda ev, node, args: args[0] / args[1],
    "floor_divide": lambda ev, node, args: args[0] // args[1],
    "modulo": lambda ev, node, args: args[0] % args[1],
    "power": lambda ev, node, args: args[0] ** args[1],
    # Unary operations
    "negate": lambda ev, node, args: -args[0],
    "abs": lambda ev, node, args: np.abs(args[0]),
    # Comparison operations
    "equal": lambda ev, node, args: args[0] == args[1],
    "not_equal": lambda ev, node, args: args[0] != args[1],
    "less": lambda ev, node, args: args[0] < args[1],
    "less_equal": lambda ev, node, args: args[0] <= args[1],
    "greater": lambda ev, node, args: args[0] > args[1],
    "greater_equal": lambda ev, node, args: args[0] >= args[1],
    # Logical operations
    "and_": lambda ev, node, args: args[0] & args[1],
    "or_": lambda ev, node, args: args[0] | args[1],
    "invert": lambda ev, node, args: ~args[0],
    # Null checks
    "is_null": _call_is_null,
    "is_not_null": _call_is_not_null,
    "isin": _call_isin,
    # String operations
    "str_lower": lambda ev, node, args: args[0].str.lower(),
    "str_upper": lambda ev, node, args: args[0].str.upper(),
    "str_len": lambda ev, node, args: args[0].str.len(),
    "str_strip": lambda ev, node, args: args[0].str.strip(),
    "str_lstrip": lambda ev, node, args: args[0].str.lstrip(),
    "str_rstrip": lambda ev, node, args: args[0].str.rstrip(),
    "str_contains": _call_str_contains,
    "str_startswith": _call_str_startswith,
    "str_endswith": _call_str_endswith,
    "str_replace": _call_str_replace,
    "str_slice": _call_str_slice,
    "str_capitalize": lambda ev, node, args: args[0].str.capitalize(),
    "str_title": lambda ev, node, args: args[0].str.title(),
    "str_swapcase": lambda ev, node, args: args[0].str.swapcase(),
    "str_center": _call_str_center,
    "str_pad": _call_str_pad,
    "str_zfill": _call_str_zfill,
    "str_count": _call_str_count,
    "str_find": _call_str_find,
    "str_match": _call_str_match,
    "str_reverse": lambda ev, node, args: args[0].str[::-1],
    "str_is_alnum": lambda ev, node, args: args[0].str.isalnum(),
    "str_is_alpha": lambda ev, node, args: args[0].str.isalpha(),
    "str_is_digit": lambda ev, node, args: args[0].str.isdigit(),
    "str_is_decimal": lambda ev, node, args: args[0].str.isdecimal(),
    "str_is_space": lambda ev, node, args: args[0].str.isspace(),
    "str_is_lower": lambda ev, node, args: args[0].str.islower(),
    "str_is_upper": lambda ev, node, args: args[0].str.isupper(),
    "str_is_title": lambda ev, node, args: args[0].str.istitle(),
    "str_is_numeric": lambda ev, node, args: args[0].str.isnumeric(),
    "str_split": _call_str_split,
    "str_rsplit": _call_str_rsplit,
    # Aggregation operations
    "sum": lambda ev, node, args: args[0].sum(),
    "mean": lambda ev, node, args: args[0].mean(),
    "min": lambda ev, node, args: args[0].min(),
    "max": lambda ev, node, args: args[0].max(),
    "count": lambda ev, node, args: args[0].count(),
    "std": _call_std,
    "var": _call_var,
    "first": lambda ev, node, args: args[0].iloc[0] if len(args[0]) > 0 else None,
    "last": lambda ev, node, args: args[0].iloc[-1] if len(args[0]) > 0 else None,
    "n_unique": lambda ev, node, args: args[0].nunique(),
    # Datetime operations
    "dt_year": lambda ev, node, args: args[0].dt.year,
    "dt_month": lambda ev, node, args: args[0].dt.month,
    "dt_day": lambda ev, node, args: args[0].dt.day,
    "dt_hour": lambda ev, node, args: args[0].dt.hour,
    "dt_minute": lambda ev, node, args: args[0].dt.minute,
    "dt_second": lambda ev, node, args: args[0].dt.second,
    "dt_weekday": lambda ev, node, args: args[0].dt.day_of_week,
    "dt_dayofyear": lambda ev, node, args: args[0].dt.day_of_year,
    "dt_quarter": lambda ev, node, args: args[0].dt.quarter,
    "dt_is_month_start": lambda ev, node, args: args[0].dt.is_month_start,
    "dt_is_month_end": lambda ev, node, args: args[0].dt.is_month_end,
    "dt_is_year_start": lambda ev, node, args: args[0].dt.is_year_start,
    "dt_is_year_end": lambda ev, node, args: args[0].dt.is_year_end,
    "dt_date": lambda ev, node, args: args[0].dt.date,
    # Conditional operations
    "case_when": lambda ev, node, args: ev._evaluate_case_when(node),
    # Null handling
    "fill_null": lambda ev, node, args: ev._evaluate_fill_null(args[0], args[1]),
    "coalesce": lambda ev, node, args: ev._evaluate_coalesce(args),
    "ffill": _call_ffill,
    "bfill": _call_ffill,
    "interpolate_linear": lambda ev, node, args: args[0].interpolate(method="linear"),
    # Window functions
    "window": lambda ev, node, args: ev._evaluate_window(node),
    "rank": lambda ev, node, args: args[0].rank(method="min"),
    "dense_rank": lambda ev, node, args: args[0].rank(method="dense"),
    "row_number": _call_row_number,
    "row_index": _call_row_index,
    "lag": _call_lag,
    "lead": _call_lead,
    "shift": _call_shift,
    "clip": _call_clip,
    "diff": _call_diff,
    "pct_change": _call_pct_change,
    "cum_sum": lambda ev, node, args: args[0].cumsum(),
    "cum_min": lambda ev, node, args: args[0].cummin(),
    "cum_max": lambda ev, node, args: args[0].cummax(),
    "cum_mean": _call_cum_mean,
    "cum_prod": lambda ev, node, args: args[0].cumprod(),
    # Rolling window operations - convert to nullable dtype if NaN introduced
    # Operations that preserve dtype: sum, min, max
    # Operations that produce floats: mean, std, var, median
    "rolling_sum": _call_rolling_sum,
    "rolling_mean": _call_rolling_mean,
    "rolling_min": _call_rolling_min,
    "rolling_max": _call_rolling_max,
    "rolling_std": _call_rolling_std,
    "rolling_var": _call_rolling_var,
    "rolling_median": _call_rolling_median,
    "rolling_argmax": _call_rolling_argmax,
    "rolling_argmin": _call_rolling_argmin,
    "rolling_rank": _call_rolling_rank,
}
