"""
Expression evaluation for lazy pandas.

This module provides the Evaluator class that executes IR nodes
against pandas DataFrames.
"""

from __future__ import annotations

import operator
from typing import (
    TYPE_CHECKING,
    Any,
    Literal as TypingLiteral,
    cast,
)

import numpy as np

from pandas._libs import lib
from pandas._libs.missing import NA

from pandas.core.dtypes.base import ExtensionDtype
from pandas.core.dtypes.generic import (
    ABCExtensionArray,
    ABCSeries,
)
from pandas.core.dtypes.missing import isna

from pandas.core.arrays import BaseMaskedArray
from pandas.lazy import row_functions
from pandas.lazy.backends import domain
from pandas.lazy.backends.grouped import (
    ELEMENT_INTERPOLATIONS,
    bools_as_integers,
    float32_as_float64,
    one_zero,
)
from pandas.lazy.backends.times import as_time
from pandas.lazy.equivalents import (
    filled_in_common_type,
    shifted_in_groups,
)
from pandas.lazy.ir import (
    Alias,
    Call,
    Cast,
    FieldRef,
    Literal,
)
from pandas.lazy.type_inference import (
    TEXT_TRUTH_MESSAGE,
    infer_expr_dtype,
    operand_kind,
    zone_of_type,
)
from pandas.lazy.types import (
    LazyDtype,
    Schema,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from datetime import tzinfo

    from pandas._libs.missing import NAType
    from pandas._typing import (
        Dtype,
        DtypeObj,
    )

    import pandas as pd
    from pandas import (
        DataFrame,
        Series,
    )
    from pandas.api.extensions import ExtensionArray
    from pandas.lazy.ir import (
        IRNode,
    )


def _exact_shift_input(series: Series) -> Series:
    """A NumPy 64-bit int column as its masked type before a lag / lead:
    pandas shifts it through float64, rounding values past 2**53 (the
    physical engine shifts the ints themselves)."""
    dtype = series.dtype
    if isinstance(dtype, np.dtype) and dtype.kind in "iu" and dtype.itemsize == 8:
        return series.astype("Int64" if dtype.kind == "i" else "UInt64")
    return series


def in_zone(value: object, zone: tzinfo | str) -> object:
    """A time with a zone, constant or column, at the same moment in ``zone``."""
    import pandas as pd

    if isinstance(value, pd.Timestamp) and value.tz is not None:
        return value.tz_convert(zone)
    if isinstance(value, pd.Series) and getattr(value.array, "tz", None) is not None:
        return value.dt.tz_convert(zone)
    return value


def _times_in_arrow(args: list[object]) -> list[object]:
    """The operands of a sum, with NumPy times beside an Arrow column in Arrow too:
    eager hands NaT to Arrow as the smallest integer, not as missing."""
    import pyarrow as pa

    import pandas as pd

    dtypes = [getattr(arg, "dtype", None) for arg in args]
    if not any(isinstance(dtype, pd.ArrowDtype) for dtype in dtypes):
        return args
    return [
        arg.astype(pd.ArrowDtype(pa.from_numpy_dtype(dtype)))
        if isinstance(arg, pd.Series)
        and isinstance(dtype, np.dtype)
        and dtype.kind in "mM"
        else arg
        for arg, dtype in zip(args, dtypes, strict=True)
    ]


def _convert_series_to_nullable(
    series: Series, original_dtype: DtypeObj | None = None
) -> ExtensionArray | pd.Series:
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
        if isinstance(original_dtype, np.dtype) and series.dtype != original_dtype:
            # (shifted as masked by ``_exact_shift_input``: nothing missing)
            return series.astype(original_dtype)
        return series
    if isinstance(original_dtype, pd.ArrowDtype) and original_dtype.kind == "f":
        # an Arrow float holds its own nulls
        return series

    # Determine the appropriate nullable dtype
    if original_dtype is not None:
        if original_dtype == np.dtype(bool):
            return pd.array(series, dtype=pd.BooleanDtype())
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


# Window functions (the inner call of ``.over()``) by how they are computed.
_WINDOW_AGGREGATES = {
    **{name: name for name in ("sum", "mean", "min", "max", "count", "std", "var")},
    "product": "prod",
    "any": "any",
    "all": "all",
}
# the aggregates that add values up (those of float32 values in float64)
_ADDED_UP = frozenset({"sum", "mean", "std", "var"})
# summaries of a partition broadcast to its rows, as the aggregate without
# ``over()`` computes them (first / last skip missing values, n_unique counts
# -0.0 and 0.0 once)
_WINDOW_SUMMARIES = frozenset({"median", "first", "last", "n_unique", "quantile"})
_WINDOW_RANKS: dict[str, TypingLiteral["min", "dense"]] = {
    "rank": "min",
    "dense_rank": "dense",
}


def _arrow_or_eager(
    function: str,
    left: object,
    right: object,
    eager: Callable[[object, object], object],
) -> object:
    """``//`` and ``%`` with an Arrow number column through the engine's
    Arrow kernel, as the physical engine computes them: eager has no
    ``%`` for Arrow columns, and its ``//`` by zero raises. Anything else
    as eager computes it."""
    import pyarrow as pa
    import pyarrow.compute as pc

    from pandas._config import is_nan_na

    import pandas as pd
    from pandas.lazy.backends import dispatch_kernel

    def arrow(x: object) -> object:
        dtype = getattr(x, "dtype", None)
        if isinstance(x, pd.Series) and isinstance(dtype, pd.ArrowDtype):
            arrow_type = dtype.pyarrow_dtype
            if pa.types.is_integer(arrow_type) or pa.types.is_floating(arrow_type):
                return x.array._pa_array  # type: ignore[attr-defined]
        return None

    a, b = arrow(left), arrow(right)
    if a is None and b is None:
        return eager(left, right)
    if (a is None and isinstance(left, pd.Series)) or (
        b is None and isinstance(right, pd.Series)
    ):
        return eager(left, right)
    result = dispatch_kernel(
        function, "arrow", left if a is None else a, right if b is None else b
    )
    if pa.types.is_floating(result.type) and is_nan_na():
        # as Arrow arithmetic in pandas: a NaN it produces is missing
        result = pc.if_else(pc.is_nan(result), pa.scalar(None, result.type), result)
    column = left if a is not None else right
    assert isinstance(column, pd.Series)
    return pd.Series(
        pd.arrays.ArrowExtensionArray(result), index=column.index, copy=False
    )


def _ddof_of(node: Call) -> dict[str, int]:
    """``{"ddof": n}`` of a std / var call that names one, else empty."""
    if node.function in ("std", "var") and "ddof" in node.kwargs:
        return {"ddof": int(node.kwargs["ddof"])}
    return {}


def _rank_options(
    node: Call,
) -> tuple[TypingLiteral["min", "max", "average", "dense"], bool]:
    """``method`` and ``ascending`` of a rank call, for ``Series.rank``."""
    return (
        node.kwargs.get("method", _WINDOW_RANKS[node.function]),
        node.kwargs.get("ascending", True),
    )


# rolling statistics a window over partitions computes, as Rolling methods
_WINDOW_ROLLING = {
    "rolling_sum": "sum",
    "rolling_mean": "mean",
    "rolling_min": "min",
    "rolling_max": "max",
    "rolling_std": "std",
    "rolling_var": "var",
    "rolling_count": "count",
    "rolling_median": "median",
}


def _not_a_window(function: str) -> str:
    return (
        f"Window function not supported: {function}. over() takes an aggregate, "
        "a ranking, a running or a shifted value; put other steps outside it, "
        "as in col('a').sum().over('g') + 1"
    )


_WINDOW_CUMULATIVE = {
    "cum_sum": "cumsum",
    "cum_min": "cummin",
    "cum_max": "cummax",
    "cum_prod": "cumprod",
}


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
        self._schema: Schema | None = None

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

        if isinstance(node, FieldRef):
            return self._df[node.name]

        elif isinstance(node, Literal):
            return node.value

        elif isinstance(node, Alias):
            # Alias just wraps an expression, evaluate the inner
            return self.evaluate(node.arg)

        elif isinstance(node, Call):
            return self._column_of(self._evaluate_call(node))

        elif isinstance(node, Cast):
            result = self.evaluate(node.arg)
            if np.ndim(result) == 0:
                # a literal or a whole-column aggregate
                from pandas import Series

                result = Series(result, index=self._df.index)
            if node.rounds and not isinstance(result.dtype, np.dtype):
                floats = result.to_numpy(node.target_dtype, na_value=np.nan)
                return self._column_of(result._constructor(floats, result.index))
            try:
                return self._column_of(result.astype(node.target_dtype))
            except Exception as err:
                node.note(err)
                raise

        else:
            raise NotImplementedError(f"Unknown IR node type: {type(node)}")

    def _column_of(self, result: object) -> object:
        """A column result as a Series on the frame's index: windows and
        casts give arrays, and an outer function (``.over()`` or not) calls
        Series methods on what it reads."""
        if isinstance(result, (np.ndarray, ABCExtensionArray)):
            if result.ndim == 1 and len(result) == len(self._df):
                from pandas import Series

                return Series(result, index=self._df.index, copy=False)
        return result

    def _evaluate_call(self, node: Call) -> Any:
        """Evaluate a Call node."""
        if node.function in ("fill_null", "coalesce"):
            node = filled_in_common_type(node, self._columns())
        if node.function == "window":
            # (the function inside is computed for each partition, not on all rows)
            return self._evaluate_window(node)
        args = [self.evaluate(arg) for arg in node.args]
        if node.function in _WIDENED_ARITHMETIC:
            args = self._integers_widened_to_plan(node, args)
        if node.function in ("add", "subtract"):
            args = _times_in_arrow(args)
        rule = _CALLS.get(node.function)
        if rule is None:
            raise NotImplementedError(f"Function not implemented: {node.function}")
        if node.function.startswith("dt_") and _holds_dates(args[0]):
            # (eager has no ``.dt`` for them)
            if node.function == "dt_date":
                return args[0]
            args = [args[0].astype("datetime64[s]"), *args[1:]]
        if args and np.ndim(args[0]) == 0 and reads_a_column(node.function):
            return self._of_one_value(rule, node, args)
        result = rule(self, node, args)
        if node.function in _ROLLING_FLOAT and args:
            # float64 in the column's storage (eager: always NumPy)
            source = getattr(args[0], "dtype", None)
            target = _storage_dtype(source, "", "Float64", "double[pyarrow]")
            if target and getattr(result, "dtype", None) == np.float64:
                return result.astype(target)
        return result

    def _of_one_value(
        self, rule: Callable[..., object], node: Call, args: list[object]
    ) -> object:
        """A function of a single value (a literal or a whole-column aggregate): that
        of a column of one row, unless another argument is a column."""
        from pandas import Series

        if any(isinstance(arg, ABCSeries) for arg in args):
            column = Series(args[0], index=self._df.index)
            return rule(self, node, [column, *args[1:]])
        text = node.function.startswith("str_") and isna(args[0])
        one = Series([args[0]], dtype="str" if text else None)
        result = rule(self, node, [one, *args[1:]])
        if isinstance(result, ABCExtensionArray):  # (a lag or lead)
            return result[0]
        return result.iloc[0] if isinstance(result, ABCSeries) else result

    def _integers_widened_to_plan(self, node: Call, args: list[object]) -> list[object]:
        """NumPy integer columns narrower than the planned integer type cast
        to it when the other operand is a scalar integer (a whole-column
        count, n_unique or sum): pandas keeps the column's width beside a
        Python int, wrapping around (``int32 + n_unique``) or raising
        (``int32 + sum`` past int32). The physical engine does the same
        (``ArrayEvaluator._integers_widened_to_plan``)."""
        if not any(
            isinstance(a, (int, np.integer)) and not isinstance(a, (bool, np.bool_))
            for a in args
        ):
            return args
        widths = [_numpy_int_width(a) for a in args]
        if not any(widths):
            return args
        if self._schema is None:
            self._schema = Schema.from_dataframe(self._df)
        try:
            planned = infer_expr_dtype(node, self._schema)
        except (KeyError, TypeError, ValueError):
            return args
        target = planned.numpy_dtype
        if planned.arrow_type is not None or target is None or target.kind not in "iu":
            return args
        return [
            cast("Series", a).astype(target) if 0 < width < target.itemsize else a
            for a, width in zip(args, widths, strict=True)
        ]

    def _evaluate_case_when(self, node: Call) -> pd.Series:
        """Evaluate a case_when (when/then/otherwise) expression."""

        cases = node.kwargs.get("cases", ())
        otherwise_node: Any = node.kwargs.get("otherwise")

        # Evaluate the otherwise value first to get the base result
        otherwise_value = self.evaluate(otherwise_node)

        from pandas import Series

        evaluated = [
            (self.evaluate(condition_node), self.evaluate(value_node))
            for condition_node, value_node in reversed(cases)
        ]
        planned = self._planned(node)
        zone = zone_of_type(planned)
        if zone is not None:
            otherwise_value = in_zone(otherwise_value, zone)
            evaluated = [(c, in_zone(v, zone)) for c, v in evaluated]
        missing = [v is None or v is NA for _, v in evaluated]
        if otherwise_value is None or otherwise_value is NA or any(missing):
            # a missing value beside others is missing in their type
            result = self._repeated(node, None)
            if otherwise_value is not None and otherwise_value is not NA:
                result = result.mask(np.ones(len(result), bool), otherwise_value)
        elif not hasattr(otherwise_value, "__len__") or isinstance(
            otherwise_value, str
        ):
            # If otherwise is a scalar, we need to broadcast it
            result = Series([otherwise_value] * len(self._df), index=self._df.index)
        else:
            result = self._as_planned_float(node, otherwise_value.copy())

        times = planned.to_pandas_dtype()
        if times.kind in "mM" and getattr(result.dtype, "kind", "O") == times.kind:
            # (one unit that holds all values)
            result = result.astype(times)

        # Apply cases in reverse order (last case has lowest priority)
        for condition, value in evaluated:
            # A null in the condition must fall through to the otherwise branch
            # (treat NA as False), matching pandas/physical when/then semantics;
            # otherwise Series.mask/where would propagate or mistreat the NA.
            if hasattr(condition, "fillna"):
                condition = condition.fillna(False).astype(bool)
            else:
                true = not isna(condition) and bool(condition)
                condition = Series(true, index=self._df.index)

            # Use np.where or Series.where to apply the condition
            if hasattr(value, "__len__") and not isinstance(value, str):
                # value is a Series
                result = result.where(~condition, value)
            elif value is None and result.dtype == object:
                # (``mask`` would write NaN)
                result = result.copy()
                result[condition] = None
            else:
                # value is a scalar
                result = result.mask(condition, value)

        if isinstance(result.array, BaseMaskedArray):
            if planned.na_semantics == "nan":
                # (a masked integer beside NaN is a float: missing is NaN)
                return result.astype("float64")
        return result

    def _as_planned_float(self, node: Call, values: pd.Series) -> pd.Series:
        """``values`` as floats if ``node``, which they are a part of, is planned as
        floats: a nullable or Arrow column of integers takes no fraction."""
        import pandas as pd

        dtype = values.dtype
        if not isinstance(dtype, ExtensionDtype) or dtype.kind not in "iu":
            return values
        planned = self._planned(node).numpy_dtype
        if planned is None or planned.kind != "f":
            return values
        is_arrow = isinstance(dtype, pd.ArrowDtype)
        return values.astype("double[pyarrow]" if is_arrow else "Float64")

    def _evaluate_window(self, node: Call) -> ExtensionArray | pd.Series:
        """Evaluate a window function (aggregation with .over())."""

        inner_node = node.args[0]
        partition_by = node.kwargs.get("partition_by", ())

        # Get the inner function to apply
        if not isinstance(inner_node, Call):
            raise ValueError("Window function requires an aggregation or window op")
        shifted = shifted_in_groups(node, self._columns())
        if shifted is not None:
            return self.evaluate(shifted)

        # Evaluate the column we're aggregating
        col_series: Any
        if inner_node.args:
            col_series = self.evaluate(inner_node.args[0])
        else:
            # For row_number, we don't have a column
            col_series = None

        if inner_node.args and np.ndim(col_series) == 0:
            # a constant or a whole-column aggregate is there in every row of a
            # partition, as in the rows of a group of ``group_by().agg()``
            col_series = self._repeated(inner_node.args[0], col_series)
        if not partition_by:
            return self._global_window(node, inner_node, col_series)
        return self._partitioned_window(inner_node, col_series, partition_by)

    def _columns(self) -> Schema:
        """The types of the frame's columns."""
        if self._schema is None:
            self._schema = Schema.from_dataframe(self._df)
        return self._schema

    def _planned(self, node: IRNode) -> LazyDtype:
        """The planned type of ``node``."""
        return infer_expr_dtype(node, self._columns())

    def _repeated(self, node: IRNode, value: object) -> pd.Series:
        """The single value of ``node`` in each row, as a column of the planned type."""
        from pandas import Series

        dtype: Dtype = self._planned(node).to_pandas_dtype()
        if dtype == "str":
            dtype = "str"  # (in the storage that pandas is set to)
        if value is None and dtype == object:
            value = [None] * len(self._df)  # (a scalar None would be NaN)
        if value is None and isinstance(dtype, np.dtype) and dtype.kind in "mM":
            # (pandas fills with a NaT of nanoseconds, of which NumPy 2.0 to 2.3
            # makes another time)
            value = np.full(len(self._df), "NaT", dtype)
        try:
            return Series(value, index=self._df.index, dtype=dtype)
        except (TypeError, ValueError):  # (such as a missing value for a NumPy int)
            return Series(value, index=self._df.index)

    def _lagged(
        self, node: Call, values: pd.Series, keys: list[pd.Series] | None
    ) -> ExtensionArray | pd.Series:
        """``lag`` or ``lead``, within groups of equal ``keys`` if given. Rows without
        a row before (or after) take the default; without one they are missing, in the
        nullable type that can hold it."""
        from pandas import Series

        n = node.kwargs.get("n", 1)
        n = n if node.function == "lag" else -n

        def moved(column: pd.Series) -> pd.Series:
            grouped = column if keys is None else column.groupby(keys, sort=False)
            return cast("pd.Series", grouped.shift(n))

        shifted = moved(_exact_shift_input(values))
        default = node.kwargs.get("default")
        if default is None:
            return _convert_series_to_nullable(shifted, values.dtype)
        found = moved(Series(1.0, index=values.index)).notna()
        filled = shifted.where(found, self.evaluate(default))
        return filled.astype(values.dtype)

    def _global_window(
        self, node: Call, inner_node: Call, col_series: pd.Series
    ) -> ExtensionArray | pd.Series:
        """A window function over the whole frame (no partition)."""
        from pandas import Series

        func_name = inner_node.function
        if func_name in _ADDED_UP:
            agg_value = _accumulated(col_series, func_name, **_ddof_of(inner_node))
            return self._repeated(node, agg_value)
        if func_name in _WINDOW_AGGREGATES:
            aggregate = getattr(col_series, _WINDOW_AGGREGATES[func_name])
            agg_value = aggregate(**_ddof_of(inner_node))
            return self._repeated(node, agg_value)
        if func_name in _WINDOW_SUMMARIES:
            # one partition of every row: the types of the partitioned form
            whole = Series(np.zeros(len(self._df), dtype=np.int8), index=self._df.index)
            return self._partition_summary(inner_node, col_series, [whole])
        if func_name in _WINDOW_RANKS:
            tie, ascending = _rank_options(inner_node)
            return col_series.rank(method=tie, ascending=ascending)
        if func_name == "row_number":
            return Series(range(1, len(self._df) + 1), index=self._df.index)
        if func_name in ("lag", "lead"):
            return self._lagged(inner_node, col_series, None)
        if func_name in _WINDOW_CUMULATIVE:
            # the same rule as the function without ``over()``
            method = _WINDOW_CUMULATIVE[func_name]
            if method in ("cummin", "cummax"):
                return _arrow_bool_extreme(col_series, method)
            return getattr(_arrow_bool_as_int(col_series), method)()
        if func_name == "cum_mean":
            return _cumulative_mean(col_series)
        raise NotImplementedError(_not_a_window(func_name))

    def _grouped_rolling(
        self,
        inner_node: Call,
        col_series: pd.Series,
        partition_cols: list[str | pd.Series],
    ) -> pd.Series:
        """A rolling statistic within each partition, as eager's
        ``groupby(keys)[col].rolling(window, min_periods).<stat>()`` with
        its rows put back in their own order (eager orders them by group);
        missing for a row whose key is missing. float64 in the column's
        storage, as the rolling statistic without ``over()``."""
        from pandas import (
            RangeIndex,
            Series,
        )

        n = len(self._df)
        positions = RangeIndex(n)
        values = col_series.set_axis(positions)
        keys = [
            (self._df[c] if isinstance(c, str) else c).set_axis(positions)
            for c in partition_cols
        ]
        kwargs = inner_node.kwargs
        rolling = values.groupby(keys, sort=False).rolling(
            int(kwargs["window"]), min_periods=kwargs.get("min_periods")
        )
        method = _WINDOW_ROLLING[inner_node.function]
        if method in ("std", "var"):
            rolled = getattr(rolling, method)(ddof=kwargs.get("ddof", 1))
        else:
            rolled = getattr(rolling, method)()
        out = np.full(n, np.nan)
        out[rolled.index._get_level_values(rolled.index.nlevels - 1).to_numpy()] = (
            rolled.to_numpy(dtype=np.float64, na_value=np.nan)
        )
        target = _storage_dtype(col_series.dtype, "", "Float64", "double[pyarrow]")
        result = Series(out, index=self._df.index)
        return result.astype(target) if target else result

    def _partition_summary(
        self,
        inner_node: Call,
        col_series: pd.Series,
        partition_cols: list[str | pd.Series],
    ) -> pd.Series:
        """median / first / last / n_unique / quantile of each partition on
        each of its rows; missing for a row whose key is missing."""
        func_name = inner_node.function
        values = col_series
        if func_name == "n_unique":
            values = one_zero(values)
        elif func_name in ("median", "quantile"):
            if func_name == "quantile" and values.dtype.kind == "b":
                # eager has no grouped quantile of booleans either
                raise NotImplementedError(
                    "Window function not supported: quantile of booleans"
                )
            values = bools_as_integers(_arrow_bool_as_int(values))
        keys = [self._df[c] if isinstance(c, str) else c for c in partition_cols]
        groups: Any = values.groupby(keys, sort=False)
        if func_name == "n_unique":
            return groups.transform("nunique")
        if func_name == "quantile":
            return groups.transform(
                "quantile",
                q=inner_node.kwargs.get("q", 0.5),
                interpolation=inner_node.kwargs.get("interpolation", "linear"),
            )
        return groups.transform(func_name)

    def _partitioned_window(
        self,
        inner_node: Call,
        col_series: pd.Series,
        partition_by: tuple[FieldRef, ...],
    ) -> ExtensionArray | pd.Series:
        """A window function within each partition: group, then transform."""

        func_name = inner_node.function
        partition_cols: list[str | pd.Series] = []
        for p in partition_by:
            if isinstance(p, FieldRef):
                # -0.0 and 0.0 are one partition on every storage
                key = one_zero(self._df[p.name])
                partition_cols.append(p.name if key is self._df[p.name] else key)
            else:
                # Evaluate the expression
                key = self.evaluate(p)
                if np.ndim(key) == 0:
                    key = self._repeated(p, key)
                partition_cols.append(key)

        grouped = self._df.groupby(partition_cols, sort=False)

        def column_groups() -> Any:
            """The windowed column, grouped: the frame's own groups for a
            plain column, else the computed series grouped the same way."""
            arg = inner_node.args[0]
            if isinstance(arg, FieldRef) and arg.name:
                return grouped[arg.name]
            return col_series.groupby(
                [self._df[c] if isinstance(c, str) else c for c in partition_cols],
                sort=False,
            )

        if func_name in _WINDOW_AGGREGATES:
            # Use transform to broadcast aggregate back to each row
            result = column_groups().transform(
                _WINDOW_AGGREGATES[func_name], **_ddof_of(inner_node)
            )
            wide = float32_as_float64(col_series)
            if func_name in _ADDED_UP and wide is not col_series:
                # (added up in float64 and rounded once, as without over())
                keys = [
                    self._df[c] if isinstance(c, str) else c for c in partition_cols
                ]
                wide_groups: Any = wide.groupby(keys, sort=False)
                exact = wide_groups.transform(func_name, **_ddof_of(inner_node))
                return exact.astype(result.dtype)
            return result
        if func_name in _WINDOW_SUMMARIES:
            return self._partition_summary(inner_node, col_series, partition_cols)
        if func_name in _WINDOW_RANKS:
            from pandas import ArrowDtype

            tie, ascending = _rank_options(inner_node)
            groups = column_groups()
            if (
                isinstance(col_series.dtype, ArrowDtype)
                and col_series.dtype.type is str
            ):
                # (eager has no grouped rank of Arrow text)
                keys = [
                    self._df[c] if isinstance(c, str) else c for c in partition_cols
                ]
                groups = col_series.astype("str").groupby(keys, sort=False)
            ranks = groups.rank(method=tie, ascending=ascending)
            if isinstance(col_series.dtype, ArrowDtype) and ranks.dtype == np.float64:
                # eager's grouped rank of an Arrow timestamp is NumPy; its
                # whole-column rank and every other Arrow type stay Arrow
                return ranks.astype("double[pyarrow]")
            return ranks
        if func_name == "row_number":
            # Row number within each group
            return grouped.cumcount() + 1
        if func_name in ("lag", "lead"):
            keys = [self._df[c] if isinstance(c, str) else c for c in partition_cols]
            return self._lagged(inner_node, col_series, keys)
        if func_name in _WINDOW_CUMULATIVE:
            return getattr(column_groups(), _WINDOW_CUMULATIVE[func_name])()
        if func_name == "cum_mean":
            # the group's values so far that are not missing
            keys = [self._df[c] if isinstance(c, str) else c for c in partition_cols]
            seen = col_series.notna().groupby(keys, sort=False).cumsum()
            values = _arrow_bool_as_int(col_series)
            if values is not col_series:
                return values.groupby(keys, sort=False).cumsum() / seen
            return column_groups().cumsum() / seen
        if func_name in _WINDOW_ROLLING:
            return self._grouped_rolling(inner_node, col_series, partition_cols)
        if func_name in ("ffill", "bfill"):
            # rows of a group in row order; a row whose key is missing is in
            # no group and stays missing
            return getattr(column_groups(), func_name)(
                limit=inner_node.kwargs.get("limit")
            )
        raise NotImplementedError(_not_a_window(func_name))

    def _evaluate_fill_null(self, series: pd.Series, fill_value: Any) -> pd.Series:
        """Evaluate fill_null operation."""
        import pandas as pd

        if isinstance(fill_value, (pd.Series, pd.Index)) or hasattr(
            fill_value, "dtype"
        ):
            # fill_value is a column: take it where the series is missing
            return series.where(pd.notna(series), fill_value)
        _check_fill_value(series, fill_value)
        return series.fillna(fill_value)

    def _evaluate_coalesce(self, args: list[Any]) -> pd.Series:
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


def _check_fill_value(series: pd.Series, value: Any) -> None:
    """Refuse a scalar fill value of another kind than the column.

    Eager decides this by storage and by the data: a NumPy or ``str``
    column with a missing value becomes an object column, one without is
    returned as it is, and a masked or Arrow column raises. Here the
    column keeps its type or the call raises ``TypeError``, whatever the
    storage and the data. A float column takes an integer, an integer
    column a float without a fraction, and an object column anything.
    """

    dtype = getattr(series, "dtype", None)
    if dtype is None:
        return
    column = operand_kind(LazyDtype.from_pandas_dtype(dtype))
    kind = domain.kind_of(value)
    if column == domain.OTHER or domain.fill_in_domain(column, kind):
        return
    if column == domain.INT and kind == domain.FLOAT and float(value).is_integer():
        return
    raise TypeError(
        f"fill_null: a {column} column cannot be filled with the {kind} value {value!r}"
    )


def _call_is_null(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    import pandas as pd

    return pd.isna(args[0])


def _call_is_not_null(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    import pandas as pd

    return pd.notna(args[0])


_ROLLING_FLOAT = frozenset(
    {
        *("rolling_sum", "rolling_mean", "rolling_min", "rolling_max"),
        *("rolling_std", "rolling_var", "rolling_median", "rolling_rank"),
        *("rolling_count", "rolling_quantile", "rolling_skew", "rolling_kurt"),
        *("rolling_apply", "rolling_cov", "rolling_corr"),
        *("rolling_argmax", "rolling_argmin"),
    }
)


def _storage_dtype(dtype: Any, numpy: str, masked: str, arrow: str) -> str:
    """The name of a result dtype in the storage of ``dtype`` (see
    ``LazyDtype.na_semantics``: ``str`` and categoricals count as NumPy)."""

    family = LazyDtype.from_pandas_dtype(dtype).na_semantics
    return {"arrow": arrow, "na": masked}.get(family or "nan", numpy)


def _call_isin(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:

    values = node.kwargs.get("values", [])
    dtype = getattr(args[0], "dtype", None)
    found = _of_times("isin", args[0], values=list(values))
    if found is not None:
        return found
    result = args[0].isin(values)
    if getattr(dtype, "kind", None) == "f" and any(
        isinstance(value, (int, float, np.number)) and value == 0 for value in values
    ):
        # (Arrow's lookup tells -0.0 from 0.0)
        result |= (args[0] == 0).fillna(False)
    # a mask in the column's storage (eager: NumPy for an Arrow column)
    return result.astype(_storage_dtype(dtype, "bool", "boolean", "bool[pyarrow]"))


def _text_truth(function: str) -> Callable[..., Any]:
    def call(ev: Evaluator, node: Call, args: list[Any]) -> Any:
        import pyarrow as pa

        import pandas as pd

        dtype = getattr(args[0], "dtype", None)
        if isinstance(dtype, pd.StringDtype) or (
            isinstance(dtype, pd.ArrowDtype)
            and dtype.kind in "OSU"
            and not pa.types.is_decimal(dtype.pyarrow_dtype)
        ):
            raise TypeError(TEXT_TRUTH_MESSAGE.format(function=function))
        return getattr(args[0], function)()

    return call


def _of_times(name: str, column: pd.Series, **kwargs: object) -> pd.Series | None:
    """The kernel ``name`` on a column of times or of spans of time; None for other
    types. (Eager drops the nanoseconds of a constant beside an Arrow column, and
    raises for one that the column's unit cannot hold.)"""
    import pandas as pd

    dtype = column.dtype
    if getattr(dtype, "kind", None) not in ("M", "m"):
        return None
    if isinstance(dtype, pd.ArrowDtype):
        from pandas.lazy.backends.arrow import core as arrow_core

        found = getattr(arrow_core, f"arrow_{name}")(
            column.array._pa_array,  # type: ignore[attr-defined]
            **kwargs,
        )
        return pd.Series(
            pd.array(found, dtype="bool[pyarrow]"), column.index, name=column.name
        )
    if not isinstance(dtype, np.dtype):
        return None
    from pandas.lazy.backends.numpy import core as numpy_core

    found = getattr(numpy_core, f"numpy_{name}")(column.to_numpy(), **kwargs)
    return pd.Series(found, column.index, name=column.name)


def _call_between(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    kind = getattr(args[0].dtype, "kind", None)
    bounds = (node.kwargs["left"], node.kwargs["right"])
    if kind in ("M", "m") and all(as_time(bound, kind) is not None for bound in bounds):
        found = _of_times("between", args[0], **node.kwargs)
        if found is not None:
            return found
    return args[0].between(
        node.kwargs["left"],
        node.kwargs["right"],
        inclusive=node.kwargs.get("inclusive", "both"),
    )


def _call_str_len_bytes(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    # (eager pandas has no such method)
    import pyarrow.compute as pc

    import pandas as pd

    texts = args[0]
    chars = texts.str.len()
    if isinstance(texts.dtype, pd.ArrowDtype):
        found = pc.binary_length(texts.array.__arrow_array__())
        return pd.Series(
            found, index=texts.index, name=texts.name, dtype=pd.ArrowDtype(found.type)
        )
    sizes = texts.str.encode("utf-8", "surrogatepass").str.len()
    # (what is missing, or no text, as ``len`` gives it)
    return sizes.astype(chars.dtype)


def _call_str_contains(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    pattern = args[1]
    regex = node.kwargs.get("regex", True)
    return args[0].str.contains(pattern, regex=regex)


def _call_str_startswith(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    pattern = args[1]
    return args[0].str.startswith(pattern)


def _call_str_endswith(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    pattern = args[1]
    return args[0].str.endswith(pattern)


def _call_str_replace(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    pat = args[1]
    repl = args[2]
    regex = node.kwargs.get("regex", True)
    return args[0].str.replace(pat, repl, regex=regex)


def _call_str_slice(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    start = node.kwargs.get("start")
    stop = node.kwargs.get("stop")
    return args[0].str.slice(start=start, stop=stop)


def _call_str_center(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    width = args[1]
    fillchar = args[2] if len(args) > 2 else " "
    return args[0].str.center(width, fillchar)


def _call_str_pad(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    width = args[1]
    side = node.kwargs.get("side", "left")
    fillchar = node.kwargs.get("fillchar", " ")
    return args[0].str.pad(width, side=side, fillchar=fillchar)


def _call_text_part(ev: Evaluator, node: Call, args: list[object]) -> pd.Series:
    """The part ``at`` of a text that is split, missing if there are fewer."""
    from pandas.lazy.backends.arrow.string import part_of_text

    text, how = args[0], node.kwargs
    limit = 1 if how["in_two"] else None
    return part_of_text(text, how["by"], how["at"], limit)


def _call_text_group(ev: Evaluator, node: Call, args: list[object]) -> pd.Series:
    """What a group of a regular expression matches, missing without a match."""
    text, how = args[0], node.kwargs
    groups = text.astype("str").str.extract(how["pattern"], expand=True)
    found = groups.iloc[:, how["at"]]
    return found.astype(text.dtype).rename(text.name)


def _call_str_zfill(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    width = args[1]
    return args[0].str.zfill(width)


def _call_tz_localize(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    import pandas as pd

    times = args[0]
    if isinstance(times.dtype, pd.ArrowDtype) and node.kwargs["ambiguous"] != "raise":
        # (eager pandas has no choice between the two times for Arrow columns)
        from pandas.lazy.backends.arrow.datetime import arrow_dt_tz_localize

        moments = arrow_dt_tz_localize(times.array._pa_array, **node.kwargs)
        array = pd.arrays.ArrowExtensionArray(moments)
        return pd.Series(array, index=times.index, name=times.name)
    return times.dt.tz_localize(**node.kwargs)


def _call_str_count(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    pattern = args[1]
    return args[0].str.count(pattern)


def _call_str_find(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    sub = args[1]
    start = node.kwargs.get("start", 0)
    end = node.kwargs.get("end")
    return args[0].str.find(sub, start=start, end=end)


def _call_str_match(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    pattern = args[1]
    return args[0].str.match(pattern)


def _call_str_split(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    pattern = args[1]
    n = args[2] if len(args) > 2 else -1
    regex = node.kwargs.get("regex", False)
    return args[0].str.split(pattern, n=n, regex=regex)


def _call_str_rsplit(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    pattern = args[1]
    n = args[2] if len(args) > 2 else -1
    return args[0].str.rsplit(pattern, n=n)


def _arrow_bool_as_int(values: pd.Series) -> pd.Series:
    """A ``bool[pyarrow]`` column as ``int64[pyarrow]``; anything else as
    it is.

    Eager has no cumulative function, deviation or median for
    ``bool[pyarrow]`` (it raises), while a NumPy or masked boolean column
    counts as 0 / 1 there. Here the Arrow one does too.
    """
    import pyarrow as pa

    arrow = getattr(getattr(values, "dtype", None), "pyarrow_dtype", None)
    if arrow is not None and pa.types.is_boolean(arrow):
        return values.astype("int64[pyarrow]")
    return values


def _arrow_bool_extreme(values: pd.Series, func: str) -> pd.Series:
    """cum_min / cum_max: a ``bool[pyarrow]`` column stays one."""
    as_int = _arrow_bool_as_int(values)
    result = getattr(as_int, func)()
    return result if as_int is values else result.astype(values.dtype)


def _call_std(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    ddof = node.kwargs.get("ddof", 1)
    return _accumulated(_arrow_bool_as_int(args[0]), "std", ddof=ddof)


def _call_median(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    return _arrow_bool_as_int(args[0]).median()


def _call_var(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    ddof = node.kwargs.get("ddof", 1)
    return _accumulated(_arrow_bool_as_int(args[0]), "var", ddof=ddof)


def _call_ffill(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    func = node.function
    return getattr(args[0], func)(limit=node.kwargs.get("limit"))


def _call_row_number(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    # Row number is 1-based
    from pandas import Series

    return Series(range(1, len(args[0]) + 1), index=args[0].index)


def _call_may_be_first(ev: Evaluator, node: Call, args: list[object]) -> pd.Series:
    # Made by the optimizer: the filter that follows drops the rows.
    from pandas import Series

    return Series(True, index=ev._df.index)


def _call_row_index(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    # Row index is 0-based by default, with optional offset.
    # Align to the input index so downstream DataFrame construction
    # does not misalign rows for non-RangeIndex inputs.
    from pandas import Series

    offset = node.kwargs.get("offset", 0)
    return Series(range(offset, offset + len(ev._df)), index=ev._df.index)


def _call_lag(ev: Evaluator, node: Call, args: list[Any]) -> ExtensionArray | pd.Series:
    return ev._lagged(node, args[0], None)


def _call_shift(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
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
    return _typed_missing(result, args[0])


def _typed_missing(result: pd.Series, source: pd.Series) -> pd.Series:
    """A shifted or differenced NumPy bool column as a masked ``boolean``
    column: the rows without a neighbour are missing, and eager's answer,
    an object column of bools and NaN, has no type to plan with."""
    if getattr(source, "dtype", None) == np.dtype(bool) and result.dtype == object:
        return result.astype("boolean")
    return result


def _call_clip(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    # Parity with the physical evaluator (was eager-unimplemented).
    values = args[0]
    lower, upper = node.kwargs.get("lower"), node.kwargs.get("upper")
    dtype = getattr(values, "dtype", None)
    fractional = any(
        isinstance(bound, (float, np.floating)) and not float(bound).is_integer()
        for bound in (lower, upper)
    )
    if fractional and getattr(dtype, "kind", "") in "iu":
        # a float column in the same storage (eager raises for a masked or
        # Arrow integer column)
        values = values.astype(
            _storage_dtype(dtype, "float64", "Float64", "double[pyarrow]")
        )
    return values.clip(lower, upper)


def _call_diff(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    periods = node.kwargs.get("periods", 1)
    source = getattr(args[0], "dtype", None)
    if isinstance(source, np.dtype) and source.kind in "iu":
        # exact where pandas' int64 difference wraps (2**62 - -2**62)
        from pandas import Series
        from pandas.lazy.backends.numpy.neighbors import numpy_diff

        values = args[0].to_numpy()
        return Series(numpy_diff(values, periods), index=args[0].index)
    result = args[0].diff(periods)
    if source in (np.dtype("int8"), np.dtype("int16")):
        # float64, as for every other integer width (eager: float32)
        return result.astype(np.float64)
    return _typed_missing(result, args[0])


def _call_pct_change(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    # fill_method=None: no implicit forward-fill (pandas' default
    # going forward, and what the NumPy kernel computes)
    return args[0].pct_change(node.kwargs.get("periods", 1), fill_method=None)


def _cumulative_mean(values: pd.Series) -> pd.Series:
    """The mean of the values so far that are not missing; a missing row
    stays missing, as in ``cumsum`` (pandas has no ``cummean``)."""
    return values.cumsum() / values.notna().cumsum()


def _first_valid(values: pd.Series, last: bool = False) -> Any:
    """The first (last) value that is not missing, as a grouped ``first``."""
    valid = values.dropna()
    if len(valid) == 0:
        return None
    return valid.iloc[-1 if last else 0]


def _accumulated(
    values: pd.Series, func: str, **options: int
) -> float | np.floating | NAType:
    """The sum, mean, std or var of a column; of a float32 one, added up in
    float64 and rounded once (see ``float32_as_float64``)."""
    import pandas as pd

    wide = float32_as_float64(values)
    result = getattr(wide, func)(**options)
    if wide is not values and str(values.dtype) != "float[pyarrow]":
        return result if result is pd.NA else np.float32(result)
    return result


def _call_quantile(ev: Evaluator, node: Call, args: list[Any]) -> Any:
    import pandas as pd

    interpolation = node.kwargs.get("interpolation", "linear")
    values = bools_as_integers(args[0])
    result = values.quantile(node.kwargs.get("q", 0.5), interpolation=interpolation)
    if values is not args[0] and interpolation in ELEMENT_INTERPOLATIONS:
        # a boolean column: the value it holds there, not 0 / 1
        return result if pd.isna(result) else bool(result)
    return result


def _call_cum_mean(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    return _cumulative_mean(_arrow_bool_as_int(args[0]))


def _rolling(node: Call, args: list[Any]) -> Any:
    return args[0].rolling(
        node.kwargs.get("window"), min_periods=node.kwargs.get("min_periods")
    )


def _rolled(name: str) -> Callable[..., Any]:
    """The evaluation of ``rolling_<name>`` by the method ``name`` of eager's rolling
    windows (floats, NaN where a window has too few values)."""

    def evaluate(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
        options = {
            key: value
            for key, value in node.kwargs.items()
            if key not in ("window", "min_periods")
        }
        return getattr(_rolling(node, args), name)(*args[1:], **options)

    return evaluate


def _rolled_place(place: Callable[..., Any]) -> Callable[..., Any]:
    """The evaluation of ``rolling_argmin`` / ``rolling_argmax``: the place of the first
    such value, counted from the window's start, missing values skipped."""

    def evaluate(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
        least = node.kwargs.get("min_periods")
        least = node.kwargs["window"] if least is None else max(least, 1)

        def of_window(values: pd.Series) -> Any:
            if values.count() < least:
                return np.nan
            return place(values.to_numpy(dtype=np.float64, na_value=np.nan))

        return _rolling(node, args).apply(of_window, raw=False)

    return evaluate


def _call_rolling_quantile(ev: Evaluator, node: Call, args: list[Any]) -> pd.Series:
    return _rolling(node, args).quantile(node.kwargs["quantile"])


def _holds_dates(column: object) -> bool:
    """Whether an object column has ``datetime.date`` objects only, or no value."""
    if getattr(column, "dtype", None) != object:
        return False
    return lib.infer_dtype(column, skipna=True) in ("date", "empty")


def _numpy_int_width(value: object) -> int:
    """The bytes of a NumPy integer column's values, 0 for anything else."""
    dtype = getattr(value, "dtype", None)
    if isinstance(dtype, np.dtype) and dtype.kind in "iu":
        return dtype.itemsize
    return 0


# Arithmetic whose narrow integer columns are widened to the planned type
# beside a scalar integer (``Evaluator._integers_widened_to_plan``).
_WIDENED_ARITHMETIC = frozenset(
    {"add", "subtract", "multiply", "floor_divide", "modulo", "power"}
)

# Functions that take a single value as they take a column (or read no argument).
_OF_VALUES = _WIDENED_ARITHMETIC | {
    *("divide", "negate", "abs", "is_null", "is_not_null", "and_", "or_"),
    *("equal", "not_equal", "less", "less_equal", "greater", "greater_equal"),
    *("case_when", "coalesce", "window", "row_number", "row_index"),
}


def reads_a_column(function: str) -> bool:
    """Whether ``function`` calls the methods of a column on its first argument."""
    return function not in _OF_VALUES


# How the pandas evaluator computes each function: ``rule(evaluator, node,
# args)`` with ``args`` the evaluated arguments.
_CALLS: dict[str, Callable[..., Any]] = {
    # Arithmetic operations
    "add": lambda ev, node, args: args[0] + args[1],
    "subtract": lambda ev, node, args: args[0] - args[1],
    "multiply": lambda ev, node, args: args[0] * args[1],
    "divide": lambda ev, node, args: args[0] / args[1],
    "floor_divide": lambda ev, node, args: _arrow_or_eager(
        "floor_divide", args[0], args[1], operator.floordiv
    ),
    "modulo": lambda ev, node, args: _arrow_or_eager(
        "modulo", args[0], args[1], operator.mod
    ),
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
    "between": _call_between,
    # String operations
    "str_lower": lambda ev, node, args: args[0].str.lower(),
    "str_upper": lambda ev, node, args: args[0].str.upper(),
    "str_len": lambda ev, node, args: args[0].str.len(),
    "str_len_bytes": _call_str_len_bytes,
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
    "str_ljust": lambda ev, node, args: args[0].str.ljust(args[1], *args[2:3]),
    "str_rjust": lambda ev, node, args: args[0].str.rjust(args[1], *args[2:3]),
    "str_repeat": lambda ev, node, args: args[0].str.repeat(args[1]),
    "str_get": lambda ev, node, args: args[0].str.get(args[1]),
    "str_normalize": lambda ev, node, args: args[0].str.normalize(args[1]),
    "str_pad": _call_str_pad,
    "str_zfill": _call_str_zfill,
    "text_part": _call_text_part,
    "text_group": _call_text_group,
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
    "sum": lambda ev, node, args: _accumulated(args[0], "sum"),
    "mean": lambda ev, node, args: _accumulated(args[0], "mean"),
    "min": lambda ev, node, args: args[0].min(),
    "max": lambda ev, node, args: args[0].max(),
    "count": lambda ev, node, args: args[0].count(),
    "std": _call_std,
    "var": _call_var,
    "first": lambda ev, node, args: _first_valid(args[0]),
    "last": lambda ev, node, args: _first_valid(args[0], last=True),
    "median": _call_median,
    "any": _text_truth("any"),
    "all": _text_truth("all"),
    "product": lambda ev, node, args: args[0].prod(),
    "quantile": _call_quantile,
    "n_unique": lambda ev, node, args: one_zero(args[0]).nunique(),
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
    "dt_time": lambda ev, node, args: args[0].dt.time,
    "dt_days_in_month": lambda ev, node, args: args[0].dt.days_in_month,
    "dt_truncate": lambda ev, node, args: row_functions.truncate(
        args[0], node.kwargs["unit"]
    ),
    "dt_month_end": lambda ev, node, args: row_functions.month_end(args[0]),
    "dt_floor": lambda ev, node, args: args[0].dt.floor(node.kwargs["unit"]),
    "dt_ceil": lambda ev, node, args: args[0].dt.ceil(node.kwargs["unit"]),
    "dt_round": lambda ev, node, args: args[0].dt.round(node.kwargs["unit"]),
    "dt_normalize": lambda ev, node, args: args[0].dt.normalize(),
    "dt_strftime": lambda ev, node, args: args[0].dt.strftime(node.kwargs["format"]),
    "dt_tz_convert": lambda ev, node, args: args[0].dt.tz_convert(node.kwargs["tz"]),
    "dt_tz_localize": _call_tz_localize,
    # Conditional operations
    "case_when": lambda ev, node, args: ev._evaluate_case_when(node),
    # Null handling
    "fill_null": lambda ev, node, args: ev._evaluate_fill_null(args[0], args[1]),
    "coalesce": lambda ev, node, args: ev._evaluate_coalesce(args),
    "ffill": _call_ffill,
    "bfill": _call_ffill,
    "interpolate_linear": lambda ev, node, args: args[0].interpolate(method="linear"),
    # Window functions
    "rank": lambda ev, node, args: args[0].rank(
        method=node.kwargs.get("method", "min"),
        ascending=node.kwargs.get("ascending", True),
    ),
    "dense_rank": lambda ev, node, args: args[0].rank(method="dense"),
    "row_number": _call_row_number,
    "row_index": _call_row_index,
    "may_be_first": _call_may_be_first,
    "lag": _call_lag,
    "lead": _call_lag,
    "shift": _call_shift,
    "clip": _call_clip,
    **{
        name: lambda ev, node, args: row_functions.number_function(
            node.function, args[0]
        )
        for name in ("sqrt", "exp", "log", "log2", "log10", "log1p", "floor", "ceil")
    },
    "round": lambda ev, node, args: args[0].round(node.kwargs["decimals"]),
    "round_away": lambda ev, node, args: row_functions.round_away(
        args[0], node.kwargs["decimals"]
    ),
    "diff": _call_diff,
    "pct_change": _call_pct_change,
    "cum_sum": lambda ev, node, args: _arrow_bool_as_int(args[0]).cumsum(),
    "cum_min": lambda ev, node, args: _arrow_bool_extreme(args[0], "cummin"),
    "cum_max": lambda ev, node, args: _arrow_bool_extreme(args[0], "cummax"),
    "cum_mean": _call_cum_mean,
    "cum_prod": lambda ev, node, args: _arrow_bool_as_int(args[0]).cumprod(),
    # Rolling window operations - convert to nullable dtype if NaN introduced
    # Operations that preserve dtype: sum, min, max
    # Operations that produce floats: mean, std, var, median
    **{
        f"rolling_{name}": _rolled(name)
        for name in (
            *("sum", "mean", "min", "max", "std", "var", "median", "rank", "count"),
            *("skew", "kurt", "cov", "corr", "apply"),
        )
    },
    "rolling_quantile": _call_rolling_quantile,
    "rolling_argmax": _rolled_place(np.nanargmax),
    "rolling_argmin": _rolled_place(np.nanargmin),
}
