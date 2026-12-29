"""
Expression building API for lazy pandas.

Provides col(), lit(), and the Expr class for building expression trees.
"""

from __future__ import annotations

from functools import lru_cache
from typing import (
    TYPE_CHECKING,
    Any,
    Literal as OneOf,
    NoReturn,
    cast,
)

import numpy as np

from pandas.core.dtypes.common import (
    is_list_like,
    pandas_dtype,
)

from pandas.lazy.ir import (
    Alias,
    Call,
    Cast,
    FieldRef,
    IRNode,
    Literal,
)
from pandas.lazy.naming import extract_output_name  # noqa: F401
from pandas.lazy.types import (
    LazyDtype,
    column_names,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pandas import Index


def _to_expr(value: Any) -> Expr:
    """Convert a value to an Expr, wrapping non-Expr values as Literal."""
    if isinstance(value, Expr):
        return value
    return Expr(Literal(_one_value(value)))


def _one_value[T](value: T) -> T:
    """``value`` if it is a single value, the only kind of constant there is."""
    if is_list_like(value):
        raise TypeError(
            f"a constant in an expression is one value, got {type(value).__name__}. "
            "Put an array into a column of the frame before .lazy(), and test "
            "membership with .isin(values)"
        )
    return value


def _arithmetic(function: str, left: Any, right: Any) -> Expr:
    return Expr(Call(function, (_operand(left), _operand(right))))


def _operand(value: Any) -> IRNode:
    """An operand of arithmetic. A NumPy number counts as the Python one, as in eager
    pandas: it does not widen the column it meets."""
    node = _to_expr(value)._ir
    if (
        isinstance(node, Literal)
        and node.dtype is None
        and isinstance(node.value, (np.integer, np.floating))
        and not isinstance(node.value, np.timedelta64)
    ):
        return Literal(node.value.item())
    return node


def _whole(name: str, value: object, least: int | None = None) -> int:
    """``value`` as the whole number that an argument such as a row count is."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a whole number, got {value!r}")
    if least is not None and value < least:
        raise ValueError(f"{name} must be at least {least}, got {value}")
    return int(value)


def _whole_or_none(name: str, value: object, least: int | None = None) -> int | None:
    return None if value is None else _whole(name, value, least)


def _fraction(name: str, value: object) -> float:
    """``value`` as a number from 0 to 1."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be one number from 0 to 1, got {value!r}")
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be from 0 to 1, got {value}")
    return float(value)


_INTERPOLATIONS = ("linear", "lower", "higher", "midpoint", "nearest")


def _is_dtype(dtype: object) -> bool:
    """Whether a cast can name ``dtype``."""
    if isinstance(dtype, str):
        return _is_dtype_name(dtype)
    if dtype is None:
        # (NumPy would read float64)
        return False
    if isinstance(dtype, LazyDtype):
        return True
    try:
        pandas_dtype(dtype)
    except TypeError:
        return False
    return True


@lru_cache(maxsize=256)
def _is_dtype_name(name: str) -> bool:
    try:
        pandas_dtype(name)
    except TypeError:
        return False
    return True


def _text(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be text, got {value!r}")
    return value


def _fill(value: object) -> str:
    if not isinstance(value, str) or len(value) != 1:
        raise TypeError(f"fillchar must be one character, got {value!r}")
    return value


def _affixes(value: object) -> str | tuple[str, ...]:
    """The text, or tuple of texts, that startswith and endswith look for."""
    if isinstance(value, tuple) and all(isinstance(item, str) for item in value):
        return value
    return _text("pattern", value)


def _one_of(name: str, value: object, allowed: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
    return value


def col(name: str) -> Expr:
    """
    Reference a column by name.

    Parameters
    ----------
    name : str
        The name of the column to reference.

    Returns
    -------
    Expr
        An expression referencing the column.

    Examples
    --------
    >>> from pandas.lazy import col
    >>> expr = col("a")
    >>> expr
    Expr(FieldRef('a'))
    """
    if not isinstance(name, str):
        raise TypeError(f"Column name must be a string, got {type(name).__name__}")
    return _column(name)


@lru_cache(maxsize=4096)
def _column(name: str) -> Expr:
    # (the operators that select or rename name every column of their input)
    return Expr(FieldRef(name))


def whole_frame(columns: Index) -> tuple[Expr, ...]:
    """Each column of a frame as it is."""
    from pandas import StringDtype

    names: Iterable[str] = columns
    if isinstance(columns.dtype, StringDtype) and not columns.hasnans:
        # (known from the last query on the frame)
        names = column_names(columns)
    other = next((name for name in names if not isinstance(name, str)), None)
    if columns.nlevels > 1:
        raise TypeError(
            "lazy pandas names columns by text, and this frame's columns are a "
            f"MultiIndex (first label {other!r}). Flatten them first, for example "
            "df.set_axis(['_'.join(label) for label in df.columns], axis=1).lazy()"
        )
    if other is not None:
        raise TypeError(
            "lazy pandas names columns by text, and this frame has the label "
            f"{other!r} ({type(other).__name__}). Rename the columns first, for "
            "example df.rename(columns=str).lazy()"
        )
    return tuple(map(col, names))


def lit(value: Any, dtype: LazyDtype | None = None) -> Expr:
    """
    Create a literal value expression.

    Parameters
    ----------
    value : Any
        The literal value.
    dtype : LazyDtype, optional
        The type of the literal. If not provided, it will be inferred.

    Returns
    -------
    Expr
        An expression representing the literal value.

    Examples
    --------
    >>> from pandas.lazy import lit
    >>> expr = lit(42)
    >>> expr
    Expr(Literal(42))
    """
    return Expr(Literal(_one_value(value), dtype))


# the method of an expression for a NumPy function of one argument, and the
# operator (and its reflection) for one of two
_UFUNC_METHODS = {
    "sqrt": "sqrt",
    "exp": "exp",
    "log": "log",
    "log2": "log2",
    "log10": "log10",
    "log1p": "log1p",
    "floor": "floor",
    "ceil": "ceil",
    "absolute": "abs",
    "negative": "__neg__",
    "positive": "__pos__",
    "invert": "__invert__",
}
_UFUNC_OPERATORS = {
    "add": ("__add__", "__radd__"),
    "subtract": ("__sub__", "__rsub__"),
    "multiply": ("__mul__", "__rmul__"),
    "divide": ("__truediv__", "__rtruediv__"),
    "floor_divide": ("__floordiv__", "__rfloordiv__"),
    "remainder": ("__mod__", "__rmod__"),
    "power": ("__pow__", "__rpow__"),
    "bitwise_and": ("__and__", "__rand__"),
    "bitwise_or": ("__or__", "__ror__"),
    "greater": ("__gt__", "__lt__"),
    "greater_equal": ("__ge__", "__le__"),
    "less": ("__lt__", "__gt__"),
    "less_equal": ("__le__", "__ge__"),
    "equal": ("__eq__", "__eq__"),
    "not_equal": ("__ne__", "__ne__"),
}

# what a method of eager pandas is called here
_EAGER_NAMES = {
    "isna": "is_null",
    "isnull": "is_null",
    "notna": "is_not_null",
    "notnull": "is_not_null",
    "fillna": "fill_null",
    "astype": "cast",
    "cumsum": "cum_sum",
    "cumprod": "cum_prod",
    "cummax": "cum_max",
    "cummin": "cum_min",
    "nunique": "n_unique",
    "prod": "product",
    "rename": "alias",
}


class Expr:
    """
    Expression builder with operator overloading.

    Wraps an IR node and provides methods/operators for building
    expression trees. This class is immutable - all operations return
    new Expr instances.

    Examples
    --------
    >>> from pandas.lazy import col, lit
    >>> expr = col("a") + col("b")
    >>> expr = col("a") > 0
    >>> expr = col("a").alias("new_name")
    """

    __slots__ = ("_ir",)

    def __init__(self, node: IRNode) -> None:
        self._ir = node

    def alias(self, name: str) -> Expr:
        """
        Give this expression an output name.

        Parameters
        ----------
        name : str
            The name for the output column.

        Returns
        -------
        Expr
            A new expression with the alias.

        Examples
        --------
        >>> from pandas.lazy import col
        >>> expr = col("a").alias("new_a")
        """
        if not isinstance(name, str):
            raise TypeError(f"Alias name must be a string, got {type(name).__name__}")
        return Expr(Alias(self._ir, name))

    def __repr__(self) -> str:
        return f"Expr({self._ir!r})"

    # an array or a Series beside an expression is refused as a constant;
    # without these NumPy and pandas make an expression of each element
    __pandas_priority__ = 5000

    def __array_ufunc__(
        self, ufunc: np.ufunc, method: str, *inputs: object, **kwargs: object
    ) -> Expr:
        """``np.sqrt(col("a"))`` and the like, as the method of that name."""
        if method == "__call__" and not kwargs:
            name = ufunc.__name__
            if len(inputs) == 1 and name in _UFUNC_METHODS:
                return getattr(self, _UFUNC_METHODS[name])()
            if len(inputs) == 2 and name in _UFUNC_OPERATORS:
                # (NumPy hands its own numbers over as arrays without dimensions)
                left, right = (
                    value[()]
                    if isinstance(value, np.ndarray) and value.ndim == 0
                    else value
                    for value in inputs
                )
                forward, reflected = _UFUNC_OPERATORS[name]
                if isinstance(left, Expr):
                    return getattr(left, forward)(right)
                return getattr(right, reflected)(left)
        raise TypeError(f"np.{ufunc.__name__} cannot be applied to an expression")

    if not TYPE_CHECKING:

        def __getattr__(self, name: str) -> NoReturn:
            # (only reached for a name the class lacks)
            hint = ""
            if name in _EAGER_NAMES:
                hint = f"; it is called {_EAGER_NAMES[name]} here"
            raise AttributeError(f"'Expr' object has no attribute {name!r}{hint}")

    # -------------------------------------------------------------------------
    # Arithmetic operators
    # -------------------------------------------------------------------------

    def __add__(self, other: Any) -> Expr:
        """Add two expressions: col("a") + col("b") or col("a") + 1"""
        return _arithmetic("add", self, other)

    def __radd__(self, other: Any) -> Expr:
        """Reverse add: 1 + col("a")"""
        return _arithmetic("add", other, self)

    def __sub__(self, other: Any) -> Expr:
        """Subtract: col("a") - col("b") or col("a") - 1"""
        return _arithmetic("subtract", self, other)

    def __rsub__(self, other: Any) -> Expr:
        """Reverse subtract: 1 - col("a")"""
        return _arithmetic("subtract", other, self)

    def __mul__(self, other: Any) -> Expr:
        """Multiply: col("a") * col("b") or col("a") * 2"""
        return _arithmetic("multiply", self, other)

    def __rmul__(self, other: Any) -> Expr:
        """Reverse multiply: 2 * col("a")"""
        return _arithmetic("multiply", other, self)

    def __truediv__(self, other: Any) -> Expr:
        """Divide: col("a") / col("b") or col("a") / 2"""
        return _arithmetic("divide", self, other)

    def __rtruediv__(self, other: Any) -> Expr:
        """Reverse divide: 1 / col("a")"""
        return _arithmetic("divide", other, self)

    def __floordiv__(self, other: Any) -> Expr:
        """Floor divide: col("a") // col("b") or col("a") // 2"""
        return _arithmetic("floor_divide", self, other)

    def __rfloordiv__(self, other: Any) -> Expr:
        """Reverse floor divide: 10 // col("a")"""
        return _arithmetic("floor_divide", other, self)

    def __mod__(self, other: Any) -> Expr:
        """Modulo: col("a") % col("b") or col("a") % 2"""
        return _arithmetic("modulo", self, other)

    def __rmod__(self, other: Any) -> Expr:
        """Reverse modulo: 10 % col("a")"""
        return _arithmetic("modulo", other, self)

    def __pow__(self, other: Any) -> Expr:
        """Power: col("a") ** 2"""
        return _arithmetic("power", self, other)

    def __rpow__(self, other: Any) -> Expr:
        """Reverse power: 2 ** col("a")"""
        return _arithmetic("power", other, self)

    # -------------------------------------------------------------------------
    # Unary operators
    # -------------------------------------------------------------------------

    def __neg__(self) -> Expr:
        """Negate: -col("a")"""
        return Expr(Call("negate", (self._ir,)))

    def __pos__(self) -> Expr:
        """Positive (identity): +col("a")"""
        return self  # No-op, return self

    def __abs__(self) -> Expr:
        """Absolute value: abs(col("a"))"""
        return Expr(Call("abs", (self._ir,)))

    def abs(self) -> Expr:
        """
        Absolute value of each element.

        Examples
        --------
        >>> col("change").abs()
        """
        return Expr(Call("abs", (self._ir,)))

    # -------------------------------------------------------------------------
    # Comparison operators
    # -------------------------------------------------------------------------

    def __eq__(self, other: object) -> Expr:  # type: ignore[override]
        """Equal: col("a") == col("b") or col("a") == 1"""
        return Expr(Call("equal", (self._ir, _to_expr(other)._ir)))

    def __ne__(self, other: object) -> Expr:  # type: ignore[override]
        """Not equal: col("a") != col("b") or col("a") != 1"""
        return Expr(Call("not_equal", (self._ir, _to_expr(other)._ir)))

    def __lt__(self, other: Any) -> Expr:
        """Less than: col("a") < col("b") or col("a") < 1"""
        return Expr(Call("less", (self._ir, _to_expr(other)._ir)))

    def __le__(self, other: Any) -> Expr:
        """Less than or equal: col("a") <= col("b") or col("a") <= 1"""
        return Expr(Call("less_equal", (self._ir, _to_expr(other)._ir)))

    def __gt__(self, other: Any) -> Expr:
        """Greater than: col("a") > col("b") or col("a") > 1"""
        return Expr(Call("greater", (self._ir, _to_expr(other)._ir)))

    def __ge__(self, other: Any) -> Expr:
        """Greater than or equal: col("a") >= col("b") or col("a") >= 1"""
        return Expr(Call("greater_equal", (self._ir, _to_expr(other)._ir)))

    def __bool__(self) -> bool:
        """Expr has no boolean value — guard against Python ``and``/``or``/``not``.

        ``__eq__`` and the other comparisons build new expressions rather than
        returning a bool, so ``col("a") and col("b")`` or ``if col("a") == 1``
        would otherwise silently keep only one operand. Raise instead, pointing
        to the element-wise ``&``/``|``/``~`` operators.
        """
        raise TypeError(
            "The truth value of an Expr is ambiguous. Use '&', '|', '~' for "
            "element-wise boolean logic (e.g. (col('a') > 0) & (col('b') < 10)) "
            "instead of 'and', 'or', 'not'."
        )

    # -------------------------------------------------------------------------
    # Logical operators
    # -------------------------------------------------------------------------

    def __and__(self, other: Expr) -> Expr:
        """Logical AND: (col("a") > 0) & (col("b") < 10)"""
        return Expr(Call("and_", (self._ir, _to_expr(other)._ir)))

    def __rand__(self, other: Any) -> Expr:
        """Reverse AND"""
        return Expr(Call("and_", (_to_expr(other)._ir, self._ir)))

    def __or__(self, other: Expr) -> Expr:
        """Logical OR: (col("a") > 0) | (col("b") < 10)"""
        return Expr(Call("or_", (self._ir, _to_expr(other)._ir)))

    def __ror__(self, other: Any) -> Expr:
        """Reverse OR"""
        return Expr(Call("or_", (_to_expr(other)._ir, self._ir)))

    def __invert__(self) -> Expr:
        """Logical NOT: ~(col("a") > 0)"""
        return Expr(Call("invert", (self._ir,)))

    # -------------------------------------------------------------------------
    # Null checks
    # -------------------------------------------------------------------------

    def is_null(self) -> Expr:
        """Check if values are null/NA: col("a").is_null()"""
        return Expr(Call("is_null", (self._ir,)))

    def is_not_null(self) -> Expr:
        """Check if values are not null/NA: col("a").is_not_null()"""
        return Expr(Call("is_not_null", (self._ir,)))

    def isin(self, values: Iterable[Any]) -> Expr:
        """
        Check if values are contained in a set of values.

        Parameters
        ----------
        values : list, tuple, set, array, Series or other iterable
            The values to check membership against.

        Returns
        -------
        Expr
            Boolean expression indicating membership.

        Examples
        --------
        >>> col("payment_type").isin([1, 2])
        >>> col("region").isin(["North", "South", "East"])
        """
        if isinstance(values, Expr) or not is_list_like(values):
            raise TypeError(
                "isin takes a list of values (or a tuple, set, array or Series), "
                f"got {type(values).__name__}"
            )
        values = list(values)
        # Pass values as a kwarg since it's a set, not a column reference
        return Expr(Call("isin", (self._ir,), {"values": values}))

    def fill_null(self, value: Any) -> Expr:
        """
        Fill null values with a replacement value.

        Parameters
        ----------
        value : Any
            The value to use for filling nulls. Can be a scalar or Expr.

        Returns
        -------
        Expr
            Expression with nulls filled.

        Raises
        ------
        TypeError
            At collection, when a scalar ``value`` is of another kind than
            the column (text into numbers, a number into text). The column
            keeps its type on every storage; eager ``fillna`` turns a NumPy
            column into an object one instead. A float column takes an
            integer, an integer column a float without a fraction, and an
            object column anything.

        Examples
        --------
        >>> col("a").fill_null(0)
        >>> col("a").fill_null(col("b"))
        """
        return Expr(Call("fill_null", (self._ir, _to_expr(value)._ir)))

    def cast(self, dtype: Any) -> Expr:
        """
        Cast expression to a different dtype.

        Parameters
        ----------
        dtype : dtype
            The target dtype. Can be a numpy dtype, pandas dtype string,
            or Python type (int, float, str, bool).

        Returns
        -------
        Expr
            Expression cast to the target dtype.

        Examples
        --------
        >>> col("a").cast("float64")
        >>> col("a").cast(int)
        >>> col("a").cast("string")
        """
        if not _is_dtype(dtype):
            raise TypeError(f"cast: {dtype!r} is not a dtype")
        return Expr(Cast(self._ir, dtype))

    # -------------------------------------------------------------------------
    # Aggregation methods
    # -------------------------------------------------------------------------

    def sum(self) -> Expr:
        """
        Compute the sum of values.

        Returns
        -------
        Expr
            Aggregation expression.

        Examples
        --------
        >>> col("a").sum()
        """
        return Expr(Call("sum", (self._ir,), is_aggregate=True))

    def mean(self) -> Expr:
        """
        Compute the mean of values.

        Returns
        -------
        Expr
            Aggregation expression.

        Examples
        --------
        >>> col("a").mean()
        """
        return Expr(Call("mean", (self._ir,), is_aggregate=True))

    def min(self) -> Expr:
        """
        Compute the minimum value.

        Returns
        -------
        Expr
            Aggregation expression.

        Examples
        --------
        >>> col("a").min()
        """
        return Expr(Call("min", (self._ir,), is_aggregate=True))

    def max(self) -> Expr:
        """
        Compute the maximum value.

        Returns
        -------
        Expr
            Aggregation expression.

        Examples
        --------
        >>> col("a").max()
        """
        return Expr(Call("max", (self._ir,), is_aggregate=True))

    def count(self) -> Expr:
        """
        Count non-null values.

        Returns
        -------
        Expr
            Aggregation expression.

        Examples
        --------
        >>> col("a").count()
        """
        return Expr(Call("count", (self._ir,), is_aggregate=True))

    def std(self, ddof: int = 1) -> Expr:
        """
        Compute the standard deviation.

        Parameters
        ----------
        ddof : int, default 1
            Delta degrees of freedom.

        Returns
        -------
        Expr
            Aggregation expression.

        Examples
        --------
        >>> col("a").std()
        """
        return Expr(
            Call(
                "std", (self._ir,), {"ddof": _whole("ddof", ddof, 0)}, is_aggregate=True
            )
        )

    def var(self, ddof: int = 1) -> Expr:
        """
        Compute the variance.

        Parameters
        ----------
        ddof : int, default 1
            Delta degrees of freedom.

        Returns
        -------
        Expr
            Aggregation expression.

        Examples
        --------
        >>> col("a").var()
        """
        return Expr(
            Call(
                "var", (self._ir,), {"ddof": _whole("ddof", ddof, 0)}, is_aggregate=True
            )
        )

    def corr(self, other: Expr) -> Expr:
        """
        Pearson correlation coefficient between this expression and ``other``.

        Composed from sums so it works inside ``group_by().agg(...)`` (and as
        a global aggregate) without a dedicated kernel: the engine computes the
        six leaf sums - n, Sx, Sy, Sxx, Syy, Sxy - and evaluates the closed
        form ``(n*Sxy - Sx*Sy) / sqrt((n*Sxx - Sx^2)(n*Syy - Sy^2))`` as a
        post-aggregation projection. The mean of each whole column is taken off
        first: of values near 1e9 that differ by 10 the sums of squares are the
        same in all their digits. A side of one value has no correlation.

        Examples
        --------
        >>> ldf.group_by("g").agg(col("x").corr(col("y")).alias("r"))
        """
        # Pairwise-complete: restrict both sides to the rows where BOTH are
        # present, so all six leaf sums range over the same rows (matching
        # ``pandas.Series.corr``). Mask with a float NaN sentinel (skipped by
        # sum/count) rather than ``* 0`` (which the optimizer folds away) or a
        # null literal (which makes the masked column object-dtyped and breaks
        # the grouped-aggregate decomposition).
        nan = lit(float("nan"))
        xp = when(other.is_null()).then(nan).otherwise(self - self.mean())
        yp = when(self.is_null()).then(nan).otherwise(other - other.mean())
        n = xp.count()
        sx, sy = xp.sum(), yp.sum()
        sxx, syy, sxy = (xp * xp).sum(), (yp * yp).sum(), (xp * yp).sum()
        numerator = n * sxy - sx * sy
        denominator = ((n * sxx - sx * sx) * (n * syy - sy * sy)) ** 0.5
        result = (numerator / denominator).clip(-1.0, 1.0)
        differ = (xp.min() < xp.max()) & (yp.min() < yp.max())
        return when(differ).then(result).otherwise(nan)

    def first(self) -> Expr:
        """
        Get the first value.

        Returns
        -------
        Expr
            Aggregation expression.

        Examples
        --------
        >>> col("a").first()
        """
        return Expr(Call("first", (self._ir,), is_aggregate=True))

    def last(self) -> Expr:
        """
        Get the last value.

        Returns
        -------
        Expr
            Aggregation expression.

        Examples
        --------
        >>> col("a").last()
        """
        return Expr(Call("last", (self._ir,), is_aggregate=True))

    def n_unique(self) -> Expr:
        """
        Count unique values.

        Returns
        -------
        Expr
            Aggregation expression.

        Examples
        --------
        >>> col("a").n_unique()
        """
        return Expr(Call("n_unique", (self._ir,), is_aggregate=True))

    def median(self) -> Expr:
        """
        Compute the median value.

        Returns
        -------
        Expr
            Aggregation expression.

        Examples
        --------
        >>> col("a").median()
        """
        return Expr(Call("median", (self._ir,), is_aggregate=True))

    def quantile(self, q: float = 0.5, interpolation: str = "linear") -> Expr:
        """
        Compute the quantile value.

        Parameters
        ----------
        q : float, default 0.5
            Quantile to compute (0.0 to 1.0).
        interpolation : str, default "linear"
            Interpolation method.

        Returns
        -------
        Expr
            Aggregation expression.

        Examples
        --------
        >>> col("a").quantile(0.75)
        """
        return Expr(
            Call(
                "quantile",
                (self._ir,),
                {
                    "q": _fraction("q", q),
                    "interpolation": _one_of(
                        "interpolation", interpolation, _INTERPOLATIONS
                    ),
                },
                is_aggregate=True,
            )
        )

    def any(self) -> Expr:
        """
        Check if any value is True.

        Returns
        -------
        Expr
            Aggregation expression.

        Examples
        --------
        >>> col("flag").any()
        """
        return Expr(Call("any", (self._ir,), is_aggregate=True))

    def all(self) -> Expr:
        """
        Check if all values are True.

        Returns
        -------
        Expr
            Aggregation expression.

        Examples
        --------
        >>> col("flag").all()
        """
        return Expr(Call("all", (self._ir,), is_aggregate=True))

    def product(self) -> Expr:
        """
        Compute the product of values.

        Returns
        -------
        Expr
            Aggregation expression.

        Examples
        --------
        >>> col("a").product()
        """
        return Expr(Call("product", (self._ir,), is_aggregate=True))

    # -------------------------------------------------------------------------
    # General transforms
    # -------------------------------------------------------------------------

    def round(
        self,
        decimals: int = 0,
        mode: OneOf["half_to_even", "half_away_from_zero"] = "half_to_even",
    ) -> Expr:
        """
        Round to a number of decimals.

        Parameters
        ----------
        decimals : int, default 0
            Number of decimals. A negative number rounds to tens, hundreds, ...
        mode : {"half_to_even", "half_away_from_zero"}, default "half_to_even"
            Where a value halfway goes: to the even digit as in pandas, or away
            from zero as in SQL.

        Returns
        -------
        Expr
            Expression with rounded values, of the type of the column.

        Examples
        --------
        >>> col("price").round(2)
        """
        if mode == "half_away_from_zero":
            return Expr(
                Call(
                    "round_away",
                    (self._ir,),
                    {"decimals": _whole("decimals", decimals)},
                )
            )
        if mode != "half_to_even":
            raise ValueError(f"mode is half_to_even or half_away_from_zero, not {mode}")
        return Expr(
            Call("round", (self._ir,), {"decimals": _whole("decimals", decimals)})
        )

    def sqrt(self) -> Expr:
        """
        The square root; missing for a negative value.

        Returns
        -------
        Expr
            Expression of floats.

        Examples
        --------
        >>> col("a").sqrt()
        """
        return Expr(Call("sqrt", (self._ir,)))

    def exp(self) -> Expr:
        """
        e to the power of each value.

        Returns
        -------
        Expr
            Expression of floats.

        Examples
        --------
        >>> col("a").exp()
        """
        return Expr(Call("exp", (self._ir,)))

    def log(self) -> Expr:
        """
        The natural logarithm; missing for a negative value.

        Returns
        -------
        Expr
            Expression of floats.

        Examples
        --------
        >>> col("a").log()
        """
        return Expr(Call("log", (self._ir,)))

    def log2(self) -> Expr:
        """
        The logarithm to base 2.

        Returns
        -------
        Expr
            Expression of floats.

        Examples
        --------
        >>> col("a").log2()
        """
        return Expr(Call("log2", (self._ir,)))

    def log10(self) -> Expr:
        """
        The logarithm to base 10.

        Returns
        -------
        Expr
            Expression of floats.

        Examples
        --------
        >>> col("a").log10()
        """
        return Expr(Call("log10", (self._ir,)))

    def log1p(self) -> Expr:
        """
        The natural logarithm of 1 plus each value, exact for small ones.

        Returns
        -------
        Expr
            Expression of floats.

        Examples
        --------
        >>> col("a").log1p()
        """
        return Expr(Call("log1p", (self._ir,)))

    def floor(self) -> Expr:
        """
        Round down to a whole number, in the type of the column.

        Returns
        -------
        Expr
            Expression with whole numbers.

        Examples
        --------
        >>> col("a").floor()
        """
        return Expr(Call("floor", (self._ir,)))

    def ceil(self) -> Expr:
        """
        Round up to a whole number, in the type of the column.

        Returns
        -------
        Expr
            Expression with whole numbers.

        Examples
        --------
        >>> col("a").ceil()
        """
        return Expr(Call("ceil", (self._ir,)))

    def clip(self, lower: Any = None, upper: Any = None) -> Expr:
        """
        Clip (limit) values to a given range.

        Parameters
        ----------
        lower : scalar, optional
            Minimum value. Values below this will be set to lower.
        upper : scalar, optional
            Maximum value. Values above this will be set to upper.

        Returns
        -------
        Expr
            Expression with clipped values.

        Examples
        --------
        >>> col("a").clip(lower=0, upper=100)
        """
        return Expr(Call("clip", (self._ir,), {"lower": lower, "upper": upper}))

    def diff(self, periods: int = 1) -> Expr:
        """
        Calculate the difference between consecutive values.

        Parameters
        ----------
        periods : int, default 1
            Number of periods to shift for calculating difference.

        Returns
        -------
        Expr
            Expression with differences.

        Examples
        --------
        >>> col("a").diff()
        >>> col("a").diff(periods=2)
        """
        return Expr(Call("diff", (self._ir,), {"periods": _whole("periods", periods)}))

    def pct_change(self, periods: int = 1) -> Expr:
        """
        Calculate percentage change between consecutive values.

        Parameters
        ----------
        periods : int, default 1
            Number of periods to shift for calculating change.

        Returns
        -------
        Expr
            Expression with percentage changes.

        Examples
        --------
        >>> col("price").pct_change()
        """
        return Expr(
            Call("pct_change", (self._ir,), {"periods": _whole("periods", periods)})
        )

    def shift(self, periods: int = 1, fill_value: Any = None) -> Expr:
        """
        Shift values by specified number of periods.

        Parameters
        ----------
        periods : int, default 1
            Number of periods to shift. Positive shifts forward.
        fill_value : Any, optional
            Value to use for filling gaps.

        Returns
        -------
        Expr
            Expression with shifted values.

        Examples
        --------
        >>> col("a").shift(1)
        >>> col("a").shift(-1, fill_value=0)
        """
        return Expr(
            Call(
                "shift",
                (self._ir,),
                {"periods": _whole("periods", periods), "fill_value": fill_value},
            )
        )

    def between(self, left: Any, right: Any, inclusive: str = "both") -> Expr:
        """
        Check if values are between left and right bounds.

        Parameters
        ----------
        left : scalar
            Left bound.
        right : scalar
            Right bound.
        inclusive : str, default "both"
            Include boundaries: "both", "neither", "left", or "right".

        Returns
        -------
        Expr
            Boolean expression indicating if values are in range.

        Examples
        --------
        >>> col("a").between(0, 100)
        >>> col("a").between(0, 100, inclusive="left")
        """
        return Expr(
            Call(
                "between",
                (self._ir,),
                {
                    "left": left,
                    "right": right,
                    "inclusive": _one_of(
                        "inclusive", inclusive, ("both", "neither", "left", "right")
                    ),
                },
            )
        )

    def ffill(self, limit: int | None = None) -> Expr:
        """
        Forward fill missing values.

        Parameters
        ----------
        limit : int, optional
            Maximum number of consecutive NaN values to forward fill.

        Returns
        -------
        Expr
            Expression with forward-filled values.

        Examples
        --------
        >>> col("a").ffill()
        >>> col("a").ffill(limit=2)
        """
        return Expr(
            Call("ffill", (self._ir,), {"limit": _whole_or_none("limit", limit, 1)})
        )

    def bfill(self, limit: int | None = None) -> Expr:
        """
        Backward fill missing values.

        Parameters
        ----------
        limit : int, optional
            Maximum number of consecutive NaN values to backward fill.

        Returns
        -------
        Expr
            Expression with backward-filled values.

        Examples
        --------
        >>> col("a").bfill()
        >>> col("a").bfill(limit=2)
        """
        return Expr(
            Call("bfill", (self._ir,), {"limit": _whole_or_none("limit", limit, 1)})
        )

    # -------------------------------------------------------------------------
    # Window functions
    # -------------------------------------------------------------------------

    def over(self, partition_by: str | Expr | list[str | Expr] | None = None) -> Expr:
        """
        Apply aggregation as a window function over partitions.

        This turns an aggregation into a window function that computes
        the aggregation over each partition and broadcasts the result
        back to each row.

        Parameters
        ----------
        partition_by : str, Expr, or list, optional
            Column(s) to partition by. If None, computes over the entire
            DataFrame (equivalent to a global aggregation broadcasted).

        Returns
        -------
        Expr
            Window expression.

        Examples
        --------
        >>> # Running sum over entire DataFrame
        >>> col("value").sum().over()
        >>> # Sum per group
        >>> col("value").sum().over("group")
        >>> # Sum per multiple groups
        >>> col("value").sum().over(["region", "year"])
        """
        # Normalize partition_by to a tuple of IR nodes
        if partition_by is None:
            partition_nodes: tuple[IRNode, ...] = ()
        elif isinstance(partition_by, str):
            partition_nodes = (FieldRef(partition_by),)
        elif isinstance(partition_by, Expr):
            partition_nodes = (partition_by._ir,)
        elif isinstance(partition_by, list):
            partition_nodes = tuple(
                FieldRef(p) if isinstance(p, str) else p._ir for p in partition_by
            )
        else:
            type_name = type(partition_by).__name__
            raise TypeError(f"partition_by must be str, Expr, or list, got {type_name}")

        return Expr(
            Call(
                "window",
                (self._ir,),
                {"partition_by": partition_nodes},
            )
        )

    def rank(self, method: str = "min", descending: bool = False) -> Expr:
        """
        Compute rank of values within each partition.

        By default equal values share the smallest of their ranks and the
        next rank skips ahead (SQL ``RANK()``), which is
        ``Series.rank(method="min")`` in eager pandas, not its default
        ``method="average"``.

        Parameters
        ----------
        method : {"min", "max", "average", "dense"}, default "min"
            The rank equal values share: the smallest of their ranks, the
            largest, the mean of them, or ranks without gaps.
        descending : bool, default False
            Rank the largest value first.

        Returns
        -------
        Expr
            Expression with rank values (1-based); a missing value ranks
            as missing.

        Examples
        --------
        >>> col("value").rank().over("group")
        >>> col("value").rank("average", descending=True).over("group")
        """
        if method not in ("min", "max", "average", "dense"):
            raise ValueError(
                f"rank method must be min, max, average or dense, got {method!r}"
            )
        kwargs: dict[str, object] = {}
        if method != "min":
            kwargs["method"] = method
        if descending:
            kwargs["ascending"] = False
        return Expr(Call("rank", (self._ir,), kwargs))

    def dense_rank(self) -> Expr:
        """
        Compute dense rank of values (no gaps in ranking).

        Returns
        -------
        Expr
            Expression with dense rank values (1-based).

        Examples
        --------
        >>> col("value").dense_rank().over("group")
        """
        return Expr(Call("dense_rank", (self._ir,)))

    def row_number(self) -> Expr:
        """
        Compute row number within each partition.

        Returns
        -------
        Expr
            Expression with row numbers (1-based).

        Examples
        --------
        >>> col("value").row_number().over("group")
        """
        return Expr(Call("row_number", (self._ir,)))

    def lag(self, n: int = 1, default: Any = None) -> Expr:
        """
        Access value from previous row.

        Parameters
        ----------
        n : int, default 1
            Number of rows to look back.
        default : Any, optional
            Value to use for rows without a previous value.

        Returns
        -------
        Expr
            Expression with lagged values.

        Examples
        --------
        >>> col("value").lag(1).over("group")
        >>> col("value").lag(2, default=0).over("group")
        """
        default_node = _to_expr(default)._ir if default is not None else None
        return Expr(
            Call("lag", (self._ir,), {"n": _whole("n", n), "default": default_node})
        )

    def lead(self, n: int = 1, default: Any = None) -> Expr:
        """
        Access value from next row.

        Parameters
        ----------
        n : int, default 1
            Number of rows to look forward.
        default : Any, optional
            Value to use for rows without a next value.

        Returns
        -------
        Expr
            Expression with lead values.

        Examples
        --------
        >>> col("value").lead(1).over("group")
        >>> col("value").lead(2, default=0).over("group")
        """
        default_node = _to_expr(default)._ir if default is not None else None
        return Expr(
            Call("lead", (self._ir,), {"n": _whole("n", n), "default": default_node})
        )

    def cum_sum(self) -> Expr:
        """
        Compute cumulative sum.

        Returns
        -------
        Expr
            Expression with cumulative sums.

        Examples
        --------
        >>> col("value").cum_sum().over("group")
        """
        return Expr(Call("cum_sum", (self._ir,)))

    def cum_min(self) -> Expr:
        """
        Compute cumulative minimum.

        Returns
        -------
        Expr
            Expression with cumulative minimums.

        Examples
        --------
        >>> col("value").cum_min().over("group")
        """
        return Expr(Call("cum_min", (self._ir,)))

    def cum_max(self) -> Expr:
        """
        Compute cumulative maximum.

        Returns
        -------
        Expr
            Expression with cumulative maximums.

        Examples
        --------
        >>> col("value").cum_max().over("group")
        """
        return Expr(Call("cum_max", (self._ir,)))

    def cum_mean(self) -> Expr:
        """
        Compute cumulative mean.

        Returns
        -------
        Expr
            Expression with cumulative means.

        Examples
        --------
        >>> col("value").cum_mean().over("group")
        """
        return Expr(Call("cum_mean", (self._ir,)))

    def cum_prod(self) -> Expr:
        """
        Compute cumulative product.

        Returns
        -------
        Expr
            Expression with cumulative products.

        Examples
        --------
        >>> col("value").cum_prod().over("group")
        """
        return Expr(Call("cum_prod", (self._ir,)))

    # -------------------------------------------------------------------------
    # Rolling Window Operations
    # -------------------------------------------------------------------------

    def rolling_sum(self, window: int, min_periods: int | None = None) -> Expr:
        """
        Compute rolling sum over a window.

        Parameters
        ----------
        window : int
            Size of the rolling window.
        min_periods : int or None, default None
            Minimum number of observations required. Defaults to window size.

        Returns
        -------
        Expr
            Expression with rolling sums.

        Examples
        --------
        >>> col("value").rolling_sum(window=5)
        """
        return Expr(
            Call(
                "rolling_sum",
                (self._ir,),
                {
                    "window": _whole("window", window, 0),
                    "min_periods": _whole_or_none("min_periods", min_periods, 0),
                },
            )
        )

    def rolling_mean(self, window: int, min_periods: int | None = None) -> Expr:
        """
        Compute rolling mean over a window.

        Parameters
        ----------
        window : int
            Size of the rolling window.
        min_periods : int or None, default None
            Minimum number of observations required. Defaults to window size.

        Returns
        -------
        Expr
            Expression with rolling means.

        Examples
        --------
        >>> col("value").rolling_mean(window=5)
        """
        return Expr(
            Call(
                "rolling_mean",
                (self._ir,),
                {
                    "window": _whole("window", window, 0),
                    "min_periods": _whole_or_none("min_periods", min_periods, 0),
                },
            )
        )

    def rolling_min(self, window: int, min_periods: int | None = None) -> Expr:
        """
        Compute rolling minimum over a window.

        Parameters
        ----------
        window : int
            Size of the rolling window.
        min_periods : int or None, default None
            Minimum number of observations required. Defaults to window size.

        Returns
        -------
        Expr
            Expression with rolling minimums.

        Examples
        --------
        >>> col("value").rolling_min(window=5)
        """
        return Expr(
            Call(
                "rolling_min",
                (self._ir,),
                {
                    "window": _whole("window", window, 0),
                    "min_periods": _whole_or_none("min_periods", min_periods, 0),
                },
            )
        )

    def rolling_max(self, window: int, min_periods: int | None = None) -> Expr:
        """
        Compute rolling maximum over a window.

        Parameters
        ----------
        window : int
            Size of the rolling window.
        min_periods : int or None, default None
            Minimum number of observations required. Defaults to window size.

        Returns
        -------
        Expr
            Expression with rolling maximums.

        Examples
        --------
        >>> col("value").rolling_max(window=5)
        """
        return Expr(
            Call(
                "rolling_max",
                (self._ir,),
                {
                    "window": _whole("window", window, 0),
                    "min_periods": _whole_or_none("min_periods", min_periods, 0),
                },
            )
        )

    def rolling_std(
        self, window: int, min_periods: int | None = None, ddof: int = 1
    ) -> Expr:
        """
        Compute rolling standard deviation over a window.

        Parameters
        ----------
        window : int
            Size of the rolling window.
        min_periods : int or None, default None
            Minimum number of observations required. Defaults to window size.
        ddof : int, default 1
            Delta degrees of freedom.

        Returns
        -------
        Expr
            Expression with rolling standard deviations.

        Examples
        --------
        >>> col("value").rolling_std(window=5)
        """
        return Expr(
            Call(
                "rolling_std",
                (self._ir,),
                {
                    "window": _whole("window", window, 0),
                    "min_periods": _whole_or_none("min_periods", min_periods, 0),
                    "ddof": _whole("ddof", ddof, 0),
                },
            )
        )

    def rolling_var(
        self, window: int, min_periods: int | None = None, ddof: int = 1
    ) -> Expr:
        """
        Compute rolling variance over a window.

        Parameters
        ----------
        window : int
            Size of the rolling window.
        min_periods : int or None, default None
            Minimum number of observations required. Defaults to window size.
        ddof : int, default 1
            Delta degrees of freedom.

        Returns
        -------
        Expr
            Expression with rolling variances.

        Examples
        --------
        >>> col("value").rolling_var(window=5)
        """
        return Expr(
            Call(
                "rolling_var",
                (self._ir,),
                {
                    "window": _whole("window", window, 0),
                    "min_periods": _whole_or_none("min_periods", min_periods, 0),
                    "ddof": _whole("ddof", ddof, 0),
                },
            )
        )

    def rolling_median(self, window: int, min_periods: int | None = None) -> Expr:
        """
        Compute rolling median over a window.

        Parameters
        ----------
        window : int
            Size of the rolling window.
        min_periods : int or None, default None
            Minimum number of observations required. Defaults to window size.

        Returns
        -------
        Expr
            Expression with rolling medians.

        Examples
        --------
        >>> col("value").rolling_median(window=5)
        """
        return Expr(
            Call(
                "rolling_median",
                (self._ir,),
                {
                    "window": _whole("window", window, 0),
                    "min_periods": _whole_or_none("min_periods", min_periods, 0),
                },
            )
        )

    def rolling_argmax(self, window: int, min_periods: int | None = None) -> Expr:
        """
        Compute rolling argmax (index of maximum) over a window.

        Parameters
        ----------
        window : int
            Size of the rolling window.
        min_periods : int or None, default None
            Minimum number of observations required. Defaults to window size.

        Returns
        -------
        Expr
            Expression with indices of rolling maximums.

        Examples
        --------
        >>> col("value").rolling_argmax(window=5)
        """
        return Expr(
            Call(
                "rolling_argmax",
                (self._ir,),
                {
                    "window": _whole("window", window, 0),
                    "min_periods": _whole_or_none("min_periods", min_periods, 0),
                },
            )
        )

    def rolling_argmin(self, window: int, min_periods: int | None = None) -> Expr:
        """
        Compute rolling argmin (index of minimum) over a window.

        Parameters
        ----------
        window : int
            Size of the rolling window.
        min_periods : int or None, default None
            Minimum number of observations required. Defaults to window size.

        Returns
        -------
        Expr
            Expression with indices of rolling minimums.

        Examples
        --------
        >>> col("value").rolling_argmin(window=5)
        """
        return Expr(
            Call(
                "rolling_argmin",
                (self._ir,),
                {
                    "window": _whole("window", window, 0),
                    "min_periods": _whole_or_none("min_periods", min_periods, 0),
                },
            )
        )

    def rolling_rank(
        self, window: int, min_periods: int | None = None, pct: bool = False
    ) -> Expr:
        """
        Compute rolling rank over a window.

        Parameters
        ----------
        window : int
            Size of the rolling window.
        min_periods : int or None, default None
            Minimum number of observations required. Defaults to window size.
        pct : bool, default False
            If True, compute percentage rank.

        Returns
        -------
        Expr
            Expression with rolling ranks.

        Examples
        --------
        >>> col("value").rolling_rank(window=5)
        >>> col("value").rolling_rank(window=5, pct=True)
        """
        return Expr(
            Call(
                "rolling_rank",
                (self._ir,),
                {
                    "window": _whole("window", window, 0),
                    "min_periods": _whole_or_none("min_periods", min_periods, 0),
                    "pct": pct,
                },
            )
        )

    def rolling_count(self, window: int, min_periods: int | None = None) -> Expr:
        """
        Count non-null values in a rolling window.

        Parameters
        ----------
        window : int
            Size of the rolling window.
        min_periods : int or None, default None
            Minimum number of observations required. Defaults to 1.

        Returns
        -------
        Expr
            Expression with rolling counts.

        Examples
        --------
        >>> col("value").rolling_count(window=5)
        """
        return Expr(
            Call(
                "rolling_count",
                (self._ir,),
                {
                    "window": _whole("window", window, 0),
                    "min_periods": _whole_or_none("min_periods", min_periods, 0),
                },
            )
        )

    def rolling_quantile(
        self, window: int, quantile: float, min_periods: int | None = None
    ) -> Expr:
        """
        Compute rolling quantile over a window.

        Parameters
        ----------
        window : int
            Size of the rolling window.
        quantile : float
            Quantile to compute (0.0 to 1.0).
        min_periods : int or None, default None
            Minimum number of observations required. Defaults to window size.

        Returns
        -------
        Expr
            Expression with rolling quantiles.

        Examples
        --------
        >>> col("value").rolling_quantile(window=5, quantile=0.5)
        >>> col("value").rolling_quantile(window=10, quantile=0.75)
        """
        return Expr(
            Call(
                "rolling_quantile",
                (self._ir,),
                {
                    "window": _whole("window", window, 0),
                    "quantile": _fraction("quantile", quantile),
                    "min_periods": _whole_or_none("min_periods", min_periods, 0),
                },
            )
        )

    def rolling_skew(self, window: int, min_periods: int | None = None) -> Expr:
        """
        Compute rolling skewness over a window.

        Parameters
        ----------
        window : int
            Size of the rolling window.
        min_periods : int or None, default None
            Minimum number of observations required. Defaults to 3.

        Returns
        -------
        Expr
            Expression with rolling skewness values.

        Examples
        --------
        >>> col("value").rolling_skew(window=10)
        """
        return Expr(
            Call(
                "rolling_skew",
                (self._ir,),
                {
                    "window": _whole("window", window, 0),
                    "min_periods": _whole_or_none("min_periods", min_periods, 0),
                },
            )
        )

    def rolling_kurt(self, window: int, min_periods: int | None = None) -> Expr:
        """
        Compute rolling kurtosis over a window.

        Parameters
        ----------
        window : int
            Size of the rolling window.
        min_periods : int or None, default None
            Minimum number of observations required. Defaults to 4.

        Returns
        -------
        Expr
            Expression with rolling kurtosis values (excess kurtosis).

        Examples
        --------
        >>> col("value").rolling_kurt(window=10)
        """
        return Expr(
            Call(
                "rolling_kurt",
                (self._ir,),
                {
                    "window": _whole("window", window, 0),
                    "min_periods": _whole_or_none("min_periods", min_periods, 0),
                },
            )
        )

    def rolling_apply(
        self, window: int, func: Any, min_periods: int | None = None, raw: bool = True
    ) -> Expr:
        """
        Apply a custom function to a rolling window.

        Parameters
        ----------
        window : int
            Size of the rolling window.
        func : callable
            Function to apply to each window. Should accept an array
            and return a scalar.
        min_periods : int or None, default None
            Minimum number of observations required. Defaults to window size.
        raw : bool, default True
            If True, pass raw numpy array to function.

        Returns
        -------
        Expr
            Expression with custom rolling function results.

        Examples
        --------
        >>> col("value").rolling_apply(window=5, func=np.nanmean)
        """
        return Expr(
            Call(
                "rolling_apply",
                (self._ir,),
                {
                    "window": _whole("window", window, 0),
                    "func": func,
                    "min_periods": _whole_or_none("min_periods", min_periods, 0),
                    "raw": raw,
                },
            )
        )

    def rolling_cov(
        self, other: Expr | str, window: int, min_periods: int | None = None
    ) -> Expr:
        """
        Compute rolling covariance with another column.

        Parameters
        ----------
        other : Expr or str
            The other column to compute covariance with.
        window : int
            Size of the rolling window.
        min_periods : int or None, default None
            Minimum number of observations required. Defaults to window size.

        Returns
        -------
        Expr
            Expression with rolling covariance values.

        Examples
        --------
        >>> col("x").rolling_cov(col("y"), window=10)
        >>> col("x").rolling_cov("y", window=10)
        """
        # Treat string as column reference for convenience
        other_expr = col(other) if isinstance(other, str) else other
        return Expr(
            Call(
                "rolling_cov",
                (self._ir, other_expr._ir),
                {
                    "window": _whole("window", window, 0),
                    "min_periods": _whole_or_none("min_periods", min_periods, 0),
                },
            )
        )

    def rolling_corr(
        self, other: Expr | str, window: int, min_periods: int | None = None
    ) -> Expr:
        """
        Compute rolling Pearson correlation with another column.

        Parameters
        ----------
        other : Expr or str
            The other column to compute correlation with.
        window : int
            Size of the rolling window.
        min_periods : int or None, default None
            Minimum number of observations required. Defaults to window size.

        Returns
        -------
        Expr
            Expression with rolling correlation values.

        Examples
        --------
        >>> col("x").rolling_corr(col("y"), window=10)
        >>> col("x").rolling_corr("y", window=10)
        """
        # Treat string as column reference for convenience
        other_expr = col(other) if isinstance(other, str) else other
        return Expr(
            Call(
                "rolling_corr",
                (self._ir, other_expr._ir),
                {
                    "window": _whole("window", window, 0),
                    "min_periods": _whole_or_none("min_periods", min_periods, 0),
                },
            )
        )

    # -------------------------------------------------------------------------
    # Accessors
    # -------------------------------------------------------------------------

    @property
    def str(self) -> ExprStringAccessor:
        """Access string methods on this expression."""
        return ExprStringAccessor(self)

    @property
    def dt(self) -> ExprDatetimeAccessor:
        """Access datetime methods on this expression."""
        return ExprDatetimeAccessor(self)

    # -------------------------------------------------------------------------
    # Note: Expr is intentionally unhashable since __eq__ returns Expr
    # Use expr._ir for identity comparison if needed
    # -------------------------------------------------------------------------

    __hash__ = None  # type: ignore[assignment]


class ExprStringAccessor:
    """
    String accessor for Expr, providing string operations.

    This class is accessed via `Expr.str` and provides methods similar
    to pandas Series.str accessor, but for lazy expressions.

    Examples
    --------
    >>> from pandas.lazy import col
    >>> expr = col("name").str.lower()
    >>> expr = col("text").str.contains("pattern")
    """

    __slots__ = ("_expr",)

    def __init__(self, expr: Expr) -> None:
        self._expr = expr

    def _make_call(self, func: str, *args: Any, **kwargs: Any) -> Expr:
        """Helper to create a Call node with this expression as first arg."""
        ir_args = (self._expr._ir, *(_to_expr(a)._ir for a in args))
        return Expr(Call(func, ir_args, kwargs))

    def lower(self) -> Expr:
        """
        Convert strings to lowercase.

        Returns
        -------
        Expr
            Expression with lowercase strings.

        Examples
        --------
        >>> col("name").str.lower()
        """
        return self._make_call("str_lower")

    def upper(self) -> Expr:
        """
        Convert strings to uppercase.

        Returns
        -------
        Expr
            Expression with uppercase strings.

        Examples
        --------
        >>> col("name").str.upper()
        """
        return self._make_call("str_upper")

    def len(self) -> Expr:
        """
        Compute the length of each string.

        Returns
        -------
        Expr
            Expression with string lengths.

        Examples
        --------
        >>> col("name").str.len()
        """
        return self._make_call("str_len")

    def len_bytes(self) -> Expr:
        """
        Compute the number of bytes of each string in UTF-8.

        This is ``len`` for ASCII text, and faster than it on others.

        Returns
        -------
        Expr
            Expression with string lengths in bytes.

        Examples
        --------
        >>> col("name").str.len_bytes()
        """
        return self._make_call("str_len_bytes")

    def strip(self) -> Expr:
        """
        Strip whitespace from both ends of strings.

        Returns
        -------
        Expr
            Expression with stripped strings.

        Examples
        --------
        >>> col("name").str.strip()
        """
        return self._make_call("str_strip")

    def lstrip(self) -> Expr:
        """
        Strip whitespace from the left side of strings.

        Returns
        -------
        Expr
            Expression with left-stripped strings.

        Examples
        --------
        >>> col("name").str.lstrip()
        """
        return self._make_call("str_lstrip")

    def rstrip(self) -> Expr:
        """
        Strip whitespace from the right side of strings.

        Returns
        -------
        Expr
            Expression with right-stripped strings.

        Examples
        --------
        >>> col("name").str.rstrip()
        """
        return self._make_call("str_rstrip")

    def contains(self, pattern: str, *, regex: bool = True) -> Expr:
        """
        Test if pattern is contained within each string.

        Parameters
        ----------
        pattern : str
            Character sequence or regular expression.
        regex : bool, default True
            If True, assumes pattern is a regular expression.
            If False, treats pattern as a literal string.

        Returns
        -------
        Expr
            Boolean expression.

        Examples
        --------
        >>> col("text").str.contains("foo")
        >>> col("text").str.contains("foo", regex=False)
        """
        return self._make_call("str_contains", _text("pattern", pattern), regex=regex)

    def startswith(self, pattern: str) -> Expr:
        """
        Test if each string starts with pattern.

        Parameters
        ----------
        pattern : str
            Character sequence to search for.

        Returns
        -------
        Expr
            Boolean expression.

        Examples
        --------
        >>> col("name").str.startswith("Dr.")
        """
        return Expr(
            Call("str_startswith", (self._expr._ir, Literal(_affixes(pattern))))
        )

    def endswith(self, pattern: str) -> Expr:
        """
        Test if each string ends with pattern.

        Parameters
        ----------
        pattern : str
            Character sequence to search for.

        Returns
        -------
        Expr
            Boolean expression.

        Examples
        --------
        >>> col("name").str.endswith(".txt")
        """
        return Expr(Call("str_endswith", (self._expr._ir, Literal(_affixes(pattern)))))

    def replace(self, pat: str, repl: str, *, regex: bool = True) -> Expr:
        """
        Replace occurrences of pattern with replacement.

        Parameters
        ----------
        pat : str
            Character sequence or regular expression.
        repl : str
            Replacement string.
        regex : bool, default True
            If True, assumes pattern is a regular expression.
            If False, treats pattern as a literal string.

        Returns
        -------
        Expr
            Expression with replaced strings.

        Examples
        --------
        >>> col("text").str.replace("old", "new")
        """
        return self._make_call(
            "str_replace", _text("pat", pat), _text("repl", repl), regex=regex
        )

    def slice(self, start: int | None = None, stop: int | None = None) -> Expr:
        """
        Slice substrings from each string.

        Parameters
        ----------
        start : int, optional
            Start position for slice.
        stop : int, optional
            Stop position for slice.

        Returns
        -------
        Expr
            Expression with sliced strings.

        Examples
        --------
        >>> col("name").str.slice(0, 3)
        """
        return self._make_call(
            "str_slice",
            start=_whole_or_none("start", start),
            stop=_whole_or_none("stop", stop),
        )

    def capitalize(self) -> Expr:
        """
        Convert strings to have only the first character capitalized.

        Returns
        -------
        Expr
            Expression with capitalized strings.

        Examples
        --------
        >>> col("name").str.capitalize()
        """
        return self._make_call("str_capitalize")

    def title(self) -> Expr:
        """
        Convert strings to titlecase.

        Returns
        -------
        Expr
            Expression with titlecased strings.

        Examples
        --------
        >>> col("name").str.title()
        """
        return self._make_call("str_title")

    def swapcase(self) -> Expr:
        """
        Swap case of strings (upper becomes lower and vice versa).

        Returns
        -------
        Expr
            Expression with swapped case strings.

        Examples
        --------
        >>> col("name").str.swapcase()
        """
        return self._make_call("str_swapcase")

    def center(self, width: int, fillchar: str = " ") -> Expr:
        """
        Center strings in the specified width.

        Parameters
        ----------
        width : int
            Minimum width of resulting string.
        fillchar : str, default " "
            Character to use for padding.

        Returns
        -------
        Expr
            Expression with centered strings.

        Examples
        --------
        >>> col("name").str.center(10)
        >>> col("name").str.center(10, "-")
        """
        return self._make_call("str_center", _whole("width", width), _fill(fillchar))

    def pad(self, width: int, side: str = "left", fillchar: str = " ") -> Expr:
        """
        Pad strings to specified width.

        Parameters
        ----------
        width : int
            Minimum width of resulting string.
        side : {"left", "right", "both"}, default "left"
            Side to pad on.
        fillchar : str, default " "
            Character to use for padding.

        Returns
        -------
        Expr
            Expression with padded strings.

        Examples
        --------
        >>> col("name").str.pad(10, side="left")
        """
        return self._make_call(
            "str_pad",
            _whole("width", width),
            side=_one_of("side", side, ("left", "right", "both")),
            fillchar=_fill(fillchar),
        )

    def zfill(self, width: int) -> Expr:
        """
        Pad strings with zeros on the left.

        Parameters
        ----------
        width : int
            Minimum width of resulting string.

        Returns
        -------
        Expr
            Expression with zero-padded strings.

        Examples
        --------
        >>> col("id").str.zfill(5)
        """
        return self._make_call("str_zfill", _whole("width", width))

    def count(self, pattern: str) -> Expr:
        """
        Count occurrences of pattern in each string.

        Parameters
        ----------
        pattern : str
            Character sequence or regular expression.

        Returns
        -------
        Expr
            Expression with occurrence counts.

        Examples
        --------
        >>> col("text").str.count("a")
        """
        return self._make_call("str_count", _text("pattern", pattern))

    def find(self, sub: str, start: int = 0, end: int | None = None) -> Expr:
        """
        Return lowest index of substring.

        Parameters
        ----------
        sub : str
            Substring to search for.
        start : int, default 0
            Start position for search.
        end : int, optional
            End position for search.

        Returns
        -------
        Expr
            Expression with index positions (-1 if not found).

        Examples
        --------
        >>> col("text").str.find("needle")
        """
        return self._make_call(
            "str_find",
            _text("sub", sub),
            start=_whole("start", start),
            end=_whole_or_none("end", end),
        )

    def match(self, pattern: str) -> Expr:
        """
        Determine if each string matches a regular expression.

        Parameters
        ----------
        pattern : str
            Regular expression pattern.

        Returns
        -------
        Expr
            Boolean expression.

        Examples
        --------
        >>> col("text").str.match(r"^[A-Z]")
        """
        return self._make_call("str_match", _text("pattern", pattern))

    def reverse(self) -> Expr:
        """
        Reverse each string.

        Returns
        -------
        Expr
            Expression with reversed strings.

        Examples
        --------
        >>> col("name").str.reverse()
        """
        return self._make_call("str_reverse")

    def isalnum(self) -> Expr:
        """
        Check whether all characters are alphanumeric.

        Returns
        -------
        Expr
            Boolean expression.

        Examples
        --------
        >>> col("text").str.isalnum()
        """
        return self._make_call("str_is_alnum")

    def isalpha(self) -> Expr:
        """
        Check whether all characters are alphabetic.

        Returns
        -------
        Expr
            Boolean expression.

        Examples
        --------
        >>> col("text").str.isalpha()
        """
        return self._make_call("str_is_alpha")

    def isdigit(self) -> Expr:
        """
        Check whether all characters are digits.

        Returns
        -------
        Expr
            Boolean expression.

        Examples
        --------
        >>> col("text").str.isdigit()
        """
        return self._make_call("str_is_digit")

    def isdecimal(self) -> Expr:
        """
        Check whether all characters are decimal.

        Returns
        -------
        Expr
            Boolean expression.

        Examples
        --------
        >>> col("text").str.isdecimal()
        """
        return self._make_call("str_is_decimal")

    def isspace(self) -> Expr:
        """
        Check whether all characters are whitespace.

        Returns
        -------
        Expr
            Boolean expression.

        Examples
        --------
        >>> col("text").str.isspace()
        """
        return self._make_call("str_is_space")

    def islower(self) -> Expr:
        """
        Check whether all characters are lowercase.

        Returns
        -------
        Expr
            Boolean expression.

        Examples
        --------
        >>> col("text").str.islower()
        """
        return self._make_call("str_is_lower")

    def isupper(self) -> Expr:
        """
        Check whether all characters are uppercase.

        Returns
        -------
        Expr
            Boolean expression.

        Examples
        --------
        >>> col("text").str.isupper()
        """
        return self._make_call("str_is_upper")

    def istitle(self) -> Expr:
        """
        Check whether all characters are titlecase.

        Returns
        -------
        Expr
            Boolean expression.

        Examples
        --------
        >>> col("text").str.istitle()
        """
        return self._make_call("str_is_title")

    def isnumeric(self) -> Expr:
        """
        Check whether all characters are numeric.

        Returns
        -------
        Expr
            Boolean expression.

        Examples
        --------
        >>> col("text").str.isnumeric()
        """
        return self._make_call("str_is_numeric")

    def split(self, pattern: str = " ", n: int = -1, *, regex: bool = False) -> Expr:
        """
        Split strings by pattern.

        Parameters
        ----------
        pattern : str, default " "
            String or regex pattern to split on.
        n : int, default -1
            Maximum number of splits. -1 means no limit.
        regex : bool, default False
            Whether to treat pattern as regex.

        Returns
        -------
        Expr
            Expression with list of split strings.

        Examples
        --------
        >>> col("text").str.split(" ")
        >>> col("text").str.split(",", n=2)
        """
        return self._make_call(
            "str_split", _text("pattern", pattern), _whole("n", n), regex=regex
        )

    def rsplit(self, pattern: str = " ", n: int = -1) -> Expr:
        """
        Split strings by pattern from the right.

        Parameters
        ----------
        pattern : str, default " "
            String pattern to split on.
        n : int, default -1
            Maximum number of splits. -1 means no limit.

        Returns
        -------
        Expr
            Expression with list of split strings.

        Examples
        --------
        >>> col("text").str.rsplit(" ", n=2)
        """
        return self._make_call("str_rsplit", _text("pattern", pattern), _whole("n", n))

    def repeat(self, repeats: int) -> Expr:
        """
        Repeat strings a specified number of times.

        Parameters
        ----------
        repeats : int
            Number of times to repeat each string.

        Returns
        -------
        Expr
            Expression with repeated strings.

        Examples
        --------
        >>> col("text").str.repeat(3)
        """
        if not isinstance(repeats, Expr):
            repeats = _whole("repeats", repeats, 0)
        return self._make_call("str_repeat", repeats)

    def get(self, index: int) -> Expr:
        """
        Extract character at specified position.

        Parameters
        ----------
        index : int
            Position of character to extract (supports negative indexing).

        Returns
        -------
        Expr
            Expression with single characters.

        Examples
        --------
        >>> col("text").str.get(0)  # First character
        >>> col("text").str.get(-1)  # Last character
        """
        return self._make_call("str_get", _whole("index", index))

    def ljust(self, width: int, fillchar: str = " ") -> Expr:
        """
        Left-justify strings in a field of given width.

        Parameters
        ----------
        width : int
            Minimum width of resulting string.
        fillchar : str, default " "
            Character to use for padding.

        Returns
        -------
        Expr
            Expression with left-justified strings.

        Examples
        --------
        >>> col("text").str.ljust(10)
        """
        return self._make_call("str_ljust", _whole("width", width), _fill(fillchar))

    def rjust(self, width: int, fillchar: str = " ") -> Expr:
        """
        Right-justify strings in a field of given width.

        Parameters
        ----------
        width : int
            Minimum width of resulting string.
        fillchar : str, default " "
            Character to use for padding.

        Returns
        -------
        Expr
            Expression with right-justified strings.

        Examples
        --------
        >>> col("text").str.rjust(10)
        """
        return self._make_call("str_rjust", _whole("width", width), _fill(fillchar))

    def normalize(self, form: str = "NFC") -> Expr:
        """
        Normalize Unicode strings.

        Parameters
        ----------
        form : str, default "NFC"
            Unicode normalization form: "NFC", "NFKC", "NFD", or "NFKD".

        Returns
        -------
        Expr
            Expression with normalized strings.

        Examples
        --------
        >>> col("text").str.normalize("NFC")
        """
        return self._make_call(
            "str_normalize", _one_of("form", form, ("NFC", "NFKC", "NFD", "NFKD"))
        )


class ExprDatetimeAccessor:
    """
    Datetime accessor for Expr, providing datetime component extraction.

    This class is accessed via `Expr.dt` and provides methods similar
    to pandas Series.dt accessor, but for lazy expressions.

    Examples
    --------
    >>> from pandas.lazy import col
    >>> expr = col("timestamp").dt.year
    >>> expr = col("date").dt.month
    """

    __slots__ = ("_expr",)

    def __init__(self, expr: Expr) -> None:
        self._expr = expr

    def _make_call(self, func: str) -> Expr:
        """Helper to create a Call node with this expression as first arg."""
        return Expr(Call(func, (self._expr._ir,)))

    @property
    def year(self) -> Expr:
        """
        Extract the year component.

        Returns
        -------
        Expr
            Expression with year values.

        Examples
        --------
        >>> col("date").dt.year
        """
        return self._make_call("dt_year")

    @property
    def month(self) -> Expr:
        """
        Extract the month component (1-12).

        Returns
        -------
        Expr
            Expression with month values.

        Examples
        --------
        >>> col("date").dt.month
        """
        return self._make_call("dt_month")

    @property
    def day(self) -> Expr:
        """
        Extract the day component (1-31).

        Returns
        -------
        Expr
            Expression with day values.

        Examples
        --------
        >>> col("date").dt.day
        """
        return self._make_call("dt_day")

    @property
    def hour(self) -> Expr:
        """
        Extract the hour component (0-23).

        Returns
        -------
        Expr
            Expression with hour values.

        Examples
        --------
        >>> col("timestamp").dt.hour
        """
        return self._make_call("dt_hour")

    @property
    def minute(self) -> Expr:
        """
        Extract the minute component (0-59).

        Returns
        -------
        Expr
            Expression with minute values.

        Examples
        --------
        >>> col("timestamp").dt.minute
        """
        return self._make_call("dt_minute")

    @property
    def second(self) -> Expr:
        """
        Extract the second component (0-59).

        Returns
        -------
        Expr
            Expression with second values.

        Examples
        --------
        >>> col("timestamp").dt.second
        """
        return self._make_call("dt_second")

    @property
    def weekday(self) -> Expr:
        """
        Extract the day of the week (Monday=0, Sunday=6).

        Returns
        -------
        Expr
            Expression with weekday values.

        Examples
        --------
        >>> col("date").dt.weekday
        """
        return self._make_call("dt_weekday")

    @property
    def dayofweek(self) -> Expr:
        """Alias for weekday."""
        return self._make_call("dt_weekday")

    @property
    def dayofyear(self) -> Expr:
        """
        Extract the day of the year (1-366).

        Returns
        -------
        Expr
            Expression with day of year values.

        Examples
        --------
        >>> col("date").dt.dayofyear
        """
        return self._make_call("dt_dayofyear")

    @property
    def quarter(self) -> Expr:
        """
        Extract the quarter (1-4).

        Returns
        -------
        Expr
            Expression with quarter values.

        Examples
        --------
        >>> col("date").dt.quarter
        """
        return self._make_call("dt_quarter")

    @property
    def is_month_start(self) -> Expr:
        """
        Check if date is first day of month.

        Returns
        -------
        Expr
            Boolean expression.

        Examples
        --------
        >>> col("date").dt.is_month_start
        """
        return self._make_call("dt_is_month_start")

    @property
    def is_month_end(self) -> Expr:
        """
        Check if date is last day of month.

        Returns
        -------
        Expr
            Boolean expression.

        Examples
        --------
        >>> col("date").dt.is_month_end
        """
        return self._make_call("dt_is_month_end")

    @property
    def is_year_start(self) -> Expr:
        """
        Check if date is first day of year.

        Returns
        -------
        Expr
            Boolean expression.

        Examples
        --------
        >>> col("date").dt.is_year_start
        """
        return self._make_call("dt_is_year_start")

    @property
    def is_year_end(self) -> Expr:
        """
        Check if date is last day of year.

        Returns
        -------
        Expr
            Boolean expression.

        Examples
        --------
        >>> col("date").dt.is_year_end
        """
        return self._make_call("dt_is_year_end")

    @property
    def date(self) -> Expr:
        """
        Extract the date part (without time).

        Returns
        -------
        Expr
            Expression with date values.

        Examples
        --------
        >>> col("timestamp").dt.date
        """
        return self._make_call("dt_date")

    @property
    def time(self) -> Expr:
        """
        Extract the time part (without date).

        Returns
        -------
        Expr
            Expression with time values.

        Examples
        --------
        >>> col("timestamp").dt.time
        """
        return self._make_call("dt_time")

    @property
    def days_in_month(self) -> Expr:
        """
        Get the number of days in the month.

        Returns
        -------
        Expr
            Expression with days in month values.

        Examples
        --------
        >>> col("date").dt.days_in_month
        """
        return self._make_call("dt_days_in_month")

    def floor(self, unit: str) -> Expr:
        """
        Floor datetime to specified unit.

        Parameters
        ----------
        unit : str
            Unit to floor to (e.g., "D" for day, "h" for hour).

        Returns
        -------
        Expr
            Expression with floored datetimes.

        Examples
        --------
        >>> col("timestamp").dt.floor("D")
        >>> col("timestamp").dt.floor("h")
        """
        return Expr(Call("dt_floor", (self._expr._ir,), {"unit": unit}))

    def truncate(self, unit: str) -> Expr:
        """
        The start of the month, quarter or year of each time.

        Parameters
        ----------
        unit : {"month", "quarter", "year"}
            For shorter units see ``floor``.

        Returns
        -------
        Expr
            Expression with times of the type of the column.

        Examples
        --------
        >>> col("timestamp").dt.truncate("month")
        """
        if unit not in ("month", "quarter", "year"):
            raise ValueError(f"unit must be month, quarter or year, not {unit!r}")
        return Expr(Call("dt_truncate", (self._expr._ir,), {"unit": unit}))

    def month_end(self) -> Expr:
        """
        The start of the last day of the month of each time.

        Returns
        -------
        Expr
            Expression with times of the type of the column.

        Examples
        --------
        >>> col("timestamp").dt.month_end()
        """
        return self._make_call("dt_month_end")

    def ceil(self, unit: str) -> Expr:
        """
        Ceil datetime to specified unit.

        Parameters
        ----------
        unit : str
            Unit to ceil to (e.g., "D" for day, "h" for hour).

        Returns
        -------
        Expr
            Expression with ceiled datetimes.

        Examples
        --------
        >>> col("timestamp").dt.ceil("D")
        >>> col("timestamp").dt.ceil("h")
        """
        return Expr(Call("dt_ceil", (self._expr._ir,), {"unit": unit}))

    def round(self, unit: str) -> Expr:
        """
        Round datetime to specified unit.

        Parameters
        ----------
        unit : str
            Unit to round to (e.g., "D" for day, "h" for hour).

        Returns
        -------
        Expr
            Expression with rounded datetimes.

        Examples
        --------
        >>> col("timestamp").dt.round("D")
        >>> col("timestamp").dt.round("h")
        """
        return Expr(Call("dt_round", (self._expr._ir,), {"unit": unit}))

    def normalize(self) -> Expr:
        """
        Normalize datetime to midnight (remove time component).

        Returns
        -------
        Expr
            Expression with normalized datetimes.

        Examples
        --------
        >>> col("timestamp").dt.normalize()
        """
        return self._make_call("dt_normalize")

    def strftime(self, format: str) -> Expr:
        """
        Format datetime as string.

        Parameters
        ----------
        format : str
            strftime format string.

        Returns
        -------
        Expr
            Expression with formatted strings.

        Examples
        --------
        >>> col("timestamp").dt.strftime("%Y-%m-%d")
        """
        return Expr(Call("dt_strftime", (self._expr._ir,), {"format": format}))

    def tz_convert(self, tz: str | None) -> Expr:
        """
        Show times that have a time zone in another one.

        Parameters
        ----------
        tz : str or None
            Name of the time zone. None gives the times in UTC, without a zone.

        Returns
        -------
        Expr
            Expression with the same moments in the other zone.

        See Also
        --------
        tz_localize : Give times without a zone one, or take it away.

        Examples
        --------
        >>> col("timestamp").dt.tz_convert("Europe/Berlin")
        """
        return Expr(Call("dt_tz_convert", (self._expr._ir,), {"tz": tz}))

    def tz_localize(
        self,
        tz: str | None,
        ambiguous: bool | OneOf["raise"] = "raise",
        nonexistent: OneOf["raise", "shift_forward", "shift_backward"] = "raise",
    ) -> Expr:
        """
        Give times without a time zone one, or take it away.

        Parameters
        ----------
        tz : str or None
            Name of the time zone that the times are in. None gives the local times
            of a column that has a zone, without the zone.
        ambiguous : bool or "raise", default "raise"
            What a time means that a clock shows twice, when it is set back: True for
            the first one (daylight saving time), False for the second one.
        nonexistent : {"raise", "shift_forward", "shift_backward"}, default "raise"
            What a time becomes that no clock shows, when it is set forward: the first
            time after the gap or the last one before it.

        Returns
        -------
        Expr
            Expression with the same local times.

        See Also
        --------
        tz_convert : Show times that have a zone in another one.

        Examples
        --------
        >>> col("timestamp").dt.tz_localize("Europe/Berlin")
        """
        if not (ambiguous == "raise" or isinstance(ambiguous, bool)):
            raise ValueError("ambiguous must be True, False or 'raise'")
        if nonexistent not in ("raise", "shift_forward", "shift_backward"):
            raise ValueError(
                "nonexistent must be 'raise', 'shift_forward' or 'shift_backward'"
            )
        return Expr(
            Call(
                "dt_tz_localize",
                (self._expr._ir,),
                {"tz": tz, "ambiguous": ambiguous, "nonexistent": nonexistent},
            )
        )


# =============================================================================
# Conditional Expressions (when/then/otherwise)
# =============================================================================


def when(condition: Expr) -> When:
    """
    Start a conditional expression with when/then/otherwise.

    Parameters
    ----------
    condition : Expr
        A boolean expression that determines which values to select.

    Returns
    -------
    When
        A When object that can be chained with .then()

    Examples
    --------
    >>> from pandas.lazy import col, when
    >>> # Simple conditional
    >>> expr = when(col("a") > 0).then(1).otherwise(0)
    >>> # Multiple conditions can be chained
    >>> expr = (
    ...     when(col("a") > 100)
    ...     .then("high")
    ...     .when(col("a") > 50)
    ...     .then("medium")
    ...     .otherwise("low")
    ... )

    See Also
    --------
    When : The When builder class.
    Then : The Then builder class.
    """
    if not isinstance(condition, Expr):
        raise TypeError(
            f"condition must be an Expr, got {type(condition).__name__}. "
            f"Use col('name') for column references."
        )
    return When(((condition, None),))


class When:
    """
    Builder for conditional expressions (when/then/otherwise).

    This class is created by the when() function and allows building
    conditional expressions through method chaining.

    Do not instantiate directly - use the when() function.

    Examples
    --------
    >>> from pandas.lazy import col, when
    >>> expr = when(col("a") > 0).then(1).otherwise(0)
    """

    __slots__ = ("_cases",)

    def __init__(self, cases: tuple[tuple[Expr, Expr | None], ...]) -> None:
        # cases is a tuple of (condition, value) pairs
        # The last value may be None if .then() hasn't been called yet
        self._cases = cases

    def then(self, value: Any) -> Then:
        """
        Specify the value to use when the condition is true.

        Parameters
        ----------
        value : Any
            The value to use when the condition is true.
            Can be a scalar, Expr, or column reference.

        Returns
        -------
        Then
            A Then object for chaining .when() or .otherwise().

        Examples
        --------
        >>> when(col("a") > 0).then(1)
        >>> when(col("a") > 0).then(col("b"))
        """
        value_expr = _to_expr(value)
        # Update the last case with the value
        updated_cases = (*self._cases[:-1], (self._cases[-1][0], value_expr))
        return Then(updated_cases)  # type: ignore[arg-type]


class Then:
    """
    Builder for conditional expressions after .then().

    This class allows chaining additional .when() conditions or
    completing the expression with .otherwise().

    Do not instantiate directly - use when().then().

    Examples
    --------
    >>> from pandas.lazy import col, when
    >>> # Chain another condition
    >>> expr = when(col("a") > 0).then(1).when(col("a") < 0).then(-1).otherwise(0)
    >>> # Complete with otherwise
    >>> expr = when(col("a") > 0).then(1).otherwise(0)
    """

    __slots__ = ("_cases",)

    def __init__(self, cases: tuple[tuple[Expr, Expr], ...]) -> None:
        self._cases = cases

    if not TYPE_CHECKING:

        def __getattr__(self, name: str) -> NoReturn:
            raise AttributeError(
                "when(...).then(...) is not an expression yet: finish it with "
                f".otherwise(value) before .{name}"
            )

    def when(self, condition: Expr) -> When:
        """
        Add another condition to the chain.

        Parameters
        ----------
        condition : Expr
            A boolean expression for this condition.

        Returns
        -------
        When
            A When object that can be chained with .then().

        Examples
        --------
        >>> (
        ...     when(col("a") > 100)
        ...     .then("high")
        ...     .when(col("a") > 50)
        ...     .then("medium")
        ...     .otherwise("low")
        ... )
        """
        if not isinstance(condition, Expr):
            raise TypeError(
                f"condition must be an Expr, got {type(condition).__name__}. "
                f"Use col('name') for column references."
            )
        return When((*self._cases, (condition, None)))

    def otherwise(self, value: Any) -> Expr:
        """
        Specify the default value when no conditions match.

        Parameters
        ----------
        value : Any
            The default value to use when no conditions are true.
            Can be a scalar, Expr, or column reference.

        Returns
        -------
        Expr
            The complete conditional expression.

        Examples
        --------
        >>> when(col("a") > 0).then(1).otherwise(0)
        >>> when(col("a") > 0).then(col("b")).otherwise(col("c"))
        """
        value_expr = _to_expr(value)

        # Build the IR node for the conditional
        # cases: tuple of (condition, value) pairs
        # otherwise_value: the default value
        cases_ir = tuple((c._ir, v._ir) for c, v in self._cases)
        return Expr(
            Call(
                "case_when",
                (),  # No positional args, all in kwargs
                {"cases": cases_ir, "otherwise": value_expr._ir},
            )
        )


def coalesce(*exprs: Expr | Any) -> Expr:
    """
    Return the first non-null value from the given expressions.

    Parameters
    ----------
    *exprs : Expr or scalar
        Expressions to coalesce. At least one must be provided.

    Returns
    -------
    Expr
        Expression that evaluates to the first non-null value.

    Examples
    --------
    >>> from pandas.lazy import col, coalesce
    >>> # Use col b if col a is null
    >>> expr = coalesce(col("a"), col("b"))
    >>> # Use col b, then col c, then default 0
    >>> expr = coalesce(col("a"), col("b"), 0)
    """
    if not exprs:
        raise ValueError("coalesce requires at least one expression")

    expr_nodes = tuple(_to_expr(e)._ir for e in exprs)
    return Expr(Call("coalesce", expr_nodes))


def given_exprs[T](
    exprs: tuple[T, ...], named: dict[str, Expr] | None = None
) -> tuple[T, ...]:
    """
    The expressions of a call such as ``select("a", b, c=d)``.

    They may be given one by one or as one list; a keyword is the name of
    its expression, and a cast of a column keeps the column's name.
    """
    if len(exprs) == 1 and isinstance(exprs[0], (list, tuple)):
        exprs = tuple(exprs[0])
    out = [_cast_keeps_name(e) for e in exprs]
    for name, e in (named or {}).items():
        if not isinstance(e, Expr):
            raise TypeError(
                f"{name}= takes an expression, got {type(e).__name__}. "
                "Use lit(value) for a constant or col('name') for a column."
            )
        out.append(cast("T", e.alias(name)))
    return tuple(out)


def _cast_keeps_name[T](e: T) -> T:
    if isinstance(e, Expr):
        node = e._ir
        if isinstance(node, Cast) and isinstance(node.arg, FieldRef):
            return cast("T", e.alias(node.arg.name))
    return e


def normalize_exprs(exprs: tuple[Expr | str, ...]) -> tuple[Expr, ...]:
    """
    Normalize mixed str/Expr inputs to Expr.

    Parameters
    ----------
    exprs : tuple of Expr or str
        The expressions to normalize.

    Returns
    -------
    tuple of Expr
        All inputs converted to Expr.
    """
    result = []
    for e in exprs:
        if isinstance(e, str):
            result.append(col(e))
        elif isinstance(e, Expr):
            result.append(e)
        else:
            raise TypeError(
                f"Expected Expr or str, got {type(e).__name__}. "
                f"Use col('name') for column references or lit(value) for literals."
            )
    return tuple(result)
