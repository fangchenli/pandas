"""``.str`` and ``.dt`` of a captured column."""

from __future__ import annotations

import contextlib
import functools
import inspect
import re
from typing import (
    TYPE_CHECKING,
    cast,
)

import numpy as np

from pandas._libs.lib import no_default

from pandas import (
    ArrowDtype,
    CategoricalDtype,
    DataFrame,
    DatetimeTZDtype,
    Timedelta,
)
from pandas.lazy.backends import text_reading as parse
from pandas.lazy.capture import (
    kinds,
)
from pandas.lazy.capture.base import (
    call_eager,
    columns_beside,
    wrap,
)
from pandas.lazy.capture.file_objects import (
    AS_TIMES,
    holds_dates,
)
from pandas.lazy.capture.rows import Unsupported
from pandas.lazy.capture.unrun import (
    UNRUN,
    NeedsRows,
)
from pandas.lazy.capture.unrun_text import (
    extract_unrun,
    split_unrun,
)
from pandas.lazy.capture.values import (
    dtype_of,
)
from pandas.lazy.expr import (
    lit,
    when,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from pandas.lazy.capture.series import CaptureSeries
    from pandas.lazy.expr import Expr
    from pandas.lazy.types import LazyDtype


class Accessor:
    """``.str`` and ``.dt``."""

    _DT = frozenset(
        "year month day hour minute second dayofweek weekday dayofyear quarter".split()
    )

    def __init__(self, series: CaptureSeries, kind: str) -> None:
        self._series = series
        self._kind = kind

    def __getattr__(self, name: str) -> Any:
        series = self._series
        if self._kind == "dt" and series._expr is not None:
            assert series._rows is not None
            if holds_dates(dtype_of(series._rows, series._expr)):
                raise Unsupported(AS_TIMES)
        if self._kind == "dt" and getattr(series, "_periods", None) is not None:
            return _of_periods(series, name)
        if series._expr is None:
            with contextlib.suppress(Unsupported):
                series._plan()
        if series._expr is not None:
            assert series._rows is not None
            dtype = dtype_of(series._rows, series._expr)
            if self._kind == "dt" and name in self._DT and dtype.is_datetime():
                return series._with(getattr(series._expr.dt, name), series.name)
            if self._kind == "dt" and name in _LENGTHS_OF_TIME:
                parts = _length_of_time(name, series._expr, dtype)
                if parts is not None:
                    if name == "total_seconds":
                        return lambda: series._with(parts, series.name)
                    return series._with(parts, series.name)
            if UNRUN.get() and name == "strftime" and dtype.is_datetime():
                times = series._expr.dt
                return lambda date_format: series._with(
                    times.strftime(date_format), series.name
                )
            if UNRUN.get() and name in _NAMES and dtype.is_datetime():
                named = series._expr.dt.strftime(_NAMES[name])
                return lambda: series._with(named, series.name)
            if UNRUN.get() and name == "to_period" and dtype.is_datetime():
                return functools.partial(_periods_unrun, series)
            if name in ("strftime", "day_name", "month_name") and dtype.is_datetime():
                return functools.partial(self._as_text, name)
            if name == "date" and dtype.is_datetime() and not UNRUN.get():
                dates = self._series._parsed(
                    "Series.dt.date",
                    lambda times: parse.times_as_text(times, name, (), {}),
                    "objects",
                )
                return self._eager(name) if dates is None else dates
            if name == "to_period" and dtype.is_datetime():
                return functools.partial(self._to_period, series)
            if UNRUN.get() and self._kind == "str" and name in _PARTS:
                return functools.partial(_PARTS[name], series)
            if self._kind == "str" and name in ("split", "extract", "cat"):
                return functools.partial(getattr(self, f"_{name}"), series)
            methods = _StrMethods if self._kind == "str" else _DtMethods
            method = getattr(methods, name, None)
            if method is not None and (
                dtype.is_string()
                and not isinstance(dtype.to_pandas_dtype(), CategoricalDtype)
                if self._kind == "str"
                else dtype.is_datetime()
                and not isinstance(dtype.to_pandas_dtype(), DatetimeTZDtype)
            ):

                def call(*args: Any, **kwargs: Any) -> Any:
                    try:
                        inspect.signature(method).bind(series._expr, *args, **kwargs)
                        expr = method(series._expr, *args, **kwargs)
                    except (TypeError, Unsupported):
                        return self._eager(name)(*args, **kwargs)
                    out = series._with(expr, series.name)
                    out._is_new_text = out._dtype().is_string()
                    return out

                return call
        return self._eager(name)

    def _as_text(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """Times as text, by way of the different ones."""
        out = self._series._parsed(
            f"Series.dt.{name}",
            lambda times: parse.times_as_text(times, name, args, kwargs),
        )
        return self._eager(name)(*args, **kwargs) if out is None else out

    def _split(
        self,
        series: CaptureSeries,
        pat: Any = None,
        *,
        n: Any = -1,
        expand: Any = False,
        regex: Any = None,
    ) -> Any:
        kind = series._ready()
        pieces = parse.Pieces.of(series.to_pandas(), pat, n=n, regex=regex)
        given = {"n": n, "expand": expand, "regex": regex}
        if pieces is not None and expand is False:
            series._session._record(kind, "Series.str.split", "parts of text")
            return kinds.split_text(series, pieces, pat, given)
        out = pieces.frame() if pieces is not None and expand is True else None
        if out is None:
            return self._eager("split")(pat, **given)
        series._session._record(kind, "Series.str.split", "parts of text")
        return columns_beside(series, out)

    def _extract(
        self, series: CaptureSeries, pat: Any, flags: Any = 0, expand: Any = True
    ) -> Any:
        kind = series._ready()
        values = series.to_pandas()
        found = parse.groups_of(values, pat, flags)
        if found is None or expand not in (True, False):
            return self._eager("extract")(pat, flags=flags, expand=expand)
        series._session._record(kind, "Series.str.extract", "parts of text")
        like = values.iloc[:1].str.extract(pat, flags=flags, expand=expand)
        if kinds.is_real_series(like):
            return wrap(series._session, found[0].rename(like.name), [series])
        out = DataFrame(dict(enumerate(found)), copy=False)
        out.columns = like.columns
        return columns_beside(series, out)

    def _cat(
        self,
        series: CaptureSeries,
        others: Any = None,
        sep: Any = None,
        na_rep: Any = None,
        join: Any = "left",
    ) -> Any:
        items = others if type(others) is list else [others]
        rows, expr = series._plan()
        with contextlib.suppress(Unsupported):
            stored = series._dtype().to_pandas_dtype()
            if not all(
                isinstance(item, kinds.series)
                and item._plan()[0] is rows
                and item._dtype().to_pandas_dtype() == stored
                for item in items
            ) or not (sep is None or type(sep) is str):
                raise Unsupported("text of other rows")
            if na_rep is not None and type(na_rep) is not str:
                raise Unsupported("na_rep")
            parts = [expr, *(item._plan()[1] for item in items)]
            if na_rep is not None:
                parts = [part.fill_null(na_rep) for part in parts]
            out = parts[0]
            for part in parts[1:]:
                out = out + lit(sep) + part if sep else out + part
            result = series._with(out, series.name)
            result._is_new_text = True
            return result
        return self._eager("cat")(others, sep=sep, na_rep=na_rep, join=join)

    @staticmethod
    def _to_period(series: CaptureSeries, *args: Any, **kwargs: Any) -> Any:
        return series._parsed(
            "Series.dt.to_period",
            lambda values: values.dt.to_period(*args, **kwargs),
            "periods, which no plan holds",
        )

    def _eager(self, name: str) -> Any:
        series = self._series
        what = f"Series.{self._kind}.{name}"
        series._session._record("fallback", what, "not captured")
        series._compute_rows()
        value = getattr(getattr(series.to_pandas(), self._kind), name)
        if not callable(value):
            return wrap(series._session, value, [series])
        return lambda *args, **kwargs: call_eager(
            series._session, value, args, kwargs, series
        )

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, slice) and key.step is None and self._kind == "str":
            return self.slice(key.start, key.stop)
        if type(key) is int and self._kind == "str":
            return self.get(key)
        return self._eager("__getitem__")(key)


_PARTS: dict[str, Callable[..., Any]] = {"split": split_unrun, "extract": extract_unrun}
_NAMES = {"day_name": "%A", "month_name": "%B"}
_UNITS = {"M": "month", "Q": "quarter", "Y": "year"}


def _periods_unrun(series: CaptureSeries, freq: Any = None) -> CaptureSeries:
    """``dt.to_period`` in code that is not run: the text of the periods, which
    sorts, groups and joins as they do."""
    times = series._plan()[1].dt
    if freq == "Q":
        quarter = times.quarter
        text = times.strftime("%Y") + when(quarter == lit(1)).then(lit("Q1")).when(
            quarter == lit(2)
        ).then(lit("Q2")).when(quarter == lit(3)).then(lit("Q3")).otherwise(lit("Q4"))
    elif freq in ("M", "Y", "D"):
        text = times.strftime({"M": "%Y-%m", "Y": "%Y", "D": "%Y-%m-%d"}[freq])
    else:
        raise NeedsRows(f"periods of freq {freq!r} have no plan")
    out = series._with(text, series.name)
    out._periods = series, freq
    return out


def _of_periods(periods: CaptureSeries, name: str) -> Any:
    """``.dt`` of what ``_periods_unrun`` gives."""
    assert periods._periods is not None
    series, freq = periods._periods
    times = series._plan()[1].dt
    start = times.floor("D") if freq == "D" else times.truncate(_UNITS[freq])
    starts = series._with(start, series.name)
    if name == "start_time":
        return starts
    if name == "to_timestamp":

        def to_timestamp(freq: Any = None, how: Any = "start") -> CaptureSeries:
            if freq is not None or how not in ("s", "start"):
                raise NeedsRows("the ends of periods have no plan")
            return starts

        return to_timestamp
    if name in ("year", "quarter", "month", "day") and freq != "Q":
        return getattr(Accessor(starts, "dt"), name)
    raise NeedsRows(f"``dt.{name}`` of periods has no plan")


_LENGTHS_OF_TIME = ("days", "total_seconds")


def _length_of_time(name: str, value: Expr, dtype: LazyDtype) -> Expr | None:
    """An attribute of times between times; None if they are not NumPy's."""
    stored = dtype.to_pandas_dtype()
    if UNRUN.get() and isinstance(stored, ArrowDtype) and stored.kind == "m":
        stored = stored.numpy_dtype
    if not isinstance(stored, np.dtype) or stored.kind != "m":
        return None
    unit = cast("Any", np.datetime_data(stored)[0])
    if unit not in ("s", "ms", "us", "ns"):
        return None
    day = lit(Timedelta(days=1).as_unit(unit))
    second = lit(Timedelta(seconds=1).as_unit(unit))
    if name == "days":
        return value // day
    if UNRUN.get():
        return value / second
    if unit == "ns":
        return None  # eager's ``%`` rounds long ones where a value is missing
    # Whole seconds and the rest each on their own, as eager does: one division
    # rounds a long time given in short units.
    return value // second + (value % second) / second


class _DtMethods:
    """The ``.dt`` methods that are captured, for times without a time zone."""

    @staticmethod
    def _unit(freq: object) -> str:
        if not isinstance(freq, str) or not re.fullmatch(r"\d*(D|h|min|s)", freq):
            raise Unsupported("a frequency that is not a fixed length of time")
        return freq

    @staticmethod
    def floor(time: Expr, freq: Any) -> Expr:
        return time.dt.floor(_DtMethods._unit(freq))

    @staticmethod
    def ceil(time: Expr, freq: Any) -> Expr:
        return time.dt.ceil(_DtMethods._unit(freq))

    @staticmethod
    def round(time: Expr, freq: Any) -> Expr:
        return time.dt.round(_DtMethods._unit(freq))

    @staticmethod
    def normalize(time: Expr) -> Expr:
        return time.dt.normalize()


class _StrMethods:
    """The ``.str`` methods that are captured, with pandas' own defaults."""

    @staticmethod
    def len(text: Expr) -> Expr:
        return text.str.len()

    @staticmethod
    def lower(text: Expr) -> Expr:
        return text.str.lower()

    @staticmethod
    def upper(text: Expr) -> Expr:
        return text.str.upper()

    @staticmethod
    def strip(text: Expr) -> Expr:
        return text.str.strip()

    @staticmethod
    def lstrip(text: Expr) -> Expr:
        return text.str.lstrip()

    @staticmethod
    def rstrip(text: Expr) -> Expr:
        return text.str.rstrip()

    @staticmethod
    def title(text: Expr) -> Expr:
        return text.str.title()

    @staticmethod
    def capitalize(text: Expr) -> Expr:
        return text.str.capitalize()

    @staticmethod
    def contains(
        text: Expr,
        pat: str,
        case: bool = True,
        flags: int = 0,
        na: Any = no_default,
        regex: bool = True,
    ) -> Expr:
        flags = flags if regex else 0  # as eager does
        if case is not True or flags:
            if flags not in (0, re.IGNORECASE) or not isinstance(pat, str):
                raise Unsupported("flags other than re.IGNORECASE")
            # (the engine compares other letters than ASCII by rules of its own)
            if not pat.isascii():
                raise Unsupported("a pattern of other letters, whatever their case")
            pat = f"(?i:{pat if regex else re.escape(pat)})"
            regex = True
        out = text.str.contains(pat, regex=regex)
        if na is no_default:
            return out
        if type(na) is not bool:
            raise Unsupported("an ``na`` that is not True or False")
        return when(text.is_null()).then(lit(na)).otherwise(out)

    @staticmethod
    def count(text: Expr, pat: str, flags: int = 0) -> Expr:
        if not isinstance(pat, str) or flags:
            raise Unsupported("a compiled pattern, or flags")
        re.compile(pat)
        return text.str.count(pat)

    @staticmethod
    def zfill(text: Expr, width: int) -> Expr:
        return text.str.zfill(width)

    @staticmethod
    def get(text: Expr, i: int) -> Expr:
        if type(i) is not int:
            raise Unsupported("a place that is no whole number")
        # (missing where the text is too short)
        one = text.str.slice(i, i + 1 if i != -1 else None)
        return when(one != lit("")).then(one).otherwise(lit(None))

    @staticmethod
    def match(text: Expr, pat: str) -> Expr:
        if not isinstance(pat, str) or re.match(r"\(\?[a-zA-Z]", pat):
            raise Unsupported("a compiled pattern, or one with flags")
        re.compile(pat)  # raises as eager does
        return text.str.contains(f"^(?:{pat})", regex=True)

    isalnum = staticmethod(lambda text: text.str.isalnum())
    isalpha = staticmethod(lambda text: text.str.isalpha())
    isdigit = staticmethod(lambda text: text.str.isdigit())
    isdecimal = staticmethod(lambda text: text.str.isdecimal())
    isnumeric = staticmethod(lambda text: text.str.isnumeric())
    isspace = staticmethod(lambda text: text.str.isspace())
    islower = staticmethod(lambda text: text.str.islower())
    isupper = staticmethod(lambda text: text.str.isupper())

    @staticmethod
    def startswith(text: Expr, pat: str) -> Expr:
        return text.str.startswith(pat)

    @staticmethod
    def endswith(text: Expr, pat: str) -> Expr:
        return text.str.endswith(pat)

    @staticmethod
    def replace(text: Expr, pat: str, repl: str, *, regex: bool = False) -> Expr:
        return text.str.replace(pat, repl, regex=regex)

    @staticmethod
    def slice(text: Expr, start: int | None = None, stop: int | None = None) -> Expr:
        return text.str.slice(start, stop)
