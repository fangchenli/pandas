"""Steps that are made of other steps: ``pct_change``, ``eq``, ``add_prefix`` ..."""

from __future__ import annotations

import re
from typing import (
    TYPE_CHECKING,
    Any,
)

import pandas as pd
from pandas.lazy.capture import kinds
from pandas.lazy.capture.base import (
    captured,
    planned_method,
)
from pandas.lazy.capture.frame import CaptureFrame
from pandas.lazy.capture.groupby import CaptureGroupBy
from pandas.lazy.capture.rows import Unsupported
from pandas.lazy.capture.series import CaptureSeries
from pandas.lazy.capture.values import (
    dtype_of,
    holds_numbers,
    is_scalar,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Hashable,
    )

    from pandas.lazy.expr import Expr
    from pandas.lazy.types import LazyDtype


def _pct_change_of_series(
    self: CaptureSeries, periods: int = 1, fill_method: None = None
) -> Any:
    if not holds_numbers(self._dtype()) or fill_method is not None:
        raise Unsupported("values that are not numbers")
    before = planned_method(CaptureSeries, "shift")(self, periods)
    return self / before - 1


def _pct_change_of_frame(
    self: CaptureFrame, periods: int = 1, fill_method: None = None
) -> Any:
    return self._each("pct_change", periods, fill_method)


def _pct_change_of_groups(
    self: CaptureGroupBy, periods: int = 1, fill_method: None = None
) -> Any:
    def window(dtype: LazyDtype, expr: Expr, keys: list[str | Expr]) -> Expr:
        if not holds_numbers(dtype) or fill_method is not None:
            raise Unsupported("values that are not numbers")
        return expr / self._shifted(dtype, expr, keys, periods) - 1

    return self._windows(window)


def _operator_of_series(operator: str) -> Callable[..., Any]:
    """``a.div(b)``, which is ``a / b`` for a value, or a column of the same rows."""

    def method(
        self: CaptureSeries,
        other: Any,
        level: None = None,
        fill_value: Any = None,
        axis: Any = 0,
    ) -> Any:
        if level is not None:
            raise Unsupported("a level")
        if isinstance(other, CaptureSeries):
            if other._plan()[0] is not self._plan()[0]:
                raise Unsupported("a column of other rows")
            if fill_value is not None:
                raise Unsupported("fill_value beside a column")
        elif not is_scalar(other) or pd.isna(other) is True:
            raise Unsupported("something other than a column or a value")
        elif fill_value is not None:
            self = planned_method(CaptureSeries, "fillna")(self, fill_value)
        return planned_method(CaptureSeries, operator)(self, other)

    return method


def _add_prefix(self: CaptureFrame, prefix: str, axis: Any = None) -> Any:
    return _relabelled(self, lambda label: f"{prefix}{label}", axis)


def _add_suffix(self: CaptureFrame, suffix: str, axis: Any = None) -> Any:
    return _relabelled(self, lambda label: f"{label}{suffix}", axis)


def _relabelled(
    self: CaptureFrame, name: Callable[[Hashable], str], axis: Any
) -> CaptureFrame:
    if axis not in (None, 1, "columns"):
        raise Unsupported("other row labels")
    return planned_method(CaptureFrame, "rename")(self, columns=name)


def _filter(
    self: CaptureFrame,
    items: Any = None,
    like: str | None = None,
    regex: str | None = None,
    axis: Any = None,
) -> Any:
    if axis not in (None, 1, "columns"):
        raise Unsupported("rows by their labels")
    if (items is not None) + (like is not None) + (regex is not None) != 1:
        raise Unsupported("none or several of items, like and regex")
    columns = self._plan()[1]
    if items is not None:
        return _only(self, [name for name in items if name in columns])
    if regex is not None:
        test = re.compile(regex).search
        return _only(self, [name for name in columns if test(str(name))])
    return _only(self, [name for name in columns if str(like) in str(name)])


def _select_dtypes(self: CaptureFrame, include: Any = None, exclude: Any = None) -> Any:
    rows, columns = self._plan()
    types = [dtype_of(rows, expr).to_pandas_dtype() for expr in columns.values()]
    like = pd.DataFrame({i: pd.Series([], dtype=t) for i, t in enumerate(types)})
    labels = [*columns]
    return _only(self, [labels[i] for i in like.select_dtypes(include, exclude)])


def _only(self: CaptureFrame, names: list[Hashable]) -> CaptureFrame:
    rows, columns = self._plan()
    if not names or len(set(names)) < len(names):
        raise Unsupported("no column left, or one twice")
    return kinds.frame(self._session, rows, {name: columns[name] for name in names})


def _install(kind: type, name: str, method: Callable[..., Any]) -> None:
    method.__name__ = name
    setattr(kind, name, captured(method))


_install(CaptureSeries, "pct_change", _pct_change_of_series)
_install(CaptureFrame, "pct_change", _pct_change_of_frame)
_install(CaptureGroupBy, "pct_change", _pct_change_of_groups)
_install(CaptureFrame, "add_prefix", _add_prefix)
_install(CaptureFrame, "add_suffix", _add_suffix)
_install(CaptureFrame, "filter", _filter)
_install(CaptureFrame, "select_dtypes", _select_dtypes)

_OPERATORS = {
    **{name: name for name in ("add", "sub", "mul", "truediv", "floordiv", "mod")},
    **{name: name for name in ("pow", "radd", "rsub", "rmul", "rtruediv")},
    **{name: name for name in ("eq", "ne", "lt", "le", "gt", "ge")},
    "div": "truediv",
    "divide": "truediv",
    "rdiv": "rtruediv",
    "multiply": "mul",
    "subtract": "sub",
}
for _name, _operator in _OPERATORS.items():
    _install(CaptureSeries, _name, _operator_of_series(f"__{_operator}__"))
