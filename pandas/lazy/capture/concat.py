"""``pd.concat`` of captured frames."""

from __future__ import annotations

import dataclasses
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas.core.dtypes.cast import find_common_type
from pandas.core.dtypes.dtypes import BaseMaskedDtype

from pandas import (
    ArrowDtype,
    DataFrame,
    DatetimeTZDtype,
    StringDtype,
)
from pandas.api.types import pandas_dtype
from pandas.lazy.capture.base import (
    Naming,
    wrap,
)
from pandas.lazy.capture.columns import col
from pandas.lazy.capture.frame import CaptureFrame
from pandas.lazy.capture.rows import (
    RANGE,
    RowIndex,
    Rows,
    Unsupported,
    as_output,
    stored_names,
)
from pandas.lazy.capture.series import CaptureSeries
from pandas.lazy.capture.values import (
    dtype_of,
    is_label,
)
from pandas.lazy.expr import (
    lit,
)
from pandas.lazy.frame import concat

if TYPE_CHECKING:
    from collections.abc import Hashable

    from pandas.lazy.capture.session import Capture
    from pandas.lazy.expr import Expr
    from pandas.lazy.frame import LazyDataFrame


def stack_rows(
    session: Capture,
    objs: Any,
    *,
    axis: Any = 0,
    join: str = "outer",
    ignore_index: bool = False,
    keys: Any = None,
    names: Any = None,
    sort: bool = False,
) -> Any:
    """The frames one below the other, or side by side if they share rows."""
    if isinstance(objs, dict):
        if keys is not None:
            raise Unsupported("a dict and keys")
        keys, objs = list(objs), list(objs.values())
    items = [wrap(session, item) for item in objs]
    if not items or not all(
        isinstance(x, (CaptureFrame, CaptureSeries)) for x in items
    ):
        raise Unsupported("something that is not a frame or a Series")
    # the name of the columns, where all have the same
    of_columns = {getattr(item, "_columns_name", None) for item in items}
    naming = Naming(items, of_columns.pop() if len(of_columns) == 1 else None)
    with naming:
        out = _stacked(
            session, items, axis, join, ignore_index, keys, names=names, sort=sort
        )
    return naming.named(out)


def _stacked(
    session: Capture,
    items: list[Any],
    axis: Any,
    join: str,
    ignore_index: bool,
    keys: Any,
    *,
    names: Any,
    sort: bool,
) -> Any:
    if axis in (1, "columns"):
        if ignore_index or keys is not None or sort:
            raise Unsupported("columns with new labels")
        return _side_by_side(session, items)
    if axis not in (0, "index") or join not in ("outer", "inner"):
        raise Unsupported("arguments")
    series = all(isinstance(item, CaptureSeries) for item in items)
    if series:
        labels = {item.name for item in items}
        frames = [item.to_frame("value") for item in items]
    else:
        if not all(isinstance(item, CaptureFrame) for item in items):
            raise Unsupported("a frame above a Series")
        frames = items
    out = _above_each_other(session, frames, join, sort, ignore_index, keys, names)
    if not series:
        return out
    name = labels.pop() if len(labels) == 1 else None
    return CaptureSeries(session, name, out._rows, out._columns["value"])


def _side_by_side(session: Capture, items: list[Any]) -> CaptureFrame:
    frames = []
    for item in items:
        if isinstance(item, CaptureSeries):
            if not is_label(item.name):
                raise Unsupported("a column without a name")
            item = item.to_frame()
        frames.append(item)
    plans = [frame._plan() for frame in frames]
    labels = [label for _, columns in plans for label in columns]
    if len(set(labels)) != len(labels):
        raise Unsupported("a column of both frames")
    rows = plans[0][0]
    if all(other is rows for other, _ in plans):
        columns = {name: expr for _, columns in plans for name, expr in columns.items()}
        return CaptureFrame(session, rows, columns)
    parts = [frame.to_pandas() for frame in frames]
    index = parts[0].index
    if not all(index.equals(part.index) for part in parts[1:]):
        raise Unsupported("frames with other labels, side by side")
    names = index.names
    if any(part.index.names != names for part in parts):
        raise Unsupported("labels with other names")
    data = {name: part[name].set_axis(index) for part in parts for name in part}
    return CaptureFrame(session, eager=DataFrame(data, index=index))


def _above_each_other(
    session: Capture,
    frames: list[CaptureFrame],
    join: str,
    sort: bool,
    ignore_index: bool,
    keys: Any,
    names: Any,
) -> CaptureFrame:
    plans = [frame._plan() for frame in frames]
    empty = any(f._eager is not None and len(f._eager) == 0 for f in frames)
    types = _types(plans, join, sort, empty=empty)
    stored = stored_names(types)
    exprs = [_as_types(rows, columns, types, stored) for rows, columns in plans]
    new = {label: col(name) for label, name in stored.items()}

    def plain() -> LazyDataFrame:
        return concat(
            [
                rows.reading(part).select(*part)
                for (rows, _), part in zip(plans, exprs, strict=True)
            ]
        )

    if ignore_index:
        if keys is not None:
            raise Unsupported("keys that are not kept")
        return CaptureFrame(session, Rows.unlabelled(plain()), new)
    index, outer = _labels(plans, keys, names, stored.values())

    def labelled() -> LazyDataFrame:
        parts = []
        for i, ((rows, _), part) in enumerate(zip(plans, exprs, strict=True)):
            ldf, own = rows.with_labels()
            levels = [col(name) for name in own.columns]
            if outer is not None:
                key = lit(outer[i])
                if isinstance(outer[i], str):
                    key = key.cast(pandas_dtype("str"))
                levels.insert(0, key)
            renamed = [
                level.alias(name)
                for level, name in zip(levels, index.columns, strict=True)
            ]
            parts.append(rows._with_flags(ldf, part).select(*renamed, *part))
        return concat(parts)

    if outer is None and all(rows.index is RANGE for rows, _ in plans):
        return CaptureFrame(session, Rows(plain(), labelled, index), new)
    one = labelled()
    return CaptureFrame(session, Rows(one, one, index), new)


def _types(
    plans: list[tuple[Rows, dict[Hashable, Expr]]],
    join: str,
    sort: bool,
    *,
    empty: bool,
) -> dict[Hashable, Any]:
    """The columns of the result and their types.

    ``empty``: one of the frames is known to have no rows.
    """
    everywhere = set(plans[0][1]).intersection(*(columns for _, columns in plans))
    labels = list(dict.fromkeys(label for _, columns in plans for label in columns))
    if join == "inner":
        labels = [label for label in labels if label in everywhere]
    if not labels or (sort and len(everywhere) < len(labels)):
        raise Unsupported("no column in common, or columns to sort")
    types = {}
    for label in labels:
        found = [
            dtype_of(rows, columns[label]).to_pandas_dtype()
            for rows, columns in plans
            if label in columns
        ]
        types[label] = _common(found, missing=label not in everywhere)
        if empty and any(dtype != types[label] for dtype in found):
            raise Unsupported("types of a frame without rows")
    return types


def _as_types(
    rows: Rows,
    columns: dict[Hashable, Expr],
    types: dict[Hashable, Any],
    stored: dict[Hashable, str],
) -> list[Expr]:
    """The columns of one frame as those of the result."""
    out = []
    for label, dtype in types.items():
        expr = columns.get(label, lit(None))
        if label not in columns or dtype_of(rows, expr).to_pandas_dtype() != dtype:
            expr = expr.cast(dtype)
        out.append(as_output(expr, stored[label]))
    return out


def _labels(
    plans: list[tuple[Rows, dict[Hashable, Expr]]], keys: Any, names: Any, taken: Any
) -> tuple[RowIndex, list[Any] | None]:
    """The index of the result, and the values of an outer level if it has one."""
    each = [rows.with_labels() for rows, _ in plans]
    levels = {len(index.columns) for _, index in each}
    if len(levels) != 1:
        raise Unsupported("labels of different numbers of levels")
    types = {
        tuple(ldf.schema[name].to_pandas_dtype() for name in index.columns)
        for ldf, index in each
    }
    if len(types) != 1:
        raise Unsupported("labels of different types")
    given = {index.names for _, index in each}
    inner = given.pop() if len(given) == 1 else (None,) * levels.pop()
    if keys is None:
        if names is not None:
            raise Unsupported("names without keys")
        return RowIndex.of(inner, taken), None
    keys = list(keys)
    if (
        len(keys) != len(plans)
        or len(set(keys)) != len(keys)
        or not (
            all(type(key) is str for key in keys)
            or all(type(key) is int for key in keys)
        )
    ):
        raise Unsupported("keys that are not names or numbers")
    if names is None:
        names = [None]
    if len(names) == 1:
        names = [*names, *inner]
    if len(names) != len(inner) + 1:
        raise Unsupported("names of other levels")
    index = RowIndex.of(names, taken)
    outer = () if keys == sorted(keys) else tuple(keys)
    return dataclasses.replace(index, outer=outer), keys


def _common(types: list[Any], *, missing: bool) -> Any:
    """The type of a column stacked from columns of these types."""
    first = types[0]
    if any(dtype != first for dtype in types):
        if not all(isinstance(t, np.dtype) and t.kind in "iuf" for t in types):
            raise Unsupported("columns of different types")
        first = find_common_type(types)
    if not missing:
        return first
    if isinstance(first, np.dtype) and first.kind in "iu":
        return np.dtype("float64")
    if (isinstance(first, np.dtype) and first.kind in "fM") or isinstance(
        first, (StringDtype, BaseMaskedDtype, ArrowDtype, DatetimeTZDtype)
    ):
        return first
    raise Unsupported("a type without missing values")
