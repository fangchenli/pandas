"""What ``by`` and ``level`` of ``DataFrame.groupby`` say: the keys."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import (
    dataclass,
    field,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas import (
    CategoricalDtype,
    DataFrame,
    Grouper,
    Index,
    MultiIndex,
    Series,
)
from pandas.api.extensions import ExtensionArray
from pandas.lazy.capture import (
    kinds,
    time_bins,
)
from pandas.lazy.capture.base import unwrap
from pandas.lazy.capture.columns import col
from pandas.lazy.capture.rows import (
    Unsupported,
    free_names,
)
from pandas.lazy.capture.values import (
    dtype_of,
    is_label,
    is_scalar,
    level_number,
)

if TYPE_CHECKING:
    from pandas.lazy.capture.frame import CaptureFrame
    from pandas.lazy.capture.rows import Rows
    from pandas.lazy.capture.session import Capture
    from pandas.lazy.expr import Expr


@dataclass
class Keys:
    """The keys of a group-by, by name."""

    exprs: dict[Hashable, Expr] = field(default_factory=dict)
    # those that are columns, which are not among the values
    of_columns: set[Hashable] = field(default_factory=set)
    # the rows with keys from outside beside them, and the frame's columns there
    planned: tuple[Rows, dict[Hashable, Expr]] | None = None

    @classmethod
    def of(cls, frame: CaptureFrame, by: Any, level: Any) -> Keys:
        keys = cls()
        rows, columns = frame._plan()
        if level is not None:
            if by is not None or rows.index.kind == "range":
                raise Unsupported("level and by, or a level of a default index")
            for item in level if isinstance(level, list) else [level]:
                at = level_number([*rows.index.names], item)
                keys._add(rows, rows.index.names[at], col(rows.index.columns[at]))
        else:
            outside = _from_outside(frame, by)
            if outside is not None:
                keys.planned, by = outside
                rows, columns = keys.planned
            for item in by if isinstance(by, list) else [by]:
                name, expr = keys._read(frame._session, rows, columns, item)
                keys._add(rows, name, expr)
        if not keys.exprs:
            raise Unsupported("no keys")
        return keys

    def _add(self, rows: Rows, name: Hashable, expr: Expr) -> None:
        if not (is_label(name) or name is None) or name in self.exprs:
            raise Unsupported("a key without a name of its own")
        dtype = dtype_of(rows, expr).to_pandas_dtype()
        if isinstance(dtype, CategoricalDtype) and dtype.categories.dtype == object:
            raise Unsupported("categories of several types")
        self.exprs[name] = expr

    def _read(
        self,
        session: Capture,
        rows: Rows,
        columns: dict[Hashable, Expr],
        item: Any,
    ) -> tuple[Hashable, Expr]:
        """The name of one key and its values."""
        if isinstance(item, kinds.series):
            if item._rows is not rows or item._expr is None:
                raise Unsupported("a key from other rows")
            if columns.get(item.name) is item._expr:
                self.of_columns.add(item.name)
            return item.name, item._expr
        if isinstance(item, Grouper):
            times = time_bins.check_grouper(item)
            name, time = time_bins.times_of(rows, columns, item.key)
            if item.key is not None:
                self.of_columns.add(name)
            return name, time_bins.TimeBins(session, rows, time, name, times).key
        if not isinstance(item, Hashable) or item is None:
            raise Unsupported("a key that is not a label")
        if item in columns:
            self.of_columns.add(item)
            return item, columns[item]
        if rows.index.names.count(item) != 1:
            raise Unsupported("a key that is not a column")
        return item, col(rows.index.columns[rows.index.names.index(item)])


def _from_outside(
    frame: CaptureFrame, by: Any
) -> tuple[tuple[Rows, dict[Hashable, Expr]], list[Any]] | None:
    """Keys that are not columns, stored beside the frame's own columns.

    Arrays, a Series, and functions and dicts of the labels, as eager reads
    them. Gives the new plan and ``by`` in terms of it, or None if every key
    is a label or a captured column of these rows.
    """
    items = by if isinstance(by, list) else [by]
    if isinstance(by, list) and _is_one_array(frame, by):
        items = [np.asarray(by)]
    if not any(_is_from_outside(item) for item in items):
        return None
    _, columns = frame._plan()
    df = frame.to_pandas()
    free = free_names("key ", columns)
    added: dict[str, Series] = {}
    keys: list[Any] = []  # labels, or the name of a key and where it is stored
    for item in items:
        if is_label(item):
            keys.append(item)
        elif _is_column_of(item, df, columns):
            keys.append(item.name)
        else:
            stored = next(free)
            name, added[stored] = _values_of(unwrap(item), df)
            keys.append((name, stored))
    session = frame._session
    rows, exprs = kinds.frame(session, eager=df.assign(**added))._plan()
    keys = [
        kinds.series(session, key[0], rows, exprs[key[1]])
        if isinstance(key, tuple)
        else key
        for key in keys
    ]
    return (rows, {name: exprs[name] for name in columns}), keys


def _is_one_array(frame: CaptureFrame, by: list[Any]) -> bool:
    """Whether eager takes the list for the keys of the rows, not for columns."""
    rows, columns = frame._plan()
    # the number of rows last: it may take a query
    return (
        all(is_scalar(item) for item in by)
        and not all(item in columns or item in rows.index.names for item in by)
        and len(by) == len(frame)
    )


def _is_from_outside(item: object) -> bool:
    if isinstance(item, kinds.series):
        return False
    return callable(item) or isinstance(
        item, (np.ndarray, Index, Series, ExtensionArray, dict)
    )


def _is_column_of(item: Any, df: DataFrame, columns: dict[Hashable, Expr]) -> bool:
    """Whether a key is a column of the frame, which eager leaves out then."""
    if isinstance(item, kinds.series):
        return item._expr is not None and columns.get(item.name) is item._expr
    if type(item) is not Series or not is_label(item.name) or item.name not in df:
        return False
    return item._mgr.references_same_values(df[item.name]._mgr, 0)


def _values_of(item: Any, df: DataFrame) -> tuple[Hashable, Series]:
    """The name and the values of a key that eager's groupby takes."""
    name = getattr(item, "name", None) if isinstance(item, (Index, Series)) else None
    if isinstance(item, dict):
        item = item.get
    if callable(item) and not isinstance(item, (Index, Series, ExtensionArray)):
        item = df.index.map(item)
        name = item.name
    if isinstance(item, MultiIndex) or getattr(item, "ndim", 1) != 1:
        raise Unsupported("keys of several levels")
    if kinds.is_real_series(item):
        if not item.index.equals(df.index):
            raise Unsupported("keys with other labels")
        item = item.array
    if len(item) != len(df):
        raise Unsupported("a key of another length")
    return name, Series(item, index=df.index)
