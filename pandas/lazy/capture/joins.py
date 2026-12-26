"""``DataFrame.merge`` and ``DataFrame.join`` of captured frames."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    cast,
)

from pandas.lazy.capture import kinds
from pandas.lazy.capture.columns import col
from pandas.lazy.capture.rows import (
    Rows,
    Unsupported,
    as_output,
    free_names,
    stored_names,
)
from pandas.lazy.capture.unrun import NeedsRows
from pandas.lazy.capture.values import (
    as_names,
    dtype_of,
    is_label,
)

if TYPE_CHECKING:
    from collections.abc import Hashable

    from pandas.lazy.capture.frame import CaptureFrame
    from pandas.lazy.expr import Expr
    from pandas.lazy.frame import LazyDataFrame
    from pandas.lazy.plan import JoinHow
    from pandas.lazy.types import LazyDtype


def join(left: CaptureFrame, other: Any, on: Any, how: JoinHow) -> CaptureFrame:
    """``left.join(other, on, how)``: by the labels of ``other``."""
    session = left._session
    if kinds.is_real_series(other):
        other = kinds.series(session, other.name, eager=other)
    elif kinds.is_real_frame(other):
        other = kinds.frame(session, eager=other)
    if isinstance(other, kinds.series):
        other = other.to_frame()
    if not isinstance(other, kinds.frame):
        raise Unsupported("several frames")
    if how != "left" and (how != "inner" or on is None):
        raise Unsupported(f"how={how!r}")
    rows, columns = left._plan()
    right, added = other._plan()
    if columns.keys() & added.keys():
        raise Unsupported("a column of both frames")
    labelled, stored = _with_one_level(right)
    key, dtype = _left_key(rows, columns, on)
    if dtype.to_pandas_dtype() != labelled.schema[stored].to_pandas_dtype():
        raise Unsupported("keys of two types")
    free = free_names("joined ", {*rows.plain.columns, *stored_names(columns).values()})
    left_key, right_key = next(free), next(free)
    names = dict(zip(added, free, strict=False))
    table = right._with_flags(labelled, added.values()).select(
        col(stored).alias(right_key),
        *(as_output(expr, names[label]) for label, expr in added.items()),
    )
    both = {**columns, **{label: col(name) for label, name in names.items()}}

    def joined(ldf: LazyDataFrame) -> LazyDataFrame:
        return ldf.with_columns(key.alias(left_key)).join(
            table, left_on=left_key, right_on=right_key, how=how
        )

    return kinds.frame(session, *rows.derive(both, joined, by_label=on is None))


def _with_one_level(rows: Rows) -> tuple[LazyDataFrame, str]:
    """A plan with the labels, and the column that holds them."""
    labelled, index = rows.with_labels()
    if len(index.columns) != 1:
        raise Unsupported("several levels")
    return labelled, index.columns[0]


def _left_key(
    rows: Rows, columns: dict[Hashable, Expr], on: Any
) -> tuple[Expr, LazyDtype]:
    """What ``join`` looks up in the labels of the other frame, and its type."""
    if on is None:
        labelled, stored = _with_one_level(rows)
        return col(stored), labelled.schema[stored]
    if not is_label(on) or on not in columns:
        raise Unsupported("a key that is not a column")
    return columns[on], dtype_of(rows, columns[on])


def merge(
    left: CaptureFrame,
    right: Any,
    how: JoinHow,
    on: Any,
    left_on: Any,
    right_on: Any,
    suffixes: Any,
) -> CaptureFrame:
    """``left.merge(right, ...)``: by columns of both."""
    if kinds.is_real_frame(right):
        right = kinds.frame(left._session, eager=right)
    if not isinstance(right, kinds.frame) or how not in (
        *("inner", "left", "right", "outer"),
    ):
        raise Unsupported(f"how={how!r}")
    if not all(isinstance(suffix, str) for suffix in suffixes):
        raise Unsupported("suffixes")
    if on is None and left_on is None and right_on is None:
        on = [name for name in left.columns if name in right.columns]
    keys = (
        (as_names(on), as_names(on))
        if on is not None
        else (as_names(left_on), as_names(right_on))
    )
    pairs = list(zip(*keys, strict=True))
    if keys[0] != keys[1] and any(a == b for a, b in pairs):
        raise Unsupported("some keys of one name and some of two")
    plans = [_as_plan(left), _as_plan(right)]
    for pair in pairs:
        if not all(
            name in plan.columns for name, plan in zip(pair, plans, strict=True)
        ):
            raise Unsupported("a key that is not a column")
        types = [
            plan.schema[cast("str", name)].to_pandas_dtype()
            for name, plan in zip(pair, plans, strict=True)
        ]
        if types[0] != types[1]:
            raise Unsupported("keys of two types")
    by = (
        {"on": keys[0]}
        if keys[0] == keys[1]
        else {"left_on": keys[0], "right_on": keys[1]}
    )
    out = plans[0].join(
        plans[1], how=how, suffix=tuple(suffixes), **cast("dict[str, Any]", by)
    )
    columns: dict[Hashable, Expr] = {name: col(name) for name in out.columns}
    return kinds.frame(left._session, Rows.unlabelled(out), columns)


def asof_unrun(
    left: CaptureFrame,
    right: CaptureFrame,
    on: Any = None,
    left_on: Any = None,
    right_on: Any = None,
    by: Any = None,
    left_by: Any = None,
    right_by: Any = None,
    suffixes: Any = ("_x", "_y"),
    allow_exact_matches: bool = True,
    direction: Any = "backward",
    **others: Any,
) -> CaptureFrame:
    """``pd.merge_asof``, for code that is not run."""
    if any(value is not None and value is not False for value in others.values()):
        raise NeedsRows(f"merge_asof with {next(iter(others))}")
    try:
        out = _as_plan(left).join_asof(
            _as_plan(right),
            on=on,
            left_on=left_on,
            right_on=right_on,
            by=by,
            by_left=left_by,
            by_right=right_by,
            strategy=direction,
            allow_exact_matches=allow_exact_matches,
            suffix=suffixes,
        )
    except Unsupported as err:
        raise NeedsRows(f"merge_asof is not written as SQL: {err}") from None
    columns: dict[Hashable, Expr] = {name: col(name) for name in out.columns}
    return kinds.frame(left._session, Rows.unlabelled(out), columns)


def _as_plan(frame: CaptureFrame) -> LazyDataFrame:
    """The columns of a frame alone, under their own names."""
    rows, columns = frame._plan()
    if any(name != label for label, name in stored_names(columns).items()):
        raise Unsupported("column labels that are not strings")
    exprs = [as_output(expr, cast("str", label)) for label, expr in columns.items()]
    return rows.reading(exprs).select(*exprs)
