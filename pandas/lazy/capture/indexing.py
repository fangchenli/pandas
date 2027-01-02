"""``loc``, ``iloc``, ``at`` and ``iat``, and ``[]`` for rows."""

from __future__ import annotations

import contextlib
from typing import (
    TYPE_CHECKING,
    cast,
)

import numpy as np

from pandas import (
    Series,
    Timestamp,
)
from pandas.api import types as api
from pandas.lazy.capture import kinds
from pandas.lazy.capture.base import (
    Naming,
    planned_method,
    timed,
    unwrap,
    wrap,
)
from pandas.lazy.capture.columns import col
from pandas.lazy.capture.rows import (
    REFUSALS,
    Unsupported,
)
from pandas.lazy.capture.small import (
    is_small,
    same_rows,
)
from pandas.lazy.capture.unrun import (
    UNRUN,
    ListOfUnknowns,
    NeedsRows,
)
from pandas.lazy.capture.unrun_labels import (
    Labels,
    picked,
)
from pandas.lazy.capture.values import (
    dtype_of,
    first_and_length,
    fits,
    is_scalar,
)
from pandas.lazy.expr import (
    lit,
)

if TYPE_CHECKING:
    from typing import Any

    from pandas.lazy.capture.base import Proxy
    from pandas.lazy.capture.frame import CaptureFrame
    from pandas.lazy.capture.series import CaptureSeries


class Indexer:
    """``loc`` / ``iloc`` / ``at`` / ``iat``."""

    def __init__(self, owner: Proxy, name: str) -> None:
        self._owner = owner
        self._session = owner._session
        self._name = name
        self._axis: Any = None

    def __call__(self, axis: Any = None) -> Indexer:
        """``df.loc(axis=0)``"""
        out = Indexer(self._owner, self._name)
        out._axis = axis
        return out

    def _of(self, eager: Any) -> Any:
        if self._name == "[]":
            return eager
        indexer = getattr(eager, self._name)
        return indexer if self._axis is None else indexer(axis=self._axis)

    def __getitem__(self, key: Any) -> Any:
        owner = self._owner
        if self._axis is not None:
            return self._read(key)
        if callable(key):
            key = key(owner)
        elif type(key) is tuple:
            key = tuple(part(owner) if callable(part) else part for part in key)
        if is_small(owner, key) and same_rows(owner._eager, key):
            return self._at_once(key)
        naming = Naming.of("loc", owner)
        with naming:
            return naming.named(self._item(owner, key))

    def _item(self, owner: Any, key: Any) -> Any:
        if UNRUN.get() and self._name == "loc":
            first = key[0] if type(key) is tuple and len(key) == 2 else key
            found = _by_labels(owner, first)
            if found is not None:
                return found if first is key else Indexer(found, "loc")[:, key[1]]
        try:
            if isinstance(owner, kinds.frame) and type(key) is tuple:
                if len(key) == 2 and isinstance(key[0], kinds.series):
                    if self._name == "iloc":
                        raise Unsupported("a mask of another kind")
                    kept = _rows_of(owner, key[0])
                    return Indexer(kept, self._name)[:, key[1]]
                part = self._columns(owner, key)
                if part is not None:
                    owner, key = part
                    if type(key) is slice and key == slice(None):
                        return owner
            if isinstance(key, kinds.series):
                if self._name == "iloc":
                    raise Unsupported("a mask of another kind")
                return _rows_of(owner, key)
            if self._name == "iloc" and type(key) is slice:
                return owner._slice(*first_and_length(key, owner))
        except REFUSALS:
            # no plan for it: eager does it, or raises
            owner, key = self._owner, key if owner is self._owner else None
            if key is None:
                raise
        return Indexer(owner, self._name)._read(key)

    def _columns(
        self, owner: CaptureFrame, key: tuple[Any, ...]
    ) -> tuple[Any, Any] | None:
        """The columns that the second half of a key takes, and the first half.

        None if there is no such half: a tuple may be the label of one row.
        """
        if len(key) != 2:
            return None
        rows, columns = owner._plan()
        if len(rows._labels_index().columns) != 1 and not isinstance(
            key[0], (slice, kinds.series, np.ndarray)
        ):
            return None
        places = Series(range(len(columns)), index=owner.columns)
        found = getattr(places, self._name)[unwrap(key[1])]
        labels = list(columns)
        if kinds.is_real_series(found):
            names = [labels[place] for place in found]
            if not names or len(set(names)) != len(names):
                raise Unsupported("no columns, or one taken twice")
            out: Any = kinds.frame(owner._session, rows, {n: columns[n] for n in names})
        else:
            name = labels[found]
            out = kinds.series(owner._session, name, rows, columns[name])
        if owner._eager is not None:
            # as ready as the frame is
            # (``at`` and ``iat`` take no slice)
            whole = {"at": "loc", "iat": "iloc"}.get(self._name, self._name)
            out._eager = getattr(owner._eager, whole)[:, unwrap(key[1])]
        return out, key[0]

    def _writes_columns_there(self, key: Any, value: Any) -> bool:
        """Whether to write to a small table changes no type: a new column of some
        rows has missing values if there are other rows."""
        table = self._owner._eager
        parts = key if type(key) is tuple else (key,)
        if not same_rows(table, *parts, value):
            return False
        if self._name != "loc" or table.ndim == 1 or len(parts) < 2:
            return True
        names = parts[1] if isinstance(parts[1], list) else [parts[1]]
        return all(isinstance(n, slice) or n in table.columns for n in names)

    @timed
    def _at_once(self, key: Any) -> Any:
        """What ``key`` picks of few rows."""
        owner = self._owner
        what = f"{owner._kind}.{self._name.strip('[]')}[]"
        owner._session._record("direct", what, "few rows")
        found = self._of(owner._at_hand())[unwrap(key)]
        return wrap(owner._session, found, [owner])

    @timed
    def _read(self, key: Any) -> Any:
        """Rows that are few, or picked from a frame that is ready."""
        owner = self._owner
        if UNRUN.get() and self._name in ("iloc", "iat") and type(key) is int:
            return _one_unrun(owner, key)
        what = f"{owner._kind}.{self._name.strip('[]')}[]"
        owner._settle()
        if owner._eager is None and self._axis is None and not owner._picked:
            # once: more of them are had for less from the whole result
            owner._picked = True
            with contextlib.suppress(Exception):
                few, at = self._few(key)
                owner._session._record("run", what, "a few rows needed")
                return wrap(owner._session, self._of(few)[at])
        if type(key) is not int and not is_scalar(key):
            owner._direct(what)
        elif owner._eager is None:
            owner._session._record("run", what, "result needed")
        return wrap(owner._session, self._of(owner.to_pandas())[unwrap(key)])

    def _few(self, key: Any) -> tuple[Any, Any]:
        """The rows that ``key`` names, computed alone, and the key for them."""
        owner: Any = self._owner
        frame = owner if isinstance(owner, kinds.frame) else owner.to_frame("value")
        rows, columns = frame._plan()
        if self._name in ("iloc", "iat"):
            if type(key) is not int:
                raise Unsupported("several rows by position")
            few = frame._slice(key, 1) if key >= 0 else frame.tail(-key)
            key = max(key, 0) and 0 if key >= 0 else key
        elif rows.index.kind == "range":
            if type(key) is not int or key < 0:
                raise Unsupported("several labels")
            few = frame._slice(key, 1)
        else:
            labels = key if type(key) is list else [key]
            (stored,) = rows.index.columns
            level = col(stored)
            dtype = dtype_of(rows, level)
            if not all(
                fits(dtype, label)
                or (dtype.is_datetime() and type(label) is Timestamp and not label.tz)
                for label in labels
            ):
                raise Unsupported("labels of another type")
            mask = level == lit(key) if labels is not key else level.isin(labels)
            few = frame._derived(lambda ldf: ldf.filter(mask), by_label=True)
        out = few.to_pandas()
        return (out if frame is owner else out["value"].rename(owner.name)), key

    @timed
    def __setitem__(self, key: Any, value: Any) -> None:
        owner = self._owner
        if is_small(owner, key, value) and self._writes_columns_there(key, value):
            owner._session._record(
                "direct", f"{owner._kind}.{self._name}[] =", "few rows"
            )
            eager = owner._at_hand()
            self._of(eager)[unwrap(key)] = unwrap(value)
            owner._become(eager)
            owner._writes += 1
            return
        if (
            self._name == "loc"
            and self._axis is None
            and isinstance(owner, kinds.frame)
        ):
            try:
                with Naming.of("loc", owner):
                    self._assign_where(owner, key, value)
                return
            except REFUSALS:
                pass  # no plan for it: eager does it, or raises
        owner._direct(f"{owner._kind}.{self._name}[] =")
        eager = owner.to_pandas()
        self._of(eager)[unwrap(key)] = unwrap(value)
        owner._become(eager)

    @staticmethod
    def _assign_where(owner: CaptureFrame, key: Any, value: Any) -> None:
        """``df.loc[mask, "column"] = value``"""
        mask, label = key
        if UNRUN.get() and type(label) is list and api.is_scalar(value):
            rows, columns = owner._plan()
            if not {*label} <= {*columns}:
                raise Unsupported("a column that is not there")
            # (all of them first: the mask may be one of these columns)
            new = [
                kinds.series(owner._session, name, rows, columns[name])._choose(
                    mask, value, keep=False
                )
                for name in label
            ]
            for name, one in zip(label, new, strict=True):
                owner[name] = one
            return
        if not isinstance(mask, kinds.series) or not owner._has_columns(label):
            raise Unsupported("a key that is not a mask and a column")
        rows, columns = owner._plan()
        series = kinds.series(owner._session, label, rows, columns[label])
        owner[label] = series._choose(mask, value, keep=False)


def _rows_of(owner: Any, key: CaptureSeries) -> Any:
    """The rows for which a mask holds, or those that ``idxmax`` found."""
    if key._picks is None or not isinstance(owner, kinds.frame):
        return planned_method(type(owner), "__getitem__")(owner, key)
    rows, picked = key._picks
    mine, columns = owner._plan()
    if mine is not rows:
        raise Unsupported("labels of other rows")
    out, named = picked(columns)
    columns = {name: named[name] for name in columns}
    return kinds.frame(owner._session, out, columns)


def _by_labels(owner: Any, labels: Any) -> Any:
    """The rows with these labels, in code that is not run. None for a mask."""
    if isinstance(labels, (Labels, ListOfUnknowns)):
        return picked(owner, cast("Any", labels.series))
    if not isinstance(labels, kinds.series) or labels._dtype().is_boolean():
        return None
    if labels._picks is not None and labels._picks[0] is owner._rows:
        return None  # what ``idxmax`` found
    return picked(owner, labels)


def _one_unrun(owner: Any, place: int) -> Any:
    """``series.iloc[0]`` in code that is not run."""
    if not isinstance(owner, kinds.series):
        raise NeedsRows("one row of a frame, by position, has no plan")
    frame = owner.to_frame("value")
    one = frame._slice(place, 1) if place >= 0 else frame.tail(-place).head(1)
    rows, columns = one._plan()
    return rows.unknown(columns["value"])


kinds.indexer = Indexer
