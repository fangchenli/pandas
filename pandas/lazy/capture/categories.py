"""Categoricals: ``.cat``, text made into categories, and ``get_dummies``.

A categorical is made when it is asked for, because its type holds the values
that are there. The plan goes on from the rows, with it as a column of them.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    TypeGuard,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.core.dtypes.cast import coerce_indexer_dtype

import pandas as pd
from pandas import (
    Categorical,
    CategoricalDtype,
    DataFrame,
    Index,
    Series,
    StringDtype,
)
from pandas.lazy.capture import (
    kinds,
    parse,
)
from pandas.lazy.capture.base import (
    CapturedClass,
    columns_beside,
    unwrap,
)
from pandas.lazy.capture.rows import Unsupported
from pandas.lazy.capture.unrun import UNRUN
from pandas.lazy.capture.unrun_wide import dummies
from pandas.lazy.capture.values import (
    as_names,
    check_stored,
    is_label,
)

if TYPE_CHECKING:
    from collections.abc import Hashable

    from pandas.lazy.capture.frame import CaptureFrame
    from pandas.lazy.capture.series import CaptureSeries
    from pandas.lazy.capture.session import Capture

# more different texts than this are for eager's one hash table
_MANY_CATEGORIES = 10_000
# more columns than this are not worth a plan
_MANY_COLUMNS = 100


# --- text and categories ---


def of_values(values: Series, dtype: Any) -> Series:
    """``values.astype(dtype)`` for a ``CategoricalDtype`` or "category"."""
    codes = None
    text = parse._text_of(values)
    ordered = False if isinstance(dtype, str) else dtype.ordered
    if text is not None and (isinstance(dtype, str) or dtype.categories is None):
        found = _coded(text)
        if found is not None:
            codes, names = found
            categories = Index(pd.array(names, dtype=values.dtype))
            dtype = CategoricalDtype(categories, ordered=ordered)
    elif text is not None and _is_text(dtype.categories.dtype):
        names = pa.array(dtype.categories.to_numpy(), type=text.type)
        codes = np.concatenate(parse._in_parts(text, lambda part: _places(part, names)))
        if np.count_nonzero(codes < 0) > text.null_count:
            codes = None  # a text that is no category, of which eager warns
    if codes is None:
        return values.astype(dtype)
    codes = coerce_indexer_dtype(codes, dtype.categories)
    out = Categorical.from_codes(codes, dtype=dtype, validate=False)
    return Series(out, index=values.index, name=values.name, copy=False)


def as_text(values: Series) -> Series | None:
    """``values.astype(str)`` of a categorical; None if it is not of text."""
    names = values.cat.categories
    if not _is_text(names.dtype) or names.dtype.storage != "pyarrow" or not len(names):
        return None
    named: Any = parse._text_of(Series(names))
    codes = values.cat.codes.to_numpy()
    size = -(-len(codes) // parse.thread_count()) or 1

    def named_ones(start: int) -> pa.Array:
        part = codes[start : start + size]
        return pc.take(named, pa.array(part, mask=part < 0))

    parts = parse.elementwise_pool().map(named_ones, range(0, len(codes), size))
    out = pa.chunked_array(list(parts), named.type)
    stored = type(names.array)(out.cast(pa.large_string()), dtype=names.dtype)
    return Series(stored, index=values.index, name=values.name, copy=False)


def _is_text(dtype: Any) -> TypeGuard[StringDtype]:
    return isinstance(dtype, StringDtype) and dtype.na_value is np.nan


def _places(text: pa.Array, names: pa.Array) -> np.ndarray:
    """The place of each text among ``names``, or -1."""
    return pc.index_in(text, value_set=names).fill_null(-1).to_numpy()


def _coded(text: pa.Array) -> tuple[np.ndarray, list[str]] | None:
    """The place of each text among the sorted different ones, and those."""
    parts = parse._in_parts(text, pc.dictionary_encode)
    if max(len(part.dictionary) for part in parts) > _MANY_CATEGORIES:
        return None
    named = [part.dictionary.to_pylist() for part in parts]
    names = sorted(set().union(*named))
    places = {name: i for i, name in enumerate(names)}
    starts = np.cumsum([0, *map(len, parts)])
    codes = np.empty(len(text), dtype=np.int8 if len(names) < 128 else np.int32)

    def fill(i: int) -> None:
        new = np.array([*(places[name] for name in named[i]), -1], dtype=codes.dtype)
        mine: Any = parts[i].indices
        if mine.null_count:
            mine = mine.fill_null(len(named[i]))
        new.take(mine.to_numpy(), out=codes[starts[i] : starts[i + 1]], mode="clip")

    if len(parts) > 1:
        list(parse.elementwise_pool().map(fill, range(len(parts))))
    else:
        fill(0)
    return codes, names


class CategoryAccessor:
    """``Series.cat``"""

    def __init__(self, series: CaptureSeries) -> None:
        self._series = series

    def __getattr__(self, name: str) -> Any:
        series = self._series
        if name in ("categories", "ordered"):
            return getattr(series.dtype, name)
        what = f"Series.cat.{name}"
        if name == "codes":
            return series._parsed(what, lambda values: values.cat.codes, _WHY)
        method = getattr(Series([], dtype=series.dtype).cat, name)

        def call(*args: Any, **kwargs: Any) -> Any:
            args, kwargs = unwrap(args), unwrap(kwargs)
            with series._session._lines:
                return series._parsed(
                    what,
                    lambda values: getattr(values.cat, name)(*args, **kwargs),
                    _WHY,
                )

        return call if callable(method) else method


_WHY = "the categories of the values"


class CapturedCategorical(CapturedClass):
    """``pd.Categorical``, which gives a real one."""

    def __call__(
        self,
        values: Any,
        categories: Any = None,
        ordered: Any = None,
        dtype: Any = None,
        **kwargs: Any,
    ) -> Any:
        given = {"categories": categories, "ordered": ordered, "dtype": dtype}
        given = {k: v for k, v in given.items() if v is not None} | kwargs
        if (
            not isinstance(values, kinds.series)
            or not _is_text(values.dtype)
            or given.keys() - {"categories", "ordered"}
        ):
            return super().__call__(values, **given)
        wanted = CategoricalDtype(unwrap(categories), ordered=bool(ordered))
        with self._session._lines:
            kind = values._ready()
            out = of_values(values.to_pandas(), wanted)
            self._session._record(kind, "pandas.Categorical", _WHY)
        return out.array


# --- a column for each value ---


def get_dummies(
    session: Capture,
    data: Any,
    prefix: Any = None,
    prefix_sep: Any = "_",
    dummy_na: bool = False,
    columns: Any = None,
    sparse: bool = False,
    drop_first: bool = False,
    dtype: Any = None,
) -> Any:
    """``pd.get_dummies`` of a captured frame or column."""
    how = {
        "prefix": prefix,
        "prefix_sep": prefix_sep,
        "dummy_na": dummy_na,
        "drop_first": drop_first,
        "dtype": dtype,
    }
    if sparse:
        raise Unsupported("sparse columns")
    if UNRUN.get():
        coded = None
        if not isinstance(data, kinds.series):
            coded = _replaced(data, data._plan()[1], columns)
        return dummies(data, coded, how)
    if isinstance(data, kinds.series):
        kind = data._ready()
        out = _dummies(data.to_pandas(), None, how)
        session._record(kind, "pandas.get_dummies", _WHY)
        if len(out.columns) > _MANY_COLUMNS:
            return kinds.frame(session, eager=out)
        return columns_beside(data, out)
    return _of_frame(session, data, columns, how)


def _of_frame(
    session: Capture, data: CaptureFrame, columns: Any, how: dict[str, Any]
) -> CaptureFrame:
    rows, mine = data._plan()
    coded = _replaced(data, mine, columns)
    kind = "run" if data._eager is None else "direct"
    if data._eager is None and not rows.is_ready:
        rows.compute()
    picked = kinds.frame(session, rows, {name: mine[name] for name in coded})
    out = _dummies(picked.to_pandas(), coded, how)
    rest: dict[Hashable, Any] = {k: v for k, v in mine.items() if k not in coded}
    labels = [*rest, *out.columns]
    if not labels:
        return kinds.frame(session, eager=out)
    if len(labels) > _MANY_COLUMNS or not all(map(is_label, labels)):
        raise Unsupported("too many columns, or labels a plan cannot hold")
    if len(set(labels)) < len(labels):
        raise Unsupported("a column named like another one")
    check_stored(out)
    for i, name in enumerate(out.columns):
        rest[name] = rows.attach(str(name), out.iloc[:, i])
    session._record(kind, "pandas.get_dummies", _WHY)
    return kinds.frame(session, rows, rest)


def _replaced(
    data: CaptureFrame, mine: dict[Hashable, Any], columns: Any
) -> list[Hashable]:
    """The columns that others take the place of."""
    if columns is None:
        dtypes = data.dtypes
        coded = [name for name in mine if _is_coded(dtypes[name])]
    elif type(columns) is list:
        coded = as_names(columns)
    else:
        raise Unsupported("columns that are not in a list")
    if not coded or len(set(coded)) < len(coded) or not {*coded} <= {*mine}:
        raise Unsupported("columns that are not there")
    return coded


def _is_coded(dtype: Any) -> bool:
    """Whether ``get_dummies`` takes a column of its own accord."""
    if isinstance(dtype, np.dtype):
        return dtype == object
    if isinstance(dtype, (StringDtype, CategoricalDtype)):
        return True
    return [*pd.get_dummies(DataFrame({"a": Series([], dtype=dtype)}))] != ["a"]


def _dummies(values: Any, columns: list[Hashable] | None, how: Any) -> DataFrame:
    """The columns for ``values``, which is a column or a frame of ``columns``.

    Eager pandas names and types them, from categoricals without a row.
    """
    given = {"columns": columns, **how}
    of_series = columns is None
    parts = [values] if of_series else [values[name] for name in columns or ()]
    if not all(
        _is_text(part.dtype)
        or isinstance(part.dtype, CategoricalDtype)
        or (
            isinstance(part.dtype, np.dtype)
            and part.dtype != object
            and not how["dummy_na"]
        )
        for part in parts
    ):
        # a type that decides that of the result or its labels
        return pd.get_dummies(values, **given)
    parts = [
        part
        if isinstance(part.dtype, CategoricalDtype)
        else of_values(part, "category")
        for part in parts
    ]
    none = [part.iloc[:0] for part in parts]
    like = pd.get_dummies(none[0] if of_series else pd.concat(none, axis=1), **given)
    labels = like.columns
    if of_series and isinstance(labels.dtype, CategoricalDtype):
        # the values themselves, without a prefix
        if not isinstance(values.dtype, CategoricalDtype):
            labels = labels.astype(labels.dtype.categories.dtype)
    wanted = []
    for part in parts:
        codes = part.cat.codes.to_numpy()
        places = [*range(len(part.cat.categories)), *([-1] if how["dummy_na"] else [])]
        wanted += [(codes, place) for place in places[bool(how["drop_first"]) :]]
    stored = like.dtypes.iloc[0] if len(like.columns) else None

    def column(which: tuple[np.ndarray, int]) -> Any:
        codes, place = which
        there = codes == place
        if stored == np.bool_:
            return there
        return Series(there, copy=False).astype(stored).array

    made = parse.elementwise_pool().map(column, wanted)
    out = DataFrame(dict(enumerate(made)), index=values.index, copy=False)
    out.columns = labels
    return out
