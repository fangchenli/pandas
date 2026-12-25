"""
The first rows of groups that are sorted by something else than their key.

Eager sorts the groups by key, numbers them, and sorts again: the label of a
row is its place in the order by key. ``groupby(k).size().nlargest(10)`` needs
ten of those numbers, which are counted here without the first sort.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
import itertools
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas import (
    CategoricalDtype,
    DataFrame,
    Series,
    concat,
    isna,
)
from pandas.core.arrays import (
    ArrowExtensionArray,
    BaseMaskedArray,
    DatetimeArray,
    TimedeltaArray,
)
from pandas.lazy.capture.columns import col
from pandas.lazy.capture.reads import workers_of
from pandas.lazy.capture.running import (
    collect,
    keep_columns,
    mark,
)
from pandas.lazy.frame import LazyDataFrame
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.plan import DataFrameSource

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pandas.lazy.expr import Expr
    from pandas.lazy.types import LazyDtype


@dataclass(frozen=True)
class Groups:
    """The rows of a group-by before eager's sort by key.

    ``ldf`` sorted by ``keys`` is the same rows in eager's order. No two rows
    have the same keys, so ``keys`` also settle the ties of any other sort.
    """

    ldf: LazyDataFrame
    keys: tuple[str, ...]
    computed: LazyDataFrame  # ``ldf`` before columns were added

    @classmethod
    def of(cls, ldf: LazyDataFrame, keys: Iterable[str]) -> Groups:
        mark(ldf)
        return cls(ldf, tuple(keys), ldf)

    def with_column(self, added: Expr) -> Groups:
        ldf = self.ldf.with_columns(added)
        mark(ldf)
        return Groups(ldf, self.keys, self.computed)


# Sorting this few groups is as fast as finding the positions of the top rows.
_MIN_GROUPS_TO_RANK = 20_000
MAX_ROWS_TO_RANK = 64
# Few enough rows to sort as Python values.
_FEW_ROWS = 10_000


@dataclass(frozen=True)
class Resorted:
    """Groups that eager sorts by key, numbers, and sorts by something else."""

    groups: Groups
    by: list[str]  # the keys come last, for the ties
    descending: list[bool]
    exprs: list[Expr]

    def top(
        self, start: int, length: int, exprs: list[Expr], label: str
    ) -> DataFrame | None:
        """Some of the first rows, numbered by their place in the order by key.

        None if there are too few groups for this to be faster than sorting
        them. Otherwise only the rows of the result are placed: by counting,
        for each, the groups whose keys come before.
        """
        groups, keys = self.groups.ldf, self.groups.keys
        if workers_of(groups._plan) is not None:
            return None  # they have the groups, not this process
        # the first keys may tell the groups apart, whatever the others are
        first_keys = tuple(
            itertools.takewhile(lambda key: _has_simple_order(groups.schema[key]), keys)
        )
        if not first_keys:
            return None
        read = {*self.by, *keys}.union(*map(get_referenced_columns, self.exprs))
        # kept where the plan that sorts them finds them too
        computed = self.groups.computed
        if len(keep_columns(computed._plan, set(computed.columns))) < (
            _MIN_GROUPS_TO_RANK
        ):
            return None
        kept = keep_columns(groups._plan, read)
        assert isinstance(kept, DataFrame)
        plan = DataFrameSource(kept)
        source = LazyDataFrame(plan, plan.resolve_schema())
        places = [f"__place_{i}" for i in range(len(first_keys))]
        first = _first_rows(source, self.by, self.descending, start + length)
        out = collect(
            first.lazy()  # type: ignore[no-untyped-call]
            .slice(start, length)
            .select(
                *(col(key).alias(p) for key, p in zip(first_keys, places, strict=True)),
                *self.exprs,
            )
            .select(*(col(p) for p in places), *exprs)
        )
        unique = len(first_keys) == len(keys)
        positions = _Places.of(kept, first_keys, unique=unique).find(out[places])
        if positions is None:
            return None
        out = out.drop(columns=places)
        out.insert(0, label, np.array(positions, dtype="int64"))
        return out


def _first_rows(
    rows: LazyDataFrame, by: list[str], descending: list[bool], n: int
) -> DataFrame:
    """The first ``n`` rows of a sort by several columns.

    Counts are often equal for most groups, and then a top-k by all columns
    sorts nearly everything. So this takes the ``n``-th value of the first
    column: rows before it are in, and only those equal to it need the rest.
    """
    top = rows.sort(*by, descending=descending).head(n)
    # missing floats come last, and compare as neither before nor equal
    dtype = rows.schema[by[0]]
    splits = _has_simple_order(dtype) or dtype.to_pandas_dtype() in ("f4", "f8")
    if len(by) == 1 or n == 0 or not splits:
        return collect(top)
    first, down = col(by[0]), descending[0]
    values = collect(rows.select(first).sort(by[0], descending=down).head(n + 1))
    last = values.iloc[n - 1, 0] if len(values) > n else None
    if last is None or isna(last):
        return collect(top)
    if values.iloc[n, 0] != last:  # nothing is tied across the end
        inside = first >= last if down else first <= last
        return collect(rows.filter(inside).sort(*by, descending=descending))
    better = first > last if down else first < last
    certain = collect(rows.filter(better).sort(*by, descending=descending))
    # computed once: every further column would filter all rows again
    table = collect(rows.filter(first == last))
    equal = table.lazy()  # type: ignore[no-untyped-call]
    left, by, descending = n - len(certain), by[1:], descending[1:]
    if len(table) < _FEW_ROWS:
        tied = collect(equal.sort(*by, descending=descending).head(left))
    else:
        tied = _first_rows(equal, by, descending, left)
    return concat([certain, tied], ignore_index=True)


def _has_simple_order(dtype: LazyDtype) -> bool:
    """Whether ``<`` with a scalar orders values as a sort does."""
    kind = getattr(dtype.numpy_dtype, "kind", "O")
    return not isinstance(dtype.to_pandas_dtype(), CategoricalDtype) and (
        kind in "iu" or dtype.is_string() or dtype.is_datetime()
    )


@dataclass(frozen=True)
class _Places:
    """How many rows of ``table`` come before a given one by ``keys``.

    By the first key, and then the others among the rows that share it.
    """

    table: DataFrame
    keys: tuple[str, ...]
    unique: bool  # whether the keys tell all rows apart
    integers: dict[str, np.ndarray | None]

    @classmethod
    def of(cls, table: DataFrame, keys: tuple[str, ...], *, unique: bool) -> _Places:
        return cls(table, keys, unique, {key: _integers(table[key]) for key in keys})

    def find(self, rows: DataFrame) -> list[int] | None:
        """The places of ``rows``, which has a column for each key.

        None if the keys are not ``unique`` and one of ``rows`` turns out not
        to be alone.
        """
        columns = []
        for name in rows.columns:
            numbers = _integers(rows[name])
            columns.append((rows[name] if numbers is None else numbers).tolist())
        return self._place(None, 0, list(zip(*columns, strict=True)))

    def _take(self, key: str, at: np.ndarray | None) -> Any:
        """The values of a key in the rows ``at`` (None: all)."""
        numbers = self.integers[key]
        if numbers is not None:
            return numbers if at is None else numbers[at]
        return self.table[key] if at is None else self.table[key].take(at)

    def _place(
        self, at: np.ndarray | None, level: int, wanted: list[tuple[Any, ...]]
    ) -> list[int] | None:
        """The places by ``keys[level:]`` among the rows ``at``."""
        if not wanted:
            return []
        if (len(self.table) if at is None else len(at)) < _FEW_ROWS:
            return self._among_few(at, level, wanted)
        key, last = self.keys[level], level == len(self.keys) - 1
        values = list(dict.fromkeys(row[0] for row in wanted))
        before: dict[Any, int]
        equal: dict[Any, np.ndarray]
        if self.integers[key] is not None:
            before, equal = _split_integers(self._take(key, at), values)
        else:
            find = not (last and self.unique)
            before, equal = _split_text(self._take(key, at), values, find=find)
        if last:
            if not self.unique and any(len(found) != 1 for found in equal.values()):
                return None
            return [before[row[0]] for row in wanted]
        places = [0] * len(wanted)
        for value in values:
            of_value = [i for i, row in enumerate(wanted) if row[0] == value]
            found = equal[value]
            if at is not None:
                found = at[found]
            inner = self._place(
                None if len(found) == len(self.table) else found,
                level + 1,
                [wanted[i][1:] for i in of_value],
            )
            if inner is None:
                return None
            for i, n in zip(of_value, inner, strict=True):
                places[i] = before[value] + n
        return places

    def _among_few(
        self, at: np.ndarray | None, level: int, wanted: list[tuple[Any, ...]]
    ) -> list[int] | None:
        """``_place`` by a sort."""
        columns = (self._take(key, at).tolist() for key in self.keys[level:])
        near: list[tuple[Any, ...]] = sorted(zip(*columns, strict=True))
        first = [bisect.bisect_left(near, row) for row in wanted]
        if not self.unique and any(
            bisect.bisect_right(near, row) - n != 1
            for row, n in zip(wanted, first, strict=True)
        ):
            return None
        return first


def _integers(values: Series) -> np.ndarray | None:
    """Integers in the order of ``values``, which has none missing.

    None for text, the other type that ``_has_simple_order`` lets through.
    """
    if getattr(values.dtype, "kind", "O") not in "iumM":
        return None
    array: Any = values.array
    if isinstance(array, BaseMaskedArray):
        array = array._data
    elif isinstance(array, (DatetimeArray, TimedeltaArray)):
        array = array.asi8
    else:
        if isinstance(array, ArrowExtensionArray) and array.dtype.kind in "mM":
            array = array.astype("int64[pyarrow]")
        array = array.to_numpy()
    return array


# values compared while they are in the processor's cache
_CHUNK = 1 << 16


def _split_integers(
    numbers: np.ndarray, values: list[int]
) -> tuple[dict[int, int], dict[int, np.ndarray]]:
    """For each value, how many ``numbers`` are below it and where it is."""
    below = dict.fromkeys(values, 0)
    equal: dict[int, list[np.ndarray]] = {value: [] for value in values}
    for start in range(0, len(numbers), _CHUNK):
        part = numbers[start : start + _CHUNK]
        for value in values:
            below[value] += int(np.count_nonzero(part < value))
            same = part == value
            if same.any():
                equal[value].append(np.flatnonzero(same) + start)
    empty = np.empty(0, dtype=np.intp)
    return below, {
        value: np.concatenate(found) if found else empty
        for value, found in equal.items()
    }


def _split_text(
    text: Series, values: list[str], *, find: bool
) -> tuple[dict[str, int], dict[str, np.ndarray]]:
    """As ``_split_integers``; without the positions unless ``find``."""
    source = text.to_frame("text").reset_index(drop=True)
    counts = [(col("text") < v).sum().alias(f"n{i}") for i, v in enumerate(values)]
    found = collect(source.lazy().agg(*counts)).iloc[0]  # type: ignore[no-untyped-call]
    below = {value: int(n) for value, n in zip(values, found, strict=True)}
    if not find:
        return below, {}
    at = np.flatnonzero(source["text"].isin(values).to_numpy(dtype=bool))
    there = source["text"].take(at).tolist()
    return below, {
        value: at[[i for i, other in enumerate(there) if other == value]]
        for value in values
    }
