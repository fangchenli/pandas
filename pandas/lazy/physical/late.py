"""
Columns gathered late.

A join gathers every payload column for every joined row, and a grouped
aggregate gathers its dependent keys for every group. When what follows
keeps a few of those rows (a top-k, a selective filter or join), most of a
string gather (~30x the cost of a fixed-width one per row) was for nothing:
TPC-H q2 gathers four supplier strings for 159K rows and returns 100, q10
six customer columns for 38K groups and returns 20.

``LateColumn`` is such a column before the gather: the source array and the
row of it behind each output row. Selecting rows composes (a take of row
numbers); the values are gathered when somebody reads them.

``LateColumns`` is the ``ArrayDict`` that carries them. Every ordinary way
of reading a dict (``d[name]``, ``get``, ``items``, ``values``, ``pop``,
copying it) returns gathered arrays, and the first read replaces the late
column by its values, so code that knows nothing about late columns sees a
plain dict of arrays. Code that only moves rows around (``take_all_columns``,
a join's own gather, a projection passing a column through) reads with
``raw_items`` / ``raw_get`` and hands the column on ungathered.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas._config import get_option

from pandas.compat._optional import import_optional_dependency

from pandas.lazy.backends.arrow.chunks import one_chunk
from pandas.lazy.backends.convert import selection_to_numpy
from pandas.lazy.backends.numpy.slices import (
    by_slices,
    taken,
)
from pandas.lazy.backends.types import (
    is_index_col,
    is_text_type,
)
from pandas.lazy.naming import (
    extract_output_name,
    renamed_column,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Hashable,
    )

    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
        PyArrowArray,
    )
    from pandas.lazy.expr import Expr


pa = import_optional_dependency("pyarrow")

# Gathers of at least this many rows are worth putting off.
_LATE_MIN_ROWS = 2_000

# Statistics for tests and profiling: late columns made, gathered, and the
# rows gathered.
stats = {"made": 0, "gathered": 0, "rows": 0}


class LateColumn:
    """``source`` at ``rows`` (an intp array), not gathered yet."""

    __slots__ = ("rows", "source")

    def __init__(self, source: ArrayLike, rows: np.ndarray) -> None:
        self.source = source
        self.rows = rows
        stats["made"] += 1

    def __len__(self) -> int:
        return len(self.rows)

    def take(self, idx: ArrayLike) -> LateColumn:
        if not isinstance(idx, np.ndarray):
            idx = selection_to_numpy(idx)
        return LateColumn(self.source, self.rows.take(idx))

    def take_or_missing(
        self, rows: np.ndarray, missing: np.ndarray
    ) -> LateColumn | None:
        """The column at ``rows``, a missing value where ``missing`` is set. None if
        that would copy more than it saves, or cannot be."""
        source = self.source
        if type(self) not in (LateColumn, NumberedText) or not (
            few_values(source, len(rows))
            # (no copy if it has a missing value: half as many rows as texts will do)
            or (
                not isinstance(source, np.ndarray)
                and late_source(source)
                and source.null_count
                and max(len(source) // 2, _LATE_MIN_ROWS) <= len(rows)
            )
        ):
            return None
        import pyarrow.compute as pc

        none = len(source)
        if isinstance(source, np.ndarray):
            source = np.append(source, np.nan)
        elif source.null_count:
            # (the same texts: those who number them do so once)
            none = pc.index(pc.is_null(source), True).as_py()
        else:
            source = pa.concat_arrays([one_chunk(source), pa.nulls(1, source.type)])
        # (some row for the missing ones, for now)
        at = by_slices(
            len(rows),
            np.int64,
            lambda lo, hi: np.where(
                missing[lo:hi],
                none,
                self.rows.take(rows[lo:hi], mode="clip"),
            ),
        )
        return type(self)(source, at)

    def gather(self) -> ArrayLike:
        from pandas.lazy.physical.gather import take_all_columns

        stats["gathered"] += 1
        stats["rows"] += len(self.rows)
        return take_all_columns({"c": self.source}, self.rows, late=False)["c"]

    def batch_key(self) -> Hashable | None:
        """Late columns with equal keys are gathered in one go by
        ``gather_together`` (a Parquet read of several columns at the same
        rows); None gathers this one alone."""
        return None

    @staticmethod
    def gather_together(columns: list[LateColumn]) -> list[ArrayLike]:
        return [c.gather() for c in columns]


class NumberedText(LateColumn):
    """A column whose ``source`` has each value once, and maybe missing ones: ``rows``
    are the numbers of its values (``physical/numbered_texts.py``)."""

    __slots__ = ()

    def take(self, idx: ArrayLike) -> NumberedText:
        if not isinstance(idx, np.ndarray):
            idx = selection_to_numpy(idx)
        return NumberedText(self.source, taken(self.rows, idx))


class BlankedText(LateColumn):
    """``when(keep).then(source).otherwise("")`` at ``rows`` of ``source``
    (None: every row of it, in order), not built yet.

    A deferred filter hands it to a group-by on that text (ClickBench q40's
    ``Src``): the group-by hashes the kept strings where they lie, a blank
    as the empty string (``source_rows``), and only the groups a top-k
    above keeps are ever built. Read any other way, it is built first."""

    __slots__ = ("keep",)

    source: PyArrowArray

    def __init__(
        self, source: PyArrowArray, rows: np.ndarray | None, keep: np.ndarray
    ) -> None:
        super().__init__(source, rows)  # type: ignore[arg-type]
        self.keep = keep

    def __len__(self) -> int:
        return len(self.keep)

    def take(self, idx: ArrayLike) -> BlankedText:
        if not isinstance(idx, np.ndarray):
            idx = selection_to_numpy(idx)
        rows = idx if self.rows is None else self.rows.take(idx)
        return BlankedText(self.source, rows, self.keep.take(idx))

    def source_rows(self, at: np.ndarray) -> np.ndarray:
        """The rows of ``source`` behind the positions ``at``: -1 for a
        blank."""
        rows = at if self.rows is None else self.rows.take(at)
        return np.where(self.keep.take(at), rows, -1)

    def gather(self) -> PyArrowArray:
        from pandas.lazy.backends.arrow.gaps import if_else
        from pandas.lazy.physical.gather import take_all_columns

        stats["gathered"] += 1
        stats["rows"] += len(self.keep)
        values = self.source
        if self.rows is not None:
            values = take_all_columns({"c": values}, self.rows, late=False)["c"]
        return if_else(self.keep, values, pa.scalar("", self.source.type))


class ComputedColumn(LateColumn):
    """What ``compute`` makes of the rows ``rows`` of a table, not computed yet."""

    __slots__ = ("compute",)

    def __init__(
        self, compute: Callable[[np.ndarray], ArrayLike], rows: np.ndarray
    ) -> None:
        super().__init__(None, rows)
        self.compute = compute

    def take(self, idx: ArrayLike) -> ComputedColumn:
        if not isinstance(idx, np.ndarray):
            idx = selection_to_numpy(idx)
        return ComputedColumn(self.compute, self.rows.take(idx))

    def gather(self) -> ArrayLike:
        stats["gathered"] += 1
        stats["rows"] += len(self.rows)
        return self.compute(self.rows)


def late_source(arr: ArrayLike) -> bool:
    """Is ``arr`` a column whose gather is worth putting off (an Arrow
    string column in one piece), and is ``compute.lazy.late_gather`` on?"""
    if not get_option("compute.lazy.late_gather"):
        return False
    if isinstance(arr, pa.ChunkedArray):
        if arr.num_chunks != 1:
            return False
        arr = arr.chunk(0)
    return isinstance(arr, pa.Array) and is_text_type(arr.type)


def few_values(arr: ArrayLike | None, n_rows: int) -> bool:
    """Is ``arr`` a column of texts or objects of which ``n_rows`` rows have each value
    twice or more? Then these are worth to be kept as row numbers of it."""
    if arr is None or 2 * len(arr) > n_rows or n_rows < _LATE_MIN_ROWS:
        return False
    if isinstance(arr, np.ndarray):
        return arr.dtype == object and get_option("compute.lazy.late_gather")
    return late_source(arr)


class LateColumns(dict[Any, Any]):
    """An ``ArrayDict`` some of whose columns are ``LateColumn``s (see the
    module docstring)."""

    # -- for code that moves rows around ---------------------------------

    def raw_items(self) -> Any:
        return dict.items(self)

    def raw_get(self, name: str, default: Any = None) -> LateColumn | ArrayLike:
        return dict.get(self, name, default)

    def late_names(self) -> list[str]:
        return [n for n, a in dict.items(self) if isinstance(a, LateColumn)]

    # -- every ordinary read gathers --------------------------------------

    def _gathered(self, name: str, value: Any) -> ArrayLike:
        if isinstance(value, LateColumn):
            value = value.gather()
            if dict.__contains__(self, name):
                dict.__setitem__(self, name, value)
        return value

    def gather_all(self) -> None:
        batches: dict[Any, list[tuple[str, LateColumn]]] = {}
        for name in self.late_names():
            column = dict.get(self, name)
            if not isinstance(column, LateColumn):
                # gathered meanwhile (by another thread reading it)
                continue
            key = column.batch_key()
            if key is None:
                self._gathered(name, column)
            else:
                batches.setdefault(key, []).append((name, column))
        for members in batches.values():
            if len(members) == 1:
                self._gathered(*members[0])
                continue
            values = members[0][1].gather_together([c for _, c in members])
            for (name, _), value in zip(members, values, strict=True):
                dict.__setitem__(self, name, value)

    def __getitem__(self, name: str) -> ArrayLike:
        return self._gathered(name, dict.__getitem__(self, name))

    def get(self, name: str, default: Any = None) -> Any:
        if dict.__contains__(self, name):
            return self[name]
        return default

    def items(self) -> Any:
        self.gather_all()
        return dict.items(self)

    def values(self) -> Any:
        self.gather_all()
        return dict.values(self)

    def pop(self, name: str, *default: Any) -> Any:
        if dict.__contains__(self, name):
            value = self[name]
            dict.__delitem__(self, name)
            return value
        if default:
            return default[0]
        raise KeyError(name)

    def popitem(self) -> tuple[str, ArrayLike]:
        self.gather_all()
        return dict.popitem(self)

    def setdefault(self, name: str, default: Any = None) -> ArrayLike:
        if dict.__contains__(self, name):
            return self[name]
        dict.__setitem__(self, name, default)
        return default

    def copy(self) -> ArrayDict:
        self.gather_all()
        return dict(dict.items(self))

    # Overriding ``__iter__`` (even with the same behaviour) makes
    # ``dict(d)``, ``{**d}`` and ``other.update(d)`` read through
    # ``__getitem__`` instead of copying the stored values behind our back.
    def __iter__(self) -> Any:
        return dict.__iter__(self)

    def __reduce__(self) -> Any:
        self.gather_all()
        return (dict, (dict(dict.items(self)),))


def raw_items(arrays: ArrayDict) -> Any:
    """``arrays.items()`` without gathering late columns."""
    if isinstance(arrays, LateColumns):
        return arrays.raw_items()
    return arrays.items()


def with_late(arrays: dict[str, LateColumn | ArrayLike]) -> ArrayDict:
    """``arrays`` as ``LateColumns`` when it holds a late column."""
    if any(isinstance(a, LateColumn) for a in dict.values(arrays)):
        return arrays if isinstance(arrays, LateColumns) else LateColumns(arrays)
    return arrays


def raw_update(
    out: dict[str, LateColumn | ArrayLike], other: LateColumns | ArrayDict
) -> None:
    """``out.update(other)`` that keeps ``other``'s late columns late. The
    result must be handed on through ``with_late``."""
    for name, arr in raw_items(other):
        dict.__setitem__(out, name, arr)


def passed_late(
    exprs: tuple[Expr, ...], input_arrays: LateColumns
) -> dict[int, tuple[str, LateColumn]]:
    """The expressions of ``exprs`` that pass a late column of
    ``input_arrays`` through unchanged, as ``{id(expr): (output name,
    LateColumn)}``; empty when another expression gives the same output
    name."""

    passed = {}
    names = [extract_output_name(e) for e in exprs]
    for e, name in zip(exprs, names, strict=True):
        pair = renamed_column(e)
        if pair is not None:
            column = input_arrays.raw_get(pair[1])
            if isinstance(column, LateColumn):
                passed[id(e)] = (name, column)
    if len(set(names)) != len(names):
        return {}
    return passed


def without_index(arrays: ArrayDict) -> ArrayDict:
    """``arrays`` without the columns of a source's index: nobody reads the
    index of a join that streams."""
    if not any(map(is_index_col, dict.keys(arrays))):
        return arrays
    return with_late({n: a for n, a in raw_items(arrays) if not is_index_col(n)})
