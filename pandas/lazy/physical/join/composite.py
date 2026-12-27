"""
The rows of a join chain on their way: tables left in place, and which of their
rows each joined row has (``CompositeJoin``), or a filter kept
(``SelectedArrays``). Payload columns are gathered once, at the end.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas.lazy.backends.convert import selection_to_arrow
from pandas.lazy.backends.join_keys import joinable
from pandas.lazy.backends.numpy.join import key_member_mask
from pandas.lazy.backends.types import is_index_col
from pandas.lazy.physical import late as late_columns
from pandas.lazy.physical.gather import (
    parallel_index,
    parallel_take_many,
    take_all_columns,
    take_column,
)
from pandas.lazy.physical.late import (
    LateColumn,
    few_values,
    late_source,
    raw_items,
    with_late,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.ir import IRNode
    from pandas.lazy.physical.late import LateColumns
    from pandas.lazy.types import Schema


def _selected(rows: np.ndarray | None, idx: np.ndarray) -> np.ndarray:
    """Positions ``idx`` into a selection's kept rows as source positions."""
    return idx if rows is None else parallel_index(rows, idx)


class SelectedArrays(dict[Any, Any]):
    """A filter's output left in place for a join chain: the unfiltered
    columns plus ``rows``, the ascending positions of the rows kept.

    The chain gathers only the join key at ``rows`` and composes ``rows``
    into its row indices, so a payload column is gathered once, for the
    rows that survive the joins, instead of once by the filter and again
    by the chain. Produced only by a ``PhysicalFusedPipeline`` the planner
    marked ``chain_selection``; a consumer that cannot use the selection
    calls ``materialize()`` for the filtered columns.

    A large input comes with its filter still ``pending``: ``select`` runs
    it on first use of ``rows``. Until then the chain may pass
    ``reduce(member)``, a mask of the rows whose join key the other side
    has, and the filter tests only those rows (an inner join drops the
    others whatever the filter says).
    """

    def __init__(
        self,
        arrays: ArrayDict,
        rows: np.ndarray | None = None,
        select: Callable[..., Any] | None = None,
        filters: list[IRNode] | None = None,
        source: ArrayDict | None = None,
        filter_schema: Schema | None = None,
    ) -> None:
        super().__init__(arrays)
        self._rows = rows
        self._select = select
        # the pending filter itself (its predicates, the unprojected input
        # they read and its schema), for a consumer that runs it morsel by
        # morsel instead of calling ``select``
        self.filters = filters
        self.source = source
        self.filter_schema = filter_schema

    @property
    def pending(self) -> bool:
        return self._rows is None

    @property
    def rows(self) -> np.ndarray:
        if self._rows is None:
            assert self._select is not None
            self._rows = self._select(None)
        return self._rows

    def reduce(self, member: np.ndarray) -> None:
        """Run the pending filter on the rows ``member`` marks only."""
        assert self._rows is None and self._select is not None
        self._rows = self._select(member)

    def materialize(self) -> ArrayDict:
        return take_all_columns(dict(self), self.rows)


def selected_rows(arrays: ArrayDict) -> np.ndarray | None:
    """The rows a ``SelectedArrays`` keeps; None for plain columns or a
    selection that keeps every row."""
    if not isinstance(arrays, SelectedArrays):
        return None
    rows = arrays.rows
    if arrays and len(rows) == len(next(iter(arrays.values()))):
        return None
    return rows


# A pending filter is narrowed to the other side's join keys when that side
# has at most 1/_MEMBER_RATIO of its rows and the keys span a range a byte
# table covers cheaply.
_MEMBER_RATIO = 8
_MEMBER_MAX_SPAN = 1 << 27


def _reduce_pending(pending: SelectedArrays, key: str, present: ArrayLike) -> None:
    """Narrow ``pending``'s filter to the rows whose ``key`` occurs in
    ``present`` (the other side's join keys), when that side is small
    enough for it to pay."""
    keys = pending.get(key)
    if not (
        isinstance(keys, np.ndarray)
        and isinstance(present, np.ndarray)
        and keys.dtype.kind in "iu"
        and present.dtype.kind in "iu"
        and keys.dtype != np.dtype("uint64")
        and present.dtype != np.dtype("uint64")
        and len(present) * _MEMBER_RATIO <= len(keys)
    ):
        return

    member = key_member_mask(keys, present, min(_MEMBER_MAX_SPAN, 8 * len(keys)))
    if member is not None:
        pending.reduce(member)


def materialized(arrays: ArrayDict) -> ArrayDict:
    """``arrays`` with a pending row selection (if any) applied."""
    if isinstance(arrays, SelectedArrays):
        return arrays.materialize()
    return arrays


class CompositeJoin:
    """Late-materialized join-chain result: bases + row indices, no payloads.

    Represents the output of a chain of inner joins as the original base
    ArrayDicts plus one row-index array per base (``None`` = identity) and a
    column→base map. Payload columns are gathered exactly once, in
    ``gather()``, by the topmost join of the chain.
    """

    def __init__(
        self,
        bases: list[LateColumns | ArrayDict],
        indices: list[np.ndarray | None],
        col_map: dict[str, int],
    ) -> None:
        self.bases = bases  # list[ArrayDict]
        self.indices = indices  # list[np.ndarray | None]
        self.col_map = col_map  # dict[str, int] — column name -> base pos
        # NumPy columns already gathered for a join key, at this composite's
        # rows; ``_parent`` is the composite this one extends plus the rows
        # kept of it, so a key gathered earlier in the chain is re-used by
        # a small in-cache take instead of a second gather out of the base.
        self._gathered: dict[str, np.ndarray] = {}
        self._parent: tuple[CompositeJoin, np.ndarray | None] | None = None

    @classmethod
    def from_arrays(cls, arrays: ArrayDict) -> CompositeJoin:
        data = with_late({n: a for n, a in raw_items(arrays) if not is_index_col(n)})
        return cls([data], [selected_rows(arrays)], dict.fromkeys(data, 0))

    def late_column(self, name: str) -> LateColumn | None:
        """One column that is late in its table, at the joined rows."""
        b = self.col_map.get(name)
        column = None if b is None else dict.get(self.bases[b], name)
        if b is None or not isinstance(column, LateColumn):
            return None
        idx = self.indices[b]
        return column if idx is None else column.take(idx)

    def column(self, name: str) -> ArrayLike | None:
        """The (gathered) values of one column — used for join keys only."""
        b = self.col_map.get(name)
        if b is None:
            return None
        arr = self.bases[b].get(name)
        idx = self.indices[b]
        if idx is None:
            return arr
        if not isinstance(arr, np.ndarray) and joinable(arr, arr):
            return take_column(arr, idx)
        if not isinstance(arr, np.ndarray):
            return None
        got = self._cached(name)
        if got is None:
            got = self._gathered[name] = parallel_index(arr, idx)
        return got

    def _cached(self, name: str) -> np.ndarray | None:
        """``name`` at this composite's rows if it (or an ancestor in the
        chain) already gathered it, else None."""
        got = self._gathered.get(name)
        if got is None and self._parent is not None:
            parent, rows = self._parent
            if parent.col_map.get(name) == self.col_map.get(name):
                up = parent._cached(name)
                if up is not None:
                    got = up if rows is None else parallel_index(up, rows)
                    self._gathered[name] = got
        return got

    def extend(
        self,
        chain_rows: np.ndarray | None,
        right_arrays: LateColumns | ArrayDict,
        right_idx: np.ndarray,
        drop_right_keys: set[str],
    ) -> CompositeJoin:
        """One more chain step: re-map every base through ``chain_rows`` and
        append the right side with its own row indices. ``drop_right_keys``
        are shared-name join keys already provided by the left side.
        ``chain_rows=None`` keeps every chain row in place (identity)."""
        if chain_rows is None:
            new_indices = list(self.indices)
        else:
            remap = [i for i, idx in enumerate(self.indices) if idx is not None]
            taken = parallel_take_many([(self.indices[i], chain_rows) for i in remap])
            new_indices = [chain_rows] * len(self.indices)
            for i, arr in zip(remap, taken, strict=True):
                new_indices[i] = arr
        new_indices.append(right_idx)
        bases = [*self.bases, right_arrays]
        col_map = dict(self.col_map)
        b_right = len(bases) - 1
        for n in right_arrays:
            if n not in drop_right_keys:
                col_map[n] = b_right
        out = CompositeJoin(bases, new_indices, col_map)
        out._parent = (self, chain_rows)
        return out

    def gather(
        self, names: set[str] | frozenset[str] | None = None, late: bool = False
    ) -> ArrayDict:
        """Materialize: one parallel gather per base, columns in merge order
        (only ``names``, when given). With ``late``, string columns come
        back as ``LateColumn``s (see physical/late.py)."""
        col_map = (
            self.col_map
            if names is None
            else {n: b for n, b in self.col_map.items() if n in names}
        )

        out: ArrayDict = {}
        jobs = []
        taken: list[str] = []
        for b, (base, idx) in enumerate(zip(self.bases, self.indices, strict=True)):
            pa_idx = None
            for n, a in raw_items(base):
                if col_map.get(n) != b:
                    continue
                if idx is None:
                    out[n] = a
                    continue
                if isinstance(a, LateColumn):
                    # still not needed: only its row numbers move
                    out[n] = a.take(idx)
                    continue
                if (
                    late
                    and len(idx) >= late_columns._LATE_MIN_ROWS
                    and isinstance(idx, np.ndarray)
                    and (late_source(a) or few_values(a, len(idx)))
                ):
                    # a string gather is put off until somebody reads it
                    out[n] = LateColumn(a, idx)
                    continue
                if isinstance(a, np.ndarray):
                    # only a column gathered at exactly these rows: walking
                    # the chain costs a take per step, more than one gather
                    got = self._gathered.get(n)
                    if got is not None:
                        out[n] = got
                        continue
                if not isinstance(a, np.ndarray) and isinstance(idx, np.ndarray):
                    if pa_idx is None:
                        pa_idx = selection_to_arrow(idx)
                    jobs.append((a, pa_idx))
                else:
                    jobs.append((a, idx))
                taken.append(n)
        out.update(zip(taken, parallel_take_many(jobs), strict=True))
        return with_late({n: out[n] for n in col_map})

    def n_rows(self) -> int:
        for base, idx in zip(self.bases, self.indices, strict=True):
            if idx is not None:
                return len(idx)
        return len(next(iter(self.bases[0].values()))) if self.bases[0] else 0

    def select_rows(self, keep: np.ndarray) -> None:
        """Keep only the chain rows ``keep`` (ascending positions)."""
        self._gathered = {n: parallel_index(a, keep) for n, a in self._gathered.items()}
        self._parent = None
        self.indices = [
            keep.astype(np.intp, copy=False)
            if idx is None
            else parallel_index(idx, keep)
            for idx in self.indices
        ]
