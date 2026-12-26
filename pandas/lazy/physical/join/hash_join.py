"""
The join of two tables (``PhysicalHashJoin``) and its ways to do it.
"""

from __future__ import annotations

import dataclasses
from dataclasses import (
    dataclass,
    field,
)
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from pandas.lazy.backends import (
    dispatch_kernel,
)
from pandas.lazy.backends.convert import (
    array_to_pandas,
    dataframe_to_arrays,
    extract_array,
    record_fallback,
    with_room_for_missing,
)
from pandas.lazy.backends.join_keys import (
    comparable,
    has_match,
    is_arrow_i64_key,
    is_float_key,
    joinable,
    paired_keys,
    ranked_keys,
)
from pandas.lazy.backends.numpy.join import (
    dense_unique_join,
    inner_join_indexers_i8,
    members_in_pandas,
)
from pandas.lazy.backends.types import is_index_col
from pandas.lazy.physical.base import (
    OrderDropped,
    PhysicalPlan,
    StreamedBatches,
)
from pandas.lazy.physical.gather import (
    is_arrow,
    parallel_index,
    take_all_columns,
    take_column,
    take_or_missing,
    takes_missing,
)
from pandas.lazy.physical.join import grace
from pandas.lazy.physical.join.composite import _selected
from pandas.lazy.physical.join.pairs import (
    _dense_membership_keep,
    _from_either,
    _masked_integers,
    _membership_keep,
    _one_key,
    _order_by,
    _without_missing_keys,
    in_one_storage,
    in_storage_of,
    inner_pairs,
    same_type,
    values_of_pair,
    with_unmatched,
)
from pandas.lazy.physical.late import (
    raw_items,
    raw_update,
    with_late,
)
from pandas.lazy.threads import (
    LazyPool,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )
    from typing import (
        Any,
        Literal,
    )

    from pandas import DataFrame
    from pandas.api.extensions import ExtensionArray
    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.physical.base import ExecutionContext
    from pandas.lazy.physical.join.composite import CompositeJoin
    from pandas.lazy.physical.late import LateColumns
    from pandas.lazy.types import Schema


def _index_columns(arrays: ArrayDict) -> ArrayDict:
    """The row-index columns among ``arrays`` (``preserve_index``)."""
    return {n: a for n, a in arrays.items() if is_index_col(n)}


def _rows_of(arrays: ArrayDict, rows: np.ndarray) -> ArrayDict:
    return {
        n: parallel_index(a, rows)
        if isinstance(a, np.ndarray)
        else take_all_columns({n: a}, rows)[n]
        for n, a in arrays.items()
    }


def _storage(arrays: list[ArrayLike]) -> str:
    """'arrow' / 'numpy' / 'mixed'."""
    kinds = {"arrow" if is_arrow(arr) else "numpy" for arr in arrays}
    return kinds.pop() if len(kinds) == 1 else "mixed"


def _chunked(arr: ArrayLike) -> pa.ChunkedArray:
    """An Arrow column with at least one chunk (pandas' merge cannot tell the type
    of none)."""
    if not isinstance(arr, pa.ChunkedArray):
        return pa.chunked_array([arr])
    return arr if arr.num_chunks else pa.chunked_array([pa.array([], type=arr.type)])


@dataclass
class PhysicalHashJoin(PhysicalPlan):
    """
    The join of two tables on equal keys, in the row order of ``pd.merge``.

    Over whole tables (``_join_arrays``), joins on integer or text keys run on
    the kernels of ``pandas._libs.lazy_join``: the lookup is built on the
    smaller table where that pays, and the rows are put back in order. Other
    keys go to ``pd.merge``. Under a ``SpillConfig``, an inner join of tables
    larger than an operator may hold runs through parts on disk (grace.py).

    Where a side comes in batches (``execute_batches``): side.py.
    """

    left: PhysicalPlan
    right: PhysicalPlan
    on: tuple[str, ...] | None
    left_on: tuple[str, ...] | None
    right_on: tuple[str, ...] | None
    how: Literal["inner", "left", "right", "outer", "cross", "semi", "anti"]
    suffix: tuple[str, str]
    schema: Schema

    # Estimated row counts for build/probe optimization (set by planner)
    left_rows_estimate: int | None = None
    right_rows_estimate: int | None = None
    # Nothing downstream sees the order of the rows of a left, outer, semi or
    # anti join (set by the decision layer): one with a right table too large
    # to hold may give them part by part (physical/join/side.py), and says so
    # in ``order_dropped``.
    order_free: bool = False
    order_dropped: OrderDropped = field(default_factory=OrderDropped, compare=False)
    # ... or only sorts that check for ties if it did (the query then runs
    # again, so an order that costs little is kept)
    ties_checked: bool = False
    # Whether the result is taken in batches (set by the pipeline executor):
    # an outer join whose order is seen may then run by ranges of its key
    # (physical/join/ranges.py)
    gives_batches: bool = False

    def key_pairs(self) -> list[tuple[str, str]] | None:
        """The key columns joined to each other, ``(left, right)``; None
        for a join without equal lists of them."""
        if self.on is not None:
            return [(k, k) for k in self.on]
        if self.left_on is None or self.right_on is None:
            return None
        if len(self.left_on) != len(self.right_on):
            return None
        return list(zip(self.left_on, self.right_on, strict=True))

    def as_left_join(self) -> PhysicalHashJoin:
        """This right join as a left one with its tables swapped: the same
        rows, in the same order, with the columns in ``schema``'s."""
        assert self.how == "right"
        return dataclasses.replace(
            self,
            left=self.right,
            right=self.left,
            left_on=self.right_on,
            right_on=self.left_on,
            how="left",
            suffix=(self.suffix[1], self.suffix[0]),
            left_rows_estimate=self.right_rows_estimate,
            right_rows_estimate=self.left_rows_estimate,
        )

    def streams(self) -> bool:
        """Whether a side comes batch by batch (physical/join/side.py)."""
        return any(isinstance(side, StreamedBatches) for side in self.children())

    def execute_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """The result batch by batch, one per batch of a left side that
        streams, else one."""
        if not self.streams():
            yield self.execute(context)
            return
        from pandas.lazy.physical.join import side as join_side

        yield from join_side.side_batches(self, context)

    def execute(self, context: ExecutionContext) -> ArrayDict:
        if self.streams():
            from pandas.lazy.physical.join import stream as join_stream

            return join_stream.joined(self.execute_batches(context))
        # Every other path needs both sides materialized (a hash join needs
        # the full build side): done once up front, side by side, and the
        # join strategy chosen from their actual sizes.
        left_arrays, right_arrays = self._execute_sides_parallel(context)
        return self.widened(self._join_arrays(context, left_arrays, right_arrays))

    def widened(self, result: ArrayDict) -> ArrayDict:
        """``result`` with its columns in their planned types where rows of
        the other side may be missing (ints come as float64 even if none
        is)."""
        if self.how in ("left", "right", "outer"):
            fields = self.schema.fields
            for name, arr in list(dict.items(result)):
                if isinstance(arr, np.ndarray):
                    widened = with_room_for_missing(arr, fields.get(name))
                    if widened is not arr:
                        dict.__setitem__(result, name, widened)
        return result

    def _join_arrays(
        self,
        context: ExecutionContext,
        left_arrays: ArrayDict,
        right_arrays: ArrayDict,
    ) -> ArrayDict:
        """Join two materialized sides — the whole strategy ladder.

        Split from ``execute`` so PhysicalJoinChain can run any chain step on
        already-materialized arrays with exactly this node's semantics
        (parts on disk, the kernels, ``pd.merge``).
        """
        if self.how == "cross":
            return self._execute_cross_join(left_arrays, right_arrays)
        if self.how in ("semi", "anti"):
            return self._execute_semi_anti_join(left_arrays, right_arrays)
        # Only inner joins spill: an outer one needs the rows of a part that
        # has no counterpart filled up with missing values.
        if (
            self.how == "inner"
            and self.key_pairs()
            and grace.exceeds_operator_budget(context, left_arrays, right_arrays)
        ):
            return self._reorder_columns(
                grace.grace_hash_join(self, context, left_arrays, right_arrays)
            )
        # The left table's index rides along as one of its columns where it is
        # observed downstream (else a RangeIndex is made at output). Not
        # through Arrow's join: its threads hand back the chunks of a chunked
        # input in any order, and its round trip on payload columns costs more
        # than its parallel join gains.
        return self._execute_pandas_merge(
            left_arrays,
            right_arrays,
            keep_left_index=context.preserve_index or context.user_set_index,
        )

    def _reorder_columns(self, result: ArrayDict) -> ArrayDict:
        """Reorder result columns to match schema order."""
        schema_cols = self.schema.names
        raw = dict.__getitem__  # late columns stay late
        # Filter to only columns that exist in result
        ordered = {}
        for col in schema_cols:
            if col in result:
                ordered[col] = raw(result, col)
        # Add any extra columns not in schema (shouldn't happen, but be safe)
        for col in result:
            if col not in ordered:
                ordered[col] = raw(result, col)
        return with_late(ordered)

    def _execute_semi_anti_join(
        self,
        left_data: ArrayDict,
        right_data: ArrayDict,
    ) -> ArrayDict:
        """The left rows that have a match on the right, or have none."""
        if self.on is not None:
            lkeys = rkeys = list(self.on)
        else:
            lkeys = list(self.left_on or ())
            rkeys = list(self.right_on or ())

        if len(lkeys) == 1:
            pair = values_of_pair(left_data[lkeys[0]], right_data[rkeys[0]])
            matched = has_match(*pair)
            if matched is not None:
                from pandas.lazy.physical.fused import nonzero_rows

                kept = nonzero_rows(matched if self.how == "semi" else ~matched)
                return _rows_of(left_data, kept)
        lk, rk = {}, {}
        for a, b in zip(lkeys, rkeys, strict=True):
            lk[a], rk[b] = comparable(*values_of_pair(left_data[a], right_data[b]))
        paired = paired_keys([*lk.values()], [*rk.values()])
        if paired is not None:
            ask, among = paired
            keep = _dense_membership_keep(ask, among, self.how == "semi")
            if keep is None:
                keep = _membership_keep(ask, among, self.how == "semi")
            return _rows_of(left_data, keep)

        # The rows to keep are found from the key columns only, in their
        # storage; every left column is then gathered in its own storage.
        pairs = [
            in_one_storage(a, b) for a, b in zip(lk.values(), rk.values(), strict=True)
        ]
        left_keys, right_keys = [a for a, _ in pairs], [b for _, b in pairs]
        key_storage = _storage([*left_keys, *right_keys])
        if key_storage == "arrow" and all(
            same_type(a, b) for a, b in zip(left_keys, right_keys, strict=True)
        ):
            member = dispatch_kernel(
                "semi_join", "arrow", *_without_missing_keys(left_keys, right_keys)
            )
        elif key_storage == "numpy":
            member = dispatch_kernel("semi_join", "numpy", left_keys, right_keys)
        else:
            # mixed key storage, or whole numbers beside fractions: eager pandas
            # membership (``isin``)
            record_fallback(self.how + "_join", "mixed key storage", "coercion")
            member = members_in_pandas(
                [array_to_pandas(a) for a in left_keys],
                [array_to_pandas(a) for a in right_keys],
            )
        keep = np.flatnonzero(member if self.how == "semi" else ~member)
        return take_all_columns(left_data, keep)

    def _single_key_pair(self) -> tuple[str, str] | None:
        """(left name, right name) of an inner join on one key pair."""
        if self.how != "inner":
            return None
        if self.on is not None:
            return (self.on[0], self.on[0]) if len(self.on) == 1 else None
        if (
            self.left_on is not None
            and self.right_on is not None
            and len(self.left_on) == len(self.right_on) == 1
        ):
            return self.left_on[0], self.right_on[0]
        return None

    def _join_key_arrays_i64(
        self, left_get: Callable[..., Any], right_get: Callable[..., Any]
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[str, str]]] | None:
        """This join's key pairs as one int64 array per side, equal where the
        keys are, with the pairs; None for keys that are neither integers nor
        text (backends/join_keys.py), an empty side, or a shared name whose
        columns differ in type (``pd.merge`` widens them).
        """
        pairs = self.key_pairs()
        if not pairs:
            return None
        larrs, rarrs = [], []
        for ln, rn in pairs:
            la, ra = left_get(ln), right_get(rn)
            if la is None or ra is None or not (len(la) and len(ra)):
                return None
            if ln == rn and not same_type(la, ra):
                return None
            la, ra = comparable(la, ra)
            larrs.append(la)
            rarrs.append(ra)
        one = _one_key(larrs, rarrs)
        return None if one is None else (*one, pairs)

    def _compose_step(
        self,
        left_comp: CompositeJoin,
        right_arrays: ArrayDict,
        preserve_order: bool = True,
        right_rows: np.ndarray | None = None,
    ) -> CompositeJoin | None:
        """Late-materialization chain step: join without gathering payloads.

        Given the running chain as a ``CompositeJoin`` and this step's
        materialized right side, return the extended composite — or ``None``
        when this step is ineligible at runtime (the chain driver then
        materializes and joins through ``_join_arrays``, degrading
        gracefully).

        Eligibility per step mirrors ``_try_cython_join``: inner, integer
        or text keys, no overlapping payload names.

        ``right_rows`` is the right side's pending selection (see
        ``SelectedArrays``): its key is gathered at those rows and the
        step's right row indices are mapped through them, so
        ``right_arrays`` stays unfiltered.
        """
        if self.how != "inner":
            return None
        right_get: Any = right_arrays.get
        if right_rows is not None:

            def right_get(name: str) -> ArrayLike | None:
                arr = right_arrays.get(name)
                if arr is None or right_rows is None:
                    return arr
                if isinstance(arr, np.ndarray):
                    return parallel_index(arr, right_rows)
                # (else the driver materializes this side)
                taken = joinable(arr, arr) or is_float_key(arr)
                return take_column(arr, right_rows) if taken else None

        resolved = self._join_key_arrays_i64(left_comp.column, right_get)
        if resolved is None:
            return None
        lk64, rk64, key_pairs = resolved
        shared = {rn for ln, rn in key_pairs if ln == rn}
        if (set(left_comp.col_map) & set(right_arrays)) - shared:
            return None  # driver materializes and joins via _join_arrays

        info: dict[str, bool] = {}
        chain_rows, right_idx = inner_pairs(lk64, rk64, info, preserve_order)
        # Unique right keys and every chain row matched: the output is the
        # chain's rows in order (a fact table against a dimension's primary
        # key), so nothing is re-mapped and base columns stay zero-copy.
        whole = info.get("right_unique") and len(chain_rows) == len(lk64)
        right_idx = _selected(right_rows, right_idx)
        return left_comp.extend(
            None if whole else chain_rows, right_arrays, right_idx, shared
        )

    def _suffixed_columns(
        self,
        left_cols: ArrayDict,
        right_cols: ArrayDict,
        shared: set[str],
    ) -> tuple[ArrayDict, ArrayDict] | None:
        """Both sides with ``pd.merge``'s suffixes on names they have in common.

        A name in both frames that is not a same-named join key gets the
        left suffix on the left and the right suffix on the right, as
        ``pd.merge`` names them (TPC-H q2 joins ``p_partkey`` to
        ``ps_partkey`` while the left side carries its own ``ps_partkey``).
        Returns None, which leaves the join to ``pd.merge`` and its own
        rules and errors, when a suffix is empty or a suffixed name meets
        another column.
        """
        overlap = (set(left_cols) & set(right_cols)) - shared
        if not overlap:
            return left_cols, right_cols
        lsuffix, rsuffix = self.suffix
        if not (isinstance(lsuffix, str) and isinstance(rsuffix, str)):
            return None
        if not lsuffix or not rsuffix or lsuffix == rsuffix:
            return None
        if not all(isinstance(name, str) for name in overlap):
            return None
        taken = (set(left_cols) | set(right_cols)) - overlap
        added = {name + sfx for name in overlap for sfx in (lsuffix, rsuffix)}
        if added & taken or len(added) != 2 * len(overlap):
            return None
        raw = dict.__getitem__  # late columns stay late
        left = {
            (n + lsuffix if n in overlap else n): raw(left_cols, n) for n in left_cols
        }
        right = {
            (n + rsuffix if n in overlap else n): raw(right_cols, n) for n in right_cols
        }
        return with_late(left), with_late(right)

    def _try_cython_join(
        self,
        left_arrays: ArrayDict,
        right_arrays: ArrayDict,
    ) -> ArrayDict | None:
        """Single-pass Cython hash join for inner equi-joins on integer or
        text keys (``_join_key_arrays_i64``).

        ``pd.merge``'s factorize-then-join machinery is the dominant cost of
        analytical join pipelines (measured: ~52% of TPC-H q5 in
        ``_factorize_keys`` alone). ``pandas._libs.lazy_join`` replaces it
        with a CSR-grouped hash table and a probe whose count/fill passes
        are ``nogil`` and thread-parallel — measured 7-11x over ``pd.merge``
        on the dominant TPC-H join shapes at the indexer level.

        Row order is exactly ``pd.merge``'s inner order. The kernel builds on
        the RIGHT and probes the LEFT in row order, which IS that order; when
        the right side is much larger we build on the LEFT instead (hash
        builds should be on the small side) and restore left-row-major order
        with one stable integer argsort of the output indices.

        Falls through to ``pd.merge`` (returns None) unless: inner join,
        integer or text keys (uint64 excluded — its upper range cannot
        round-trip through int64), and no overlapping payload names (keeps
        output naming trivially identical to pd.merge).
        """
        if self.how != "inner":
            return None
        left_cols = {n: a for n, a in left_arrays.items() if not is_index_col(n)}
        right_cols = {n: a for n, a in right_arrays.items() if not is_index_col(n)}
        resolved = self._join_key_arrays_i64(left_cols.get, right_cols.get)
        if resolved is None:
            return None
        lk64, rk64, key_pairs = resolved
        shared = {rn for ln, rn in key_pairs if ln == rn}
        renamed = self._suffixed_columns(left_cols, right_cols, shared)
        if renamed is None:
            return None
        left_cols, right_cols = renamed

        # No size or hit-rate gate: the kernel's indexers plus the parallel
        # per-column gathers beat pd.merge at every shape measured (2-3x on
        # wide payloads, fan-out or not). An earlier gate sent wide joins
        # with a smaller side over 500K rows, or more than half the probes
        # hitting, to pd.merge, whose key factorization then took 85 of
        # TPC-H q14's 143 ms at SF-10.
        left_idx, right_idx = inner_pairs(lk64, rk64)

        out: ArrayDict = {}
        raw_update(out, take_all_columns(left_cols, left_idx))
        right_gather = {n: a for n, a in right_cols.items() if n not in shared}
        raw_update(out, take_all_columns(right_gather, right_idx))
        raw_update(out, take_all_columns(_index_columns(left_arrays), left_idx))
        return with_late(out)

    def _try_cython_left_join(
        self,
        left_arrays: ArrayDict,
        right_arrays: ArrayDict,
    ) -> ArrayDict | None:
        """Left equi-join on integer or text keys through the CSR kernel (q13).

        The inner indexers are left-row-major with right matches in right
        order; each unmatched left row is slotted in at its place with right
        index -1, which reproduces ``pd.merge(how="left")`` row order. Right
        payloads are gathered with missing values where ``pd.merge`` puts
        them: NumPy ints and floats become float64 with NaN (ints only when
        something is missing), datetimes get NaT, Arrow columns get nulls.
        Any other right column (bool, object, ...) returns None.
        """
        left_cols = {n: a for n, a in left_arrays.items() if not is_index_col(n)}
        right_cols = {n: a for n, a in right_arrays.items() if not is_index_col(n)}
        resolved = self._join_key_arrays_i64(left_cols.get, right_cols.get)
        if resolved is None:
            return None
        lk64, rk64, key_pairs = resolved
        shared = {rn for ln, rn in key_pairs if ln == rn}
        renamed = self._suffixed_columns(left_cols, right_cols, shared)
        if renamed is None:
            return None
        left_cols, right_cols = renamed
        right_gather = {n: a for n, a in right_cols.items() if n not in shared}
        if not all(map(takes_missing, right_gather.values())):
            return None

        n_left = len(lk64)
        swapped = dense_unique_join(rk64, lk64) if len(rk64) > len(lk64) else None
        if swapped is not None:
            # unique, dense left keys (customer.c_custkey): build on the left,
            # probe the large right, then order left-major with a counting
            # sort, which keeps each left row's matches in right order
            from pandas._libs.algos import groupsort_indexer

            ri, li = swapped
            order, counts = groupsort_indexer(li.astype(np.intp, copy=False), n_left)
            ri = parallel_index(ri, order)
            matches = counts[1:]
            li = np.repeat(np.arange(n_left, dtype=np.int64), matches)
        else:
            info: dict[str, bool] = {}
            li, ri = inner_join_indexers_i8(lk64, rk64, info=info)
            matches = None
            if not info.get("right_unique"):
                matches = np.bincount(li, minlength=n_left)
        left_rows, right_rows = with_unmatched(li, ri, n_left, matches)
        out: ArrayDict = {}
        raw_update(out, take_all_columns(left_cols, left_rows))
        raw_update(out, take_or_missing(right_gather, right_rows))
        raw_update(out, take_all_columns(_index_columns(left_arrays), left_rows))
        return with_late(out)

    def _outer_join(
        self, left_arrays: ArrayDict, right_arrays: ArrayDict
    ) -> ArrayDict | None:
        """Outer equi-join on integer or text keys: the row pairs of the left
        join, then the right rows without a match, put in the order of their
        keys as ``pd.merge`` has them (missing ones last). None when the keys
        or columns need ``pd.merge`` itself."""
        left_cols = {n: a for n, a in left_arrays.items() if not is_index_col(n)}
        right_cols = {n: a for n, a in right_arrays.items() if not is_index_col(n)}
        if not self.pairs_rows(left_cols, right_cols):
            return None
        pairs = self.key_pairs() or []
        ordered = not self.order_free or self.ties_checked
        both = [comparable(left_cols[a], right_cols[b], ordered) for a, b in pairs]
        left_keys, right_keys = [a for a, _ in both], [b for _, b in both]
        if not (
            len(left_keys[0])
            and len(right_keys[0])
            and all(map(joinable, left_keys, right_keys))
        ):
            return None
        if ordered:
            ranks = list(map(ranked_keys, left_keys, right_keys))
            if None in ranks:
                return None
            left_keys, right_keys = map(list, zip(*ranks, strict=True))
        one = _one_key(left_keys, right_keys)
        if one is None:
            return None
        lk64, rk64 = one
        info: dict[str, bool] = {}
        li, ri = inner_join_indexers_i8(lk64, rk64, info=info)
        alone = np.ones(len(rk64), dtype=bool)
        alone[ri] = False
        matches = None
        if not info.get("right_unique"):
            matches = np.bincount(li, minlength=len(lk64))
        left_rows, right_rows = with_unmatched(li, ri, len(lk64), matches)
        del li, ri, matches  # (as long as the result each)
        n_left = len(left_rows)
        rest = np.flatnonzero(alone)
        if len(rest):
            none = np.full(len(rest), -1, dtype=np.int64)
            left_rows = np.concatenate([left_rows, none])
            right_rows = np.concatenate([right_rows, rest])
        if ordered:
            order = _order_by(
                [
                    np.concatenate([parallel_index(lk, left_rows[:n_left]), rk[rest]])
                    for lk, rk in zip(left_keys, right_keys, strict=True)
                ]
            )
            left_rows = parallel_index(left_rows, order)
            right_rows = parallel_index(right_rows, order)
        else:
            self.order_dropped.seen = True
        return self.row_pairs(left_cols, left_rows, right_cols, right_rows)

    def pairs_rows(self, left: ArrayDict, right: ArrayDict) -> bool:
        """Whether ``row_pairs`` can make the join's rows of these tables."""
        shared = [a for a, b in self.key_pairs() or [] if a == b]
        return (
            all(same_type(left[k], right[k]) for k in shared)
            and self._suffixed_columns(left, right, set(shared)) is not None
            and all(map(takes_missing, right.values()))
            and (self.how != "outer" or all(map(takes_missing, left.values())))
        )

    def row_pairs(
        self,
        left: ArrayDict,
        left_rows: np.ndarray,
        right: ArrayDict,
        right_rows: np.ndarray,
    ) -> ArrayDict:
        """The rows of a left or outer join from its row pairs, -1 for a row
        without a match. A key named alike on both sides comes from the row
        there is."""
        shared = {a for a, b in self.key_pairs() or [] if a == b}
        renamed = self._suffixed_columns(left, right, shared)
        assert renamed is not None
        left, right = renamed
        out: ArrayDict = {}
        if self.how == "outer" and len(left_rows) and left_rows.min() < 0:
            keys = with_late({n: a for n, a in raw_items(left) if n in shared})
            others = with_late({n: a for n, a in raw_items(left) if n not in shared})
            for name in keys:
                out[name] = _from_either(left[name], left_rows, right[name], right_rows)
            raw_update(out, take_or_missing(others, left_rows))
        else:
            raw_update(out, take_all_columns(left, left_rows))
        wanted = with_late({n: a for n, a in raw_items(right) if n not in shared})
        raw_update(out, take_or_missing(wanted, right_rows))
        return self.widened(self._reorder_columns(with_late(out)))

    def _execute_pandas_merge(
        self,
        left_arrays: ArrayDict,
        right_arrays: ArrayDict,
        keep_left_index: bool = False,
    ) -> ArrayDict:
        """Equi-join through ``pd.merge`` - the eager semantics, fastest path.

        Index columns are dropped (the merged row order is itself the eager
        order; the default RangeIndex regenerates at output), but the left's
        with ``keep_left_index`` (missing for a right row alone). Arrow-backed
        columns ride through as ArrowExtensionArray so string keys/payload
        stay columnar.
        """
        import pandas as pd
        from pandas import DataFrame
        from pandas.arrays import ArrowExtensionArray

        fast = self._try_cython_join(left_arrays, right_arrays)
        if fast is None and self.how == "left":
            fast = self._try_cython_left_join(left_arrays, right_arrays)
        if fast is None and self.how == "outer" and not keep_left_index:
            fast = self._outer_join(left_arrays, right_arrays)
        if fast is not None:
            return self._reorder_columns(fast)

        def to_frame(arrays: ArrayDict, keep_index: bool = False) -> DataFrame:
            cols: dict[str, np.ndarray | ExtensionArray] = {}
            for name, arr in arrays.items():
                if is_index_col(name) and not keep_index:
                    continue
                if is_arrow(arr):
                    ca = _chunked(arr)
                    # int32-offset string/binary columns overflow past 2 GB
                    # inside merge's pyarrow take (SEGFAULT, not a clean
                    # raise — TPC-H q2/q18 at SF-100). Upcast to 64-bit
                    # offsets before merge; only the offsets buffer is
                    # rebuilt, not the string bytes.
                    if ca.type == pa.string():
                        ca = ca.cast(pa.large_string())
                    elif ca.type == pa.binary():
                        ca = ca.cast(pa.large_binary())
                    elif pa.types.is_dictionary(ca.type):
                        # a categorical: merge cannot build its join index
                        # from an Arrow dictionary of numbers
                        cols[name] = ca.to_pandas().array
                        continue
                    # (a cast of no rows leaves no chunk)
                    cols[name] = ArrowExtensionArray(_chunked(ca))
                else:
                    cols[name] = arr
            return DataFrame(cols, copy=False)

        left_df = to_frame(left_arrays, keep_left_index)
        right_df = to_frame(right_arrays)
        retyped: ArrayDict = {}
        for a, b in self.key_pairs() or []:
            # integers in Arrow and floats: pd.merge would cast the one to
            # the other's type, which not every value fits
            la, ra = left_arrays[a], right_arrays[b]
            if is_arrow_i64_key(la) and right_df[b].dtype.kind == "f":
                left_df[a] = _masked_integers(la)
            elif is_arrow_i64_key(ra) and left_df[a].dtype.kind == "f":
                right_df[b] = _masked_integers(ra)
            elif is_arrow(la) != is_arrow(ra):
                same = in_one_storage(la, ra)
                if same[0] is not la:
                    left_df[a] = ArrowExtensionArray(_chunked(same[0]))
                if same[1] is not ra:
                    right_df[b] = ArrowExtensionArray(_chunked(same[1]))
                if a != b:
                    retyped |= {a: la, b: ra}
        if self.on is not None:
            merged = pd.merge(
                left_df,
                right_df,
                on=list(self.on),
                how=self.how,  # type: ignore[arg-type]
                suffixes=self.suffix,
            )
        else:
            merged = pd.merge(
                left_df,
                right_df,
                left_on=list(self.left_on) if self.left_on else None,
                right_on=list(self.right_on) if self.right_on else None,
                how=self.how,  # type: ignore[arg-type]
                suffixes=self.suffix,
            )
        out, _, _ = dataframe_to_arrays(merged)
        for name, key in retyped.items():
            if name in out:
                out[name] = in_storage_of(key, out[name])
        if keep_left_index:
            # (the merged frame's own index was put under the same names)
            for name in left_arrays:
                if is_index_col(name):
                    out[name] = extract_array(merged[name])
        return self._reorder_columns(out)

    def _execute_cross_join(
        self,
        left_data: ArrayDict,
        right_data: ArrayDict,
    ) -> ArrayDict:
        """Execute cross join (Cartesian product)."""

        left_df = grace.zero_copy_frame(left_data)
        right_df = grace.zero_copy_frame(right_data)
        return grace.data_columns(
            left_df.merge(right_df, how="cross", suffixes=self.suffix)
        )

    def _execute_sides_parallel(
        self, context: ExecutionContext
    ) -> tuple[ArrayDict, ArrayDict]:
        """
        Execute left and right sides of join in parallel.

        For large plans, this can provide significant speedup by overlapping
        the execution of independent subplans.

        Note: Each side gets its own ExecutionContext to avoid race conditions
        when modifying index metadata. The left side's index metadata is
        preserved in the main context for index preservation during joins.
        """

        # Create separate contexts for each side to avoid race conditions,
        # carrying over the parent's configuration (backend, thresholds,
        # preserve_index, spill settings)
        left_context = context.clone_for_subplan()
        right_context = context.clone_for_subplan()

        def execute_left() -> LateColumns | ArrayDict:
            return self.left.execute(left_context)

        def execute_right() -> LateColumns | ArrayDict:
            return self.right.execute(right_context)

        if self.left.result_is_ready and self.right.result_is_ready:
            # the pipeline engine ran both sides already: starting two
            # threads to hand over their arrays cost 0.26 ms per join
            left_arrays = execute_left()
            right_arrays = execute_right()
        else:
            with LazyPool(max_workers=2) as executor:
                left_future = executor.submit(execute_left)
                right_future = executor.submit(execute_right)

                left_arrays = left_future.result()
                right_arrays = right_future.result()

        # Preserve left side's index metadata in main context for index preservation
        # This allows joins to preserve the left table's index when preserve_index=True
        context.index_names = left_context.index_names
        context.index_is_multi = left_context.index_is_multi

        return left_arrays, right_arrays

    def children(self) -> list[PhysicalPlan]:
        return [self.left, self.right]

    @property
    def output_schema(self) -> Schema:
        return self.schema

    @property
    def is_pipeline_breaker(self) -> bool:
        """HashJoin requires build side fully materialized before probe."""
        return True
