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
import warnings

import numpy as np
import pyarrow as pa

from pandas.lazy.backends import (
    dispatch_kernel,
    has_kernel,
)
from pandas.lazy.backends.convert import (
    array_to_pandas,
    dataframe_to_arrays,
    extract_array,
    record_fallback,
    selection_to_arrow,
    selection_to_numpy,
    with_room_for_missing,
)
from pandas.lazy.backends.join_keys import (
    is_arrow_i64_key,
    joinable,
    paired_keys,
    ranked_keys,
)
from pandas.lazy.backends.numpy.join import (
    _BAIL,
    dense_unique_join,
    inner_join_indexers_i8,
    members_in_pandas,
)
from pandas.lazy.backends.spill import (
    GraceHashJoiner,
    get_arrays_bytes,
)
from pandas.lazy.backends.types import is_index_col
from pandas.lazy.naming import fresh_name
from pandas.lazy.physical.base import (
    OrderDropped,
    PhysicalPlan,
    StreamedBatches,
)
from pandas.lazy.physical.gather import (
    _is_arrow,
    _stable_row_order,
    _take_one,
    parallel_index,
    take_all_columns,
    take_or_missing,
    takes_missing,
)
from pandas.lazy.physical.join.composite import _selected
from pandas.lazy.physical.join.grace import (
    PhysicalSortMergeJoin,
    _key_sort_indices,
    zero_copy_frame,
)
from pandas.lazy.physical.join.pairs import (
    _dense_membership_keep,
    _from_either,
    _masked_integers,
    _one_key,
    _order_by,
    _without_missing_keys,
    same_type,
    with_unmatched,
)
from pandas.lazy.physical.late import (
    raw_items,
    raw_update,
    with_late,
)
from pandas.lazy.threads import (
    LazyPool,
    arrow_use_threads,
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


def _data_storage(*sides: ArrayDict) -> str:
    """'arrow' / 'numpy' / 'mixed' over the data (non-index) columns."""
    kinds = {
        "arrow" if _is_arrow(arr) else "numpy"
        for side in sides
        for name, arr in side.items()
        if not is_index_col(name)
    }
    if len(kinds) == 1:
        return kinds.pop()
    return "mixed" if kinds else "numpy"


@dataclass
class PhysicalHashJoin(PhysicalPlan):
    """
    Hash-based join with build/probe optimization.

    Good for equi-joins with reasonable key cardinality.
    Uses kernel dispatch for efficient join on Arrow or NumPy arrays.

    Build/Probe Optimization
    ------------------------
    For inner joins and semi/anti joins, the hash table is built on the
    smaller side for optimal performance. This reduces memory usage and
    improves cache locality.

    - Inner join: Build on smaller side, probe with larger
    - Left join: Must build on right (probe side is left)
    - Right join: Must build on left (probe side is right)
    - Outer join: No optimization (need both sides)

    Grace Hash Join (Spill-Enabled)
    -------------------------------
    When spilling is enabled and data exceeds memory budget, this operator
    uses Grace hash join:

    1. Partition both sides by hash of join key(s) into N partitions
    2. Spill partitions to disk
    3. For each partition pair (i, i): load into memory and perform regular hash join
    4. Concatenate results from all partition joins

    This allows joining datasets larger than available memory.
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
    # Set by the decision layer when this join feeds an order-insensitive
    # sink (groupby/sort/distinct) and key types are acero-safe: routes
    # to Arrow's internally-parallel hash join (~4x at 10M x 1M). Joins
    # whose row order is observable keep pd.merge's order.
    planned_acero: bool = False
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
        (spill-aware Grace, pd.merge/Cython fast paths, acero).
        """
        equi = self.on is not None or (
            self.left_on is not None and self.right_on is not None
        )

        # Out-of-core: spill to a Grace hash join, but only when the
        # materialized inputs actually exceed the operator memory budget.
        # Size-triggered (not merely spill-enabled), so turning spilling on no
        # longer pessimizes small joins - those fall through to the fast
        # in-memory pd.merge below; only genuinely large joins partition/spill.
        # Only inner joins spill: the Grace path's single-sided partitions need
        # null-padding of the missing side, which is not implemented (it would
        # crash / drop columns), so left/right/outer fall through to the
        # in-memory pd.merge below rather than partitioning.
        if (
            context.spill_enabled
            and context.spill_manager is not None
            and self.how == "inner"
            and equi
        ):
            assert context._spill_config is not None
            budget = context._spill_config.operator_budget_mb * 1024 * 1024
            in_memory_bytes = get_arrays_bytes(left_arrays) + get_arrays_bytes(
                right_arrays
            )
            if in_memory_bytes > budget:
                return self._execute_grace_hash_join(context, left_arrays, right_arrays)

        # pd.merge fast path. pd.merge IS the eager-pandas semantics this join
        # promises to match - so it is row-order- and null-correct by
        # construction (no acero-safe key gate needed) - and it is the fastest
        # path measured on the H2O db-benchmark: it beats both the custom
        # indexer hash join and Arrow/acero by 2-7x, because acero's parallel
        # join is undone by the Arrow<->pandas round-trip on payload columns.
        # Used for in-memory equi-joins whose index is not observed downstream
        # (the default RangeIndex regenerates at output); for the others the
        # left's index comes along (below).
        if (
            self.how in ("inner", "left", "right", "outer")
            and equi
            and not context.preserve_index
            and not context.user_set_index
        ):
            return self._execute_pandas_merge(left_arrays, right_arrays)

        # Acero fast path (planned): only when the index is not observed
        # downstream - index columns cannot survive an order-destroying
        # join meaningfully, and the default RangeIndex is regenerated
        # at output anyway.
        if (
            self.planned_acero
            and not context.preserve_index
            and not context.user_set_index
            and _data_storage(left_arrays, right_arrays) == "arrow"
        ):
            return self._execute_acero_join(left_arrays, right_arrays)

        # Separate index columns - we'll include left index in join to preserve it
        left_index_cols = {k: v for k, v in left_arrays.items() if is_index_col(k)}
        left_data = {k: v for k, v in left_arrays.items() if not is_index_col(k)}
        right_data = {k: v for k, v in right_arrays.items() if not is_index_col(k)}

        # Include left index columns in left_data so they get the same row selection
        # This allows index preservation when preserve_index=True is used
        left_data_with_index = {**left_data, **left_index_cols}

        # Cross join requires special handling (no kernel, use DataFrame)
        if self.how == "cross":
            return self._execute_cross_join(left_data_with_index, right_data)

        # Semi and anti joins
        if self.how in ("semi", "anti"):
            return self._execute_semi_anti_join(left_data_with_index, right_data)

        # The left's index rides along as one of its columns
        if self.how in ("inner", "left", "right", "outer") and equi:
            return self._execute_pandas_merge(
                left_arrays, right_arrays, keep_left_index=True
            )

        # (not Arrow's join: its threads hand back the chunks of a chunked
        # input in any order)
        return self._execute_dataframe_join(left_arrays, right_arrays, context)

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
        """Execute semi or anti join."""

        kernel_name = "semi_join" if self.how == "semi" else "anti_join"
        if self.on is not None:
            lkeys = rkeys = list(self.on)
        else:
            lkeys = list(self.left_on or ())
            rkeys = list(self.right_on or ())

        lk = {k: left_data[k] for k in lkeys}
        rk = {k: right_data[k] for k in rkeys}
        paired = paired_keys([*lk.values()], [*rk.values()])
        if paired is not None:
            ask, among = paired
            keep = _dense_membership_keep(ask, among, self.how == "semi")
            if keep is not None:
                return {
                    n: parallel_index(a, keep)
                    if isinstance(a, np.ndarray)
                    else take_all_columns({n: a}, keep)[n]
                    for n, a in left_data.items()
                }
            # (one number for all the keys)
            lkeys, rkeys = lkeys[:1], rkeys[:1]
            lk, rk = {lkeys[0]: ask}, {rkeys[0]: among}

        # Keep-positions are computed from the key columns only, in their
        # storage; every left column is then gathered in its own storage.
        pos = fresh_name("__semi_pos__", {*lkeys, *rkeys})
        n_left = len(next(iter(left_data.values()))) if left_data else 0
        positions = np.arange(n_left, dtype=np.int64)
        key_storage = _data_storage(lk, rk)
        on = {"keys": lkeys} if lkeys == rkeys else {}
        if not on:
            on = {"left_keys": lkeys, "right_keys": rkeys}
        if key_storage == "arrow":
            # (the kernel joins on shared names)
            left_table, right_table = _without_missing_keys(
                [*lk.values()], [*rk.values()]
            )
            names = left_table.column_names
            out = dispatch_kernel(
                kernel_name,
                "arrow",
                left_table.append_column(pos, selection_to_arrow(positions)),
                right_table,
                keys=names,
            )
            keep = np.sort(selection_to_numpy(out.column(pos)))
        elif key_storage == "numpy" and has_kernel(kernel_name, "numpy"):
            out = dispatch_kernel(
                kernel_name,
                "numpy",
                {**lk, pos: positions},
                rk,
                keys=on.get("keys"),
                left_keys=on.get("left_keys"),
                right_keys=on.get("right_keys"),
            )
            keep = out[pos]
        else:
            # mixed key storage: eager pandas membership (``isin``)
            record_fallback(
                self.how + "_join",
                f"{key_storage} key storage",
                "coercion" if key_storage == "mixed" else "coverage",
            )
            member = members_in_pandas(
                [array_to_pandas(lk[k]) for k in lkeys],
                [array_to_pandas(rk[k]) for k in rkeys],
            )
            keep = np.flatnonzero(member if self.how == "semi" else ~member)
        return take_all_columns(left_data, keep)

    def _execute_acero_join(
        self,
        left_arrays: ArrayDict,
        right_arrays: ArrayDict,
    ) -> ArrayDict:
        """Order-free join through Arrow's internally-parallel hash join.

        Used only when the decision layer planned it (consumer sink is
        order-insensitive, key types acero-safe) and the runtime index
        guards passed. Index columns are dropped: row order does not
        survive, and the caller's sink does not observe it.
        """

        def to_table(arrays: ArrayDict) -> pa.Table:
            cols = {}
            for name, arr in arrays.items():
                if is_index_col(name):
                    continue
                cols[name] = arr  # all-Arrow (gated by the caller)
            return pa.table(cols)

        left_table = to_table(left_arrays)
        right_table = to_table(right_arrays)

        if self.on is not None:
            keys = list(self.on)
            right_keys = keys
        else:
            keys = list(self.left_on or ())
            right_keys = list(self.right_on or ())

        join_type = "inner" if self.how == "inner" else "left outer"
        result = left_table.join(
            right_table,
            keys=keys,
            right_keys=right_keys,
            join_type=join_type,
            left_suffix=self.suffix[0],
            right_suffix=self.suffix[1],
            use_threads=arrow_use_threads(),
        )
        out: ArrayDict = {name: result.column(name) for name in result.column_names}
        return self._reorder_columns(out)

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
                return _take_one(arr, right_rows) if joinable(arr, arr) else None

        resolved = self._join_key_arrays_i64(left_comp.column, right_get)
        if resolved is None:
            return None
        lk64, rk64, key_pairs = resolved
        shared = {rn for ln, rn in key_pairs if ln == rn}
        if (set(left_comp.col_map) & set(right_arrays)) - shared:
            return None  # driver materializes and joins via _join_arrays

        dense = None
        if 4 * len(lk64) < len(rk64) <= 8 * len(lk64):
            # A large right side with unique, dense keys (a primary key such
            # as o_orderkey) still builds cheaply as a position array, and the
            # natural direction needs no order-restoring sort. Only up to 8x:
            # past that the hash build on the small left wins (q3, q5).
            dense = dense_unique_join(lk64, rk64, None)
        if dense is None and not preserve_order and len(lk64) <= 8 * len(rk64):
            # order-free: a unique, dense chain key (q5's customer keys)
            # builds a position array and the right side probes it, skipping
            # the hash build over the duplicated right keys. Also when the
            # chain is the larger side (q10: 150K customers against 57K
            # filtered orders, 6 ms hashed and 0.2 ms this way).
            swapped = dense_unique_join(rk64, lk64, None)
            if swapped is not None:
                right_idx, chain_rows = swapped
                right_idx = _selected(right_rows, right_idx)
                return left_comp.extend(chain_rows, right_arrays, right_idx, shared)
        info: dict[str, bool] = {}
        if dense is not None:
            chain_rows, right_idx = dense
            info["right_unique"] = True
        elif len(rk64) <= 4 * len(lk64):
            # Natural: build right, probe the chain in row order — preserves
            # pd.merge's cascade order by construction.
            chain_rows, right_idx = inner_join_indexers_i8(lk64, rk64, info=info)
        if info.get("right_unique") and len(chain_rows) == len(lk64):
            # Unique right keys and every chain row matched: the output is
            # the chain's rows in order (a fact table against a dimension's
            # primary key), so nothing is re-mapped and base columns stay
            # zero-copy.
            right_idx = _selected(right_rows, right_idx)
            return left_comp.extend(None, right_arrays, right_idx, shared)
        if dense is not None or len(rk64) <= 4 * len(lk64):
            pass
        elif preserve_order:
            right_probe, chain_build = inner_join_indexers_i8(rk64, lk64)
            order = _stable_row_order(chain_build, len(lk64))
            chain_rows = chain_build[order]
            right_idx = right_probe[order]
        else:
            # Order-free chain: keep the kernel's probe-major order.
            right_idx, chain_rows = inner_join_indexers_i8(rk64, lk64)

        right_idx = _selected(right_rows, right_idx)
        return left_comp.extend(chain_rows, right_arrays, right_idx, shared)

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
        cap = None
        if 4 * len(lk64) < len(rk64) <= 8 * len(lk64):
            # see _compose_step: a unique, dense large right side builds
            # cheaply and keeps the natural (order-preserving) direction

            dense = dense_unique_join(lk64, rk64, cap)
            if dense is _BAIL:
                return None
        else:
            dense = None
        if dense is not None:
            left_idx, right_idx = dense
        elif len(rk64) <= 4 * len(lk64):
            # Natural direction: build right, probe left → pd.merge order.
            result = inner_join_indexers_i8(lk64, rk64, max_hit_fraction=cap)
            if result is None:
                return None
            left_idx, right_idx = result
        else:
            # Right side much larger: build on the (small) left, probe with
            # the right, then restore left-row-major order. NumPy's stable
            # sort on integers is a radix sort.
            result = inner_join_indexers_i8(rk64, lk64, max_hit_fraction=cap)
            if result is None:
                return None
            right_probe, left_build = result
            order = _stable_row_order(left_build, len(lk64))
            left_idx = left_build[order]
            right_idx = right_probe[order]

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
        swapped = dense_unique_join(rk64, lk64, None) if len(rk64) > len(lk64) else None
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
        left_keys = [left_cols[a] for a, _ in pairs]
        right_keys = [right_cols[b] for _, b in pairs]
        if not (
            len(left_keys[0])
            and len(right_keys[0])
            and all(map(joinable, left_keys, right_keys))
        ):
            return None
        ordered = not self.order_free or self.ties_checked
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
                if _is_arrow(arr):
                    ca = (
                        arr
                        if isinstance(arr, pa.ChunkedArray)
                        else pa.chunked_array([arr])
                    )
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
                    cols[name] = ArrowExtensionArray(ca)
                else:
                    cols[name] = arr
            return DataFrame(cols, copy=False)

        left_df = to_frame(left_arrays, keep_left_index)
        right_df = to_frame(right_arrays)
        for a, b in self.key_pairs() or []:
            # integers in Arrow and floats: pd.merge would cast the one to
            # the other's type, which not every value fits
            la, ra = left_arrays[a], right_arrays[b]
            if is_arrow_i64_key(la) and right_df[b].dtype.kind == "f":
                left_df[a] = _masked_integers(la)
            elif is_arrow_i64_key(ra) and left_df[a].dtype.kind == "f":
                right_df[b] = _masked_integers(ra)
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
        if keep_left_index:
            # (the merged frame's own index was put under the same names)
            for name in left_arrays:
                if is_index_col(name):
                    out[name] = extract_array(merged[name])
        return self._reorder_columns(out)

    def _execute_grace_hash_join(
        self,
        context: ExecutionContext,
        left_arrays: ArrayDict | None = None,
        right_arrays: ArrayDict | None = None,
    ) -> ArrayDict:
        """
        Execute join using Grace hash join for larger-than-memory data.

        Grace hash join partitions both sides by hash of join keys, spills
        partitions to disk, then joins matching partition pairs in memory.

        Runtime Adaptation
        ------------------
        After partitioning, if the join detects pathological behavior
        (skewed partitions, max partition exceeds budget), it falls back
        to sort-merge join which has more predictable I/O patterns.
        """

        # Sides are normally materialized by the caller (execute) and passed
        # in so the size-based spill decision can be made; materialize here
        # only when called directly without them.
        if left_arrays is None or right_arrays is None:
            left_arrays, right_arrays = self._execute_sides_parallel(context)

        spill_manager = context.spill_manager
        if spill_manager is None:
            # Fallback to regular in-memory join
            return self._execute_dataframe_join(left_arrays, right_arrays, context)

        # Separate index columns
        left_index_cols = {k: v for k, v in left_arrays.items() if is_index_col(k)}
        left_data = {k: v for k, v in left_arrays.items() if not is_index_col(k)}
        right_data = {k: v for k, v in right_arrays.items() if not is_index_col(k)}

        # Determine join keys
        if self.on is not None:
            left_keys = list(self.on)
            right_keys = list(self.on)
        else:
            left_keys = list(self.left_on) if self.left_on else []
            right_keys = list(self.right_on) if self.right_on else []

        # Determine number of partitions based on data size and memory budget
        spill_config = context._spill_config
        assert spill_config is not None
        operator_budget = spill_config.operator_budget_mb * 1024 * 1024

        # Estimate size of left + right data

        left_size = get_arrays_bytes(left_data)
        right_size = get_arrays_bytes(right_data)
        total_size = left_size + right_size

        # Calculate number of partitions needed
        # Each partition pair should fit in operator budget
        num_partitions = max(4, int(total_size / operator_budget) + 1)
        # Cap at reasonable number to avoid too many small files
        num_partitions = min(num_partitions, 256)

        # Create Grace hash joiner
        joiner = GraceHashJoiner(
            spill_manager=spill_manager,
            num_partitions=num_partitions,
            name="join",
            suffix=self.suffix,
        )

        # Partition both sides
        joiner.partition_left(left_data, left_keys)
        joiner.partition_right(right_data, right_keys)

        # Check for pathological behavior after partitioning
        # If detected, fall back to sort-merge join
        if joiner.is_pathological(operator_budget):
            stats = joiner.get_stats()
            warnings.warn(
                f"Hash join detected pathological spill behavior "
                f"(skew_ratio={stats['skew_ratio']:.1f}, "
                f"empty_partitions={stats['empty_partitions']}/{num_partitions * 2}). "
                f"Falling back to sort-merge join.",
                RuntimeWarning,
                stacklevel=2,
            )
            return self._execute_sort_merge_fallback(
                left_data, right_data, left_keys, right_keys, context
            )

        # Perform join across all partition pairs
        # the caller sends only inner joins here
        result = joiner.join(how=self.how)  # type: ignore[arg-type]

        # Add back left index columns if present
        # Note: index ordering may not be preserved in partitioned join
        if left_index_cols:
            # For now, we don't preserve index in Grace hash join
            # This could be added by including index cols in partition data
            pass

        return self._reorder_columns(result)

    def _execute_sort_merge_fallback(
        self,
        left_data: ArrayDict,
        right_data: ArrayDict,
        left_keys: list[str],
        right_keys: list[str],
        context: ExecutionContext,
    ) -> ArrayDict:
        """
        Fall back to sort-merge join when hash join becomes pathological.

        Sort-merge join has more predictable I/O patterns and handles
        skewed data better than hash join with many partitions.
        """

        # Sort both sides by join keys
        def sort_by_keys(arrays: ArrayDict, keys: list[str]) -> ArrayDict:
            if not keys:
                return arrays
            return take_all_columns(arrays, _key_sort_indices(arrays[keys[0]]))

        left_sorted = sort_by_keys(left_data, left_keys)
        right_sorted = sort_by_keys(right_data, right_keys)

        # Use PhysicalSortMergeJoin's merge logic
        # Create a temporary instance to reuse the merge code
        temp_join = PhysicalSortMergeJoin(
            left=self.left,  # Not used, just for schema
            right=self.right,
            on=self.on,
            left_on=self.left_on,
            right_on=self.right_on,
            how=self.how,  # type: ignore[arg-type]
            suffix=self.suffix,
            schema=self.schema,
        )

        return temp_join._merge_sorted(
            left_sorted, right_sorted, left_keys, right_keys, context
        )

    def _execute_dataframe_join(
        self,
        left_arrays: ArrayDict,
        right_arrays: ArrayDict,
        context: ExecutionContext,
    ) -> ArrayDict:
        """Fallback: eager ``DataFrame.merge`` over zero-copy frames."""

        left_df = zero_copy_frame(left_arrays)
        right_df = zero_copy_frame(right_arrays)

        if self.on is not None:
            result_df = left_df.merge(
                right_df,
                on=list(self.on),
                how=self.how,  # type: ignore[arg-type]
                suffixes=self.suffix,
            )
        else:
            result_df = left_df.merge(
                right_df,
                left_on=list(self.left_on) if self.left_on else None,
                right_on=list(self.right_on) if self.right_on else None,
                how=self.how,  # type: ignore[arg-type]
                suffixes=self.suffix,
            )

        arrays, _, _ = dataframe_to_arrays(result_df)
        return {k: v for k, v in arrays.items() if not is_index_col(k)}

    def _execute_cross_join(
        self,
        left_data: ArrayDict,
        right_data: ArrayDict,
    ) -> ArrayDict:
        """Execute cross join (Cartesian product)."""

        left_df = zero_copy_frame(left_data)
        right_df = zero_copy_frame(right_data)

        result_df = left_df.merge(right_df, how="cross", suffixes=self.suffix)
        arrays, _, _ = dataframe_to_arrays(result_df)
        return {k: v for k, v in arrays.items() if not is_index_col(k)}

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
