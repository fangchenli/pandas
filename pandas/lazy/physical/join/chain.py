"""
A chain of inner joins run as one operator (``PhysicalJoinChain``).
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    replace,
)
from typing import (
    TYPE_CHECKING,
    ClassVar,
    cast,
)

import numpy as np

from pandas.lazy import engine_entry
from pandas.lazy.backends.array_eval import ArrayEvaluator
from pandas.lazy.backends.convert import selection_to_numpy
from pandas.lazy.backends.types import is_index_col
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.physical import string_keys
from pandas.lazy.physical.base import (
    PhysicalPlan,
    Projected,
    StreamedBatches,
)
from pandas.lazy.physical.gather import parallel_index
from pandas.lazy.physical.join.composite import (
    _MEMBER_RATIO,
    CompositeJoin,
    SelectedArrays,
    _reduce_pending,
    materialized,
    selected_rows,
)
from pandas.lazy.physical.late import (
    raw_items,
    with_late,
)
from pandas.lazy.physical.string_keys import (
    string_codes,
)
from pandas.lazy.threads import LazyPool

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
        Sequence,
    )
    from typing import (
        Any,
        TypeAlias,
    )

    import pyarrow as pa

    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.physical.base import (
        ExecutionContext,
        ProjectionLevels,
    )
    from pandas.lazy.physical.join.hash_join import PhysicalHashJoin
    from pandas.lazy.physical.join.table_keys import KeySplit
    from pandas.lazy.physical.projection_plan import ProjectionPlan
    from pandas.lazy.types import Schema


def streamed_slot(base_arrays: list[ArrayDict | StreamedBatches]) -> int | None:
    """The place of the base that streams (``StreamedBatches`` not split by
    key), if any."""
    for i, arrays in enumerate(base_arrays):
        if isinstance(arrays, StreamedBatches) and arrays.split is None:
            return i
    return None


# A chain is run in two (``_joins_first``) for the join to a table of so many rows.
_IN_TWO_MIN_ROWS = 100_000

# A string column's int64 codes and dictionary (``string_codes``), or None
Encoder: TypeAlias = "Callable[[ArrayLike], tuple[np.ndarray, pa.Array] | None]"


@dataclass
class ChainBatch:
    """How a join chain runs for one batch of its streamed base (see
    physical/join/stream.py): the base's place, the other tables' kept
    lookups and the string coding shared by all batches."""

    root: int
    kept: Any
    encode: Encoder


def _all_materialized(tables: list[ArrayDict]) -> list[ArrayDict]:
    """The tables of a chain with the rows of their filters taken."""
    if sum(isinstance(table, SelectedArrays) for table in tables) < 2:
        return [materialized(table) for table in tables]
    with LazyPool(max_workers=min(4, len(tables))) as pool:
        return list(pool.map(materialized, tables))


def runs_morsels() -> bool:
    from pandas import get_option

    return bool(get_option("compute.lazy.morsel_pipelines"))


@dataclass
class PhysicalJoinChain(PhysicalPlan):
    """Late-materialization chain of inner joins (one breaker, N base inputs).

    The planner collapses ``Join(Join(Join(A,B),C),D)`` trees of statically
    eligible joins (inner, single-key equi) into one of these so the pipeline
    executor feeds it the BASE relations instead of pre-materializing each
    intermediate join: the cascade of intermediate payload gathers is what
    dominates multi-join pipelines (measured 2.2x on TPC-H q7's chain).

    Execution composes the Cython kernel's indexers step by step
    (``PhysicalHashJoin._compose_step``), gathering only each step's probe
    key column, and gathers every payload column exactly once at the end —
    in pd.merge's cascade order by construction. Any step that is ineligible
    at runtime materializes the running chain and joins through the original
    node's ``_join_arrays`` (full strategy ladder), so semantics are always
    exactly those of the original nested joins. Spill / index-preserving
    contexts skip composition entirely and run the cascade.
    """

    is_pipeline_breaker: ClassVar[bool] = True

    bases: tuple[PhysicalPlan, ...]  # base inputs, left-most first
    steps: tuple[PhysicalHashJoin, ...]  # original nodes, bottom-up
    schema: Schema
    # Set by the decision layer when this chain feeds an order-insensitive
    # sink (groupby/sort/topk/distinct): composition then keeps the kernel's
    # natural probe-major order, skipping the stable-argsort restoration of
    # pd.merge's cascade order AND making the final gather sequential-ish on
    # the big base - the difference between losing and winning on full-hit
    # chains (measured: q18 1.83x loss order-preserving -> win order-free).
    order_free: bool = False
    # The row order is seen downstream: the morsel join engine may still
    # run the chain in its own order and put the rows back in the order
    # of the joins as written (set by engine/decisions.py).
    restore_order: bool = False
    # A join on its own of tables in memory. Its order costs little to keep, so
    # it does not let a sort check for ties, which could run the query again.
    alone: bool = False
    # Columns left ungathered for an aggregate that only needs them at each
    # group's first row (its dependent keys): published to the context as
    # (base array, row indices) instead of gathered for every output row.
    deferred: tuple[str, ...] = ()
    # A row-wise filter applied right above the chain: evaluated on just
    # its columns before the final gather, so payload columns are gathered
    # only for the kept rows (q5's c_nationkey == s_nationkey keeps 1/25).
    # The filter above still runs; on the kept rows it is a no-op.
    prefilter: Any = None
    # The columns the consumer right above reads, when it is a projection
    # (set by the planner): the final gather skips the rest - mostly join
    # keys, which a chain carries for every table (q9: 10 of 16 columns).
    outputs: frozenset[str] | None = None
    # String columns the aggregate above only groups by (set by the
    # planner): one gathered for many more rows than its base has comes
    # out as int64 codes, with its dictionary published to the context
    # (``key_dictionaries``); the aggregate decodes its group keys. Coding
    # the base once and gathering ints replaces gathering, then hashing, a
    # string per joined row (q9: 25 nation names for 319K rows).
    coded: tuple[str, ...] = ()
    # The number under which that aggregate finds what the context holds for it
    # (``PhysicalHashAggregate.chain_number``)
    number: int = 0
    # The projections of the consumer right above (set by the planner; see
    # engine/morsel/project.py): a chain run as morsel pipelines evaluates
    # their computed outputs inside its morsels and returns the consumer's
    # finished output (``Projected``).
    projection: ProjectionLevels = ()
    # That projection only picks the columns that the aggregate right above reads:
    # no operator waits for it
    picks: bool = False
    # ``project.PartialSums`` when the only reader of that projection is a
    # grouped aggregate made of sums (set by the planner): the morsels
    # then hand over one row per group, not every joined row.
    partial: Any = None
    # The outputs of that projection that the aggregate right above only groups by
    # (set by the planner): several of one small table are numbered on the table
    # (join/table_keys.py).
    group_keys: tuple[str, ...] = ()

    def children(self) -> list[PhysicalPlan]:
        return list(self.bases)

    def execute(self, context: ExecutionContext) -> ArrayDict:
        base_arrays = self._execute_bases(context)
        slot = streamed_slot(base_arrays)
        if slot is not None:
            from pandas.lazy.physical.join import stream as join_stream

            joined = join_stream.joined(
                join_stream.chain_batches(self, context, base_arrays, slot)
            )
            return self._with_deferred_out(context, joined)
        return self.execute_arrays(context, cast("list[ArrayDict]", base_arrays))

    def execute_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """The chain's result batch by batch: one per batch of a base that
        streams (``StreamedBatches``, see physical/join/stream.py), else
        one."""
        base_arrays = self._execute_bases(context)
        slot = streamed_slot(base_arrays)
        if slot is None:
            yield self.execute_arrays(context, cast("list[ArrayDict]", base_arrays))
            return
        from pandas.lazy.physical.join import stream as join_stream

        yield from join_stream.chain_batches(self, context, base_arrays, slot)

    def execute_arrays(
        self,
        context: ExecutionContext,
        base_arrays: list[ArrayDict],
        batch: ChainBatch | None = None,
    ) -> ArrayDict:
        """The chain over its bases' arrays. With ``batch``, the arrays of
        one base are a batch of its rows, streamed through the others'
        lookups kept from batch to batch (physical/join/stream.py)."""
        compose_ok = (
            not context.spill_enabled
            and not context.preserve_index
            and not context.user_set_index
        )
        # one join has no rows to compose if the morsels do not take it (but not batch
        # by batch: it would build its lookup for each)
        alone = len(self.steps) == 1 and batch is None
        restore = self.restore_order and not self.order_free
        split = None
        if compose_ok and batch is None and self.group_keys and self.partial is None:
            from pandas.lazy.physical.join.table_keys import split_keys

            split = split_keys(
                self.group_keys, self.projection, self.schema, base_arrays
            )
        if (
            compose_ok
            and (self.order_free or restore)
            and self.steps
            and runs_morsels()
        ):
            ran = self._run_morsels(base_arrays, restore, batch, split)
            encode = None if batch is None else batch.encode
            if ran is not None:
                ran_comp, prefiltered, projected = ran
                if split is not None:
                    return self._finish_split(
                        context,
                        ran_comp,
                        split,
                        prefiltered,
                        cast("tuple[ProjectionPlan, ArrayDict] | None", projected),
                    )
                if projected is None:
                    return self._finish(
                        context, ran_comp, prefiltered=prefiltered, encode=encode
                    )
                return self._finish_projected(
                    context, ran_comp, prefiltered, projected, encode
                )
            first = None if batch is not None else self.joins_first(base_arrays)
            if first is not None and (
                len(next(iter(dict.values(base_arrays[first + 1])), ()))
                >= _IN_TWO_MIN_ROWS
            ):
                head, rest = self.in_two(base_arrays, first)
                joined = head.execute_arrays(context, base_arrays[: first + 1])
                return rest.execute_arrays(context, [joined, *base_arrays[first + 1 :]])
        if alone or not compose_ok:
            tables = _all_materialized(base_arrays)
            joined = tables[0]
            for step, right in zip(self.steps, tables[1:], strict=True):
                joined = step._join_arrays(context, joined, right)
            return self._with_deferred_out(context, joined)
        self._reduce_first_base(base_arrays)
        comp: CompositeJoin | None = CompositeJoin.from_arrays(base_arrays[0])
        acc: ArrayDict | None = None
        for step, right in zip(self.steps, base_arrays[1:], strict=True):
            if comp is not None:
                extended = self._compose_step(step, comp, right)
                if extended is not None:
                    comp = extended
                    continue
                # Runtime-ineligible step: materialize and continue eagerly.
                acc = comp.gather()
                comp = None
            assert acc is not None
            acc = step._join_arrays(context, acc, materialized(right))
        if comp is not None:
            if split is not None:
                return self._finish_split(context, comp, split)
            return self._finish(
                context, comp, encode=None if batch is None else batch.encode
            )
        assert acc is not None
        return self._with_deferred_out(context, acc)

    def joins_first(self, columns: Sequence[Iterable[str]]) -> int | None:
        """How many of the joins to run as a chain of their own, for the morsels to
        take the others: those before one whose keys are columns of several tables
        (TPC-DS q72 joins catalog sales and its dates to inventory by item and date).
        ``columns``: those of each base."""
        owners = dict.fromkeys(columns[0], 0)
        for i, step in enumerate(self.steps):
            keys = [left for left, _ in step.key_pairs()]
            if not all(key in owners for key in keys):
                return None
            if i and len({owners[key] for key in keys}) > 1:
                return i
            for name in columns[i + 1]:
                owners.setdefault(name, i + 1)
        return None

    def in_two(
        self, columns: Sequence[Iterable[str]], first: int
    ) -> tuple[PhysicalJoinChain, PhysicalJoinChain]:
        """The ``first`` joins, and the others with the result of these as their
        left-most table."""
        names = None
        if self.outputs is not None:
            read = set(self.outputs) | set(self.deferred) | set(self.coded)
            if self.prefilter is not None:
                read |= get_referenced_columns(self.prefilter)
            for step in self.steps[first:]:
                read |= {left for left, _ in step.key_pairs()}
            names = frozenset(read & set().union(*columns[: first + 1]))
        head = replace(
            self,
            bases=self.bases[: first + 1],
            steps=self.steps[:first],
            outputs=names,
            deferred=(),
            prefilter=None,
            coded=(),
            projection=(),
            picks=False,
            partial=None,
            group_keys=(),
        )
        return head, replace(self, bases=self.bases[first:], steps=self.steps[first:])

    def _execute_bases(
        self, context: ExecutionContext
    ) -> list[ArrayDict | StreamedBatches]:
        """Every base relation's arrays, run side by side (they are
        independent; the left-most context's index metadata wins, as nested
        joins had it)."""
        contexts = [context.clone_for_subplan() for _ in self.bases]
        if any(isinstance(base, StreamedBatches) for base in self.bases):
            # a streamed base is read batch by batch, by the caller
            context.index_names = [None]
            context.index_is_multi = False
            return [
                base if isinstance(base, StreamedBatches) else base.execute(ctx)
                for base, ctx in zip(self.bases, contexts, strict=True)
            ]
        base_arrays: list[ArrayDict | StreamedBatches]
        if all(base.result_is_ready for base in self.bases):
            # already run by the pipeline engine (0.45 ms of thread starts)
            base_arrays = [
                base.execute(ctx)
                for base, ctx in zip(self.bases, contexts, strict=True)
            ]
        else:
            with LazyPool(max_workers=min(4, len(self.bases))) as ex:
                base_arrays = list(
                    ex.map(
                        lambda bc: bc[0].execute(bc[1]),
                        zip(self.bases, contexts, strict=True),
                    )
                )
        context.index_names = contexts[0].index_names
        context.index_is_multi = contexts[0].index_is_multi
        return base_arrays

    def _run_morsels(
        self,
        base_arrays: list[ArrayDict],
        restore: bool,
        batch: ChainBatch | None = None,
        split: KeySplit | None = None,
    ) -> tuple[CompositeJoin, bool, tuple[object, ...] | None] | None:
        """The chain run as morsel pipelines (``jointree.run_chain``)."""
        names = None
        if self.outputs is not None:
            names = set(self.outputs) | set(self.deferred) | set(self.coded)
        read_after = set() if split is None else split.inputs
        return engine_entry.run_chain(
            self.steps,
            base_arrays,
            names=names,
            prefilter=None if self.prefilter is None else self.prefilter._ir,
            schema=self.schema,
            projection=self.projection if split is None else split.rest,
            late=set(self.deferred) | set(self.coded) | read_after,
            partial=self.partial,
            coded=self.coded,
            encode=string_codes if batch is None else batch.encode,
            restore=restore,
            root=None if batch is None else batch.root,
            kept=None if batch is None else batch.kept,
        )

    def _reduce_first_base(self, base_arrays: list[ArrayDict]) -> None:
        """When the left-most base's filter is still pending, test only the
        rows whose key the first step's (small) right side has."""
        first = base_arrays[0]
        if not (isinstance(first, SelectedArrays) and first.pending and self.steps):
            return
        pair = self.steps[0]._single_key_pair()
        right = base_arrays[1]
        if pair is not None and (
            len(right.get(pair[1], ())) * _MEMBER_RATIO <= len(first.get(pair[0], ()))
        ):
            present = right.get(pair[1])
            rows = selected_rows(right)  # runs a small side's own filter
            if rows is not None and isinstance(present, np.ndarray):
                present = parallel_index(present, rows)
            _reduce_pending(first, pair[0], present)

    def _compose_step(
        self, step: PhysicalHashJoin, comp: CompositeJoin, right: ArrayDict
    ) -> CompositeJoin | None:
        """``comp`` joined to ``right`` without gathering; None when the
        step cannot."""
        if isinstance(right, SelectedArrays) and right.pending:
            pair = step._single_key_pair()
            if pair is not None and (
                comp.n_rows() * _MEMBER_RATIO <= len(right.get(pair[1], ()))
            ):
                _reduce_pending(right, pair[1], comp.column(pair[0]))
        right_data = with_late(
            {n: a for n, a in raw_items(right) if not is_index_col(n)}
        )
        return step._compose_step(
            comp,
            right_data,
            preserve_order=not self.order_free,
            right_rows=selected_rows(right),
        )

    def _with_deferred_out(
        self, context: ExecutionContext, acc: ArrayDict
    ) -> ArrayDict:
        for d in self.deferred:
            if d in acc:
                context.deferred_columns[self.number, d] = (acc.pop(d), None)
        return acc

    def _finish_projected(
        self,
        context: ExecutionContext,
        comp: CompositeJoin,
        prefiltered: bool,
        projected: tuple[Any, ...],
        encode: Encoder | None = None,
    ) -> ArrayDict:
        """The finished output of the projection above (``self.projection``):
        its computed columns came out of the morsels; the columns it passes
        through are gathered here."""

        if len(projected) == 3:
            # reduced for the sums-only aggregate above: its keys and
            # summed columns, nothing left to gather
            _, columns, dictionaries = projected
            context.key_dictionaries.update(
                {(self.number, name): found for name, found in dictionaries.items()}
            )
            return self._as_projected(columns)
        plan, computed = projected
        late = frozenset(plan.passthrough.values())
        gathered: ArrayDict = {}
        if comp.bases:
            gathered = self._finish(
                context, comp, prefiltered, names=late, encode=encode
            )
        return self._as_projected(
            {
                name: gathered[plan.passthrough[name]]
                if name in plan.passthrough
                else computed[name]
                for name in plan.final_names
            }
        )

    def _as_projected(self, columns: ArrayDict) -> ArrayDict:
        """``columns`` for the consumer that would apply the projection."""
        if self.picks:
            return columns
        out = Projected(columns)
        out.levels = self.projection
        return out

    def _finish_split(
        self,
        context: ExecutionContext,
        comp: CompositeJoin,
        split: KeySplit,
        prefiltered: bool = False,
        projected: tuple[ProjectionPlan, ArrayDict] | None = None,
    ) -> ArrayDict:
        """The finished output of the projection above, with the group keys of
        ``split.tables`` numbered on their tables where that pays."""
        from pandas.lazy.physical.join import table_keys

        if self.prefilter is not None and not prefiltered:
            self._apply_prefilter(comp)
        out = Projected()
        for table in split.tables:
            columns, numbered = table_keys.keys_of_joined_rows(
                table, comp, self.schema, context
            )
            out.update(raw_items(columns))
            if numbered is not None:
                context.table_keys.setdefault(self.number, []).append(numbered)
        if projected is None:
            read = {
                name for e in split.rest[0] for name in get_referenced_columns(e)
            } & set(comp.col_map)
            rest = comp.gather(read, late=True)
            columns = table_keys.evaluated(split.rest, rest, self.schema, context)
            out.update(raw_items(columns))
        else:
            plan, computed = projected
            late = frozenset(plan.passthrough.values())
            rest = self._finish(context, comp, True, names=late) if late else {}
            for name, source in plan.passthrough.items():
                dict.__setitem__(out, name, dict.__getitem__(rest, source))
            out.update(computed)
        out.levels = self.projection
        return out

    def _finish(
        self,
        context: ExecutionContext,
        comp: CompositeJoin,
        prefiltered: bool = False,
        names: frozenset[str] | None = None,
        encode: Encoder | None = None,
    ) -> ArrayDict:
        """Gather the chain's output columns (``names``, by default
        ``outputs``) out of its composite. ``encode``: codes every column
        of ``coded`` (the same codes for the same base column), where by
        default one is coded when it pays."""
        if self.prefilter is not None and not prefiltered:
            self._apply_prefilter(comp)
        deferred = [d for d in self.deferred if d in comp.col_map]
        for d in deferred:
            b = comp.col_map.pop(d)
            context.deferred_columns[self.number, d] = (
                comp.bases[b][d],
                comp.indices[b],
            )
        coded: ArrayDict = {}
        for d in self.coded:
            at = comp.col_map.get(d)
            if at is None or (names is not None and d not in names):
                continue
            idx = comp.indices[at]
            if idx is None:
                continue
            arr = comp.bases[at][d]
            if encode is None and len(idx) < max(
                string_keys.CODE_KEYS_MIN_ROWS, 2 * len(arr)
            ):
                continue
            res = (encode or string_codes)(arr)
            if res is None:
                continue
            codes, context.key_dictionaries[self.number, d] = res
            coded[d] = parallel_index(codes, idx)
            del comp.col_map[d]
        explicit = names is not None
        if names is None:
            names = self.outputs
        if names is not None:
            names = names - set(coded)
        if explicit and not names:
            out: ArrayDict = {}
        else:
            if names is not None and not (names and names <= set(comp.col_map)):
                names = None
            out = self.steps[-1]._reorder_columns(comp.gather(names, late=True))
        out.update(coded)
        return out

    def _apply_prefilter(self, comp: CompositeJoin) -> None:

        names = get_referenced_columns(self.prefilter)
        if not names or not names <= set(comp.col_map):
            return
        n = comp.n_rows()
        sub = comp.gather(names)
        evaluator = ArrayEvaluator(sub, schema=self.schema)
        mask = selection_to_numpy(evaluator.evaluate(self.prefilter._ir))
        if len(mask) != n:
            return
        keep = np.flatnonzero(mask)
        if len(keep) < n:
            comp.select_rows(keep)

    def __repr__(self) -> str:
        return f"PhysicalJoinChain({len(self.bases)} bases)"
