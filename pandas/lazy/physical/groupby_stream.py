"""
A group-by that takes its input batch by batch and spills past the memory
budget (lazy_dev/docs/LARGER_THAN_MEMORY.md).

The pipeline engine hands a group-by over a file scan its batches as they
are read (``StreamedBatches``), instead of joining them into whole columns
first. Two routes:

- Every aggregate merges from a small state (sum, count, min, max, first,
  last, any, all, product, and the mean of NumPy numbers): each batch is
  aggregated on its own with the in-memory group-by, and the partial tables
  are merged by the same group-by with the merge functions. Few groups
  (TPC-H q1) never hold more than a batch.
- Otherwise the rows of the columns read are kept.

Past the operator's share of the budget the state is split by a hash of
the group keys into ``PARTS`` files (Arrow IPC streams), and later batches
are appended to them. Each part holds whole groups, so it is finished alone
with the in-memory group-by; a part still too large is split again by other
bits of the hash. Each group carries the first input row it was seen at, so
the result keeps the first-appearance group order of the in-memory paths.
"""

from __future__ import annotations

from contextvars import copy_context
import dataclasses
from dataclasses import dataclass
from queue import (
    Full,
    Queue,
)
import threading
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pyarrow as pa

from pandas.lazy.backends.budget import arrays_nbytes
from pandas.lazy.backends.convert import concat_parts, get_array_backend
from pandas.lazy.backends.spill import _spill_table, _unspill_table
from pandas.lazy.ir import Alias, Call, FieldRef
from pandas.lazy.naming import fresh_name, fresh_names
from pandas.lazy.physical.base import (
    SELECTION_COL,
    PhysicalPlan,
    PrecomputedInput,
    empty_schema_arrays,
)
from pandas.lazy.physical.join import take_all_columns

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from pathlib import Path

    from pandas.lazy.backends.budget import MemoryBudget
    from pandas.lazy.backends.types import AggSpec, ArrayDict, ArrayLike
    from pandas.lazy.physical.base import ExecutionContext
    from pandas.lazy.physical.groupby import PhysicalHashAggregate
    from pandas.lazy.types import Schema

# rows gathered from the scan's batches before each partial aggregate,
# at most (fewer under a small budget: see ``stream_rows``)
STREAM_ROWS = 1 << 20
_MIN_STREAM_ROWS = 1 << 16
# batches of a stream in memory at once: those being read (a thread per
# core), those read ahead, the one aggregated and its temporaries
_BATCHES_HELD = 10
# files the state is split into when it passes its share of the budget
PARTS = 64
_PART_BITS = 6
# times a part can be split again (by other bits of the 64-bit hash)
_MAX_LEVEL = 64 // _PART_BITS - 1
# share of the query's budget a group-by's state may hold; the rest is
# for the batch being read and the operators around it
STATE_SHARE = 0.5

# aggregate -> (partial function, merge function)
_MERGES = {
    "sum": ("sum", "sum"),
    "count": ("count", "sum"),
    "min": ("min", "min"),
    "max": ("max", "max"),
    "first": ("first", "first"),
    "last": ("last", "last"),
    "any": ("any", "any"),
    "all": ("all", "all"),
    "product": ("product", "product"),
}
# aggregates whose merge adds values up: numbers only (a sum of text joins it)
_ADDS = {"sum", "product"}


@dataclass
class StreamedBatches(PhysicalPlan):
    """Adapter: the batches of a file-scan pipeline, read as they are
    asked for (once). Stands in for the group-by's input."""

    supports_streaming: ClassVar[bool] = True

    batches: Iterator[ArrayDict]
    schema: Schema | None = None

    def execute(self, context: ExecutionContext) -> ArrayDict:
        return _concat(list(self.batches), self.schema)

    def execute_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        yield from self.batches

    def children(self) -> list[PhysicalPlan]:
        return []

    @property
    def output_schema(self) -> Schema:
        return self.schema  # type: ignore[return-value]


def stream_rows(budget: MemoryBudget | None, schema: Schema | None) -> int:
    """Rows per batch of a stream into a group-by: ``STREAM_ROWS``, or
    fewer when the batches held at once would pass a quarter of the
    budget (each per-batch step costs about the same however many rows it
    takes, so batches are kept as large as the budget allows)."""
    if budget is None or schema is None:
        return STREAM_ROWS
    row_bytes = sum(
        dt.numpy_dtype.itemsize
        if dt.numpy_dtype is not None and dt.numpy_dtype.kind in "iufbmM"
        else 16
        for dt in schema.fields.values()
    )
    rows = budget.share(0.25) // max(row_bytes * _BATCHES_HELD, 1)
    return int(min(STREAM_ROWS, max(rows, _MIN_STREAM_ROWS)))


def takes_batches(node: PhysicalHashAggregate) -> bool:
    """Whether ``node`` can take its input as ``StreamedBatches``: every
    aggregate a plain ``Call(FieldRef)`` and no keys a join chain below
    hands over in its own form."""
    if node.deferred_keys or node.coded_keys:
        return False
    for expr in node.agg_exprs:
        ir = expr._ir
        if isinstance(ir, Alias):
            ir = ir.arg
        if not (
            isinstance(ir, Call)
            and ir.is_aggregate
            and ir.args
            and isinstance(ir.args[0], FieldRef)
        ):
            return False
    return all(isinstance(e._ir, FieldRef) for e in node.group_by)


def _concat(parts: list[ArrayDict], schema: Schema | None) -> ArrayDict:
    parts = [p for p in parts if p and len(next(iter(p.values())))]
    if not parts:
        return empty_schema_arrays(schema) if schema is not None else {}
    if len(parts) == 1:
        return parts[0]
    return {
        name: concat_parts([p[name] for p in parts], "stream")
        for name in parts[0]
        if all(name in p for p in parts)
    }


def _rows(arrays: ArrayDict) -> int:
    return len(next(iter(arrays.values()))) if arrays else 0


def _storable(arr: ArrayLike, key: bool) -> bool:
    """Whether a column can be held in spill files and keyed by hash."""
    if isinstance(arr, np.ndarray):
        return arr.dtype.kind in "iufbmM"
    if isinstance(arr, (pa.Array, pa.ChunkedArray)):
        t = arr.type
        if pa.types.is_dictionary(t) or pa.types.is_nested(t):
            return False
        return not (key and pa.types.is_null(t))
    return False


def _number(arr: ArrayLike) -> bool:
    if isinstance(arr, np.ndarray):
        return arr.dtype.kind in "iufbm"
    t = arr.type
    return (
        pa.types.is_integer(t)
        or pa.types.is_floating(t)
        or pa.types.is_boolean(t)
        or pa.types.is_decimal(t)
        or pa.types.is_duration(t)
    )


@dataclass
class _Plan:
    """What each batch is turned into, and how the pieces become the
    result."""

    group_cols: list[str]
    specs: list[AggSpec]
    first_row: str
    # merging partials: (partial output, input col, partial func) and
    # (partial output, partial output, merge func); None keeps the rows
    partial: list[AggSpec] | None
    merge: list[AggSpec] | None
    # mean output -> (partial sum, partial count)
    means: dict[str, tuple[str, str]]
    # other output -> its partial column
    names: dict[str, str] = dataclasses.field(default_factory=dict)


def _plan(
    node: PhysicalHashAggregate,
    group_cols: list[str],
    specs: list[AggSpec],
    batch: ArrayDict,
) -> _Plan | None:
    """The plan for ``specs`` over batches like ``batch``; None when the
    batches have to be joined into whole columns after all (a column no
    spill file holds, keys a hash cannot place)."""
    relevant = list(dict.fromkeys([*group_cols, *(c for _, c, _ in specs)]))
    if any(c not in batch for c in relevant):
        return None
    if not all(_storable(batch[c], c in group_cols) for c in relevant):
        return None
    taken = {*relevant, *(out for out, _, _ in specs), SELECTION_COL}
    first_row = fresh_name("__first_row__", taken)
    taken.add(first_row)
    decomposable = not node._quantiles() and not node._agg_arguments()
    for _, col, func in specs:
        arr = batch[col]
        if func == "mean":
            ok = isinstance(arr, np.ndarray) and (
                arr.dtype.kind in "iub" or arr.dtype == np.float64
            )
        elif func in _MERGES:
            ok = func not in _ADDS or _number(arr)
        else:
            ok = False
        decomposable = decomposable and ok
    if not decomposable:
        if not group_cols:
            return None
        return _Plan(group_cols, specs, first_row, None, None, {})
    partial: list[AggSpec] = []
    merge: list[AggSpec] = []
    means: dict[str, tuple[str, str]] = {}
    names: dict[str, str] = {}
    for out, col, func in specs:
        if func == "mean":
            s, c = fresh_names([f"__sum_{out}__", f"__count_{out}__"], taken)
            taken.update((s, c))
            means[out] = (s, c)
            partial += [(s, col, "sum"), (c, col, "count")]
            merge += [(s, s, "sum"), (c, c, "sum")]
        else:
            p = fresh_name(f"__part_{out}__", taken)
            taken.add(p)
            names[out] = p
            partial.append((p, col, _MERGES[func][0]))
            merge.append((p, p, _MERGES[func][1]))
    if group_cols:
        partial.append((first_row, first_row, "min"))
        merge.append((first_row, first_row, "min"))
    return _Plan(group_cols, specs, first_row, partial, merge, means, names)


class _Partitions:
    """``PARTS`` Arrow IPC stream files, one per value of ``_PART_BITS``
    bits of the key hash at ``level``."""

    def __init__(self, folder: Path, keys: list[str], level: int, tag: str) -> None:
        self.keys = keys
        self.level = level
        self.paths = [folder / f"{tag}-l{level}-p{i:02d}.arrow" for i in range(PARTS)]
        self.sizes = [0] * PARTS
        self._writers: list[pa.ipc.RecordBatchStreamWriter | None] = [None] * PARTS
        self._schema: pa.Schema | None = None

    def write(self, arrays: ArrayDict) -> int:
        """Append ``arrays``' rows to their parts; the bytes written."""
        n = _rows(arrays)
        if n == 0:
            return 0
        shift = 64 - _PART_BITS * (self.level + 1)
        ids = (
            (key_hashes(arrays, self.keys) >> np.uint64(shift)) & np.uint64(PARTS - 1)
        ).astype(np.intp)
        order = np.argsort(ids, kind="stable")
        bounds = np.concatenate(([0], np.cumsum(np.bincount(ids, minlength=PARTS))))
        ordered = take_all_columns(arrays, order, late=False)
        table = _spill_table(dict(ordered))
        if self._schema is None:
            self._schema = table.schema
        elif table.schema != self._schema:
            table = table.cast(self._schema)
        written = 0
        for i in range(PARTS):
            lo, hi = int(bounds[i]), int(bounds[i + 1])
            if lo == hi:
                continue
            piece = table.slice(lo, hi - lo)
            writer = self._writers[i]
            if writer is None:
                writer = pa.ipc.new_stream(str(self.paths[i]), self._schema)
                self._writers[i] = writer
            writer.write_table(piece)
            size = piece.nbytes
            self.sizes[i] += size
            written += size
        return written

    def close(self) -> None:
        for w in self._writers:
            if w is not None:
                w.close()
        self._writers = [None] * PARTS

    def tables(self, i: int) -> Iterator[ArrayDict]:
        """The pieces of part ``i`` as they were written."""
        if self.sizes[i] == 0:
            return
        with pa.ipc.open_stream(str(self.paths[i])) as reader:
            for batch in reader:
                yield _unspill_table(pa.Table.from_batches([batch]))

    def read(self, i: int) -> ArrayDict:
        if self.sizes[i] == 0:
            return {}
        with pa.ipc.open_stream(str(self.paths[i])) as reader:
            table = reader.read_all()
        return _unspill_table(table)

    def remove(self, i: int) -> None:
        self.paths[i].unlink(missing_ok=True)


@dataclass
class _Piece:
    """Rows a group-by holds: a partial table (which has its groups' first
    input rows), or input rows whose first is input row ``start`` and,
    with ``rows``, at those positions from it (a deferred filter kept
    them)."""

    arrays: ArrayDict
    start: int | None = None
    rows: np.ndarray | None = None

    def with_first_rows(self, name: str) -> ArrayDict:
        """The arrays with each row's input row as ``name``."""
        if self.start is None:
            return self.arrays
        n = _rows(self.arrays)
        at = (
            np.arange(self.start, self.start + n, dtype=np.int64)
            if self.rows is None
            else self.rows.astype(np.int64) + self.start
        )
        return {**self.arrays, name: at}


class _Streamed:
    """The running state of one streamed group-by."""

    def __init__(
        self, node: PhysicalHashAggregate, plan: _Plan, context: ExecutionContext
    ) -> None:
        self.node = node
        self.plan = plan
        self.budget: MemoryBudget | None = context.memory_budget
        self.cap = None if self.budget is None else self.budget.share(STATE_SHARE)
        sub = context.clone_for_subplan()
        sub.preserve_index = False
        self.sub = sub
        # the group-by run on each batch and on each merge: the filter on
        # the result and the top groups apply to the finished result only
        self.helper = dataclasses.replace(
            node, having=None, keys_only=False, top_groups=None
        )
        self.pending: list[_Piece] = []
        self.held = 0
        self.parts: _Partitions | None = None
        self.n_partials = 0

    # -- batches ----------------------------------------------------------

    def add(self, batch: ArrayDict, offset: int) -> None:
        """Take a batch whose first row is input row ``offset``."""
        plan = self.plan
        relevant = list(
            dict.fromkeys([*plan.group_cols, *(c for _, c, _ in plan.specs)])
        )
        arrays: ArrayDict = {c: batch[c] for c in relevant}
        n = _rows(batch)
        selection = batch.get(SELECTION_COL)
        rows = None
        if selection is not None:
            selection = np.asarray(selection, dtype=bool)
            if selection.all():
                selection = None
            else:
                rows = np.flatnonzero(selection)
        if plan.partial is not None:
            if plan.group_cols:
                arrays[plan.first_row] = np.arange(offset, offset + n, dtype=np.int64)
            piece = self._aggregate(arrays, plan.partial, selection)
            kept = n if rows is None else len(rows)
            if (
                self.n_partials == 0
                and plan.group_cols
                and kept >= _MIN_STREAM_ROWS
                and _rows(piece) * 2 > kept
            ):
                # the groups barely repeat within a batch, so partial
                # tables would be as large as the rows: keep the rows
                self.plan = plan = dataclasses.replace(
                    plan, partial=None, merge=None, means={}, names={}
                )
                del arrays[plan.first_row]
            else:
                self.n_partials += 1
                self._hold(_Piece(piece))
                return
        if rows is not None:
            arrays = dict(take_all_columns(arrays, rows, late=False))
        self._hold(_Piece(arrays, offset, rows))

    def _aggregate(
        self,
        arrays: ArrayDict,
        specs: list[AggSpec],
        selection: np.ndarray | None = None,
    ) -> ArrayDict:
        from pandas.lazy.physical.groupby import relevant_storage

        group_cols = self.plan.group_cols
        if not group_cols:
            if selection is not None:
                arrays = dict(
                    take_all_columns(arrays, np.flatnonzero(selection), late=False)
                )
            return dict(self.helper._execute_global_aggregation(arrays, specs).items())
        present = list(dict.fromkeys([*group_cols, *(c for _, c, _ in specs)]))
        backend = relevant_storage({get_array_backend(arrays[c]) for c in present})
        out = self.helper._execute_grouped_aggregation(
            arrays, group_cols, specs, backend, self.sub, selection
        )
        # (a late text column is gathered: the pieces are joined and kept)
        return dict(out.items())

    def _hold(self, piece: _Piece) -> None:
        if self.parts is not None:
            self._spill(piece)
            return
        size = arrays_nbytes(piece.arrays)
        if self._fits(size):
            self.pending.append(piece)
            return
        if self.plan.merge is not None and self.pending:
            # merge what is held first: few groups shrink to one table
            held, self.pending = [*self.pending, piece], []
            self._free()
            piece = _Piece(self._merge([p.arrays for p in held]))
            size = arrays_nbytes(piece.arrays)
            if size * 2 <= (self.cap or size * 2) and self._fits(size):
                self.pending.append(piece)
                return
        if not self.plan.group_cols:
            # one row per aggregate: always fits
            self.pending.append(piece)
            return
        # split by key hash from now on
        held, self.pending = [*self.pending, piece], []
        self._free()
        self.parts = _Partitions(
            self.budget.spill_dir(),  # type: ignore[union-attr]
            self.plan.group_cols,
            0,
            f"g{id(self):x}",
        )
        for p in held:
            self._spill(p)

    def _fits(self, size: int) -> bool:
        if self.budget is None:
            return True
        assert self.cap is not None
        if self.held + size > self.cap or not self.budget.reserve(size):
            return False
        self.held += size
        return True

    def _free(self) -> None:
        if self.budget is not None:
            self.budget.release(self.held)
        self.held = 0

    def _spill(self, piece: _Piece) -> None:
        assert self.parts is not None
        written = self.parts.write(piece.with_first_rows(self.plan.first_row))
        if self.budget is not None:
            self.budget.spilled_bytes += written

    def _merge(self, pieces: list[ArrayDict]) -> ArrayDict:
        joined = _concat(pieces, None)
        assert self.plan.merge is not None
        return self._aggregate(joined, self.plan.merge)

    # -- result -----------------------------------------------------------

    def finish(self, context: ExecutionContext) -> ArrayDict:
        try:
            if self.parts is None:
                result = self._finish_held([p.arrays for p in self.pending])
            else:
                self.parts.close()
                pieces = [
                    piece
                    for i in range(PARTS)
                    for piece in self._finish_part(self.parts, i)
                ]
                result = _concat(pieces, None)
        finally:
            self.pending = []
            self._free()
        return self._shape(result, context)

    def _finish_held(self, pieces: list[ArrayDict]) -> ArrayDict:
        plan = self.plan
        if plan.merge is None:
            joined = _concat(pieces, None)
            specs = list(plan.specs)
            if plan.first_row in joined:
                specs.append((plan.first_row, plan.first_row, "min"))
            return self._aggregate(joined, specs)
        if len(pieces) == 1 and self.n_partials <= 1:
            return pieces[0]
        return self._merge(pieces)

    def _finish_part(self, parts: _Partitions, i: int) -> Iterator[ArrayDict]:
        size = parts.sizes[i]
        if size == 0:
            return
        too_big = self.cap is not None and size > self.cap
        if too_big and parts.level < _MAX_LEVEL:
            # split again by the next bits of the hash, a piece at a time
            sub = _Partitions(
                parts.paths[i].parent, parts.keys, parts.level + 1, parts.paths[i].stem
            )
            for piece in parts.tables(i):
                sub.write(piece)
            parts.remove(i)
            sub.close()
            for j in range(PARTS):
                yield from self._finish_part(sub, j)
            return
        arrays = parts.read(i)
        parts.remove(i)
        if self.plan.merge is None:
            yield self._finish_held([arrays])
        else:
            yield self._merge([arrays])

    def _shape(self, result: ArrayDict, context: ExecutionContext) -> ArrayDict:
        """Groups in first-appearance order, each mean finished, the
        outputs in the operator's order."""
        plan = self.plan
        if plan.first_row in result and _rows(result):
            order = np.argsort(np.asarray(result[plan.first_row]), kind="stable")
            if not (order[1:] > order[:-1]).all():
                result = dict(take_all_columns(result, order, late=False))
        out: ArrayDict = {c: result[c] for c in plan.group_cols}
        for name, _, _ in plan.specs:
            if name in plan.means:
                s, c = plan.means[name]
                total = np.asarray(result[s], dtype=np.float64)
                count = np.asarray(result[c], dtype=np.float64)
                with np.errstate(invalid="ignore", divide="ignore"):
                    out[name] = total / count
            else:
                out[name] = result[plan.names.get(name, name)]
        for name, arr in list(out.items()):
            if isinstance(arr, pa.ChunkedArray) and arr.num_chunks == 1:
                out[name] = arr.chunk(0)
        if plan.group_cols:
            return self.node._place_group_keys(out, plan.group_cols, context)
        return out


def read_ahead(batches: Iterator[ArrayDict], depth: int = 2) -> Iterator[ArrayDict]:
    """``batches``, made on a thread of their own up to ``depth`` ahead of
    their use: the scan's decoding and the operators above it run while
    the group-by works on the batch before. Errors are raised here, in
    the order the batches came."""
    # ("batch", arrays), ("error", the exception) or ("done", None)
    queue: Queue[tuple[str, ArrayDict | BaseException | None]] = Queue(maxsize=depth)
    stop = threading.Event()

    def put(item: tuple[str, ArrayDict | BaseException | None]) -> bool:
        while not stop.is_set():
            try:
                queue.put(item, timeout=0.1)
            except Full:
                continue
            return True
        return False

    def produce() -> None:
        try:
            for batch in batches:
                if not put(("batch", batch)):
                    return
        except BaseException as error:  # handed to the consumer
            put(("error", error))
            return
        put(("done", None))

    # (the conversion ledger of a strict collect is a context variable)
    thread = threading.Thread(
        target=copy_context().run, args=(produce,), name="stream-read", daemon=True
    )
    thread.start()
    try:
        while True:
            kind, value = queue.get()
            if kind == "done":
                return
            if kind == "error":
                assert isinstance(value, BaseException)
                raise value
            yield value  # type: ignore[misc]
    finally:
        stop.set()
        thread.join()


def _gathered(batches: Iterable[ArrayDict], rows: int) -> Iterator[ArrayDict]:
    """``batches`` joined into pieces of about ``rows`` rows (a batch of
    most of that many is passed on alone, not joined to the next)."""
    group: list[ArrayDict] = []
    n = 0
    for b in batches:
        m = _rows(b)
        if m == 0:
            continue
        group.append(b)
        n += m
        if n >= rows * 3 // 4:
            yield _concat(group, None)
            group, n = [], 0
    if group:
        yield _concat(group, None)


def execute_streamed(
    node: PhysicalHashAggregate,
    group_cols: list[str],
    specs: list[AggSpec],
    context: ExecutionContext,
) -> ArrayDict:
    """The group-by ``node`` over its input's batches (see the module)."""
    rows = stream_rows(context.memory_budget, node.input.output_schema)
    source = _gathered(node.input.execute_batches(context), rows)
    first = next(source, None)
    schema = node.input.output_schema
    plan = None if first is None else _plan(node, group_cols, specs, first)
    if plan is None:
        # the in-memory group-by over the whole input
        rest = [] if first is None else [first, *source]
        whole = _concat(rest, schema)
        return dataclasses.replace(
            node, input=PrecomputedInput(arrays=whole, schema=schema)
        )._execute(context)
    state = _Streamed(node, plan, context)
    offset = 0
    for batch in _chain(first, source):
        state.add(batch, offset)
        offset += _rows(batch)
    return state.finish(context)


def _chain(first: ArrayDict | None, rest: Iterator[ArrayDict]) -> Iterator[ArrayDict]:
    if first is not None:
        yield first
    yield from rest


# =============================================================================
# Key hashes
# =============================================================================

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_NULL_HASH = np.uint64(0x5BD1E9955BD1E995)


def _mix(h: np.ndarray) -> np.ndarray:
    """splitmix64's finaliser, in place."""
    with np.errstate(over="ignore"):
        h ^= h >> np.uint64(30)
        h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(27)
        h *= np.uint64(0x94D049BB133111EB)
        h ^= h >> np.uint64(31)
    return h


def key_hashes(arrays: ArrayDict, keys: list[str]) -> np.ndarray:
    """A 64-bit hash of each row's group keys on which keys the group-by
    takes as one group are equal, whatever batch they came in (-0.0 and
    0.0, every NaN, every missing value)."""
    n = _rows(arrays)
    h = np.zeros(n, dtype=np.uint64)
    for k in keys:
        with np.errstate(over="ignore"):
            h = h * _GOLDEN + _column_hash(arrays[k], n)
    return _mix(h)


def _column_hash(arr: ArrayLike, n: int) -> np.ndarray:
    from pandas.core.util.hashing import hash_array

    if isinstance(arr, np.ndarray):
        kind = arr.dtype.kind
        if kind == "f":
            v = arr.astype(np.float64) + 0.0
            nan = np.isnan(v)
            v[nan] = 0.0
            out = hash_array(v, categorize=False)
            out[nan] = _NULL_HASH
            return out
        if kind in "mM":
            out = hash_array(arr.view(np.int64), categorize=False)
            out[np.isnat(arr)] = _NULL_HASH
            return out
        return hash_array(arr, categorize=False)
    if isinstance(arr, pa.ChunkedArray):
        arr = arr.combine_chunks() if arr.num_chunks != 1 else arr.chunk(0)
    t = arr.type
    nulls = arr.is_null().to_numpy(zero_copy_only=False) if arr.null_count else None
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        out = _text_hash(arr.fill_null("") if nulls is not None else arr, n)
    elif pa.types.is_integer(t) or pa.types.is_boolean(t) or pa.types.is_temporal(t):
        if pa.types.is_boolean(t):
            arr = arr.cast(pa.int8())
        elif not pa.types.is_integer(t):
            arr = arr.view(pa.int64()) if t.bit_width == 64 else arr.cast(pa.int64())
        v = arr.fill_null(0).to_numpy(zero_copy_only=False)
        out = hash_array(np.ascontiguousarray(v.astype(np.int64)), categorize=False)
    elif pa.types.is_floating(t):
        v = arr.cast(pa.float64()).fill_null(0.0).to_numpy(zero_copy_only=False)
        return _column_hash(np.where(nulls, np.nan, v) if nulls is not None else v, n)
    else:
        # decimals, binary and the rest: through their pandas values
        from pandas.lazy.backends.convert import array_to_pandas

        return hash_array(np.asarray(array_to_pandas(arr), dtype=object))
    if nulls is not None:
        out[nulls] = _NULL_HASH
    return out


def _text_hash(arr: pa.Array, n: int) -> np.ndarray:
    from pandas._libs.lazy_groupby import hash_string_col

    bufs = arr.buffers()
    wide = pa.types.is_large_string(arr.type)
    offsets = np.frombuffer(
        bufs[1], dtype=np.int64 if wide else np.int32, count=arr.offset + n + 1
    )[arr.offset :]
    offsets = np.ascontiguousarray(offsets.astype(np.int64, copy=False))
    data = (
        np.zeros(0, dtype=np.uint8)
        if bufs[2] is None
        else np.frombuffer(bufs[2], dtype=np.uint8)
    )
    acc = np.empty(n, dtype=np.uint64)
    acc2 = np.empty(n, dtype=np.uint64)
    hash_string_col(offsets, data, acc, acc2, True, 0, n)
    return acc
