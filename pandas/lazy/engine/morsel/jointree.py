"""
A chain of inner joins as morsel pipelines.

The chain's base tables form a tree (each join step attaches one table to
a table already in the chain). The largest table is the root: its rows
stream through one pipeline, morsel by morsel, that runs the table's own
filter and probes each neighbouring table's lookup, carrying only a
selection vector and one build-row vector per probed table. Every other
table is built the same way first, by its own pipeline, into a lookup
keyed on the column its parent probes with: a pipeline per table, each
depending on its children's.

No column is copied on the way. The result is what the whole-column chain
produces, as one row-index array per base (``CompositeJoin``), in an
unspecified row order: callers use it only where the order is not
observable.
"""

from __future__ import annotations

import itertools
import sys
from typing import (
    TYPE_CHECKING,
    Any,
    TypeAlias,
    cast,
)

import numpy as np

from pandas._libs import lazy_morsel as lm
from pandas.compat._optional import import_optional_dependency

from pandas.lazy import (
    cost,
    engine_entry,
)
from pandas.lazy.backends.array_eval import ArrayEvaluator
from pandas.lazy.backends.arrow.codes import (
    coded_test_column,
    column_codes,
    selection_table,
)
from pandas.lazy.backends.arrow.core import arrow_take
from pandas.lazy.backends.convert import selection_to_numpy
from pandas.lazy.backends.join_keys import (
    JoinKeys,
    as_i8,
    comparable,
    is_float_key,
    is_i64_key,
    is_number_key,
    joinable,
    key_packing,
    packed_keys,
    whole_keys,
)
from pandas.lazy.backends.numpy.join import (
    give_pos,
    join_pool,
)
from pandas.lazy.backends.types import is_index_col
from pandas.lazy.cost import get_morsel_size
from pandas.lazy.engine.morsel.project import (
    concat_pieces,
    plan_projection,
)
from pandas.lazy.engine.morsel.scheduler import (
    MorselPipeline,
    fork,
    on_worker,
    run_pipelines,
    worker_count,
)
from pandas.lazy.expr_props import (
    is_row_wise,
    split_conjuncts,
)
from pandas.lazy.ir import (
    Call,
    FieldRef,
)
from pandas.lazy.optimize.utils import collect_columns
from pandas.lazy.physical.join.composite import (
    CompositeJoin,
    SelectedArrays,
    selected_rows,
)
from pandas.lazy.physical.join.pairs import same_type
from pandas.lazy.physical.late import (
    raw_items,
    with_late,
)
from pandas.lazy.physical.range_mask import (
    datetime_value,
    int_bounds,
    is_number,
    literal_bound,
    pair_ranges,
    range_spec,
)
from pandas.lazy.threads import elementwise_pool

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Sequence,
    )

    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.engine.morsel.project import (
        PartialSums,
        ProjectionPlan,
    )
    from pandas.lazy.ir import IRNode
    from pandas.lazy.physical.base import ProjectionLevels
    from pandas.lazy.physical.groupby.totals import MorselTotals
    from pandas.lazy.physical.join.hash_join import PhysicalHashJoin
    from pandas.lazy.types import Schema

    # A test that no kernel runs: "expr", the condition, its columns, their types
    _ExprTest = tuple[str, IRNode, ArrayDict, Schema | None]


pa = import_optional_dependency("pyarrow")

# A chain whose largest table has fewer rows runs whole-column.
_MIN_ROWS = 100_000

# A build side whose keys span at most this many values is looked up through
# a position array whatever its size: the array is scratch that the next
# join reuses, and a probe of it is one load where a hash table's is a
# hash, a load and a compare.
_DENSE_MIN_SLOTS = 1 << 24

# A worker evaluates the projection once this many rows have come together
# out of its morsels (or the morsel size, if smaller).
_EVAL_MIN_ROWS = 32_768
# A worker evaluates its own leftover batch when it holds this many rows.
_FLUSH_MIN_ROWS = 8_192

# A morsel's tests and probes run as one kernel call (``lm.MorselProgram``)
# when they all have a kernel; off: a call per step, with the interpreter
# in between.
_COMPILED_MORSELS = True

_COMPARISONS = {
    "equal": 0,
    "not_equal": 1,
    "less": 2,
    "less_equal": 3,
    "greater": 4,
    "greater_equal": 5,
}

_I64_MIN = -(2**63)
_I64_MAX = 2**63 - 1


class Ineligible(Exception):
    """Raised mid-run by something only the data shows (a packed key that
    would overflow); the caller runs the whole-column chain instead."""


# ---------------------------------------------------------------------------
# Filters on a selection
# ---------------------------------------------------------------------------


def _bound_test(source: ArrayDict, part: IRNode) -> tuple[Any, ...] | None:
    """A one-sided comparison of a NumPy int64 / datetime64 / float64
    column with a literal, as a range test."""

    bound = literal_bound(part)
    if bound is None:
        return None
    name, is_lower, strict, value = bound
    arr = source.get(name)
    if not (isinstance(arr, np.ndarray) and arr.ndim == 1 and arr.flags.c_contiguous):
        return None
    if arr.dtype == np.int64 or arr.dtype.kind == "M":
        if arr.dtype.kind == "M":
            value = datetime_value(value, np.datetime_data(arr.dtype)[0])
            if value is None:
                return None
            vals = arr.view(np.int64)
            floor = _I64_MIN + 1  # NaT never passes
        else:
            vals = arr
            floor = _I64_MIN
        if is_lower:
            bounds = int_bounds((value, strict), (_I64_MAX, False))
        else:
            bounds = int_bounds((floor, False), (value, strict))
        if bounds is None:
            return None
        lo, hi = max(bounds[0], floor), bounds[1]
        if lo > hi:
            return ("empty",)
        return ("i8", vals, lo, hi)
    if arr.dtype == np.float64:
        if not is_number(value):
            return None
        as_float = float(value)
        if as_float != value:  # inexact int -> float, or NaN
            return None
        if is_lower:
            return ("f8", arr, as_float, np.inf, strict, False)
        return ("f8", arr, -np.inf, as_float, False, strict)
    return None


_RANK = {"empty": 0, "i8": 1, "f8": 1, "code": 2, "expr": 3}


def compile_tests(
    source: ArrayDict, irs: list[IRNode], schema: Schema | None
) -> list[Any] | None:
    """The filters ``irs`` (all must hold) as tests a morsel can run on its
    selection, cheapest first; None when some conjunct needs whole columns
    (a non-row-wise expression, a string column without codes)."""

    parts = pair_ranges([c for ir in irs for c in split_conjuncts(ir)])
    tests: list[Any] = []
    for part in parts:
        spec = range_spec(source, part)
        if spec is not None:
            tests.append(("empty",) if spec[0] == "empty" else spec)
            continue
        spec = _bound_test(source, part)
        if spec is not None:
            tests.append(spec)
            continue
        name = coded_test_column(part)
        if name is not None and column_codes(source.get(name)) is not None:
            got = ArrayEvaluator(source, schema=schema)._coded_test(part)
            if got is None:
                return None
            table = selection_table(got[1], got[0])
            if table is None:
                return None
            tests.append(
                ("code", got[0].codes, np.ascontiguousarray(table).view(np.uint8))
            )
            continue
        if not is_row_wise(part):
            return None
        names: set[str] = set()
        collect_columns(part, names)
        columns = {}
        for name in names:
            arr = source.get(name)
            if not (isinstance(arr, np.ndarray) and arr.ndim == 1):
                return None
            columns[name] = arr
        if not columns:
            return None
        tests.append(("expr", part, columns, schema))
    tests.sort(key=lambda t: _RANK[t[0]])
    return tests


def _run_test(
    test: tuple[Any, ...], sel: np.ndarray | None, lo: int, n: int, out: np.ndarray
) -> int:
    """Apply one test to the live rows; the survivors go to ``out``."""
    kind = test[0]
    if kind == "i8":
        return lm.range_sel_i8(test[1], sel, lo, n, test[2], test[3], out)
    if kind == "f8":
        a, b, a_strict, b_strict = test[2:]
        return lm.range_sel_f8(test[1], sel, lo, n, a, b, a_strict, b_strict, out)
    if kind == "code":
        return lm.code_sel(test[1], test[2], sel, lo, n, out)
    if kind == "empty":
        return 0

    mask = np.ascontiguousarray(_expr_mask(test, sel, lo, n), dtype=bool)
    return lm.mask_sel(mask.view(np.uint8), sel, lo, n, out)


def _expr_mask(test: _ExprTest, sel: np.ndarray | None, lo: int, n: int) -> np.ndarray:
    """Which of the live rows pass a test that no kernel runs."""
    _, ir, columns, schema = test
    if sel is None:
        local = {c: a[lo : lo + n] for c, a in columns.items()}
    else:
        local = {c: a.take(sel[:n]) for c, a in columns.items()}
    return selection_to_numpy(ArrayEvaluator(local, schema=schema).evaluate(ir))


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------


# A build side whose keys are few for a long span (at least this many slots,
# and this many per key) skips clearing the position array
# (``sparse_build``): clearing 24 MB costs more than scattering 100K keys
# into it. A probe then pays one more load, of the build key, per hit.
_SPARSE_MIN_SPAN = 1 << 20
_SPARSE_MIN_SPAN_PER_ROW = 8

# Position arrays this long are filled by several threads.
_PARALLEL_BUILD_MIN_SLOTS = 1 << 20


def _dense_build(keys: np.ndarray, kmin: int, pos: np.ndarray) -> bool:
    """``pos[key - kmin] = row`` (-1 = absent); False on a repeated key.
    A long array is filled by slot range on the join pool: clearing it
    costs more than scattering a short build side into it."""
    from pandas._libs.lazy_join import dense_build_range_i8

    span = len(pos)
    n_threads = worker_count()
    if span < _PARALLEL_BUILD_MIN_SLOTS or n_threads == 1:
        return not dense_build_range_i8(keys, kmin, 0, span, pos)
    bounds = np.linspace(0, span, n_threads + 1).astype(np.int64)
    ranges = [(int(bounds[i]), int(bounds[i + 1])) for i in range(n_threads)]
    if on_worker():
        dups = fork(
            [
                lambda r=r: dense_build_range_i8(keys, kmin, r[0], r[1], pos)
                for r in ranges
            ]
        )
    else:
        dups = list(
            join_pool().map(
                lambda r: dense_build_range_i8(keys, kmin, r[0], r[1], pos), ranges
            )
        )
    return not any(dups)


# Membership tables over this many keys are built across the workers.
_PARALLEL_MEMBER_MIN_KEYS = 500_000

# Sparse builds of this many keys are shared by the workers.
_PARALLEL_SPARSE_MIN_KEYS = 50_000


def _sparse_build(keys: np.ndarray, kmin: int, pos: np.ndarray) -> bool:
    n_tasks = worker_count()
    if len(keys) < _PARALLEL_SPARSE_MIN_KEYS or n_tasks == 1:
        return lm.sparse_build(keys, kmin, pos)
    bounds = np.linspace(0, len(pos), n_tasks + 1).astype(np.int64)
    return all(
        fork(
            [
                lambda a=int(bounds[i]), b=int(bounds[i + 1]): lm.sparse_build(
                    keys, kmin, pos, a, b
                )
                for i in range(n_tasks)
            ]
        )
    )


# Hash tables of this many keys are built by several threads.
_PARALLEL_HASH_BUILD_MIN_KEYS = 100_000
# Keys from which a hash table takes one and a half slots a key, not two.
_LEAN_HASH_MIN_KEYS = 1 << 24
# The slot array is cut into regions of about this many slots (their keys
# and slots stay in a core's cache while it fills them), at least
# _HASH_REGIONS_PER_THREAD per thread.
_HASH_REGION_SLOTS = 1 << 15
_HASH_REGIONS_PER_THREAD = 4
_HASH_MAX_REGIONS = 1 << 14


def _run_tasks(tasks: list[Callable[..., Any]]) -> list[Any]:
    """Run zero-argument ``tasks`` side by side: on the scheduler's idle
    workers from inside a run, else on the join pool."""

    if len(tasks) < 2:
        return [task() for task in tasks]
    if on_worker():
        return fork(tasks)

    return list(join_pool().map(lambda task: task(), tasks))


def _hash_regions(n: int, n_threads: int) -> tuple[int, int]:
    """``(slots, regions)`` of a parallel hash build over ``n`` keys: a
    power of two at least twice ``n``, cut into a power of two of regions
    (at least _HASH_REGIONS_PER_THREAD a thread, about _HASH_REGION_SLOTS
    slots each). A table of many keys takes at least one and a half
    slots a key instead (_LEAN_HASH_MIN_KEYS): far beyond the caches
    either way, and TPC-H partsupp at SF-50 (40M keys) takes 1.1 GB
    rather than 2.1."""
    m = 8
    wanted = 2 * n if n < _LEAN_HASH_MIN_KEYS else n + n // 2
    while m < wanted:
        m <<= 1
    regions = 1
    while regions < _HASH_MAX_REGIONS and (
        regions < n_threads * _HASH_REGIONS_PER_THREAD
        or m // regions > _HASH_REGION_SLOTS
    ):
        regions <<= 1
    return m, min(regions, m)


def _rows_by_region(
    keys: np.ndarray, m: int, regions: int, n_threads: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(firsts, rows, listed)``: the rows of each key slot region listed
    together, region ``r`` at ``firsts[r]:firsts[r + 1]`` (each region in
    row order), with their keys' hashes."""
    from pandas._libs import lazy_join as lj

    n = len(keys)
    shift = (m // regions).bit_length() - 1
    mask = m - 1
    step = -(-n // n_threads)
    starts = list(range(0, n, step))
    counted = np.zeros((len(starts), regions), dtype=np.int64)
    _run_tasks(
        [
            lambda i=i, a=a: lj.region_counts(
                keys, a, min(n, a + step), mask, shift, counted[i]
            )
            for i, a in enumerate(starts)
        ]
    )
    firsts = np.zeros(regions + 1, dtype=np.int64)
    np.cumsum(counted.sum(axis=0), out=firsts[1:])
    # a region lists its rows chunk after chunk: in row order
    at = np.ascontiguousarray(firsts[None, :-1] + np.cumsum(counted, axis=0) - counted)
    rows = np.empty(n, dtype=np.int64)
    listed = np.empty(n, dtype=np.int64)
    _run_tasks(
        [
            lambda i=i, a=a: lj.region_scatter(
                keys, a, min(n, a + step), mask, shift, at[i], rows, listed
            )
            for i, a in enumerate(starts)
        ]
    )
    return firsts, rows, listed


def _region_spans(firsts: np.ndarray, share: int) -> list[tuple[int, int]]:
    """Runs of neighbouring regions holding about ``share`` rows each: one
    task's work."""
    regions = len(firsts) - 1
    cuts = [0]
    for r in range(1, regions):
        if firsts[r] - firsts[cuts[-1]] >= share:
            cuts.append(r)
    cuts.append(regions)
    return list(itertools.pairwise(cuts))


def _dense_limit(n: int) -> int:
    """The widest key span a lookup of ``n`` keys addresses directly: the
    usual cap, or more while its int32 positions still take less memory
    than the hash table would (16 bytes a slot, ``_hash_regions``).
    TPC-H orders at SF-50: 75M keys over a 300M span, 1.2 GB of positions
    against a 2.1 GB hash table (4.3 GB at two slots a key)."""
    from pandas.lazy.backends.numpy import join as nj

    limit = min(
        nj._DENSE_JOIN_MAX_SLOTS,
        max(_DENSE_MIN_SLOTS, nj._DENSE_JOIN_SLOTS_PER_ROW * n),
    )
    m, _ = _hash_regions(n, 1)
    return max(limit, min(2**31 - 1, 4 * m))


def lookup_bytes(n: int, span: int | None, member: bool = False) -> int:
    """The bytes a ``Lookup`` of ``n`` distinct keys over a range of ``span``
    values takes (None: not known, at least that of keys without gaps)."""
    if span is None:
        span = n
    if span <= _dense_limit(n):
        return span if member and _MEMBER_LOOKUPS else 4 * span
    slots, _ = _hash_regions(n, 1)
    return 16 * slots


def hash_build(
    keys: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """``build_join_table_i8(keys)`` across threads: ``(slots, counts,
    offsets, group_rows)``, the last three None for keys that do not
    repeat (a slot then holds its key's row)."""
    from pandas._libs import lazy_join as lj

    n = len(keys)
    n_threads = worker_count()
    if n < _PARALLEL_HASH_BUILD_MIN_KEYS or n_threads < 2:
        slots, _, counts, offsets, group_rows = lj.build_join_table_i8(keys)
        if len(counts) == n:
            return slots, None, None, None
        return slots, counts, offsets, group_rows
    m, regions = _hash_regions(n, n_threads)
    width = m // regions
    firsts, rows, listed = _rows_by_region(keys, m, regions, n_threads)
    spans = _region_spans(firsts, -(-n // (n_threads * _HASH_REGIONS_PER_THREAD)))

    slots = np.empty(2 * m, dtype=np.int64)
    spill = np.empty(n, dtype=np.int64)
    placed = np.empty(regions, dtype=np.int64)
    repeats = np.empty(regions, dtype=np.int64)
    spilled = np.empty(regions, dtype=np.int64)
    _run_tasks(
        [
            lambda a=a, b=b: lj.region_insert(
                listed,
                rows,
                firsts,
                a,
                b,
                width,
                slots,
                spill,
                placed,
                repeats,
                spilled,
            )
            for a, b in spans
        ]
    )
    with_spill = np.flatnonzero(spilled).tolist()
    n_groups = int(placed.sum())
    for r in with_spill:
        a = int(firsts[r])
        n_groups += lj.spill_insert(listed, rows, spill, a, a + int(spilled[r]), slots)
    if n_groups == n:
        return slots, None, None, None
    # keys repeat: number the groups, then list each group's rows
    bases = np.cumsum(placed) - placed
    gid = np.empty(n, dtype=np.int64)
    counts = np.empty(n_groups, dtype=np.int64)
    _run_tasks(
        [
            lambda a=a, b=b: lj.region_group(
                listed, firsts, a, b, width, bases, slots, gid, counts
            )
            for a, b in spans
        ]
    )
    base = int(placed.sum())
    for r in with_spill:
        a = int(firsts[r])
        base = lj.spill_group(
            listed, spill, a, a + int(spilled[r]), base, slots, gid, counts
        )
    offsets = np.empty(n_groups + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    cursor = offsets[:-1].copy()
    group_rows = np.empty(n, dtype=np.int64)
    _run_tasks(
        [
            lambda a=a, b=b: lj.region_fill(
                rows, gid, int(firsts[a]), int(firsts[b]), cursor, group_rows
            )
            for a, b in spans
        ]
    )
    return slots, counts, offsets, group_rows


# A build side nothing reads a column of is a filter on its keys: its lookup
# is a byte per key slot (``Lookup(member=True)``), a quarter of a position
# array to write and to probe.
_MEMBER_LOOKUPS = True


# Outputs this long are put together by several workers.
_PARALLEL_COLLECT_MIN_ROWS = 100_000


def _collect(
    parts: list[Any],
    tasks: list[Callable[..., Any]],
    through: np.ndarray | None = None,
    source: np.ndarray | None = None,
) -> np.ndarray:
    """The concatenation of ``parts`` (arrays, or ``(lo, hi)`` for a row
    range), each row mapped through the index array ``through`` when
    given; with ``source``, a range stands for that slice of ``source``
    and arrays are its values already.

    Small results are made here. A long one is returned unfilled and the
    callables that fill it are added to ``tasks``, so workers share the
    copying and the first touch of its pages."""
    sizes = [p[1] - p[0] if isinstance(p, tuple) else len(p) for p in parts]
    total = sum(sizes)
    given = through if through is not None else source
    out = np.empty(total, dtype=np.intp if given is None else given.dtype)
    n_tasks = worker_count() if total >= _PARALLEL_COLLECT_MIN_ROWS else 1

    # plain int64 copies go through a kernel that gives up the GIL
    fast = (
        through is None
        and out.dtype == np.int64
        and (given is None or given.flags.c_contiguous)
        and all(
            isinstance(p, tuple) or (p.dtype == np.int64 and p.flags.c_contiguous)
            for p in parts
        )
    )

    def fill(first: int, last: int, start: int) -> None:
        if fast:
            chunk = parts[first:last]
            if given is not None:
                chunk = [
                    given[p[0] : p[1]] if isinstance(p, tuple) else p for p in chunk
                ]
            lm.fill_parts(chunk, out, start)
            return
        for part, size in zip(parts[first:last], sizes[first:last], strict=True):
            dest = out[start : start + size]
            if isinstance(part, tuple):
                if given is None:
                    dest[:] = np.arange(part[0], part[1], dtype=np.intp)
                else:
                    dest[:] = given[part[0] : part[1]]
            elif through is None:
                dest[:] = part
            else:
                np.take(through, part, out=dest, mode="clip")
            start += size

    if n_tasks == 1:
        fill(0, len(parts), 0)
        return out
    target = -(-total // n_tasks)
    first = start = acc = 0
    for i, size in enumerate(sizes):
        acc += size
        if acc >= target or i == len(sizes) - 1:
            tasks.append(lambda a=first, b=i + 1, c=start: fill(a, b, c))
            first = i + 1
            start += acc
            acc = 0
    return out


# The default morsel grows with the thread count past this many threads
# (to half the default per thread). A morsel costs a fixed amount of Python
# between its kernel calls, and the threads take turns for the interpreter
# lock to run it: with 131K-row morsels TPC-H q7 at SF-10 took 83 ms on 4
# threads and 119 ms on 8; with 524K-row morsels 88 and 57 ms. A size set
# through the option is kept. Without the lock (a free-threaded Python) the
# small ones are better at 16 threads as well.
_MORSEL_GROWTH_THREADS = 4


def _morsel_rows() -> int:

    size = get_morsel_size()
    threads = worker_count()
    if (
        size == cost.MORSEL_SIZE
        and threads > _MORSEL_GROWTH_THREADS
        and getattr(sys, "_is_gil_enabled", lambda: True)()
    ):
        size = size * threads // 2
    return size


def _with_python_tests(rows: int) -> int:
    """The rows of a morsel whose tests are evaluated in Python as well: the threads
    wait for each other there (TPC-DS q48: 170 ms, with twice the rows 125)."""
    return rows * 2 if get_morsel_size() == cost.MORSEL_SIZE else rows


class Lookup:
    """Key -> build row(s) of one built table."""

    def __init__(self, keys: np.ndarray, member: bool = False) -> None:
        # ``member``: the probes only ask whether a key is present (they
        # get no build rows back)
        from pandas.lazy.backends.numpy import join as nj

        self.n = n = len(keys)
        self.kind = "empty"
        self.unique = True
        self._scratch = None
        if n == 0:
            return
        if keys.dtype == np.int64 and keys.flags.c_contiguous:
            kmin, kmax = lm.minmax_i8(keys)
        else:
            kmin, kmax = int(keys.min()), int(keys.max())
        kmin = int(kmin)
        span = int(kmax) - kmin + 1
        limit = _dense_limit(n)
        if member and _MEMBER_LOOKUPS and span <= limit:
            # one call: a byte per slot is a millisecond for 6M slots and
            # 1.3M keys, less than handing slot ranges to the workers costs
            table = np.empty(span, dtype=np.uint8)
            if not lm.member_build_range(keys, kmin, 0, span, table):
                self.kind = "member"
                self.table = table
                self.kmin = kmin
                return
            # a repeated key fans out: the general lookups count matches
        if span <= limit and n < 2**31 - 1:
            scratch = nj.take_pos(span)
            pos = scratch[:span]
            if span >= _SPARSE_MIN_SPAN and span >= _SPARSE_MIN_SPAN_PER_ROW * n:
                # few keys for the span: skip clearing the array
                if _sparse_build(keys, kmin, pos):
                    self.kind = "sparse"
                    self._scratch = scratch
                    self.pos = pos
                    self.kmin = kmin
                    self.keys = keys
                    return
            elif _dense_build(keys, kmin, pos):
                self.kind = "dense"
                self._scratch = scratch
                self.pos = pos
                self.kmin = kmin
                return
            nj.give_pos(scratch)
        slots, counts, offsets, group_rows = hash_build(keys)
        self.slots = slots
        if counts is None:
            self.kind = "unique"
            return
        self.kind = "multi"
        self.unique = False
        self.counts = counts
        self.offsets = offsets
        self.group_rows = group_rows

    @classmethod
    def member_of(cls, pieces: list[np.ndarray]) -> Lookup | None:
        """A membership lookup over the keys in ``pieces`` (contiguous
        int64 arrays), marked piece by piece so the keys are never put
        together; None when their span is too wide or a key repeats."""
        from pandas.lazy.backends.numpy import join as nj

        pieces = [p for p in pieces if len(p)]
        n = sum(len(p) for p in pieces)
        if not (n and _MEMBER_LOOKUPS):
            return None
        limit = min(
            nj._DENSE_JOIN_MAX_SLOTS,
            max(_DENSE_MIN_SLOTS, nj._DENSE_JOIN_SLOTS_PER_ROW * n),
        )
        threads = worker_count()
        if n >= _PARALLEL_MEMBER_MIN_KEYS and threads > 1:
            # a long table is cleared and marked by slot range across the
            # workers (q21 at SF-10: 7.3M order keys over a 60M span took
            # 20 ms on one thread)
            kmin, kmax = lm.pieces_bounds(pieces)
            span = kmax - kmin + 1
            if span > limit:
                return None
            table = np.empty(span, dtype=np.uint8)
            bounds = np.linspace(0, span, threads + 1).astype(np.int64)
            dups = _run_tasks(
                [
                    lambda i=i: lm.member_pieces_range(
                        pieces, kmin, int(bounds[i]), int(bounds[i + 1]), table
                    )
                    for i in range(threads)
                ]
            )
            if any(dups):
                return None
        else:
            built = lm.member_table(pieces, limit)
            if built is None:
                return None
            table, kmin = built
        self = cls.__new__(cls)
        self.n = n
        self.kind = "member"
        self.unique = True
        self._scratch = None
        self.table = table
        self.kmin = kmin
        return self

    def probe(
        self,
        keys: np.ndarray,
        sel: np.ndarray | None,
        lo: Any,
        n: int,
        out_sel: np.ndarray,
        out_pos: np.ndarray,
        out_right: np.ndarray,
    ) -> int:
        kind = self.kind
        if kind == "member":
            return lm.probe_member(
                keys, sel, lo, n, self.table, self.kmin, out_sel, out_pos
            )
        if kind == "dense":
            return lm.probe_dense(
                keys, sel, lo, n, self.pos, self.kmin, out_sel, out_pos, out_right
            )
        if kind == "sparse":
            return lm.probe_sparse(
                keys,
                sel,
                lo,
                n,
                self.pos,
                self.kmin,
                self.keys,
                out_sel,
                out_pos,
                out_right,
            )
        if kind == "unique":
            return lm.probe_unique(
                keys, sel, lo, n, self.slots, out_sel, out_pos, out_right
            )
        if kind == "multi":
            assert self.offsets is not None and self.group_rows is not None
            return lm.probe_multi(
                keys,
                sel,
                lo,
                n,
                self.slots,
                self.counts,
                self.offsets,
                self.group_rows,
                out_sel,
                out_pos,
                out_right,
            )
        return 0

    def matches(self, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The rows of ``keys`` (contiguous int64) that match, in order,
        and the build row of each match (a row's in the build's order)."""
        from pandas.lazy.backends.numpy.join import pairs_in_order

        if self.kind == "empty":
            none = np.empty(0, dtype=np.intp)
            return none, none

        def probe(lo: int, n: int, *out: np.ndarray) -> int:
            return self.probe(keys, None, lo, n, *out)

        per_row = 1.0 if self.unique else self.n / len(self.counts)
        return pairs_in_order(probe, len(keys), per_row)

    def release(self) -> None:
        if self._scratch is not None:
            give_pos(self._scratch)
            self._scratch = None
            del self.pos


# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------


class KeyLookup:
    """The one or two integer key columns of a table built once, for joins
    that probe it again and again in their rows' order
    (physical/join/side.py)."""

    def __init__(self, cols: list[np.ndarray], distinct: bool = False) -> None:
        # ``distinct``: the joins only ask whether a key is there
        from pandas import unique

        self.packing = None
        if len(cols) == 2:
            self.packing = key_packing(cols[0], cols[1])
            if self.packing is None:
                raise OverflowError("the two keys do not fit one int64")
        keys = self._one_key(cols)
        self.lookup = Lookup(unique(keys) if distinct else keys)
        # whether a probing row matches one row at most
        self.unique = self.lookup.unique
        # the rows, or distinct keys, that ``matches`` numbers
        self.n = self.lookup.n

    def _one_key(self, cols: list[np.ndarray]) -> np.ndarray:
        if self.packing is None:
            return as_i8(cols[0])
        return packed_keys(cols, self.packing)

    def matches(self, cols: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """``Lookup.matches`` of the probing table's key columns."""
        return self.lookup.matches(self._one_key(cols))

    def release(self) -> None:
        self.lookup.release()


class _Edge:
    """A probe of ``child``'s lookup with ``keys`` (one or two columns of
    the probing table)."""

    def __init__(self, child: TablePipeline, keys: list[_Keys]) -> None:
        self.child = child
        self.keys = keys
        self.seen = 0
        self.kept = 0
        # whether the matched build rows are kept: False when nothing above
        # reads a column of the child's side (the probe only filters)
        self.carry = True

    def rate(self) -> float:
        lookup = self.child.lookup
        assert lookup is not None
        if not lookup.unique:
            # fan-out probes decide the order of the output rows, so they
            # keep their planned order (after every filtering probe)
            # whatever their measured rate: the same query gives the same
            # row order, and the same float sums, on every run
            return 2.0
        if self.seen:
            return self.kept / self.seen
        return 1.0


# A probe known to keep at most this share of the rows runs before the tests that
# no kernel runs.
_SELECTIVE = 0.5


# One morsel whose projection is evaluated later, with others:
# (sequence number, rows, first row, selection, rows of each edge's side)
_Pending: TypeAlias = (
    "tuple[int, int, int, np.ndarray | None, list[tuple[_Edge, np.ndarray]]]"
)


class _State:
    """A worker's scratch buffers and its share of the sink."""

    def __init__(self, cap: int, n_edges: int = 0) -> None:
        self.pieces: list[Any] = []
        self.computed: list[Any] = []
        self.pending: list[_Pending] = []
        self.pending_rows = 0
        self.cap = 0
        self.n_edges = n_edges
        # for a compiled morsel: the order its probes run in, and what the
        # call reports back (see ``lm.MorselProgram.run``)
        self.order = np.arange(n_edges, dtype=np.int32)
        self.stats = np.empty(2 * n_edges + 1, dtype=np.int64)
        self.grow(cap)

    def grow(self, cap: int) -> None:
        self.cap = cap
        self.a = np.empty(cap, dtype=np.intp)
        self.b = np.empty(cap, dtype=np.intp)
        self.pos = np.empty(cap, dtype=np.intp)
        self.right = np.empty(cap, dtype=np.intp)
        self.keys = np.empty(cap, dtype=np.int64)
        # a compiled morsel's build rows, a row per probe
        self.refs = np.empty((self.n_edges, cap), dtype=np.intp)

    def other(self, buf: np.ndarray | None) -> np.ndarray:
        return self.b if buf is self.a else self.a


class TablePipeline(MorselPipeline):
    """One table of the join tree: scan, filter, probe the children, then
    collect the surviving rows (and, for a child, build its lookup)."""

    def __init__(
        self,
        base: int,
        data: ArrayDict,
        n_rows: int,
        rows: np.ndarray | None,
        tests: list[Any],
    ) -> None:
        self.base = base
        self.data = data
        self.rows = rows  # a selection resolved up front, or None
        self.tests = tests
        self.n_rows = n_rows if rows is None else len(rows)
        self.morsel_size = _morsel_rows()
        if any(test[0] == "expr" for test in tests):
            self.morsel_size = _with_python_tests(self.morsel_size)
        self.edges: list[_Edge] = []
        self.build_keys: list[np.ndarray] | None = None  # set on a child
        self.pack: tuple[int, int, int, int] | None = None
        self.lookup: Lookup | None = None
        # nothing above reads this table's columns (or those below it):
        # its lookup only answers whether a key is present
        self.member_only = False
        self.indices: dict[int, np.ndarray | None] = {}
        self.n_out = 0
        # the bases whose row indices the result reports (None: all)
        self.wanted: set[int] | None = None
        # a row-wise predicate over the joined columns, applied to each
        # morsel after its probes: (ir, schema, [(name, array, base)])
        self.post: tuple[Any, ...] | None = None
        # a projection whose computed outputs each morsel evaluates:
        # (ProjectionPlan, [(name, array, base)]); their pieces, in morsel
        # order, end up in ``projected``
        self.project: tuple[Any, ...] | None = None
        # (PartialSums, [(output name, local input or None if computed)]):
        # the projection's only reader is a sums-only aggregate
        self.partial: tuple[Any, ...] | None = None
        self.projected: dict[Any, Any] | None = None
        # (bases, radices): each row's place in the row order of the joins
        # as written is the number these bases' row indices spell in the
        # mixed radix; the reduced rows of ``partial`` carry it (_ROW_RANK)
        self.rank: tuple[Any, ...] | None = None
        # the children were run ahead of this pipeline (run_chain)
        self.children_done = False
        # (lm.MorselProgram or None, whether it applies ``post``), once the
        # first morsel has asked for it
        self._program: tuple[Any, bool] | None = None
        self._carrying: list[_Edge] = []

    @property
    def deps(self) -> tuple[TablePipeline, ...]:  # type: ignore[override]
        if self.children_done:
            return ()
        return tuple(e.child for e in self.edges)

    def estimate_rows(self) -> int:
        """About how many rows this pipeline will give, from a few short
        runs of rows spread over the table (its children are built)."""
        n = self.n_rows
        if n <= _PILOT_RUNS * _PILOT_RUN_ROWS:
            return n
        st = self.new_state()
        project, self.project = self.project, None
        try:
            step = n // _PILOT_RUNS
            for i in range(_PILOT_RUNS):
                lo = i * step
                self.run_morsel(st, i, lo, lo + _PILOT_RUN_ROWS)
        finally:
            self.project = project
        kept = sum((p[2] - p[1]) if p[3] is None else len(p[3]) for p in st.pieces)
        return int(kept * (n / (_PILOT_RUNS * _PILOT_RUN_ROWS)))

    def new_state(self) -> _State:
        return _State(self.morsel_size, len(self.edges))

    def _compile(self) -> tuple[lm.MorselProgram | None, bool]:
        """This pipeline's tests and probes as one kernel call per morsel:
        ``(program, whether it also applies post)``; the program is None
        when a step only runs in Python (a test that evaluates an
        expression). The children's lookups are built by now."""
        if not _COMPILED_MORSELS:
            return None, False
        prog = lm.MorselProgram()
        try:
            for test in self.tests:
                kind = test[0]
                if kind == "i8":
                    prog.add_range_i8(test[1], test[2], test[3])
                elif kind == "f8":
                    prog.add_range_f8(test[1], test[2], test[3], test[4], test[5])
                elif kind == "code":
                    prog.add_code(test[1], test[2])
                elif kind == "empty":
                    prog.add_empty()
                else:
                    return None, False
            for edge in self.edges:
                lookup = edge.child.lookup
                assert lookup is not None
                pack = edge.child.pack
                k1 = edge.keys[0]
                k2 = edge.keys[1] if pack is not None else None
                kind = lookup.kind
                if kind == "member":
                    if edge.carry:
                        return None, False
                    prog.add_probe_member(
                        k1, k2, pack, False, lookup.table, lookup.kmin
                    )
                elif kind == "dense":
                    prog.add_probe_dense(
                        k1, k2, pack, edge.carry, lookup.pos, lookup.kmin
                    )
                elif kind == "sparse":
                    prog.add_probe_sparse(
                        k1, k2, pack, edge.carry, lookup.pos, lookup.kmin, lookup.keys
                    )
                elif kind == "unique":
                    prog.add_probe_unique(k1, k2, pack, edge.carry, lookup.slots)
                elif kind == "multi":
                    assert lookup.offsets is not None
                    assert lookup.group_rows is not None
                    prog.add_probe_multi(
                        k1,
                        k2,
                        pack,
                        edge.carry,
                        lookup.slots,
                        lookup.counts,
                        lookup.offsets,
                        lookup.group_rows,
                    )
                else:
                    prog.add_probe_empty(k1, k2, pack, edge.carry)
            self._carrying = [edge for edge in self.edges if edge.carry]
            return prog, self._compile_post(prog)
        except (TypeError, ValueError):
            # an array the kernels do not take as it is, or too many steps
            return None, False

    def _compile_post(self, prog: Any) -> bool:
        """Add ``post`` to ``prog`` when it compares two int64 columns."""
        if self.post is None:
            return False
        ir, _, columns = self.post
        if not isinstance(ir, Call):
            return False
        compare = _COMPARISONS.get(ir.function)
        if compare is None or len(ir.args) != 2 or ir.kwargs:
            return False
        by_name = {name: (arr, base) for name, arr, base in columns}
        sides: list[tuple[Any, int, Any]] = []
        for arg in ir.args:
            if not isinstance(arg, FieldRef):
                return False
            arr, base = by_name[arg.name]
            if arr.dtype != np.int64 or not arr.flags.c_contiguous:
                return False
            if base == self.base:
                sides.append((arr, -1, None))
                continue
            for i, edge in enumerate(self.edges):
                if base in edge.child.indices:
                    if not edge.carry:
                        return False
                    sides.append((arr, i, edge.child.indices[base]))
                    break
            else:
                return False
        (left, left_probe, left_below), (right, right_probe, right_below) = sides
        prog.set_post(
            compare, left, left_probe, left_below, right, right_probe, right_below
        )
        return True

    def _run_compiled(
        self, prog: Any, st: _State, lo: int, hi: int
    ) -> tuple[int, np.ndarray | None, None, list[tuple[_Edge, np.ndarray]]]:
        """The morsel through ``prog``: ``(rows left, sel, buf, refs)`` as
        the steps of ``_run_steps`` leave them."""
        edges = self.edges
        n_edges = len(edges)
        if n_edges > 1:
            st.order[:] = sorted(range(n_edges), key=lambda i: edges[i].rate())
        if hi - lo > st.cap:
            st.grow(hi - lo)
        rows = None if self.rows is None else self.rows[lo:hi]
        while True:
            n = prog.run(
                rows,
                lo,
                hi,
                st.order,
                st.a,
                st.b,
                st.pos,
                st.right,
                st.keys,
                st.refs,
                st.stats,
            )
            if n >= 0:
                break
            st.grow(-n)  # a fan-out probe's output: run the morsel again
        stats = st.stats
        for i, edge in enumerate(edges):
            seen = int(stats[2 * i])
            if seen >= 0:
                edge.seen += seen
                edge.kept += int(stats[2 * i + 1])
        if n == 0:
            return 0, None, None, []
        where = int(stats[2 * n_edges])
        # the surviving rows and the build rows leave the scratch buffers
        # in one more call (a copy each would be a release of the GIL each)
        scratch = None if where < 2 else (st.a if where == 2 else st.b)
        kept, built = prog.results(n, scratch, st.refs)
        refs = list(zip(self._carrying, built, strict=True))
        if where == 0:
            return n, None, None, refs
        if where == 1:
            return n, rows, None, refs
        # ``kept`` is the morsel's own array: nothing left in scratch
        return n, kept, None, refs

    def _run_steps(
        self, st: _State, lo: int, hi: int
    ) -> tuple[
        int, np.ndarray | None, np.ndarray | None, list[tuple[_Edge, np.ndarray]]
    ]:
        """The morsel's tests and probes, a kernel call each: ``(rows
        left, sel, buf, refs)``. ``sel`` holds the surviving rows (None:
        every row of the range), ``buf`` is the scratch buffer it lives in
        (None: not scratch), ``refs`` the build rows per carrying edge."""
        n = hi - lo
        sel = None if self.rows is None else self.rows[lo:hi]
        buf = None  # the scratch buffer ``sel`` lives in, if any
        edges = self.edges
        if len(edges) > 1:
            edges = sorted(edges, key=_Edge.rate)
        tests, late = self.tests, []
        if edges and edges[0].rate() <= _SELECTIVE:
            # tests that no kernel runs cost more than a probe
            late = [test for test in tests if test[0] == "expr"]
            tests = [test for test in tests if test[0] != "expr"]
        for test in tests:
            out = st.other(buf)
            n = _run_test(test, sel, lo, n, out)
            sel = buf = out
            if n == 0:
                break
        refs: list[tuple[_Edge, np.ndarray]] = []
        if n and edges:
            for edge in edges:
                if late and edge.rate() > _SELECTIVE:
                    n, sel, buf, refs = self._run_late(late, sel, buf, lo, n, refs)
                    late = []
                    if n == 0:
                        break
                lookup = edge.child.lookup
                assert lookup is not None
                if n > st.cap:
                    st.grow(n)
                    buf = None
                out = st.other(buf)
                packed = edge.child.pack
                while True:
                    if packed is not None:
                        k1, k2 = edge.keys
                        if isinstance(k1, lm.StoredKeys):
                            # (``right`` is free until the probe)
                            k1.load(sel, lo, n, st.keys)
                            cast("lm.StoredKeys", k2).load(sel, lo, n, st.right)
                            lm.pack2(st.keys, st.right, None, 0, n, *packed, st.keys)
                        else:
                            lm.pack2(
                                k1, cast("np.ndarray", k2), sel, lo, n, *packed, st.keys
                            )
                        m = lookup.probe(st.keys, None, 0, n, out, st.pos, st.right)
                    elif isinstance(edge.keys[0], lm.StoredKeys):
                        edge.keys[0].load(sel, lo, n, st.keys)
                        m = lookup.probe(st.keys, None, 0, n, out, st.pos, st.right)
                    else:
                        m = lookup.probe(
                            edge.keys[0], sel, lo, n, out, st.pos, st.right
                        )
                    if m >= 0:
                        break
                    st.grow(-m)  # ``sel`` keeps its old buffer alive
                    buf = None
                    out = st.a
                edge.seen += n
                edge.kept += m
                if not (lookup.unique and m == n):
                    pos = st.pos[:m]
                    if packed is not None or isinstance(edge.keys[0], lm.StoredKeys):
                        # the probe saw local keys: map back to rows
                        if sel is None:
                            np.add(pos, lo, out=out[:m])
                        else:
                            np.take(sel[:n], pos, out=out[:m])
                    sel = buf = out
                    refs = [(e, r.take(pos)) for e, r in refs]
                if edge.carry:
                    refs.append((edge, st.right[:m].copy()))
                n = m
                if n == 0:
                    break
        if n and late:
            n, sel, buf, refs = self._run_late(late, sel, buf, lo, n, refs)
        return n, sel, buf, refs

    def _run_late(
        self,
        tests: list[_ExprTest],
        sel: np.ndarray | None,
        buf: np.ndarray | None,
        lo: int,
        n: int,
        refs: list[tuple[_Edge, np.ndarray]],
    ) -> tuple[
        int, np.ndarray | None, np.ndarray | None, list[tuple[_Edge, np.ndarray]]
    ]:
        """``_run_steps`` of tests that come after a probe."""
        for test in tests:
            keep = np.flatnonzero(_expr_mask(test, sel, lo, n))
            if len(keep) == n:
                continue
            n = len(keep)
            sel = keep + lo if sel is None else sel.take(keep)
            buf = None  # (a new array, not scratch)
            refs = [(e, r.take(keep)) for e, r in refs]
            if n == 0:
                break
        return n, sel, buf, refs

    def run_morsel(self, st: _State, seq: int, lo: int, hi: int) -> None:
        program = self._program
        if program is None:
            # the workers may each compile it once: the programs are equal
            program = self._program = self._compile()
        prog, post_done = program
        if prog is not None:
            n, sel, buf, refs = self._run_compiled(prog, st, lo, hi)
        else:
            n, sel, buf, refs = self._run_steps(st, lo, hi)
        if n and self.post is not None and not post_done:
            keep = self._post_rows(sel, lo, n, refs)
            if len(keep) < n:
                n = len(keep)
                sel = keep + lo if sel is None else sel.take(keep)
                buf = None  # a fresh array, not scratch
                refs = [(e, r.take(keep)) for e, r in refs]
        if n == 0:
            return
        if sel is None:
            kept = None
            st.pieces.append((seq, lo, hi, None, refs, None))
        else:
            kept = sel[:n]
            # a child's build keys are gathered here, while the morsel's
            # rows are in the cache, not by one thread at the end
            keys = None
            if self.build_keys is not None:
                keys = [k.take(kept) for k in self.build_keys]
            if buf is not None:
                kept = kept.copy()  # out of the worker's scratch buffer
            st.pieces.append((seq, lo, hi, kept, refs, keys))
        if self.project is not None:
            # the projection runs once enough rows have come together: a
            # morsel a selective join left a few rows of would pay an
            # evaluation's fixed cost for them, and a string of short calls
            # that each give up the GIL
            st.pending.append((seq, n, lo, kept, refs))
            st.pending_rows += n
            if st.pending_rows >= min(_EVAL_MIN_ROWS, self.morsel_size):
                self._evaluate(st.pending, st.computed)
                st.pending = []
                st.pending_rows = 0

    def _local_columns(
        self,
        columns: list[tuple[str, np.ndarray, int]],
        sel: np.ndarray | None,
        lo: int,
        n: int,
        refs: list[tuple[_Edge, np.ndarray]],
    ) -> ArrayDict:
        """The joined columns ``columns`` at the morsel's live rows."""
        local = {}
        rows: dict[int, Any] = {}
        for name, arr, base in columns:
            idx = rows.get(base, rows)
            if idx is rows:
                if base == self.base:
                    idx = None if sel is None else sel[:n]
                else:
                    for edge, ref in refs:
                        if base in edge.child.indices:
                            below = edge.child.indices[base]
                            idx = ref if below is None else below.take(ref)
                            break
                rows[base] = idx
            if idx is None:
                local[name] = arr[lo : lo + n]
            elif isinstance(arr, np.ndarray):
                local[name] = arr.take(idx)
            else:
                local[name] = arrow_take(arr, idx)
        return local

    def _post_rows(
        self,
        sel: np.ndarray | None,
        lo: int,
        n: int,
        refs: list[tuple[_Edge, np.ndarray]],
    ) -> np.ndarray:
        """Places, among the ``n`` live rows, of those ``post`` keeps."""

        assert self.post is not None
        ir, schema, columns = self.post
        local = self._local_columns(columns, sel, lo, n, refs)
        mask = selection_to_numpy(ArrayEvaluator(local, schema=schema).evaluate(ir))
        return np.flatnonzero(mask)

    def flush(self, st: _State) -> None:
        # a few leftover rows per worker are cheaper evaluated together in
        # ``finalize`` than in several short evaluations side by side
        if st.pending_rows >= _FLUSH_MIN_ROWS:
            pending = st.pending
            st.pending = []
            st.pending_rows = 0
            self._evaluate(pending, st.computed)

    def finalize(self, states: list[_State]) -> None:
        tasks: list[Callable[..., Any]] = []
        pieces = sorted((p for st in states for p in st.pieces), key=lambda p: p[0])
        identity = self.rows is None and all(p[3] is None for p in pieces)
        total = sum((p[2] - p[1]) if p[3] is None else len(p[3]) for p in pieces)
        self.n_out = total
        wanted = self.wanted
        indices: dict[int, np.ndarray | None] = {}
        whole = identity and total == self.n_rows
        if wanted is None or self.base in wanted:
            if whole:
                own = None
            elif not pieces:
                own = np.empty(0, dtype=np.intp)
            else:
                own = _collect(
                    [(p[1], p[2]) if p[3] is None else p[3] for p in pieces], tasks
                )
            indices[self.base] = own
        for edge in self.edges:
            if not edge.carry:
                continue
            below = {
                b: idx
                for b, idx in edge.child.indices.items()
                if wanted is None or b in wanted
            }
            if not below:
                continue
            parts = [r for p in pieces for e, r in p[4] if e is edge]
            ref = None
            for b, idx in below.items():
                if idx is not None:
                    indices[b] = _collect(parts, tasks, through=idx)
                else:
                    if ref is None:
                        ref = _collect(parts, tasks)
                    indices[b] = ref
        self.indices = indices
        if self.project is not None:
            tasks.extend(self._concat_computed(states))
        cols = None
        member = None
        if self.member_only and self.build_keys is not None and pieces and not whole:
            if len(self.build_keys) == 1:
                key = self.build_keys[0]
                member = [key[p[1] : p[2]] if p[5] is None else p[5][0] for p in pieces]
        if member is not None and not all(
            m.dtype == np.int64 and m.flags.c_contiguous for m in member
        ):
            member = None
        if self.build_keys is not None and not whole and pieces and member is None:
            cols = [
                _collect(
                    [(p[1], p[2]) if p[5] is None else p[5][i] for p in pieces],
                    tasks,
                    source=k,
                )
                for i, k in enumerate(self.build_keys)
            ]
        fork(tasks)
        if member is not None:
            # a filter on the keys: marked piece by piece
            self.lookup = Lookup.member_of(member)
            if self.lookup is not None:
                return
            cols = [np.concatenate(member)]
        if self.build_keys is not None:
            self._build(whole, pieces, cols)

    def _evaluate(
        self, pending: list[_Pending], out: list[tuple[int, ArrayDict]]
    ) -> None:
        """Evaluate the projection over the morsels ``pending`` (``(seq,
        rows, lo, sel, refs)``) at once; append each morsel's share of the
        result to ``out`` as ``(seq, columns)``."""
        if not pending:
            return
        assert self.project is not None
        plan, columns = self.project
        total = sum(p[1] for p in pending)
        local = {}
        rows: dict[int, Any] = {}
        for name, arr, base in columns:
            idx = rows.get(base, rows)
            if idx is rows:
                idx = rows[base] = self._pending_rows(base, pending)
            if isinstance(idx, slice):
                local[name] = arr[idx]
            elif isinstance(arr, np.ndarray):
                local[name] = arr.take(idx)
            else:
                local[name] = arrow_take(arr, idx)
        partial = self.partial
        ranked = partial is not None and self.rank is not None
        if partial is not None:
            # the aggregate above reads only its keys and summed columns
            result = _partial_columns(plan, partial[1], local, total)
            if ranked:
                result[_ROW_RANK] = self._ranks(pending, total)
        else:
            result = plan.evaluate(local, total)
        if partial is None and len(pending) == 1:
            out.append((pending[0][0], result))
            return
        start = 0
        for seq, n, _, _, _ in pending:
            if len(pending) == 1:
                share = result
            else:
                share = {name: arr[start : start + n] for name, arr in result.items()}
            if partial is not None:
                spec = partial[0]
                reduced = spec.reduced(share, n, share[_ROW_RANK] if ranked else None)
                if reduced is not None:
                    share, first = reduced
                    if ranked:
                        # a group's rows stand where its first row stood
                        share[_ROW_RANK] = first
            out.append((seq, share))
            start += n

    def _ranks(self, pending: list[_Pending], total: int) -> np.ndarray:
        """The rank (see ``rank``) of each live row of ``pending``."""
        assert self.rank is not None
        bases, radices = self.rank
        rank = np.zeros(total, dtype=np.int64)
        for base, radix in zip(bases, radices, strict=True):
            rows = self._pending_rows(base, pending)
            if isinstance(rows, slice):
                rows = np.arange(rows.start, rows.stop, dtype=np.int64)
            if radix != 1:
                rank *= radix
            rank += rows
        return rank

    def _pending_rows(self, base: int, pending: list[_Pending]) -> np.ndarray | slice:
        """The rows of ``base`` behind the live rows of ``pending``'s
        morsels: an index array, or a slice for one untouched morsel."""
        parts = []
        for _, n, lo, sel, refs in pending:
            if base == self.base:
                if sel is not None:
                    parts.append(sel)
                elif len(pending) == 1:
                    return slice(lo, lo + n)
                else:
                    parts.append(np.arange(lo, lo + n, dtype=np.intp))
                continue
            for edge, ref in refs:
                if base in edge.child.indices:
                    below = edge.child.indices[base]
                    parts.append(ref if below is None else below.take(ref))
                    break
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def _concat_computed(self, states: list[_State]) -> list[Callable[..., Any]]:

        assert self.project is not None
        plan, columns = self.project
        done = [c for st in states for c in st.computed]
        self._evaluate([p for st in states for p in st.pending], done)
        done.sort(key=lambda c: c[0])
        if not done:
            # no row survived: typed empty columns
            local = {name: arr[:0] for name, arr, _ in columns}
            if self.partial is None:
                result = plan.evaluate(local, 0)
            else:
                result = _partial_columns(plan, self.partial[1], local, 0)
                if self.rank is not None:
                    result[_ROW_RANK] = np.empty(0, dtype=np.int64)
                if not self.partial[0].keys:
                    # (sums of no rows)
                    result, _ = self.partial[0].reduced(result, 0, None)
            done = [(0, result)]
        self.projected = projected = {}

        def column(name: str) -> None:
            projected[name] = concat_pieces([c[1][name] for c in done])

        names = plan.computed
        if self.partial is not None:
            names = list(done[0][1])
        return [lambda name=name: column(name) for name in names]

    def _build(
        self, whole: bool, pieces: list[Any], cols: list[np.ndarray] | None
    ) -> None:
        assert self.build_keys is not None
        if whole:
            cols = self.build_keys
        elif not pieces:
            cols = [k[:0] for k in self.build_keys]
        assert cols is not None
        if len(cols) == 1:
            self.lookup = Lookup(
                np.ascontiguousarray(cols[0], dtype=np.int64), self.member_only
            )
            return
        packing = key_packing(*cols)
        if packing is None:
            raise Ineligible
        self.pack = packing
        self.lookup = Lookup(packed_keys(cols, packing), self.member_only)

    def release(self) -> None:
        if self.lookup is not None:
            self.lookup.release()
        for edge in self.edges:
            edge.child.release()


# ---------------------------------------------------------------------------
# Planning a chain
# ---------------------------------------------------------------------------


def plan_chain(
    steps: tuple[PhysicalHashJoin, ...],
    base_arrays: list[Any],
    root: int | None = None,
    batches: bool = False,
) -> tuple[Any, ...] | None:
    """The join tree of a chain as ``(datas, col_map, links, root)``;
    None when a step cannot run here. ``links[i]`` joins base ``i + 1`` to
    an earlier base: ``(earlier base, its key columns, the new base's key
    columns)``, integers or text, or floats where there is one key
    (``_numbered_links``). The root is the largest base unless ``root`` names
    one. Keys that are floats are made integers by what they hold, so not with
    ``batches`` of the root."""

    datas = [
        with_late({n: a for n, a in raw_items(arrays) if not is_index_col(n)})
        for arrays in base_arrays
    ]
    sizes = []
    for data in datas:
        if not data:
            return None
        n = len(next(iter(dict.values(data))))
        if n == 0:
            return None
        sizes.append(n)
    col_map = dict.fromkeys(datas[0], 0)
    links = []
    for i, step in enumerate(steps, start=1):
        pairs = step.key_pairs()
        if step.how != "inner" or not pairs:
            return None
        right = datas[i]
        owners = set()
        left_keys, right_keys = [], []
        for ln, rn in pairs:
            owner = col_map.get(ln)
            if owner is None:
                return None
            la: Any = datas[owner].get(ln)
            ra: Any = right.get(rn)
            if la is None or ra is None or (ln == rn and not same_type(la, ra)):
                return None
            alone = len(pairs) == 1 and is_number_key(la) and is_number_key(ra)
            if not (batches or alone):
                la, ra = comparable(la, ra)
            if not joinable(la, ra) and (batches or not alone):
                return None
            owners.add(owner)
            left_keys.append(la)
            right_keys.append(ra)
        if len(owners) != 1:
            return None
        shared = {rn for ln, rn in pairs if ln == rn}
        if (set(col_map) & set(right)) - shared:
            return None
        for col in right:
            if col not in shared:
                col_map[col] = i
        links.append((owners.pop(), left_keys, right_keys))
    if root is None:
        root = max(range(len(sizes)), key=sizes.__getitem__)
        if sizes[root] < _MIN_ROWS:
            return None
    return datas, col_map, links, root


class NumberedLinks:
    """The keys of a chain's links as at most two integer columns
    (``JoinKeys``), kept while a table streams through the chain: the
    numbers of a table's keys serve every batch until the table changes."""

    def __init__(self) -> None:
        # by link: the keys numbered, and what the last lookup of others
        # among them gave
        self.made: dict[int, tuple[int, list[ArrayLike], JoinKeys]] = {}
        self.found: dict[int, tuple[int, list[ArrayLike], list[np.ndarray]]] = {}

    def drop(self, base: int) -> None:
        """Forget what came of the rows of table ``base``."""
        self.found = {k: v for k, v in self.found.items() if v[0] != base}
        for link in [k for k, v in self.made.items() if v[0] == base]:
            del self.made[link]
            self.found.pop(link, None)

    def numbered(
        self,
        link: int,
        child: int,
        own: list[ArrayLike],
        parent: int | None,
        other: list[ArrayLike],
    ) -> tuple[list[np.ndarray], Sequence[_Keys]]:
        """The key columns ``own`` of table ``child`` and ``other`` of the
        table ``parent`` that probes it (None: the root, new with every
        batch), as integers that are equal where the keys are. Those of the
        root are made as its rows are read, if they can."""
        made = self.made.get(link)
        if made is None or not _same(made[1], own):
            made = self.made[link] = (child, own, JoinKeys(own))
            self.found.pop(link, None)
        keys = made[2]
        if parent is None:
            return keys.cols, keys.in_place(other) or _found(keys, other)
        found = self.found.get(link)
        if found is None or not _same(found[1], other):
            found = self.found[link] = (parent, other, _found(keys, other))
        return keys.cols, found[2]


def _same(a: list[ArrayLike], b: list[ArrayLike]) -> bool:
    return all(x is y for x, y in zip(a, b, strict=True))


# A column of join keys: int64, or made for the rows of a morsel
_Keys: TypeAlias = "np.ndarray | lm.StoredKeys"
# A join step as in ``plan_chain``, with keys that the kernels take
_Link: TypeAlias = "tuple[int, Sequence[_Keys], Sequence[_Keys]]"


def _found(keys: JoinKeys, other: list[ArrayLike]) -> list[np.ndarray]:
    cols = keys.numbered(other)
    assert cols is not None, "plan_chain checked the kinds"
    return cols


def _numbered_links(
    links: list[tuple[int, list[ArrayLike], list[ArrayLike]]],
    root: int,
    numbers: NumberedLinks,
) -> list[_Link] | None:
    """The links with keys that the kernels take, one or two NumPy integer
    columns: other ones are numbered in the table that is probed, looked up
    from the one nearer the root (for the root as its rows are read). None if a key
    is integers on one side and fractions on the other."""
    out: list[_Link] = list(links)
    seen = {root}
    todo = [root]
    for here in todo:
        for i, (owner, left_keys, right_keys) in enumerate(links):
            if here not in (owner, i + 1) or {owner, i + 1} <= seen:
                continue
            child = i + 1 if here == owner else owner
            seen.add(child)
            todo.append(child)
            if len(left_keys) <= 2 and all(map(is_i64_key, left_keys + right_keys)):
                continue
            if not all(map(joinable, left_keys, right_keys)):
                # floats on one side or both
                pair = left_keys[0], right_keys[0]
                own = whole_keys(pair[here == owner])
                if own is None or here != root:
                    pair = comparable(*pair)
                    if not joinable(*pair):
                        return None
                    left_keys, right_keys = [pair[0]], [pair[1]]
                else:
                    held = JoinKeys([own])
                    probed = held.in_place([pair[here != owner]])
                    assert probed is not None
                    sides = probed, held.cols
                    out[i] = (owner, *(sides if here == owner else sides[::-1]))
                    continue
            parent = None if here == root else here
            own, other = right_keys, left_keys
            if here != owner:
                own, other = other, own
            made, found = numbers.numbered(i, child, own, parent, other)
            out[i] = (owner, *((found, made) if here == owner else (made, found)))
    return out


# A string key of the sums-only aggregate is coded when its table has at
# most this many rows: coding a column costs about 120 ns a row of its
# table, and the morsels cannot tell up front how many joined rows will
# use the codes (TPC-H q10's seven customer columns: 1.3 s at SF-10).
_PARTIAL_CODE_MAX_ROWS = 1 << 16

# The reduced rows' rank column (not a name a frame's column can have).
_ROW_RANK = "\0rank"

# Restoring the written order: a base found to hold each of its join keys
# once is left out of the rank (its row follows from an earlier base's).
# The check is made for bases up to _UNIQUE_CHECK_ROWS rows, and for larger
# ones (up to _UNIQUE_CHECK_MAX_ROWS) only when the rank would not fit.
_UNIQUE_CHECK_ROWS = 65_536
_UNIQUE_CHECK_MAX_ROWS = 2_000_000
_RANK_LIMIT = 2**62
# Putting rows back costs a sort of the result and scattered gathers after
# it (about 50 ns a row), which the join engine earns only on a result much
# shorter than the table it scans: 571K rows out of 6M lost 5 ms to the
# order-keeping joins, 6M out of 6M 80 ms; TPC-H q2's 159K out of 800K won
# 9 ms. The result's length is estimated from _PILOT_RUNS runs of
# _PILOT_RUN_ROWS rows before the scan starts.
_RESTORE_MAX_ROWS = 250_000
_RESTORE_MAX_FRACTION = 1 / 16
# A join of two tables alone: the most rows of the smaller, as a share of the larger
_LONE_MAX_BUILD = 1 / 16
_PILOT_RUNS = 32
_PILOT_RUN_ROWS = 256


def _keys_unique(keys: Sequence[_Keys]) -> bool:
    from pandas import (
        Index,
        MultiIndex,
    )

    columns = []
    for key in keys:
        if isinstance(key, lm.StoredKeys):
            out = np.empty(len(key), dtype=np.int64)
            key.load(None, 0, len(out), out)
            columns.append(out)
        else:
            columns.append(key)
    if len(columns) == 1:
        return bool(Index(columns[0]).is_unique)
    return bool(MultiIndex.from_arrays(columns).is_unique)


def _rank_plan(
    sizes: list[int], links: list[_Link]
) -> tuple[list[int], list[int] | None]:
    """How to number the result's rows in the order the joins as written
    give them (eager's): ``(bases, radices)``. That order is the bases'
    row indices compared base by base, in the order the bases are joined:
    an inner join keeps its left side's order and gives each left row its
    matches in the right side's order. A base whose join keys are unique
    adds nothing (one match, fixed by the earlier base it joins to).
    ``radices`` is None when the mixed-radix number does not fit an int64:
    the rows are then ordered by comparing the index columns themselves."""
    unique: dict[int, bool] = {}

    def is_unique(i: int) -> bool:
        if i not in unique:
            unique[i] = _keys_unique(links[i - 1][2])
        return unique[i]

    def product(bases: list[int]) -> int:
        total = 1
        for b in bases:
            total *= sizes[b]
        return total

    bases = [0] + [
        i
        for i in range(1, len(sizes))
        if not (sizes[i] <= _UNIQUE_CHECK_ROWS and is_unique(i))
    ]
    if product(bases) >= _RANK_LIMIT:
        for i in sorted(bases[1:], key=sizes.__getitem__):
            if sizes[i] > _UNIQUE_CHECK_MAX_ROWS:
                break
            if is_unique(i):
                bases.remove(i)
                if product(bases) < _RANK_LIMIT:
                    break
    if product(bases) >= _RANK_LIMIT:
        return bases, None
    return bases, [sizes[b] for b in bases]


# Sorting the ranks: below _RANK_SORT_PARALLEL_MIN_ROWS one sort; above,
# the ranks are split by value range into buckets of about
# _RANK_BUCKET_ROWS rows (at most _RANK_MAX_BUCKETS) and the buckets are
# sorted side by side.
_RANK_SORT_PARALLEL_MIN_ROWS = 32_768
_RANK_BUCKET_ROWS = 16_384
_RANK_MAX_BUCKETS = 1024
# With more columns to sort by than fit one number, up to this many buckets
# are made so that a bucket's band of ranks is narrow enough for one number
# to hold it and the remaining columns.
_RANK_MAX_NARROW_BUCKETS = 4096


def _stable_order(rank: np.ndarray) -> np.ndarray:
    """Stable argsort of ``rank``. Ranks seldom repeat, and NumPy's default
    sort is several times faster than its stable one where the CPU has a
    vector sort, so that one runs first and is kept when no rank repeats
    (then every sort gives the same order)."""
    order = np.argsort(rank)
    if lm.strictly_ascending_through(rank, order):
        return order
    return np.argsort(rank, kind="stable")


def _fuse(columns: list[np.ndarray], parallel: bool = True) -> np.ndarray | None:
    """One int64 per row that compares as ``columns`` do, left to right
    (each column counted from its smallest value); None when the number
    does not fit. Long columns are put together across threads
    (``parallel`` False from inside a pool task: it must not wait on the
    pool it runs on)."""
    lows = []
    radices = []
    total = 1
    for c in columns:
        lo, hi = lm.minmax_i8(c)
        lows.append(int(lo))
        radices.append(int(hi) - int(lo) + 1)
        total *= radices[-1]
    if total >= _RANK_LIMIT:
        return None
    n = len(columns[0])
    rank = np.empty(n, dtype=np.int64)

    def fill(a: int, b: int) -> None:
        out = rank[a:b]
        np.subtract(columns[0][a:b], lows[0], out=out)
        for c, lo, radix in zip(columns[1:], lows[1:], radices[1:], strict=True):
            if radix != 1:
                out *= radix
                out += c[a:b]
                out -= lo

    n_threads = worker_count()
    if not parallel or n < _RANK_SORT_PARALLEL_MIN_ROWS or n_threads < 2:
        fill(0, n)
    else:
        step = -(-n // n_threads)
        list(
            elementwise_pool().map(
                lambda a: fill(a, min(n, a + step)), range(0, n, step)
            )
        )
    return rank


def _order_within(
    rank: np.ndarray, pos: np.ndarray | None, rest: list[np.ndarray]
) -> np.ndarray:
    """Stable argsort of the rows ``pos`` by (``rank``, then the columns
    ``rest`` at ``pos``)."""
    if not rest:
        return _stable_order(rank)
    keys = [rank] + [c if pos is None else c.take(pos) for c in rest]
    fused = _fuse(keys, parallel=False)
    if fused is not None:
        return _stable_order(fused)
    return np.lexsort(keys[::-1])


def _rank_order(
    rank: np.ndarray, rest: list[Any] | tuple[Any, ...] = (), band: int | None = None
) -> np.ndarray:
    """Stable argsort by the int64 ``rank`` (then by the int64 columns
    ``rest``, left to right), across threads when long. ``band``: how many
    rank values a bucket may span for one number to hold it and ``rest``."""

    rest = list(rest)
    n = len(rank)
    n_threads = worker_count()
    if n < max(2, _RANK_SORT_PARALLEL_MIN_ROWS) or (n_threads < 2 and not rest):
        if n < 2:
            return np.arange(n, dtype=np.int64)
        return _order_within(rank, None, rest)
    lo, hi = lm.minmax_i8(rank)
    span = hi - lo
    want = min(_RANK_MAX_BUCKETS, max(n_threads, n // _RANK_BUCKET_ROWS))
    shift = max(0, span.bit_length() - (want - 1).bit_length())
    if band is not None and band >> shift == 0:
        narrow = max(0, band.bit_length() - 1)
        if (span >> narrow) < _RANK_MAX_NARROW_BUCKETS:
            shift = narrow
    n_buckets = (span >> shift) + 1
    pool = elementwise_pool()
    step = -(-n // n_threads)
    starts = list(range(0, n, step))
    counts = np.zeros((len(starts), n_buckets), dtype=np.int64)

    def count(i: int) -> None:
        a = starts[i]
        lm.rank_bucket_counts(rank, a, min(n, a + step), lo, shift, counts[i])

    list(pool.map(count, range(len(starts))))
    sizes = counts.sum(axis=0)
    firsts = np.cumsum(sizes) - sizes
    # a bucket holds its rows chunk after chunk: equal ranks stay in order
    at = np.ascontiguousarray(firsts[None, :] + np.cumsum(counts, axis=0) - counts)
    by_rank = np.empty(n, dtype=np.int64)
    by_pos = np.empty(n, dtype=np.int64)

    def scatter(i: int) -> None:
        a = starts[i]
        lm.rank_bucket_scatter(
            rank, a, min(n, a + step), lo, shift, at[i], by_rank, by_pos
        )

    list(pool.map(scatter, range(len(starts))))
    order = np.empty(n, dtype=np.int64)

    lows = np.empty(len(rest), dtype=np.int64)
    radices = np.empty(len(rest), dtype=np.int64)
    in_one = bool(rest)
    if rest:
        band = 1 << shift
        for i, c in enumerate(rest):
            c_lo, c_hi = lm.minmax_i8(c)
            band *= int(c_hi) - int(c_lo) + 1
            if band >= _RANK_LIMIT:
                in_one = False
                break
            lows[i] = c_lo
            radices[i] = int(c_hi) - int(c_lo) + 1
    firsts = np.ascontiguousarray(firsts, dtype=np.int64)
    sizes = np.ascontiguousarray(sizes, dtype=np.int64)

    def sort(first: int, last: int) -> None:
        if in_one:
            # one number per row holds its place in the bucket's band and
            # the remaining columns: a whole task in one call
            lm.rank_sort_buckets(
                by_rank, by_pos, firsts, sizes, first, last, rest, lows, radices, order
            )
            return
        for b in range(first, last):
            a = int(firsts[b])
            e = a + int(sizes[b])
            if e - a < 2:
                order[a:e] = by_pos[a:e]
                continue
            pos = by_pos[a:e]
            np.take(pos, _order_within(by_rank[a:e], pos, rest), out=order[a:e])

    # a task: neighbouring buckets of about _RANK_BUCKET_ROWS rows together
    tasks = []
    first = rows = 0
    for b in range(n_buckets):
        rows += int(sizes[b])
        if rows >= _RANK_BUCKET_ROWS or b == n_buckets - 1:
            tasks.append((rows, first, b + 1))
            first = b + 1
            rows = 0
    # longest first: a short one never waits behind them at the end
    tasks.sort(key=lambda t: -t[0])
    list(pool.map(lambda t: sort(t[1], t[2]), tasks))
    return order


def _columns_order(columns: list[np.ndarray]) -> np.ndarray:
    """Stable argsort of rows by int64 ``columns`` compared left to right,
    for columns whose joint number does not fit an int64: the leading
    columns that do fit make the rank the rows are split by, and each
    bucket (a narrow band of that rank) is sorted by the rest."""
    spans = []
    for c in columns:
        lo, hi = lm.minmax_i8(c)
        spans.append(int(hi) - int(lo) + 1)
    total = 1
    lead = 0
    for span in spans:
        total *= span
        if total >= _RANK_LIMIT:
            break
        lead += 1
    lead = max(lead, 1)
    rank: Any = _fuse(columns[:lead]) if lead > 1 else columns[0]
    rest_total = 1
    for span in spans[lead:]:
        rest_total *= span
    band = _RANK_LIMIT // rest_total
    return _rank_order(rank, columns[lead:], band if band > 1 else None)


def _restore_order(
    top: TablePipeline, bases: list[int], radices: list[int] | None, reduced: bool
) -> None:
    """Put ``top``'s result (row indices and projected columns) in the
    order of the joins as written."""
    if reduced:
        assert top.projected is not None
        rank = top.projected.pop(_ROW_RANK)
        n = len(rank)
    else:
        n = top.n_out
        columns = []
        for b in bases:
            idx = top.indices[b]
            if idx is None:
                idx = np.arange(n, dtype=np.int64)
            columns.append(np.ascontiguousarray(idx, dtype=np.int64))
        if radices is None:
            rank = None
        else:
            rank = np.zeros(n, dtype=np.int64)
            for idx, radix in zip(columns, radices, strict=True):
                if radix != 1:
                    rank *= radix
                rank += idx
    if n < 2:
        return
    if rank is None:
        order = _columns_order(columns)
        if lm.is_ascending_i8(order):
            return
    else:
        if lm.is_ascending_i8(rank):
            return
        order = _rank_order(rank)
    jobs: list[tuple[dict[Any, Any], int | str, ArrayLike]] = []
    for b, idx in top.indices.items():
        if idx is None:
            top.indices[b] = order
        else:
            jobs.append((top.indices, b, idx))
    if top.projected is not None:
        for name, arr in top.projected.items():
            jobs.append((top.projected, name, arr))
    taken: list[Any] = []

    def take(job: tuple[dict[int | str, np.ndarray], int | str, np.ndarray]) -> None:
        into, key, arr = job
        if isinstance(arr, np.ndarray):
            into[key] = arr.take(order)
        else:
            if not taken:
                taken.append(pa.array(order))
            into[key] = arr.take(taken[0])

    if n < _RANK_SORT_PARALLEL_MIN_ROWS or len(jobs) < 2 or worker_count() < 2:
        for job in jobs:
            take(job)
    else:
        if any(not isinstance(job[2], np.ndarray) for job in jobs):
            taken.append(pa.array(order))
        list(elementwise_pool().map(take, jobs))


def _source(arrays: ArrayDict) -> tuple[np.ndarray | None, list[Any]]:
    """A base's row selection as ``(rows resolved up front, tests to run
    per morsel)``."""

    if not isinstance(arrays, SelectedArrays):
        return None, []
    if arrays.pending and arrays.filters is not None:
        assert arrays.source is not None
        tests = compile_tests(arrays.source, arrays.filters, arrays.filter_schema)
        if tests is not None:
            return None, tests
    return selected_rows(arrays), []


def _mark_carried(pipeline: TablePipeline, wanted: set[int] | None) -> bool:
    """Set ``carry`` on every edge below ``pipeline``; True when its
    subtree holds a wanted base."""
    pipeline.wanted = wanted
    any_wanted = wanted is None or pipeline.base in wanted
    for edge in pipeline.edges:
        edge.carry = _mark_carried(edge.child, wanted)
        edge.child.member_only = not edge.carry
        any_wanted = any_wanted or edge.carry
    return any_wanted


def _post_filter(
    prefilter: Call | None,
    schema: Schema | None,
    datas: list[ArrayDict],
    col_map: dict[str, int],
) -> tuple[Call, Schema | None, list[Any]] | None:
    """``(predicate, schema, columns)`` for a row-wise predicate the top
    pipeline can test on its joined rows: every column it reads is a 1-D
    NumPy column of one of the bases. None otherwise."""
    if prefilter is None:
        return None

    cols: set[str] = set()
    collect_columns(prefilter, cols)
    if not cols or not cols <= set(col_map):
        return None
    columns = [(c, datas[col_map[c]][c], col_map[c]) for c in cols]
    if all(isinstance(a, np.ndarray) and a.ndim == 1 for _, a, _ in columns):
        return prefilter, schema, columns
    return None


def _partial_sources(
    plan: ProjectionPlan,
    partial: PartialSums | MorselTotals,
    datas: list[ArrayDict],
    col_map: dict[str, int],
    coded: tuple[str, ...],
    encode: Callable[..., Any] | None,
) -> tuple[list[tuple[str, str | None]], list[tuple[str, np.ndarray, int]], ArrayDict]:
    """Where the partial aggregate's key and summed columns come from.

    Returns ``(sources, extra, dictionaries)``: per aggregate column its
    name in the morsel (a computed output keeps its own name), the base
    columns the morsels must read besides the projection's inputs, and the
    dictionary of each string key that goes through as int codes."""
    sources = []
    extra: list[tuple[str, np.ndarray, int]] = []
    dictionaries: ArrayDict = {}
    for name in partial.columns:
        source = plan.passthrough.get(name)
        if source is not None:
            b = col_map[source]
            arr = datas[b][source]
            local = source
            if (
                source in coded
                and encode is not None
                and len(arr) <= _PARTIAL_CODE_MAX_ROWS
            ):
                res = encode(arr)
                if res is not None:
                    arr, dictionaries[source] = res
                    local = "\0codes:" + source
            extra.append((local, arr, b))
            source = local
        sources.append((name, source))
    return sources, extra, dictionaries


def _partial_columns(
    plan: ProjectionPlan,
    sources: list[tuple[str, str | None]],
    local: ArrayDict,
    n: int,
) -> ArrayDict:
    """The columns that the partial aggregate reads, for the ``n`` rows ``local``."""
    result = plan.evaluate(local, n)
    return {
        name: result[name] if source is None else local[source]
        for name, source in sources
    }


def _probing(keys: _Keys) -> _Keys:
    return keys if isinstance(keys, lm.StoredKeys) else as_i8(keys)


def _link_pipelines(
    base_arrays: list[ArrayDict],
    datas: list[ArrayDict],
    links: list[_Link],
    root: int,
    kept: KeptTables | None = None,
) -> TablePipeline:
    """One pipeline per base table, linked into the tree that probes
    outward from ``root``; returns the root's pipeline. With ``kept``
    holding the other tables' pipelines (built for an earlier batch of the
    root), only the root's is new: it probes their lookups."""
    neighbours: dict[int, list[Any]] = {b: [] for b in range(len(datas))}
    for i, (owner, left_keys, right_keys) in enumerate(links, start=1):
        neighbours[owner].append((i, left_keys, right_keys))
        neighbours[i].append((owner, right_keys, left_keys))
    if kept is not None and kept.pipelines is not None:
        rows, tests = _source(base_arrays[root])
        n = len(next(iter(dict.values(datas[root]))))
        top = TablePipeline(root, datas[root], n, rows, tests)
        for child, parent_keys, child_keys in neighbours[root]:
            if child in kept.stale:
                # the table's new rows, probing the kept tables below it
                below = [e.child for e in kept.pipelines[child].edges]
                rows, tests = _source(base_arrays[child])
                n = len(next(iter(dict.values(datas[child]))))
                new = TablePipeline(child, datas[child], n, rows, tests)
                new.build_keys = [as_i8(k) for k in child_keys]
                for far, near_keys, _ in neighbours[child]:
                    if far != root:
                        pipeline = next(p for p in below if p.base == far)
                        new.edges.append(_Edge(pipeline, [as_i8(k) for k in near_keys]))
                new.children_done = True
                kept.pipelines[child] = new
            top.edges.append(
                _Edge(kept.pipelines[child], [_probing(k) for k in parent_keys])
            )
        top.children_done = True
        return top

    pipelines = []
    for b, (arrays, data) in enumerate(zip(base_arrays, datas, strict=True)):
        rows, tests = _source(arrays)
        n = len(next(iter(dict.values(data))))
        pipelines.append(TablePipeline(b, data, n, rows, tests))

    seen = {root}
    stack = [root]
    while stack:
        parent = stack.pop()
        for child, parent_keys, child_keys in neighbours[parent]:
            if child in seen:
                continue
            seen.add(child)
            stack.append(child)
            pipelines[child].build_keys = [as_i8(k) for k in child_keys]
            pipelines[parent].edges.append(
                _Edge(pipelines[child], [_probing(k) for k in parent_keys])
            )
    if kept is not None:
        kept.pipelines = pipelines
    return pipelines[root]


class KeptTables:
    """The tables of a chain whose root table streams through it batch by
    batch (``run_chain(root=..., kept=...)``): every other table's
    pipeline, run and its lookup built for the first batch, probed by
    every later one, and released by ``release``."""

    def __init__(self) -> None:
        self.pipelines: list[TablePipeline] | None = None
        self.built = False
        self.numbers = NumberedLinks()
        # tables whose rows changed since they were built (``renew``)
        self.stale: set[int] = set()
        # a table's build was ineligible: every batch runs whole-column
        self.failed = False

    def renew(self, base: int) -> None:
        """Let go of table ``base``, which the root probes: the next batch
        comes with other rows of it."""
        if self.pipelines is None or not self.built:
            return
        self.numbers.drop(base)
        old = self.pipelines[base]
        if old.lookup is not None:
            old.lookup.release()
        # (its place, and the tables below it, which stay as they are)
        empty = TablePipeline(base, {}, 0, None, [])
        empty.edges = old.edges
        self.pipelines[base] = empty
        self.stale.add(base)

    def release(self) -> None:
        pipelines, self.pipelines = self.pipelines, None
        self.numbers = NumberedLinks()
        for pipeline in pipelines or ():
            if pipeline.lookup is not None:
                pipeline.lookup.release()


def _reads_keys_in_place(
    link: tuple[int, list[ArrayLike], list[ArrayLike]],
    datas: list[ArrayDict],
    root: int,
    fewer: bool,
) -> bool:
    """Whether a join of two tables alone is one for the morsels. They gain by keys of
    the larger table that need no converted copy, of Arrow or floats. NumPy columns that
    are all joined, not ``fewer`` of them or what is computed from them, are gathered
    faster whole."""
    if _n_rows(datas[1 - root]) > _n_rows(datas[root]) * _LONE_MAX_BUILD:
        return False
    _, left_keys, right_keys = link
    sides = (left_keys, right_keys)
    probed, held = sides[root], sides[1 - root]
    if not all(map(is_number_key, probed + held)):
        return False
    if not all(isinstance(key, np.ndarray) for key in probed):
        return True
    return fewer and any(map(is_float_key, probed))


def _n_rows(data: ArrayDict) -> int:
    return len(next(iter(dict.values(data))))


def run_chain(
    steps: tuple[PhysicalHashJoin, ...],
    base_arrays: list[ArrayDict],
    names: set[str] | None = None,
    prefilter: Call | None = None,
    schema: Schema | None = None,
    projection: ProjectionLevels | None = None,
    late: set[str] | None = None,
    partial: PartialSums | MorselTotals | None = None,
    coded: tuple[str, ...] = (),
    encode: Callable[..., Any] | None = None,
    restore: bool = False,
    root: int | None = None,
    kept: KeptTables | None = None,
) -> tuple[Any, bool, Any] | None:
    """The chain's result as ``(composite, prefiltered, projected)``; None
    when the chain has to run whole-column. The composite is a
    ``CompositeJoin`` in no particular row order; ``prefiltered`` says
    whether ``prefilter`` (a row-wise predicate over the joined columns)
    was applied. With ``restore`` the rows are in the order the joins as
    written give them (eager's).

    ``names``: the only columns the caller will read (None: all). The
    composite then holds just the bases that own one.

    ``projection``: the projections right above the chain (see
    ``project.projection_levels``). When some of their outputs are
    computed, ``projected`` is ``(plan, computed columns)``, the composite
    serves only the columns ``plan`` passes through (plus ``late``, the
    columns the caller reads besides the projection's inputs), and its row
    count is the computed columns'.

    ``partial``: the sums-only aggregate that is the projection's only
    reader (``project.PartialSums``), or one without keys (``MorselTotals``).
    ``projected`` is then ``(plan, columns, dictionaries)``: just the aggregate's
    key and summed columns, each morsel's rows reduced to one per group where that
    pays, and the composite is empty. A string key named in ``coded`` arrives as the
    int codes ``encode`` gives it, its dictionary in ``dictionaries``.

    ``root`` and ``kept``: the chain run for one batch of base ``root``'s
    rows (the result is that batch's share; the chain is all inner joins).
    The other tables are built on the first batch's run, into ``kept``,
    and only probed after; the caller releases ``kept``.
    """

    if kept is not None and kept.failed:
        return None
    if partial is not None and not partial.keys:
        # (no order to restore; batches come as rows)
        restore = False
        if kept is not None:
            partial = None
    planned = plan_chain(steps, base_arrays, root=root, batches=kept is not None)
    if planned is None:
        return None
    datas, col_map, links, root = planned
    if kept is None and len(links) == 1:
        fewer = bool(projection) or not (names is None or names >= set(col_map))
        if not _reads_keys_in_place(links[0], datas, root, fewer):
            return None
    # the order-keeping joins shrink the largest table in one step, which is less work
    # than to put rows back (TPC-H q17, q20)
    shrinks_first = (
        restore
        and kept is None
        and root == 0
        and isinstance(base_arrays[1], SelectedArrays)
    )
    if shrinks_first and _n_rows(datas[1]) > _UNIQUE_CHECK_ROWS:
        return None
    rank_bases: list[int] = []
    radices: list[int] | None = None
    links = _numbered_links(
        links, root, NumberedLinks() if kept is None else kept.numbers
    )
    if links is None:
        return None
    in_order = False
    if restore:
        rank_bases, radices = _rank_plan([_n_rows(data) for data in datas], links)
        in_order = root == 0 and rank_bases == [0]
        if shrinks_first and not in_order:
            return None
        if radices is None:
            # no single number per row for the reduced rows to carry
            partial = None

    post = _post_filter(prefilter, schema, datas, col_map)
    plan = None
    reduce = None
    extra: list[tuple[str, np.ndarray, int]] = []
    dictionaries: ArrayDict = {}
    if projection and (prefilter is None or post is not None):
        plan = plan_projection(
            projection,
            schema,
            set(col_map),
            selects=partial is not None and not partial.keys,
        )
        if plan is not None:
            # the computed outputs' inputs are read inside the morsels
            names = set(late or ()) | set(plan.passthrough.values())
        if (
            plan is not None
            and partial is not None
            and set(partial.columns) <= set(plan.final_names)
        ):
            sources, more, found = _partial_sources(
                plan, partial, datas, col_map, coded, encode
            )
            local = {c: datas[col_map[c]][c][:0] for c in plan.inputs}
            local.update((name, arr[:0]) for name, arr, _ in more)
            if partial.plan_for(_partial_columns(plan, sources, local, 0)):
                # every column the aggregate reads comes out of the morsels
                extra, dictionaries = more, found
                reduce = (partial, sources)
                names = set()
    wanted: set[int] | None = None
    if names is not None and names <= set(col_map) and (names or plan is not None):
        wanted = {col_map[n] for n in names}
        if post is not None:
            wanted |= {b for _, _, b in post[2]}

    if kept is not None and not kept.built:
        kept.pipelines = None  # an earlier batch's build did not finish
    top = _link_pipelines(base_arrays, datas, links, root, kept)
    top.post = post
    if post is not None and not any(test[0] == "expr" for test in top.tests):
        top.morsel_size = _with_python_tests(top.morsel_size)
    names_wanted = wanted
    if restore and wanted is not None and reduce is None:
        # the row indices the order is restored from
        wanted = wanted | set(rank_bases)
    carried = wanted
    if plan is not None:
        inputs = [(c, datas[col_map[c]][c], col_map[c]) for c in plan.inputs]
        inputs += [e for e in extra if e[0] not in plan.inputs]
        top.project = (plan, inputs)
        top.partial = reduce
        if carried is not None:
            # a morsel reaches the inputs through its build-row vectors;
            # the result still reports only the wanted bases
            carried = carried | {b for _, _, b in inputs}
    if restore and reduce is not None:
        top.rank = (rank_bases, radices)
        if carried is not None:
            carried = carried | set(rank_bases)
    _mark_carried(top, carried)
    top.wanted = wanted
    most_rows = None
    if restore and not in_order:
        most_rows = max(_RESTORE_MAX_ROWS, top.n_rows * _RESTORE_MAX_FRACTION)
    if not _run_tree(top, most_rows, kept):
        return None
    if restore:
        _restore_order(top, rank_bases, radices, reduce is not None)
    keep = sorted(range(len(datas)) if wanted is None else wanted)
    if restore and reduce is None and names_wanted is not None:
        keep = sorted(names_wanted)
    place = {b: i for i, b in enumerate(keep)}
    comp = CompositeJoin(
        [datas[b] for b in keep],
        [top.indices[b] for b in keep],
        {n: place[b] for n, b in col_map.items() if b in place},
    )
    projected: Any = None
    if reduce is not None:
        projected = (plan, top.projected, dictionaries)
    elif plan is not None:
        projected = (plan, top.projected)
    return comp, post is not None, projected


def _run_tree(
    top: TablePipeline, most_rows: float | None, kept: KeptTables | None = None
) -> bool:
    """Run the pipelines probing out from ``top``; False when a step is
    ineligible or the result would have more than ``most_rows``. With ``kept``
    the other tables' lookups stay built (see ``KeptTables``)."""
    if kept is not None:
        if not kept.built:
            try:
                for edge in top.edges:
                    run_pipelines(edge.child)
            except Ineligible:
                kept.failed = True
                kept.release()
                return False
            kept.built = True
        elif kept.stale:
            try:
                for edge in top.edges:
                    if edge.child.base in kept.stale:
                        run_pipelines(edge.child)
            except Ineligible:
                kept.failed = True
                kept.release()
                return False
        kept.stale.clear()
        top.children_done = True
        try:
            run_pipelines(top)
        except Ineligible:
            return False
        return True
    try:
        if most_rows is not None:
            for edge in top.edges:
                run_pipelines(edge.child)
            top.children_done = True
            if top.estimate_rows() > most_rows:
                return False
        run_pipelines(top)
    except Ineligible:
        return False
    finally:
        top.release()
    return True


engine_entry.run_chain = run_chain
engine_entry.hash_build = hash_build
engine_entry.lookup_bytes = lookup_bytes
engine_entry.kept_tables = KeptTables
engine_entry.key_lookup = KeyLookup
