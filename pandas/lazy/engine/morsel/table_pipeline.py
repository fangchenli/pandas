"""One table of a join chain as a morsel pipeline: its rows go through its filter and
the lookups of the tables next to it."""

from __future__ import annotations

import sys
from typing import (
    TYPE_CHECKING,
    Any,
    TypeAlias,
    cast,
)

import numpy as np

from pandas._libs import lazy_morsel as lm

from pandas.lazy import cost
from pandas.lazy.backends.array_eval import ArrayEvaluator
from pandas.lazy.backends.arrow.core import arrow_take
from pandas.lazy.backends.convert import selection_to_numpy
from pandas.lazy.backends.join_keys import (
    key_packing,
    packed_keys,
)
from pandas.lazy.cost import get_morsel_size
from pandas.lazy.engine.morsel.key_lookup import Lookup
from pandas.lazy.engine.morsel.project import concat_pieces
from pandas.lazy.engine.morsel.row_tests import (
    expr_mask,
    run_test,
)
from pandas.lazy.engine.morsel.scheduler import (
    MorselPipeline,
    fork,
    worker_count,
)
from pandas.lazy.ir import (
    Call,
    FieldRef,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.engine.morsel.project import ProjectionPlan
    from pandas.lazy.engine.morsel.row_tests import ExprTest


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


class Ineligible(Exception):
    """Raised mid-run by something only the data shows (a packed key that
    would overflow); the caller runs the whole-column chain instead."""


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


def with_python_tests(rows: int) -> int:
    """The rows of a morsel whose tests are evaluated in Python as well: the threads
    wait for each other there (TPC-DS q48: 170 ms, with twice the rows 125)."""
    return rows * 2 if get_morsel_size() == cost.MORSEL_SIZE else rows


class Edge:
    """A probe of ``child``'s lookup with ``keys`` (one or two columns of
    the probing table)."""

    def __init__(self, child: TablePipeline, keys: list[Keys]) -> None:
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
    "tuple[int, int, int, np.ndarray | None, list[tuple[Edge, np.ndarray]]]"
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
            self.morsel_size = with_python_tests(self.morsel_size)
        self.edges: list[Edge] = []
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
        # mixed radix; the reduced rows of ``partial`` carry it (ROW_RANK)
        self.rank: tuple[Any, ...] | None = None
        # the children were run ahead of this pipeline (run_chain)
        self.children_done = False
        # (lm.MorselProgram or None, whether it applies ``post``), once the
        # first morsel has asked for it
        self._program: tuple[Any, bool] | None = None
        self._carrying: list[Edge] = []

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
    ) -> tuple[int, np.ndarray | None, None, list[tuple[Edge, np.ndarray]]]:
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
        int, np.ndarray | None, np.ndarray | None, list[tuple[Edge, np.ndarray]]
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
            edges = sorted(edges, key=Edge.rate)
        tests, late = self.tests, []
        if edges and edges[0].rate() <= _SELECTIVE:
            # tests that no kernel runs cost more than a probe
            late = [test for test in tests if test[0] == "expr"]
            tests = [test for test in tests if test[0] != "expr"]
        for test in tests:
            out = st.other(buf)
            n = run_test(test, sel, lo, n, out)
            sel = buf = out
            if n == 0:
                break
        refs: list[tuple[Edge, np.ndarray]] = []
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
        tests: list[ExprTest],
        sel: np.ndarray | None,
        buf: np.ndarray | None,
        lo: int,
        n: int,
        refs: list[tuple[Edge, np.ndarray]],
    ) -> tuple[
        int, np.ndarray | None, np.ndarray | None, list[tuple[Edge, np.ndarray]]
    ]:
        """``_run_steps`` of tests that come after a probe."""
        for test in tests:
            keep = np.flatnonzero(expr_mask(test, sel, lo, n))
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
        refs: list[tuple[Edge, np.ndarray]],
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
        refs: list[tuple[Edge, np.ndarray]],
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
            result = partial_columns(plan, partial[1], local, total)
            if ranked:
                result[ROW_RANK] = self._ranks(pending, total)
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
                reduced = spec.reduced(share, n, share[ROW_RANK] if ranked else None)
                if reduced is not None:
                    share, first = reduced
                    if ranked:
                        # a group's rows stand where its first row stood
                        share[ROW_RANK] = first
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
                result = partial_columns(plan, self.partial[1], local, 0)
                if self.rank is not None:
                    result[ROW_RANK] = np.empty(0, dtype=np.int64)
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


# A column of join keys: int64, or made for the rows of a morsel
Keys: TypeAlias = "np.ndarray | lm.StoredKeys"


# The reduced rows' rank column (not a name a frame's column can have).
ROW_RANK = "\0rank"


_PILOT_RUNS = 32


_PILOT_RUN_ROWS = 256


def partial_columns(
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
