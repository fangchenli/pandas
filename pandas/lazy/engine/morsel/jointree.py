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
produces, as one row-index array per base (``_CompositeJoin``), in an
unspecified row order: callers use it only where the order is not
observable.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas._libs import lazy_morsel as lm

from pandas.lazy.cost import get_morsel_size
from pandas.lazy.engine.morsel.scheduler import (
    MorselPipeline,
    run_pipelines,
)

if TYPE_CHECKING:
    from pandas.lazy.backends.types import ArrayDict

# A chain whose largest table has fewer rows runs whole-column.
_MIN_ROWS = 100_000

# A build side whose keys span at most this many values is looked up through
# a position array whatever its size: the array is scratch that the next
# join reuses, and a probe of it is one load where a hash table's is a
# hash, a load and a compare.
_DENSE_MIN_SLOTS = 1 << 24

_I64_MIN = -(2**63)
_I64_MAX = 2**63 - 1


class Ineligible(Exception):
    """Raised mid-run by something only the data shows (a packed key that
    would overflow); the caller runs the whole-column chain instead."""


# ---------------------------------------------------------------------------
# Filters on a selection
# ---------------------------------------------------------------------------


def _bound_test(source: ArrayDict, part):
    """A one-sided comparison of a NumPy int64 / datetime64 / float64
    column with a literal, as a range test."""
    from pandas.lazy.physical.range_mask import (
        _bound,
        _datetime_value,
        _int_bounds,
        _is_number,
    )

    bound = _bound(part)
    if bound is None:
        return None
    name, is_lower, strict, value = bound
    arr = source.get(name)
    if not (isinstance(arr, np.ndarray) and arr.ndim == 1 and arr.flags.c_contiguous):
        return None
    if arr.dtype == np.int64 or arr.dtype.kind == "M":
        if arr.dtype.kind == "M":
            value = _datetime_value(value, np.datetime_data(arr.dtype)[0])
            if value is None:
                return None
            vals = arr.view(np.int64)
            floor = _I64_MIN + 1  # NaT never passes
        else:
            vals = arr
            floor = _I64_MIN
        if is_lower:
            bounds = _int_bounds((value, strict), (_I64_MAX, False))
        else:
            bounds = _int_bounds((floor, False), (value, strict))
        if bounds is None:
            return None
        lo, hi = max(bounds[0], floor), bounds[1]
        if lo > hi:
            return ("empty",)
        return ("i8", vals, lo, hi)
    if arr.dtype == np.float64:
        if not _is_number(value):
            return None
        as_float = float(value)
        if as_float != value:  # inexact int -> float, or NaN
            return None
        if is_lower:
            return ("f8", arr, as_float, np.inf, strict, False)
        return ("f8", arr, -np.inf, as_float, False, strict)
    return None


_RANK = {"empty": 0, "i8": 1, "f8": 1, "code": 2, "expr": 3}


def compile_tests(source: ArrayDict, irs: list, schema) -> list | None:
    """The filters ``irs`` (all must hold) as tests a morsel can run on its
    selection, cheapest first; None when some conjunct needs whole columns
    (a non-row-wise expression, a string column without codes)."""
    from pandas.lazy.backends.array_eval import ArrayEvaluator
    from pandas.lazy.backends.arrow.codes import (
        coded_test_column,
        column_codes,
        selection_table,
    )
    from pandas.lazy.expr_props import is_row_wise
    from pandas.lazy.optimize.utils import _collect_columns
    from pandas.lazy.physical.fused import _conjuncts
    from pandas.lazy.physical.range_mask import (
        _range_spec,
        pair_ranges,
    )

    parts = pair_ranges([c for ir in irs for c in _conjuncts(ir)])
    tests: list = []
    for part in parts:
        spec = _range_spec(source, part)
        if spec is not None:
            tests.append(("empty",) if spec[0] == "empty" else spec)
            continue
        spec = _bound_test(source, part)
        if spec is not None:
            tests.append(spec)
            continue
        name = coded_test_column(part)
        if name is not None and column_codes(source.get(name)) is not None:
            got = ArrayEvaluator(
                source, preferred_backend="auto", schema=schema
            )._coded_test(part)
            table = None if got is None else selection_table(got[1], got[0])
            if table is None:
                return None
            tests.append(
                ("code", got[0].codes, np.ascontiguousarray(table).view(np.uint8))
            )
            continue
        if not is_row_wise(part):
            return None
        names: set[str] = set()
        _collect_columns(part, names)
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


def _run_test(test, sel, lo: int, n: int, out) -> int:
    """Apply one test to the live rows; the survivors go to ``out``."""
    kind = test[0]
    if kind == "i8":
        return lm.range_sel_i8(test[1], sel, lo, n, test[2], test[3], out)
    if kind == "f8":
        return lm.range_sel_f8(test[1], sel, lo, n, *test[2:], out)
    if kind == "code":
        return lm.code_sel(test[1], test[2], sel, lo, n, out)
    if kind == "empty":
        return 0
    from pandas.lazy.backends.array_eval import ArrayEvaluator
    from pandas.lazy.backends.convert import selection_to_numpy

    _, ir, columns, schema = test
    if sel is None:
        local = {c: a[lo : lo + n] for c, a in columns.items()}
    else:
        local = {c: a.take(sel[:n]) for c, a in columns.items()}
    mask = selection_to_numpy(
        ArrayEvaluator(local, preferred_backend="auto", schema=schema).evaluate(ir)
    )
    mask = np.ascontiguousarray(mask, dtype=bool).view(np.uint8)
    return lm.mask_sel(mask, sel, lo, n, out)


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

    from pandas.lazy.backends.numpy.join import _join_pool
    from pandas.lazy.engine.morsel.scheduler import worker_count

    span = len(pos)
    n_threads = worker_count()
    if span < _PARALLEL_BUILD_MIN_SLOTS or n_threads == 1:
        return not dense_build_range_i8(keys, kmin, 0, span, pos)
    bounds = np.linspace(0, span, n_threads + 1).astype(np.int64)
    ranges = [(int(bounds[i]), int(bounds[i + 1])) for i in range(n_threads)]
    dups = _join_pool().map(
        lambda r: dense_build_range_i8(keys, kmin, r[0], r[1], pos), ranges
    )
    return not any(list(dups))


class Lookup:
    """Key -> build row(s) of one built table."""

    def __init__(self, keys: np.ndarray) -> None:
        from pandas._libs.lazy_join import build_join_table_i8

        from pandas.lazy.backends.numpy import join as nj

        self.n = n = len(keys)
        self.kind = "empty"
        self.unique = True
        self._scratch = None
        if n == 0:
            return
        kmin = int(keys.min())
        span = int(keys.max()) - kmin + 1
        limit = min(
            nj._DENSE_JOIN_MAX_SLOTS,
            max(_DENSE_MIN_SLOTS, nj._DENSE_JOIN_SLOTS_PER_ROW * n),
        )
        if span <= limit and n < 2**31 - 1:
            scratch = nj._take_pos(span)
            pos = scratch[:span]
            if span >= _SPARSE_MIN_SPAN and span >= _SPARSE_MIN_SPAN_PER_ROW * n:
                # few keys for the span: skip clearing the array
                if lm.sparse_build(keys, kmin, pos):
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
            nj._give_pos(scratch)
        slots, _, counts, offsets, group_rows = build_join_table_i8(keys)
        self.slots = slots
        if len(counts) == n:
            self.kind = "unique"
            return
        self.kind = "multi"
        self.unique = False
        self.counts = counts
        self.offsets = offsets
        self.group_rows = group_rows

    def probe(self, keys, sel, lo, n, out_sel, out_pos, out_right) -> int:
        kind = self.kind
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

    def release(self) -> None:
        if self._scratch is not None:
            from pandas.lazy.backends.numpy.join import _give_pos

            _give_pos(self._scratch)
            self._scratch = None
            self.pos = None


# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------


class _Edge:
    """A probe of ``child``'s lookup with ``keys`` (one or two columns of
    the probing table)."""

    def __init__(self, child: TablePipeline, keys: list[np.ndarray]) -> None:
        self.child = child
        self.keys = keys
        self.seen = 0
        self.kept = 0
        # whether the matched build rows are kept: False when nothing above
        # reads a column of the child's side (the probe only filters)
        self.carry = True

    def rate(self) -> float:
        lookup = self.child.lookup
        if not lookup.unique:
            return 2.0 + (self.kept / self.seen if self.seen else 0.0)
        if self.seen:
            return self.kept / self.seen
        return 1.0


class _State:
    """A worker's scratch buffers and its share of the sink."""

    def __init__(self, cap: int) -> None:
        self.pieces: list = []
        self.cap = 0
        self.grow(cap)

    def grow(self, cap: int) -> None:
        self.cap = cap
        self.a = np.empty(cap, dtype=np.intp)
        self.b = np.empty(cap, dtype=np.intp)
        self.pos = np.empty(cap, dtype=np.intp)
        self.right = np.empty(cap, dtype=np.intp)
        self.keys = np.empty(cap, dtype=np.int64)

    def other(self, buf) -> np.ndarray:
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
        tests: list,
    ) -> None:
        self.base = base
        self.data = data
        self.rows = rows  # a selection resolved up front, or None
        self.tests = tests
        self.n_rows = n_rows if rows is None else len(rows)
        self.morsel_size = get_morsel_size()
        self.edges: list[_Edge] = []
        self.build_keys: list[np.ndarray] | None = None  # set on a child
        self.pack: tuple[int, int, int, int] | None = None
        self.lookup: Lookup | None = None
        self.indices: dict[int, np.ndarray | None] = {}
        self.n_out = 0
        # the bases whose row indices the result reports (None: all)
        self.wanted: set[int] | None = None
        # a row-wise predicate over the joined columns, applied to each
        # morsel after its probes: (ir, schema, [(name, array, base)])
        self.post: tuple | None = None

    @property
    def deps(self):  # type: ignore[override]
        return tuple(e.child for e in self.edges)

    def new_state(self) -> _State:
        return _State(self.morsel_size)

    def run_morsel(self, st: _State, seq: int, lo: int, hi: int) -> None:
        n = hi - lo
        sel = None if self.rows is None else self.rows[lo:hi]
        buf = None  # the scratch buffer ``sel`` lives in, if any
        for test in self.tests:
            out = st.other(buf)
            n = _run_test(test, sel, lo, n, out)
            sel = buf = out
            if n == 0:
                break
        refs: list = []
        if n and self.edges:
            edges = self.edges
            if len(edges) > 1:
                edges = sorted(edges, key=_Edge.rate)
            for edge in edges:
                lookup = edge.child.lookup
                if n > st.cap:
                    st.grow(n)
                    buf = None
                out = st.other(buf)
                packed = edge.child.pack
                while True:
                    if packed is not None:
                        lm.pack2(*edge.keys, sel, lo, n, *packed, st.keys)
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
                    if packed is not None:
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
        if n and self.post is not None:
            keep = self._post_rows(sel, lo, n, refs)
            if len(keep) < n:
                n = len(keep)
                sel = keep + lo if sel is None else sel.take(keep)
                buf = None  # a fresh array, not scratch
                refs = [(e, r.take(keep)) for e, r in refs]
        if n == 0:
            return
        if sel is None:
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

    def _post_rows(self, sel, lo: int, n: int, refs: list) -> np.ndarray:
        """Places, among the ``n`` live rows, of those ``post`` keeps."""
        from pandas.lazy.backends.array_eval import ArrayEvaluator
        from pandas.lazy.backends.convert import selection_to_numpy

        ir, schema, columns = self.post
        local = {}
        for name, arr, base in columns:
            if base == self.base:
                local[name] = arr[lo : lo + n] if sel is None else arr.take(sel[:n])
                continue
            for edge, ref in refs:
                if base in edge.child.indices:
                    idx = edge.child.indices[base]
                    local[name] = arr.take(ref if idx is None else idx.take(ref))
                    break
        mask = selection_to_numpy(
            ArrayEvaluator(local, preferred_backend="auto", schema=schema).evaluate(ir)
        )
        return np.flatnonzero(mask)

    def finalize(self, states: list) -> None:
        from pandas.lazy.physical.join import _parallel_index

        pieces = sorted((p for st in states for p in st.pieces), key=lambda p: p[0])
        identity = self.rows is None and all(p[3] is None for p in pieces)
        total = sum((p[2] - p[1]) if p[3] is None else len(p[3]) for p in pieces)
        self.n_out = total
        if identity and total == self.n_rows:
            own = None
        elif not pieces:
            own = np.empty(0, dtype=np.intp)
        else:
            own = np.concatenate(
                [
                    np.arange(p[1], p[2], dtype=np.intp) if p[3] is None else p[3]
                    for p in pieces
                ]
            )
        wanted = self.wanted
        indices: dict[int, np.ndarray | None] = {self.base: own}
        for edge in self.edges:
            if not edge.carry:
                continue
            parts = [r for p in pieces for e, r in p[4] if e is edge]
            ref = np.concatenate(parts) if parts else np.empty(0, dtype=np.intp)
            for b, idx in edge.child.indices.items():
                if wanted is None or b in wanted:
                    indices[b] = ref if idx is None else _parallel_index(idx, ref)
        self.indices = indices
        if self.build_keys is not None:
            self._build(own, pieces)

    def _build(self, own, pieces: list) -> None:
        if own is None:
            cols = self.build_keys
        elif not pieces:
            cols = [k[:0] for k in self.build_keys]
        else:
            cols = [
                np.concatenate(
                    [k[p[1] : p[2]] if p[5] is None else p[5][i] for p in pieces]
                )
                for i, k in enumerate(self.build_keys)
            ]
        if len(cols) == 1:
            self.lookup = Lookup(np.ascontiguousarray(cols[0], dtype=np.int64))
            return
        k1, k2 = cols
        if not len(k1):
            self.pack = (0, 1, 0, 1)
            self.lookup = Lookup(np.empty(0, dtype=np.int64))
            return
        lo1, lo2 = int(k1.min()), int(k2.min())
        span1 = int(k1.max()) - lo1 + 1
        span2 = int(k2.max()) - lo2 + 1
        if span1 > (2**62) // span2:
            raise Ineligible
        self.pack = (lo1, span1, lo2, span2)
        self.lookup = Lookup((k1 - lo1) * span2 + (k2 - lo2))

    def release(self) -> None:
        if self.lookup is not None:
            self.lookup.release()
        for edge in self.edges:
            edge.child.release()


# ---------------------------------------------------------------------------
# Planning a chain
# ---------------------------------------------------------------------------


def _key_pairs(step) -> list[tuple[str, str]] | None:
    if step.how != "inner":
        return None
    if step.on is not None:
        pairs = [(k, k) for k in step.on]
    elif step.left_on is not None and step.right_on is not None:
        if len(step.left_on) != len(step.right_on):
            return None
        pairs = list(zip(step.left_on, step.right_on, strict=True))
    else:
        return None
    return pairs if len(pairs) in (1, 2) else None


def _int_key(arr) -> bool:
    return (
        isinstance(arr, np.ndarray)
        and arr.ndim == 1
        and arr.dtype.kind in "iu"
        and arr.dtype != np.dtype("uint64")
    )


def _as_i8(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.int64)


def plan_chain(steps, base_arrays: list) -> tuple | None:
    """The join tree of a chain as ``(datas, col_map, links, root)``;
    None when a step cannot run here. ``links[i]`` joins base ``i + 1`` to
    an earlier base: ``(earlier base, its key columns, the new base's key
    columns)``."""
    from pandas.lazy.physical.join import is_index_col

    datas = [
        {n: a for n, a in arrays.items() if not is_index_col(n)}
        for arrays in base_arrays
    ]
    sizes = []
    for data in datas:
        if not data:
            return None
        n = len(next(iter(data.values())))
        if n == 0:
            return None
        sizes.append(n)
    col_map = dict.fromkeys(datas[0], 0)
    links = []
    for i, step in enumerate(steps, start=1):
        pairs = _key_pairs(step)
        if pairs is None:
            return None
        right = datas[i]
        owners = set()
        left_keys, right_keys = [], []
        for ln, rn in pairs:
            owner = col_map.get(ln)
            if owner is None:
                return None
            la, ra = datas[owner].get(ln), right.get(rn)
            if not (_int_key(la) and _int_key(ra)):
                return None
            if ln == rn and la.dtype != ra.dtype:
                return None
            owners.add(owner)
            left_keys.append(la)
            right_keys.append(ra)
        if len(owners) != 1:
            return None
        shared = {rn for ln, rn in pairs if ln == rn}
        if (set(col_map) & set(right)) - shared:
            return None
        for n in right:
            if n not in shared:
                col_map[n] = i
        links.append((owners.pop(), left_keys, right_keys))
    root = max(range(len(sizes)), key=sizes.__getitem__)
    if sizes[root] < _MIN_ROWS:
        return None
    return datas, col_map, links, root


def _source(arrays) -> tuple[np.ndarray | None, list]:
    """A base's row selection as ``(rows resolved up front, tests to run
    per morsel)``."""
    from pandas.lazy.physical.join import (
        SelectedArrays,
        _selected_rows,
    )

    if not isinstance(arrays, SelectedArrays):
        return None, []
    if arrays.pending and arrays.filters is not None:
        tests = compile_tests(arrays.source, arrays.filters, arrays.filter_schema)
        if tests is not None:
            return None, tests
    return _selected_rows(arrays), []


def _mark_carried(pipeline: TablePipeline, wanted: set[int] | None) -> bool:
    """Set ``carry`` on every edge below ``pipeline``; True when its
    subtree holds a wanted base."""
    pipeline.wanted = wanted
    any_wanted = wanted is None or pipeline.base in wanted
    for edge in pipeline.edges:
        edge.carry = _mark_carried(edge.child, wanted)
        any_wanted = any_wanted or edge.carry
    return any_wanted


def run_chain(
    steps, base_arrays: list, names=None, prefilter=None, schema=None
) -> tuple[Any, bool] | None:
    """The chain's result as a ``_CompositeJoin`` in no particular row
    order, and whether ``prefilter`` (a row-wise predicate over the joined
    columns) was applied; None when the chain has to run whole-column.

    ``names``: the only columns the caller will read (None: all). The
    composite then holds just the bases that own one.
    """
    from pandas.lazy.optimize.utils import _collect_columns
    from pandas.lazy.physical.join import _CompositeJoin

    planned = plan_chain(steps, base_arrays)
    if planned is None:
        return None
    datas, col_map, links, root = planned

    post = None
    if prefilter is not None:
        cols: set[str] = set()
        _collect_columns(prefilter, cols)
        if cols and cols <= set(col_map):
            columns = [(c, datas[col_map[c]][c], col_map[c]) for c in cols]
            if all(isinstance(a, np.ndarray) and a.ndim == 1 for _, a, _ in columns):
                post = (prefilter, schema, columns)
    wanted: set[int] | None = None
    if names and names <= set(col_map):
        wanted = {col_map[n] for n in names}
        if post is not None:
            wanted |= {b for _, _, b in post[2]}

    pipelines = []
    for b, (arrays, data) in enumerate(zip(base_arrays, datas, strict=True)):
        rows, tests = _source(arrays)
        n = len(next(iter(data.values())))
        pipelines.append(TablePipeline(b, data, n, rows, tests))

    neighbours: dict[int, list] = {b: [] for b in range(len(datas))}
    for i, (owner, left_keys, right_keys) in enumerate(links, start=1):
        neighbours[owner].append((i, left_keys, right_keys))
        neighbours[i].append((owner, right_keys, left_keys))

    seen = {root}
    stack = [root]
    while stack:
        parent = stack.pop()
        for child, parent_keys, child_keys in neighbours[parent]:
            if child in seen:
                continue
            seen.add(child)
            stack.append(child)
            pipelines[child].build_keys = [_as_i8(k) for k in child_keys]
            pipelines[parent].edges.append(
                _Edge(pipelines[child], [_as_i8(k) for k in parent_keys])
            )

    top = pipelines[root]
    top.post = post
    _mark_carried(top, wanted)
    try:
        run_pipelines(top)
    except Ineligible:
        return None
    finally:
        top.release()
    keep = sorted(range(len(datas)) if wanted is None else wanted)
    place = {b: i for i, b in enumerate(keep)}
    comp = _CompositeJoin(
        [datas[b] for b in keep],
        [top.indices[b] for b in keep],
        {n: place[b] for n, b in col_map.items() if b in place},
    )
    return comp, post is not None
