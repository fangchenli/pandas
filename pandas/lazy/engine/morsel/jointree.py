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

from dataclasses import (
    dataclass,
    field,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas._libs import lazy_morsel as lm

from pandas.lazy import (
    engine_entry,
)
from pandas.lazy.backends.arrow.conditions import columns_in_place
from pandas.lazy.backends.join_keys import (
    JoinKeys,
    as_i8,
    comparable,
    is_float_key,
    is_i64_key,
    is_number_key,
    joinable,
    stored_words,
    whole_keys,
)
from pandas.lazy.backends.types import is_index_col
from pandas.lazy.engine.morsel.key_lookup import (
    KeyLookup,
    hash_build,
    lookup_bytes,
)
from pandas.lazy.engine.morsel.project import (
    plan_projection,
)
from pandas.lazy.engine.morsel.row_order import (
    UNIQUE_CHECK_ROWS,
    Link,
    rank_plan,
    restore_order,
)
from pandas.lazy.engine.morsel.row_tests import (
    compile_tests,
)
from pandas.lazy.engine.morsel.scheduler import (
    run_pipelines,
)
from pandas.lazy.engine.morsel.table_pipeline import (
    Edge,
    Ineligible,
    Keys,
    KeysAbove,
    TablePipeline,
    partial_columns,
    with_python_tests,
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
from pandas.lazy.physical.numbered_texts import shared_ranks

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
    from pandas.lazy.ir import (
        Call,
    )
    from pandas.lazy.physical.base import ProjectionLevels
    from pandas.lazy.physical.groupby.totals import MorselTotals
    from pandas.lazy.physical.join.hash_join import PhysicalHashJoin
    from pandas.lazy.types import Schema

# A chain whose largest table has fewer rows runs whole-column.
_MIN_ROWS = 100_000

# ---------------------------------------------------------------------------
# Filters on a selection
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------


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
    columns)``, integers, floats or text (``_numbered_links``). The root is the
    largest base unless ``root`` names one. Keys that are floats are made integers
    by what they hold, so not with ``batches`` of the root."""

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
    if root is None and max(sizes) < _MIN_ROWS:
        return None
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
            ranks = None
            if not batches:
                ranks = shared_ranks(dict.get(datas[owner], ln), dict.get(right, rn))
            if ranks is not None:
                owners.add(owner)
                left_keys.append(ranks[0])
                right_keys.append(ranks[1])
                continue
            la: Any = datas[owner].get(ln)
            ra: Any = right.get(rn)
            if la is None or ra is None or (ln == rn and not same_type(la, ra)):
                return None
            numbers = is_number_key(la) and is_number_key(ra)
            if not (batches or numbers):
                la, ra = comparable(la, ra)
            if not joinable(la, ra) and (batches or not numbers):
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
    ) -> tuple[list[np.ndarray], Sequence[Keys]]:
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


def _found(keys: JoinKeys, other: list[ArrayLike]) -> list[np.ndarray]:
    cols = keys.numbered(other)
    assert cols is not None, "plan_chain checked the kinds"
    return cols


def _numbered_links(
    links: list[tuple[int, list[ArrayLike], list[ArrayLike]]],
    root: int,
    numbers: NumberedLinks | None,
) -> list[Link] | None:
    """The links with keys that the kernels take, one or two NumPy integer
    columns: other ones are numbered in the table that is probed, looked up
    from the one nearer the root (for the root as its rows are read). None if a key
    is integers on one side and fractions on the other. ``numbers``: those of the
    batches before, if there are batches."""
    batches = numbers is not None
    numbers = numbers or NumberedLinks()
    out: list[Link] = list(links)
    ranges: dict[int, tuple[int, int] | None] = {}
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
            if len(left_keys) > 1 and not batches:
                words = None
                if all(map(is_number_key, left_keys + right_keys)):
                    words = (
                        stored_words(right_keys, left_keys, ranges)
                        if here == owner
                        else stored_words(left_keys, right_keys, ranges)
                    )
                if words is not None:
                    own_words, others = words
                    out[i] = (
                        (owner, [others], [own_words])
                        if here == owner
                        else (owner, [own_words], [others])
                    )
                    continue
                pairs = list(map(comparable, left_keys, right_keys))
                left_keys = [a for a, _ in pairs]
                right_keys = [b for _, b in pairs]
                if not all(map(joinable, left_keys, right_keys)):
                    return None
            if not all(map(joinable, left_keys, right_keys)):
                # floats on one side or both
                pair = left_keys[0], right_keys[0]
                own = whole_keys(pair[here == owner])
                held = None if own is None else JoinKeys([own])
                probed = held and held.in_place([pair[here != owner]])
                if held is None or probed is None:
                    pair = comparable(*pair)
                    if not joinable(*pair):
                        return None
                    left_keys, right_keys = [pair[0]], [pair[1]]
                else:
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
        if isinstance(edge.child, KeysAbove):
            edge.carry = _mark_carried(edge.child, set())
            continue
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
    pipeline can test on its joined rows: every column it reads is one of the
    bases' that kernels for NumPy read in place. None otherwise."""
    if prefilter is None:
        return None

    cols: set[str] = set()
    collect_columns(prefilter, cols)
    if not cols or not cols <= set(col_map):
        return None
    found = columns_in_place(prefilter, {c: datas[col_map[c]][c] for c in cols})
    if found is None:
        return None
    columns, viewed = found
    placed = [(c, column, col_map[c]) for c, column in columns.items()]
    return prefilter, None if viewed else schema, placed


@dataclass
class _Outputs:
    """What the caller reads of a chain's result."""

    # the columns that it gathers itself (None: all)
    names: set[str] | None
    # the projection that the morsels compute
    plan: ProjectionPlan | None = None
    # the aggregate that reads it, and where its columns come from
    reduce: tuple[Any, list[tuple[str, str | None]]] | None = None
    # columns read for that besides the projection's inputs, and their dictionaries
    extra: list[tuple[str, np.ndarray, int]] = field(default_factory=list)
    dictionaries: ArrayDict = field(default_factory=dict)

    def bases(self, col_map: dict[str, int]) -> set[int] | None:
        """The bases whose rows the caller needs; None for all."""
        names = self.names
        if names is None or not names <= set(col_map):
            return None
        if not names and self.plan is None:
            return None
        return {col_map[name] for name in names}

    def inputs(
        self, datas: list[ArrayDict], col_map: dict[str, int]
    ) -> list[tuple[str, np.ndarray, int]]:
        """The columns that the morsels read for the projection, each with its base."""
        assert self.plan is not None
        found = [(c, datas[col_map[c]][c], col_map[c]) for c in self.plan.inputs]
        return found + [e for e in self.extra if e[0] not in self.plan.inputs]

    def of(self, top: TablePipeline) -> tuple[Any, ...] | None:
        """The computed columns of ``top``, as ``run_chain`` returns them."""
        if self.reduce is not None:
            return self.plan, top.projected, self.dictionaries
        return None if self.plan is None else (self.plan, top.projected)


def _computed_outputs(
    names: set[str] | None,
    projection: ProjectionLevels,
    schema: Schema | None,
    late: set[str] | None,
    partial: PartialSums | MorselTotals | None,
    datas: list[ArrayDict],
    col_map: dict[str, int],
    coded: tuple[str, ...],
    encode: Callable[..., Any] | None,
) -> _Outputs:
    """What the morsels compute of ``projection`` and ``partial`` (``run_chain``)."""
    plan = plan_projection(
        projection,
        schema,
        set(col_map),
        selects=partial is not None and not partial.keys,
    )
    if plan is None:
        return _Outputs(names)
    # the computed outputs' inputs are read inside the morsels
    outputs = _Outputs(set(late or ()) | set(plan.passthrough.values()), plan)
    if partial is None or not set(partial.columns) <= set(plan.final_names):
        return outputs
    sources, extra, dictionaries = _partial_sources(
        plan, partial, datas, col_map, coded, encode
    )
    local = {c: datas[col_map[c]][c][:0] for c in plan.inputs}
    local.update((name, arr[:0]) for name, arr, _ in extra)
    if not partial.plan_for(partial_columns(plan, sources, local, 0)):
        return outputs
    # every column the aggregate reads comes out of the morsels
    return _Outputs(set(), plan, (partial, sources), extra, dictionaries)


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


def _probing(keys: Keys) -> Keys:
    return keys if isinstance(keys, lm.StoredKeys) else as_i8(keys)


def _link_pipelines(
    base_arrays: list[ArrayDict],
    datas: list[ArrayDict],
    links: list[Link],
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
                        new.edges.append(Edge(pipeline, [as_i8(k) for k in near_keys]))
                new.children_done = True
                kept.pipelines[child] = new
            top.edges.append(
                Edge(kept.pipelines[child], [_probing(k) for k in parent_keys])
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
            pipelines[child].build_keys = [_probing(k) for k in child_keys]
            pipelines[parent].edges.append(
                Edge(pipelines[child], [_probing(k) for k in parent_keys])
            )
    if kept is not None:
        kept.pipelines = pipelines
    else:
        for edge in pipelines[root].edges:
            _filter_by_keys_above(edge.child)
    return pipelines[root]


# A table is filtered by the keys of the one that probes it (``KeysAbove``) if it has at
# least so many rows, and so many times as many
_KEYS_ABOVE_MIN_ROWS = 100_000
_KEYS_ABOVE_TIMES = 4


def _filter_by_keys_above(parent: TablePipeline) -> None:
    """Have the long tables that ``parent`` probes read only rows with keys that its
    filters leave, and so on below them."""
    below = parent.edges.copy()
    for edge in below:
        child = edge.child
        _filter_by_keys_above(child)
        if child.n_rows < max(_KEYS_ABOVE_MIN_ROWS, _KEYS_ABOVE_TIMES * parent.n_rows):
            continue
        assert child.build_keys is not None
        above = KeysAbove(
            parent.base, parent.data, parent.table_rows, parent.rows, parent.tests
        )
        above.build_keys = edge.keys
        above.edges = [
            Edge(_filter_of(other.child), other.keys)
            for other in below
            if other.child is not child
            and other.child.n_rows * _KEYS_ABOVE_TIMES <= child.n_rows
            and (
                _has_filter(other.child)
                or other.child.n_rows * _KEYS_ABOVE_TIMES <= parent.n_rows
            )
        ]
        child.edges.append(Edge(above, list(child.build_keys)))


def _has_filter(pipeline: TablePipeline) -> bool:
    return (
        bool(pipeline.tests)
        or pipeline.rows is not None
        or any(_has_filter(edge.child) for edge in pipeline.edges)
    )


def _filter_of(pipeline: TablePipeline) -> TablePipeline:
    """A copy of ``pipeline`` and those below it, only to tell which keys it has."""
    copy = TablePipeline(
        pipeline.base,
        pipeline.data,
        pipeline.table_rows,
        pipeline.rows,
        pipeline.tests,
    )
    copy.build_keys = pipeline.build_keys
    copy.edges = [
        Edge(_filter_of(edge.child), edge.keys)
        for edge in pipeline.edges
        if _has_filter(edge.child) and not isinstance(edge.child, KeysAbove)
    ]
    return copy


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
    the larger table that need no converted copy, of Arrow or floats, and by rows that
    they skip (``_mostly_outside``). Other NumPy columns that are all joined, not
    ``fewer`` of them or what is computed from them, are gathered faster whole."""
    if _n_rows(datas[1 - root]) > _n_rows(datas[root]) * _LONE_MAX_BUILD:
        return False
    _, left_keys, right_keys = link
    sides = (left_keys, right_keys)
    probed, held = sides[root], sides[1 - root]
    if not all(map(is_number_key, probed + held)):
        return False
    if not all(isinstance(key, np.ndarray) for key in probed):
        return True
    if any(map(_mostly_outside, probed, held)):
        return True
    return fewer and any(map(is_float_key, probed))


# How many keys are looked at to tell whether most are outside a range
_RANGE_SAMPLE = 1000


def _mostly_outside(probed: ArrayLike, held: ArrayLike) -> bool:
    """Whether most of ``probed`` are below or above all of ``held``."""
    if not (is_i64_key(probed) and is_i64_key(held) and len(held)):
        return False
    least, most = lm.minmax_i8(as_i8(held))
    some = np.asarray(probed)[:: max(len(probed) // _RANGE_SAMPLE, 1)]
    return bool(2 * np.count_nonzero((some >= least) & (some <= most)) < len(some))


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
    if shrinks_first and _n_rows(datas[1]) > UNIQUE_CHECK_ROWS:
        return None
    rank_bases: list[int] = []
    radices: list[int] | None = None
    links = _numbered_links(links, root, None if kept is None else kept.numbers)
    if links is None:
        return None
    in_order = False
    if restore:
        rank_bases, radices = rank_plan([_n_rows(data) for data in datas], links)
        in_order = root == 0 and rank_bases == [0]
        if shrinks_first and not in_order:
            return None
        if radices is None:
            # no single number per row for the reduced rows to carry
            partial = None

    post = _post_filter(prefilter, schema, datas, col_map)
    outputs = _Outputs(names)
    if projection and (prefilter is None or post is not None):
        outputs = _computed_outputs(
            names, projection, schema, late, partial, datas, col_map, coded, encode
        )
    wanted = outputs.bases(col_map)
    if wanted is not None and post is not None:
        wanted |= {b for _, _, b in post[2]}
    keep = sorted(range(len(datas)) if wanted is None else wanted)

    if kept is not None and not kept.built:
        kept.pipelines = None  # an earlier batch's build did not finish
    top = _link_pipelines(base_arrays, datas, links, root, kept)
    top.post = post
    if post is not None and not any(test[0] == "expr" for test in top.tests):
        top.morsel_size = with_python_tests(top.morsel_size)
    if restore and wanted is not None and outputs.reduce is None:
        # the row indices the order is restored from
        wanted = wanted | set(rank_bases)
    carried = wanted
    if outputs.plan is not None:
        inputs = outputs.inputs(datas, col_map)
        top.project = (outputs.plan, inputs)
        top.partial = outputs.reduce
        if carried is not None:
            # a morsel reaches the inputs through its build-row vectors;
            # the result still reports only the wanted bases
            carried = carried | {b for _, _, b in inputs}
    if restore and outputs.reduce is not None:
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
        restore_order(top, rank_bases, radices, outputs.reduce is not None)
    place = {b: i for i, b in enumerate(keep)}
    comp = CompositeJoin(
        [datas[b] for b in keep],
        [top.indices[b] for b in keep],
        {n: place[b] for n, b in col_map.items() if b in place},
    )
    return comp, post is not None, outputs.of(top)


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
