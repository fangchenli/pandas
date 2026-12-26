"""
Running a query, with results reused across queries.

The nodes of a plan that later queries may start from carry a ``Slot``. It says
how often a query read those rows, and holds them once they are kept.
"""

from __future__ import annotations

import copy
from dataclasses import (
    dataclass,
    field,
    fields,
)
import functools
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
)
import warnings
import weakref

from pandas import (
    DataFrame,
    Series,
    option_context,
)
from pandas.lazy.backends.convert import LazyFallbackWarning
from pandas.lazy.capture.labels import (
    select,
    side_by_side,
)
from pandas.lazy.capture.later import Calling
from pandas.lazy.capture.reads import reads
from pandas.lazy.capture.unrun import check_may_run
from pandas.lazy.distributed.kept import KeptSource
from pandas.lazy.distributed.properties import may_round
from pandas.lazy.distributed.run import keep_on
from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import is_row_wise
from pandas.lazy.frame import LazyDataFrame
from pandas.lazy.ir import (
    Alias,
    Call,
    Cast,
    FieldRef,
)
from pandas.lazy.naming import extract_output_name
from pandas.lazy.optimize import (
    Optimizer,
    ProjectionPruning,
)
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.plan import (
    _FRAME_STATS,
    Aggregate,
    DataFrameSource,
    Filter,
    Join,
    LogicalPlan,
    Project,
    Sort,
    TimeRolling,
    with_inputs,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
    )

    from pandas.lazy.capture.reads import Read
    from pandas.lazy.capture.rows import Rows
    from pandas.lazy.distributed.kept import Kept
    from pandas.lazy.distributed.run import Workers
    from pandas.lazy.ir import IRNode
    from pandas.lazy.types import Schema

_SLOT = "_capture_slot"

# What a query needs of rows: the values of all of them, to go through all of
# them (a filter may leave few), or maybe only some
Need = Literal["all", "a look", "some"]


def share_statistics(original: DataFrame, view: DataFrame) -> None:
    """Let the planner's column samples of ``original`` serve ``view`` too.

    The engine keeps them per DataFrame object, and capture hands it a new
    object each time (Copy-on-Write views of the user's frames).
    """
    if original is view:
        return
    entry = _FRAME_STATS.get(id(original))
    if entry is None or entry[0]() is not original:
        entry = (weakref.ref(original), {})
        _FRAME_STATS[id(original)] = entry
        weakref.finalize(original, _FRAME_STATS.pop, id(original), None)
    _FRAME_STATS[id(view)] = (weakref.ref(view), entry[1])
    weakref.finalize(view, _FRAME_STATS.pop, id(view), None)


@dataclass
class Slot:
    """What is known of the result of one plan node, kept on the node.

    It lives as long as a plan that contains the node, so a kept result is
    freed with the last proxy that can use it.
    """

    runs: int = 0
    is_running: bool = False  # the query that computes the rows to keep
    columns: set[str] = field(default_factory=set)  # those of ``kept``
    # the rows this is the plan of, to see whether the caller still has them
    owners: list[weakref.ref[Rows]] = field(default_factory=list)
    _kept: DataFrame | Kept | Callable[[], DataFrame] | None = None
    _source: DataFrameSource | None = None  # made of it

    def in_use(self, node: LogicalPlan, done: frozenset[int] = frozenset()) -> set[str]:
        """The columns that the caller still has, if this is of ``node``. Not
        those of stand-ins that are ``done`` (see ``later``)."""
        found: set[str] = set()
        for ref in self.owners:
            rows = ref()
            if rows is not None:
                found |= rows.in_use(node, done)
        return found

    @property
    def kept(self) -> DataFrame | Kept | None:
        """The rows, or where workers keep them."""
        if callable(self._kept):
            self._kept = self._kept()
        return self._kept

    def as_source(self, node: LogicalPlan) -> DataFrameSource | None:
        """The kept rows of ``node``, if every column of it is kept here."""
        names = node.resolve_schema().names
        if not self.columns or not self.columns.issuperset(names):
            return None
        kept = self.kept
        if not isinstance(kept, DataFrame):
            return None
        if self._source is None or self._source.df is not kept:
            self._source = DataFrameSource(kept)
        if list(self._source.resolve_schema().names) == list(names):
            return self._source
        return DataFrameSource(select(kept, names))

    def keep(
        self,
        columns: Iterable[str],
        rows: DataFrame | Kept | Callable[[], DataFrame],
    ) -> None:
        self.columns, self._kept = set(columns), rows


@dataclass
class Beside(LogicalPlan):
    """The rows of ``input`` with columns that eager pandas computed.

    Its slot keeps the columns from the start, so a query always reads kept rows
    here (see ``_reuse``) and the engine never meets this node.
    """

    input: LogicalPlan
    schema: Schema  # of these columns alone

    def __post_init__(self) -> None:
        self._cached_schema = None

    def _resolve_schema_impl(self) -> Schema:
        below = self.input.resolve_schema()
        return type(below)({**below.fields, **self.schema.fields}, below.index_fields)

    def children(self) -> list[LogicalPlan]:
        return [self.input]

    @classmethod
    def of(cls, ldf: LazyDataFrame, column: DataFrame) -> LazyDataFrame:
        source = DataFrameSource(column)
        below, schema, kept = ldf._plan, source.resolve_schema(), source.df
        slot = slot_of(below)
        if isinstance(below, Beside) and slot is not None:
            before = slot.kept
            if isinstance(before, DataFrame):
                # one node for all such columns, however many a loop adds
                schema = type(schema)({**below.schema.fields, **schema.fields})
                below, kept = below.input, side_by_side([before, kept])
        node = cls(below, schema)
        out = type(ldf)(node, node.resolve_schema())
        mark(out)
        slot = slot_of(node)
        assert slot is not None
        slot.keep(kept.columns, kept)
        return out


# --- running a query, with results reused across queries ---


def run(query: LazyDataFrame, *, of: Rows | None = None) -> DataFrame:
    """Collect ``query``, reusing rows an earlier query already computed.

    The first query over some rows runs as one plan, so that nothing is
    computed that it does not need. When a second one arrives over the same
    rows they are computed once (only the columns read) and kept.

    Workers compute the rows again, which costs less than to bring them here.
    Only what may come out differently the second time is kept, and it stays
    with the workers (see ``_rounds``).

    ``of``: the query is these rows themselves, and its result will be kept.
    """
    check_may_run("this step")
    found = tuple(reads(query._plan))
    workers = next((read.workers for read in found if read.workers), None)
    if workers is None:
        plan = _reuse(query._plan, of)
    else:
        plan = _on_kept_rows(query._plan, _kept_or_rounds, workers, found)
    if plan is not query._plan:
        query = type(query)(plan, plan.resolve_schema())
    return collect(query, workers, found)


def _picked(plan: LogicalPlan) -> tuple[DataFrame, dict[str, str]] | None:
    """The DataFrame that ``plan`` reads, if it only computes columns beside its
    rows; and the output columns that are columns of it: name -> name there."""
    names: dict[str, str] | None = None  # output column -> column of ``plan``
    while isinstance(plan, Project):
        picked = {}
        for expr in plan.exprs:
            node, name = expr._ir, ""
            if isinstance(node, Alias):
                name, node = node.name, node.arg
            if isinstance(node, FieldRef):
                picked[name or node.name] = node.name
        names = (
            picked
            if names is None
            else {
                name: picked[below] for name, below in names.items() if below in picked
            }
        )
        if not names:
            return None
        plan = plan.input
    if names is None or not isinstance(plan, DataFrameSource):
        return None
    return plan.df, names


def collect(
    query: LazyDataFrame,
    workers: Workers | None = None,
    asked: tuple[Read, ...] = (),
) -> DataFrame:
    """The result of ``query``, by ``workers`` or by those of a file it reads.

    ``asked`` has the reads below rows that are kept, which the query does not
    show. They are told if the workers refuse it.
    """
    picked = _picked(query._plan)
    if picked is not None:
        # columns of the source as they are, which the engine would copy
        source, names = picked
        out = select(source, names.values(), names)
        rest = [name for name in query.columns if name not in names]
        if not rest:
            return out
        new = _computed(query.select(*rest), workers, asked)
        new = side_by_side([out, new])
        return select(new, query.columns)
    return _computed(query, workers, asked)


def _computed(
    query: LazyDataFrame, workers: Workers | None, asked: tuple[Read, ...]
) -> DataFrame:
    """The result of ``query`` from the engine."""
    found = reads(query._plan)
    for read in found:
        read.check()
        workers = workers or read.workers
    with (
        warnings.catch_warnings(record=True) as warned,
        option_context("compute.lazy.fallback_warnings", True),
    ):
        warnings.simplefilter("always", LazyFallbackWarning)
        # NumPy's "mean of empty slice", which eager catches itself
        warnings.simplefilter("ignore", RuntimeWarning)
        result = query.collect(use_physical_planner=True, workers=workers)
    for warning in warned:
        if not issubclass(warning.category, LazyFallbackWarning):
            warnings.warn_explicit(
                warning.message, warning.category, warning.filename, warning.lineno
            )
        elif workers is not None and "cannot run on workers" in str(warning.message):
            # which engine runs a step is not told, as eager would not
            for read in found or asked:
                read.refused(str(warning.message))
    return result  # type: ignore[return-value]


def mark(ldf: LazyDataFrame) -> None:
    """Let a plan's result be kept for later queries over the same rows."""
    if not isinstance(ldf._plan, DataFrameSource):
        ldf._plan.__dict__.setdefault(_SLOT, Slot())


def stored_column(plan: LogicalPlan, name: str) -> Series | None:
    """A column of ``plan`` that is there already: kept, or one of a source.

    Goes down only through nodes that leave the rows as they are.
    """
    while True:
        slot = slot_of(plan)
        if slot is not None and name in slot.columns:
            kept = slot.kept
            return kept[name] if isinstance(kept, DataFrame) else None
        if isinstance(plan, DataFrameSource):
            return plan.df[name]
        if isinstance(plan, Project):
            expr = next((e for e in plan.exprs if extract_output_name(e) == name), None)
            node = None if expr is None else expr._ir
            if isinstance(node, Alias):
                node = node.arg
            if not isinstance(node, FieldRef):
                return None
            name = node.name
        elif not isinstance(plan, Beside):
            return None
        plan = plan.children()[0]


def slot_of(plan: LogicalPlan) -> Slot | None:
    return plan.__dict__.get(_SLOT)


def _reuse(root: LogicalPlan, of: Rows | None) -> LogicalPlan:
    """``root`` reading kept rows where an earlier query needed the same."""
    own = (None, None) if of is None else (of.plain._plan, of.labelled._plan)
    calling = Calling()

    def seen_before(slot: Slot, node: LogicalPlan, need: Need) -> bool:
        slot.runs += 1
        if node is own[0] or node is own[1]:
            return slot.runs > 1 or bool(slot.columns)
        return slot.runs > 1 or _is_kept(slot, node, need, calling)

    return _on_kept_rows(root, seen_before)


def _is_kept(slot: Slot, node: LogicalPlan, need: Need, calling: Calling) -> bool:
    return bool(slot.columns) or _is_wanted_later(slot, node, need, calling)


def _is_wanted_later(
    slot: Slot, node: LogicalPlan, need: Need, calling: Calling
) -> bool:
    """Whether to keep rows the first time: the caller still has them, and they
    cost more to compute than to keep. ``need``: what this query needs of them."""
    if need != "some" and _read_later(node, calling):
        return True
    later = calling.later
    in_use = slot.in_use(node, frozenset() if later is None else later.done)
    if not in_use:
        return False
    if _are_groups(node):
        return True
    return (
        need == "all"
        and isinstance(node, Project)
        and any(
            _makes_text(expr._ir)
            for expr in node.exprs
            if extract_output_name(expr) in in_use
        )
    )


def _are_groups(node: LogicalPlan) -> bool:
    while isinstance(node, (Project, Sort)):
        node = node.input
    return isinstance(node, Aggregate)


def _read_later(node: LogicalPlan, calling: Calling) -> set[str]:
    """The columns of ``node`` that the caller's next lines are likely to need.

    None of rows that are little more than those of a source.
    """
    if not _takes_work(node) or (later := calling.later) is None:
        return set()
    found: set[str] = set()
    for proxy in later.live:
        if proxy._rows is None or proxy._eager is not None:
            continue
        plan = proxy._rows.plain._plan
        if plan is node:
            for label, expr in proxy._named():
                if label is None or label in later.words:
                    found |= get_referenced_columns(expr)
        elif _contains(plan, node):
            read = set().union(*map(get_referenced_columns, proxy._expressions()))
            found |= _columns_read(plan, read, node)
    return found


def _takes_work(node: LogicalPlan) -> bool:
    """Whether rows are filtered, joined, or anything but columns of a source."""
    while isinstance(node, (Project, Beside)):
        node = node.input
    return bool(node.children())


def _contains(plan: LogicalPlan, node: LogicalPlan) -> bool:
    """Whether ``plan`` would compute ``node``: not if it starts from rows
    above it that are kept, or are about to be."""
    if plan is node:
        return True
    slot = slot_of(plan)
    if slot is not None and (slot.columns or slot.is_running):
        return False
    return any(_contains(child, node) for child in plan.children())


def _columns_read(plan: LogicalPlan, read: set[str], node: LogicalPlan) -> set[str]:
    """The columns of ``node`` that ``plan`` reads for its columns ``read``."""
    stand_in = without_rows(node)

    def visit(each: LogicalPlan) -> LogicalPlan:
        return stand_in if each is node else with_inputs(each, visit)

    names = [name for name in plan.resolve_schema().names if name in read]
    if not names:
        return set()
    query = LazyDataFrame(plan, plan.resolve_schema()).select(*names)
    pruned = Optimizer([ProjectionPruning()]).optimize(visit(query._plan))
    return {
        name
        for source, columns in _sources(pruned, None)
        if source.df is stand_in.df
        for name in columns
    }


def has_windows(node: LogicalPlan) -> bool:
    """Whether the rows take windows, or the like, that are not kept yet."""
    slot = slot_of(node)
    if slot is not None and slot.columns:
        return False
    if isinstance(node, Project) and not all(
        is_row_wise(expr._ir) for expr in node.exprs
    ):
        return True
    return any(has_windows(child) for child in node.children())


def _makes_text(ir: IRNode) -> bool:
    if isinstance(ir, (Alias, Cast)):
        return _makes_text(ir.arg)
    return isinstance(ir, Call) and ir.function in _TEXT_FUNCTIONS


_TEXT_FUNCTIONS = frozenset(
    {
        *("str_lower", "str_upper", "str_title", "str_capitalize", "str_replace"),
        *("str_strip", "str_lstrip", "str_rstrip", "str_slice"),
    }
)


def _need_below(node: LogicalPlan, need: Need) -> Need:
    """What a plan needs of the rows below it, for what is needed of its own."""
    if isinstance(node, Aggregate):
        return "all"
    if isinstance(node, (Project, Sort)):
        return need
    return "a look" if need != "some" and isinstance(node, (Filter, Join)) else "some"


def _kept_or_rounds(slot: Slot, node: LogicalPlan, _: Need) -> bool:
    return bool(slot.columns) or bool(_rounded(node))


def _rounded(node: LogicalPlan) -> set[str]:
    """The columns of ``node`` that may not have the same digits when workers
    compute them again: those it computes itself, or that nodes below without
    a slot of their own do. All columns when it is not known which."""
    names = set(node.resolve_schema().names)
    if isinstance(node, DataFrameSource) or not node.children():
        return set()
    if isinstance(node, Beside):
        return set()
    found: set[str] = set()
    schemas = [child.resolve_schema() for child in node.children()]
    if isinstance(node, (Project, Aggregate)):
        exprs = node.exprs if isinstance(node, Project) else node.agg_exprs
        for expr in exprs:
            if may_round(expr._ir, schemas[0]):
                found.add(extract_output_name(expr))
    elif isinstance(node, TimeRolling) or any(
        may_round(expr._ir, schemas[0]) for expr in _expressions(node)
    ):
        return names
    for child in node.children():
        if slot_of(child) is None and _rounded(child):
            return names
    return found


def _expressions(node: LogicalPlan) -> Iterator[Expr]:
    for f in fields(node):  # type: ignore[arg-type]
        value = getattr(node, f.name)
        if isinstance(value, Expr):
            yield value
        elif isinstance(value, tuple):
            yield from (item for item in value if isinstance(item, Expr))


def _on_kept_rows(
    root: LogicalPlan,
    wanted: Callable[[Slot, LogicalPlan, Need], bool],
    workers: Workers | None = None,
    asked: tuple[Read, ...] = (),
) -> LogicalPlan:
    """``root`` with the topmost nodes that are ``wanted`` computed and kept,
    by ``workers`` and there if they are given."""
    # Stand-ins without rows take the nodes' place, so that column pruning
    # tells which columns the query reads of each.
    nodes: dict[int, LogicalPlan] = {}  # id of the stand-in's frame -> node
    seen: dict[int, LogicalPlan] = {}

    def visit(node: LogicalPlan, need: Need) -> LogicalPlan:
        if id(node) not in seen:
            slot = slot_of(node)
            if slot is not None and wanted(slot, node, need):
                ready = slot.as_source(node)
                if ready is not None:
                    seen[id(node)] = ready
                    return ready
                stand_in = without_rows(node)
                nodes[id(stand_in.df)] = node
                seen[id(node)] = stand_in
            else:
                below = functools.partial(visit, need=_need_below(node, need))
                seen[id(node)] = with_inputs(node, below)
        return seen[id(node)]

    plan = visit(root, "all")
    if not nodes:
        return plan
    plan = Optimizer([ProjectionPruning()]).optimize(plan)
    read: dict[int, set[str]] = {key: set() for key in nodes}
    for source, columns in _sources(plan, None):
        if id(source.df) in read:
            read[id(source.df)] |= columns
    kept = {
        key: keep_columns(node, read[key], workers, asked)
        for key, node in nodes.items()
    }

    def fill(node: LogicalPlan) -> LogicalPlan:
        if isinstance(node, DataFrameSource) and id(node.df) in kept:
            df = kept[id(node.df)]
            if not isinstance(df, DataFrame):
                return KeptSource(df, node.columns)
            if node.columns is not None:
                df = select(df, node.columns)
            return DataFrameSource(df)
        return with_inputs(node, fill)

    return fill(plan)


def keep_columns(
    node: LogicalPlan,
    read: set[str],
    workers: Workers | None = None,
    asked: tuple[Read, ...] = (),
) -> DataFrame | Kept:
    """The rows of ``node``, computed unless they are kept; at least ``read``."""
    slot = slot_of(node)
    assert slot is not None
    calling = Calling()
    names = node.resolve_schema().names
    have = slot.columns
    if not have or not read <= have:
        # A row count reads no column, but needs one to count. Columns already
        # kept are not computed again: a plan gives its rows in one order.
        if workers is None and has_windows(node):
            # one column at a time would compute the windows again for each
            read = read | slot.in_use(node)
        elif workers is None:
            read = read | _read_later(node, calling)
            if _are_groups(node):  # all of these at once cost little more
                read |= slot.in_use(node)
        wanted = [name for name in names if name in read - have] or names[:1]
        if workers is not None and not have:
            # The others could not be computed later in the same places. The
            # rows of a group-by are few enough to have all of them.
            more = names if isinstance(node, Aggregate) else _rounded(node)
            wanted = [name for name in names if name in {*wanted, *more}]
        below = node.input if isinstance(node, Beside) else _unslotted(node)
        query = LazyDataFrame(below, below.resolve_schema()).select(*wanted)
        reusable = (
            functools.partial(_is_kept, calling=calling)
            if workers is None
            else _kept_or_rounds
        )
        slot.is_running = True
        try:
            plan = _on_kept_rows(query._plan, reusable, workers, asked)
        finally:
            slot.is_running = False
        query = LazyDataFrame(plan, plan.resolve_schema())
        old = slot.kept
        if workers is not None and old is None:
            slot.keep(wanted, _keep(query, workers, asked))
        else:
            new = collect(query, workers, asked)
            if old is not None:
                here = old if isinstance(old, DataFrame) else old.frame()
                new = side_by_side([here, new])
            slot.keep(new.columns, new)
    assert slot.kept is not None
    return slot.kept


def _keep(
    query: LazyDataFrame, workers: Workers, asked: tuple[Read, ...]
) -> DataFrame | Kept:
    """The result of ``query``, which stays with the workers if it is large."""
    for read in reads(query._plan):
        read.check()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # as in ``_collect``
        try:
            kept = keep_on(workers, query._get_optimized_plan())
        except NotImplementedError:
            kept = None  # tried once more, to tell why
    return collect(query, workers, asked) if kept is None else kept


def without_rows(node: LogicalPlan) -> DataFrameSource:
    schema = node.resolve_schema()
    names = tuple(schema.names)
    empty = _empty(names, tuple(schema[name].to_pandas_dtype() for name in names))
    source = copy.copy(empty)
    # an object of its own: nodes are told apart by it
    source.df = empty.df._constructor_from_mgr(empty.df._mgr, axes=empty.df.axes)
    source._frame_schema = [schema]
    source._cached_schema = None
    return source


@functools.lru_cache(maxsize=256)
def _empty(names: tuple[str, ...], dtypes: tuple[Any, ...]) -> DataFrameSource:
    empty = {dtype: Series([], dtype=dtype) for dtype in set(dtypes)}
    columns = {name: empty[dtype] for name, dtype in zip(names, dtypes, strict=True)}
    return DataFrameSource(DataFrame(columns))


def _sources(
    plan: LogicalPlan, above: LogicalPlan | None
) -> Iterator[tuple[DataFrameSource, set[str]]]:
    """Every DataFrame source of a pruned plan and the columns read of it."""
    if isinstance(plan, DataFrameSource):
        if plan.columns is not None:
            yield plan, set(plan.columns)
        elif isinstance(above, Project):
            refs = (get_referenced_columns(expr) for expr in above.exprs)
            yield plan, set().union(*refs)
        else:
            yield plan, set(plan.resolve_schema().names)
    for child in plan.children():
        yield from _sources(child, plan)


def is_worth_keeping(node: LogicalPlan, names: set[str]) -> bool:
    """Whether computing one column after the other repeats much work.

    Not for rows that are kept already, or only read from a source and
    filtered: then a column that nobody asks for would cost more.
    """
    slot = slot_of(node)
    if slot is not None and names and slot.columns >= names:
        return False
    if isinstance(node, (Project, Filter, Beside)):
        return is_worth_keeping(node.children()[0], set())
    return bool(node.children())


def _unslotted(node: LogicalPlan) -> LogicalPlan:
    out = copy.copy(node)
    out.__dict__.pop(_SLOT, None)
    return out
