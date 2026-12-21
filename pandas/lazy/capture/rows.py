"""
The plan side of a captured frame: rows, their index, and running a query.

``Rows`` is one set of rows. Frames and columns that share a ``Rows`` are
aligned by construction, so their columns combine into one expression; anything
else needs eager's index alignment and is not captured.

Eager's index never enters the engine as an index. It is one of two kinds:

``range``
    A default index. Nothing is stored.
``columns``
    Ordinary columns under reserved names, set as the index of the result.

A default index stops being one when rows are dropped or moved: the surviving
rows keep their old labels. Numbering the rows blocks the pushdown of whatever
comes above, and often nobody looks at the labels. So there ``Rows`` keeps two
plans: ``plain`` without labels, for every query that does not return them, and
``labelled`` with them. In all other cases the two are one plan, and pruning
drops labels that nobody reads.
"""

from __future__ import annotations

import copy
from dataclasses import (
    dataclass,
    field,
    fields,
)
import itertools
from typing import (
    TYPE_CHECKING,
    Literal,
)
import warnings

from pandas import (
    DataFrame,
    Index,
    MultiIndex,
    RangeIndex,
    Series,
    concat,
    isna,
)

from pandas.lazy.backends.convert import LazyFallbackWarning
from pandas.lazy.expr import col
from pandas.lazy.ir import FieldRef
from pandas.lazy.optimize import (
    Optimizer,
    ProjectionPruning,
)
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.plan import (
    DataFrameSource,
    LogicalPlan,
    Project,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Hashable,
        Iterable,
        Iterator,
    )

    from pandas.lazy.expr import Expr
    from pandas.lazy.frame import LazyDataFrame

INDEX_PREFIX = "__capture_index_"
_SLOT = "_capture_slot"


class Unsupported(Exception):
    """The call has no plan with eager's answer: run it in eager pandas."""


@dataclass(frozen=True)
class RowIndex:
    """Which index the rows have (see the module docstring)."""

    kind: Literal["range", "columns"]
    names: tuple[Hashable, ...] = ()
    # the plan's columns that hold the levels, for ``columns``
    columns: tuple[str, ...] = ()

    @classmethod
    def of(cls, names: Iterable[Hashable], taken: Iterable[str] = ()) -> RowIndex:
        """An index held in columns, under names that are not ``taken``."""
        names, taken = tuple(names), set(taken)
        numbers = itertools.count()
        free = (f"{INDEX_PREFIX}{i}" for i in numbers)
        columns = itertools.islice((c for c in free if c not in taken), len(names))
        return cls("columns", names, tuple(columns))

    def build(self, out: DataFrame) -> DataFrame:
        """``out`` with its index columns made the index.

        Not ``set_index``, which turns evenly spaced integers of any width
        into an int64 RangeIndex: a type would depend on the values.
        """
        labels = out[list(self.columns)]
        index = (
            Index(labels.iloc[:, 0]).rename(self.names[0])
            if len(self.columns) == 1
            else MultiIndex.from_frame(labels, names=self.names)
        )
        return out.drop(columns=labels.columns).set_axis(index, axis=0)


RANGE = RowIndex("range")


def stored_names(labels: Iterable[Hashable]) -> dict[Hashable, str]:
    """A name for each label that a plan accepts: the label itself if it can."""
    labels = list(labels)
    names: dict[Hashable, str] = {}
    taken = set(labels)
    for i, label in enumerate(labels):
        name = label
        if not isinstance(name, str) or name.startswith("__"):
            name = f"column {i}"
            while name in taken:
                name += "_"
        names[label] = name
    return names


@dataclass
class _Slot:
    """What is known of the result of one plan node, kept on the node.

    It lives as long as a plan that contains the node, so a kept result is
    freed with the last proxy that can use it.
    """

    runs: int = 0
    kept: DataFrame | None = None


@dataclass
class Rows:
    plain: LazyDataFrame
    labelled: LazyDataFrame
    index: RowIndex
    # the index itself, while the rows are those of a source DataFrame
    given: Index | None = field(default=None, repr=False)
    _count: int | None = field(default=None, repr=False)
    # the rows these were filtered from, and the filter: enough to count them
    _filtered: tuple[LazyDataFrame, Expr] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self._mark()

    def _mark(self) -> None:
        for ldf in (self.plain, self.labelled):
            if not isinstance(ldf._plan, DataFrameSource):
                ldf._plan.__dict__.setdefault(_SLOT, _Slot())

    @classmethod
    def of_frame(cls, df: DataFrame) -> tuple[Rows, dict[Hashable, Expr]]:
        """The rows of a DataFrame, and its columns as expressions."""
        columns = stored_names(df.columns)
        data = df.set_axis(list(columns.values()), axis=1)
        given = df.index
        index = RANGE
        # the same labels as a default index, which needs no column
        if not (
            type(given) is RangeIndex
            and given.start == 0
            and given.step == 1
            and given.name is None
        ):
            index = RowIndex.of(given.names)
            levels = {
                name: Series(given.get_level_values(i), index=given)
                for i, name in enumerate(index.columns)
            }
            data = concat([data, DataFrame(levels, index=given)], axis=1)
        # labels were moved to columns, and the engine carries no index
        ldf = data.set_axis(RangeIndex(len(data)), axis=0).lazy()  # type: ignore[no-untyped-call]
        rows = cls(ldf, ldf, index, given, len(df))
        return rows, {label: col(name) for label, name in columns.items()}

    @classmethod
    def unlabelled(cls, ldf: LazyDataFrame) -> Rows:
        """Rows with a default index."""
        return cls(ldf, ldf, RANGE)

    # --- columns ---

    def add(self, name: str, expr: Expr) -> str:
        """Add a column; return the name it got.

        Columns are only ever added, so an expression built earlier over these
        rows still reads the values it was built from.
        """
        taken = set(self.labelled.columns)
        stored = name
        n = 0
        while stored in taken or stored.startswith("__"):
            n += 1
            stored = f"{name.strip('_')}__v{n}"
        shared = self.plain is self.labelled
        self.plain = self.plain.with_columns(expr.alias(stored))
        self.labelled = (
            self.plain if shared else self.labelled.with_columns(expr.alias(stored))
        )
        self._mark()
        return stored

    # --- row operations ---

    def derive(
        self,
        columns: dict[Hashable, Expr],
        op: Callable[[LazyDataFrame], LazyDataFrame],
        *,
        keeps_labels: bool = False,
        by_label: bool = False,
    ) -> tuple[Rows, dict[Hashable, Expr]]:
        """New rows: ``op`` applied to these, then projected to ``columns``.

        ``keeps_labels``: the result's default index is still ``0 .. n - 1``.
        ``by_label``: ``op`` reads the labels.
        """
        names = stored_names(columns)
        exprs = [expr.alias(names[label]) for label, expr in columns.items()]
        new = {label: col(name) for label, name in names.items()}
        if self.index.kind == "range" and keeps_labels:
            return Rows.unlabelled(op(self.plain).select(*exprs)), new
        labelled, index = self.with_labels()
        labels = [col(name) for name in index.columns]
        with_labels = op(labelled).select(*labels, *exprs)
        # Numbering the rows of a source hides nothing that could be pushed.
        one_plan = by_label or self.given is not None
        if one_plan or (self.index.kind == "columns" and self.plain is self.labelled):
            return Rows(with_labels, with_labels, index), new
        return Rows(op(self.plain).select(*exprs), with_labels, index), new

    def filter(
        self, columns: dict[Hashable, Expr], mask: Expr
    ) -> tuple[Rows, dict[Hashable, Expr]]:
        out, new = self.derive(columns, lambda ldf: ldf.filter(mask))
        out._filtered = (self.plain, mask)
        return out, new

    def with_labels(self) -> tuple[LazyDataFrame, RowIndex]:
        """The labelled plan with a default index written out as a column."""
        if self.index.kind != "range":
            return self.labelled, self.index
        index = RowIndex.of([None], self.labelled.columns)
        return self.labelled.with_row_index(index.columns[0]), index

    # --- running ---

    def collect(self, columns: dict[Hashable, Expr]) -> DataFrame:
        """The rows as a DataFrame of ``columns``, with eager's index."""
        labels = [] if self.given is not None else list(self.index.columns)
        names = [f"out{i}" for i in range(len(columns))]
        exprs = [
            expr.alias(name) for name, expr in zip(names, columns.values(), strict=True)
        ]
        query = self.labelled.select(*(col(name) for name in labels), *exprs)
        out = run(query)
        self._keep(dict(zip(names, columns.values(), strict=True)), labels, out)
        if self.given is not None:
            out = out.set_axis(self.given, axis=0)
        elif labels:
            out = self.index.build(out)
        self._count = len(out)
        return out.set_axis(Index(list(columns)), axis=1)

    def labels(self) -> Index:
        """The index alone."""
        if self.given is not None:
            return self.given
        if self.index.kind == "range":
            return RangeIndex(self.count())
        out = run(self.labelled.select(*(col(name) for name in self.index.columns)))
        return self.index.build(out).index

    def _keep(
        self, columns: dict[str, Expr], labels: list[str], out: DataFrame
    ) -> None:
        """Let later queries over the rows start from a returned result."""
        stored = {
            expr._ir.name: name
            for name, expr in columns.items()
            if isinstance(expr._ir, FieldRef)
        }
        if not stored:
            return
        data = out[list(stored.values())].set_axis(list(stored), axis=1)
        with_labels = concat([out[labels], data], axis=1) if labels else data
        for ldf, rows in ((self.labelled, with_labels), (self.plain, data)):
            slot = _slot(ldf._plan)
            if slot is not None and (
                slot.kept is None or set(slot.kept.columns) < set(rows.columns)
            ):
                slot.kept = rows

    def aggregate(self, exprs: list[Expr]) -> list[object]:
        """One value per expression, computed over the rows."""
        named = [expr.alias(f"out{i}") for i, expr in enumerate(exprs)]
        out = run(self.plain.agg(*named))
        return [out[name].iloc[0] for name in out.columns]

    def count(self) -> int:
        if self._count is None:
            for ldf in (self.plain, self.labelled):
                slot = _slot(ldf._plan)
                if slot is not None and slot.kept is not None:
                    self._count = len(slot.kept)
                    return self._count
            if self._filtered is not None:
                rows, mask = self._filtered
                query = rows.select(mask.alias("value")).agg(
                    col("value").sum().alias("value")
                )
            else:
                first = col(self.plain.columns[0]).is_null()
                query = self.plain.select(first.alias("value")).agg(
                    col("value").count().alias("value")
                )
            count = run(query)["value"].iloc[0]
            # the sum of a nullable mask without a valid value is missing
            self._count = 0 if isna(count) else int(count)
        return self._count


# --- running a query, with results reused across queries ---


def run(query: LazyDataFrame) -> DataFrame:
    """Collect ``query``, reusing rows an earlier query already computed.

    The first query over some rows runs as one plan, so that nothing is
    computed that it does not need. When a second one arrives over the same
    rows they are computed once (only the columns read) and kept.
    """
    plan = _reuse(query._plan)
    if plan is not query._plan:
        query = type(query)(plan, plan.resolve_schema())
    return _collect(query)


def _collect(query: LazyDataFrame) -> DataFrame:
    with warnings.catch_warnings():
        # Eager warns of neither: which engine runs a step, and NumPy's "mean
        # of empty slice", which it catches itself.
        warnings.simplefilter("ignore", LazyFallbackWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        result = query.collect(use_physical_planner=True)
    return result  # type: ignore[return-value]


def _slot(plan: LogicalPlan) -> _Slot | None:
    return plan.__dict__.get(_SLOT)


def _reuse(root: LogicalPlan) -> LogicalPlan:
    """``root`` reading kept rows where an earlier query needed the same."""

    def seen_before(slot: _Slot) -> bool:
        slot.runs += 1
        return slot.runs > 1 or slot.kept is not None

    return _on_kept_rows(root, seen_before)


def _on_kept_rows(root: LogicalPlan, wanted: Callable[[_Slot], bool]) -> LogicalPlan:
    """``root`` with the topmost nodes that are ``wanted`` computed and kept."""
    # Stand-ins without rows take the nodes' place, so that column pruning
    # tells which columns the query reads of each.
    nodes: dict[int, LogicalPlan] = {}  # id of the stand-in's frame -> node
    seen: dict[int, LogicalPlan] = {}

    def visit(node: LogicalPlan) -> LogicalPlan:
        if id(node) not in seen:
            slot = _slot(node)
            if slot is not None and wanted(slot):
                stand_in = _without_rows(node)
                nodes[id(stand_in.df)] = node
                seen[id(node)] = stand_in
            else:
                seen[id(node)] = _with_children(node, visit)
        return seen[id(node)]

    plan = visit(root)
    if not nodes:
        return root
    plan = Optimizer([ProjectionPruning()]).optimize(plan)
    read: dict[int, set[str]] = {key: set() for key in nodes}
    for source, columns in _sources(plan, None):
        if id(source.df) in read:
            read[id(source.df)] |= columns
    kept = {key: _keep_columns(node, read[key]) for key, node in nodes.items()}

    def fill(node: LogicalPlan) -> LogicalPlan:
        if isinstance(node, DataFrameSource) and id(node.df) in kept:
            df = kept[id(node.df)]
            if node.columns is not None:
                df = df[list(node.columns)]
            return DataFrameSource(df)
        return _with_children(node, fill)

    return fill(plan)


def _keep_columns(node: LogicalPlan, read: set[str]) -> DataFrame:
    """The rows of ``node``, computed unless they are kept; at least ``read``."""
    from pandas.lazy.frame import LazyDataFrame

    slot = _slot(node)
    assert slot is not None
    names = node.resolve_schema().names
    have = set() if slot.kept is None else set(slot.kept.columns)
    if slot.kept is None or not read <= have:
        # A row count reads no column, but needs one to count. Columns already
        # kept are not computed again: a plan gives its rows in one order.
        wanted = [name for name in names if name in read - have] or names[:1]
        query = LazyDataFrame(_unslotted(node), node.resolve_schema()).select(*wanted)
        plan = _on_kept_rows(query._plan, lambda below: below.kept is not None)
        query = LazyDataFrame(plan, plan.resolve_schema())
        new = _collect(query)
        if slot.kept is not None:
            new = concat([slot.kept, new], axis=1)
        slot.kept = new
    assert slot.kept is not None
    return slot.kept


def _without_rows(node: LogicalPlan) -> DataFrameSource:
    schema = node.resolve_schema()
    dtypes = {name: schema[name].to_pandas_dtype() for name in schema.names}
    return DataFrameSource(
        DataFrame({name: Series([], dtype=dtype) for name, dtype in dtypes.items()})
    )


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


def _unslotted(node: LogicalPlan) -> LogicalPlan:
    out = copy.copy(node)
    out.__dict__.pop(_SLOT, None)
    return out


def _with_children(
    node: LogicalPlan, visit: Callable[[LogicalPlan], LogicalPlan]
) -> LogicalPlan:
    """``node`` over visited children; ``node`` itself when none changed."""
    changes: dict[str, object] = {}
    for f in fields(node):  # type: ignore[arg-type]
        value = getattr(node, f.name)
        if isinstance(value, LogicalPlan):
            new = visit(value)
            if new is not value:
                changes[f.name] = new
        elif isinstance(value, tuple) and any(
            isinstance(item, LogicalPlan) for item in value
        ):
            items = tuple(visit(item) for item in value)
            if any(a is not b for a, b in zip(items, value, strict=True)):
                changes[f.name] = items
    if not changes:
        return node
    out = copy.copy(node)
    out.__dict__.pop(_SLOT, None)
    out.__dict__.update(changes)
    out._cached_schema = None
    return out
