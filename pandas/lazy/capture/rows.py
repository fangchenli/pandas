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
``labelled`` with them, made when first asked for. The rows of a source are
numbered by a column of the source, which blocks nothing. In all other cases
the two are one plan, and pruning drops labels that nobody reads.
"""

from __future__ import annotations

import bisect
import copy
from dataclasses import (
    dataclass,
    field,
    fields,
)
import functools
import itertools
import operator
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
)
import warnings
import weakref

import numpy as np
import pyarrow as pa

from pandas.core.dtypes.common import is_integer_dtype

from pandas import (
    CategoricalDtype,
    DataFrame,
    Index,
    MultiIndex,
    RangeIndex,
    Series,
    concat,
    isna,
    option_context,
)
from pandas.core.arrays import (
    ArrowExtensionArray,
    BaseMaskedArray,
    DatetimeArray,
    TimedeltaArray,
)
from pandas.lazy.backends.convert import LazyFallbackWarning
from pandas.lazy.capture.reads import (
    reads,
    workers_of,
)
from pandas.lazy.distributed.kept import KeptSource
from pandas.lazy.distributed.run import keep_on
from pandas.lazy.expr import (
    Expr,
    col,
    lit,
)
from pandas.lazy.expr_props import (
    ROW_WISE_FUNCTIONS,
    child_nodes,
    is_row_wise,
)
from pandas.lazy.ir import (
    Alias,
    Call,
    Cast,
    FieldRef,
    Literal as Constant,
)
from pandas.lazy.naming import extract_output_name
from pandas.lazy.optimize import (
    Optimizer,
    ProjectionPruning,
)
from pandas.lazy.optimize.shifted_sums import _shifted as shifted
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.plan import (
    _FRAME_STATS,
    Aggregate,
    DataFrameSource,
    Filter,
    LogicalPlan,
    Project,
    Sort,
    TimeRolling,
)
from pandas.lazy.type_inference import infer_expr_dtype

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Hashable,
        Iterable,
        Iterator,
    )

    from pandas.lazy.capture.reads import Read
    from pandas.lazy.distributed.kept import Kept
    from pandas.lazy.distributed.run import Workers
    from pandas.lazy.frame import LazyDataFrame
    from pandas.lazy.ir import IRNode
    from pandas.lazy.types import (
        LazyDtype,
        Schema,
    )

INDEX_PREFIX = "__capture_index_"
_MEMBER_PREFIX = "__capture_member_"
_SLOT = "_capture_slot"


class Unsupported(Exception):
    """The call has no plan with eager's answer: run it in eager pandas."""


# What a step without a plan raises, here or where the plan is checked: eager
# pandas does it then, or raises its own error. Anything else, such as an
# ``AttributeError``, is a mistake in this code and must not pass for that.
REFUSALS = (
    *(Unsupported, TypeError, ValueError, KeyError, NotImplementedError),
    *(OverflowError, pa.ArrowException),
)


def reason(err: Exception) -> str:
    """Why a step has no plan, for the report."""
    return str(err) if isinstance(err, Unsupported) else type(err).__name__


def as_output(expr: Expr, name: str) -> Expr:
    """``expr`` as an output column. A column that has the name stays as it is:
    the optimizer moves a selection of plain columns, not one of aliases."""
    node = expr._ir
    return (
        expr if isinstance(node, FieldRef) and node.name == name else expr.alias(name)
    )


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
        index = (
            Index(out[self.columns[0]]).rename(self.names[0])
            if len(self.columns) == 1
            else MultiIndex.from_frame(select(out, self.columns), names=self.names)
        )
        rest = [name for name in out.columns if name not in self.columns]
        out = select(out, rest)
        out.index = index
        return out


RANGE = RowIndex("range")


def select(
    df: DataFrame, names: Iterable[str], labels: Iterable[Hashable] | None = None
) -> DataFrame:
    """The columns ``names`` of ``df``, called ``labels`` if given.

    Not ``df[names]``, which copies the values and takes longer to find a few
    names than a small query takes to run.
    """
    names = list(names)
    columns = {i: df[name] for i, name in enumerate(names)}
    out = DataFrame(columns, index=None if columns else df.index, copy=False)
    out.columns = Index(names if labels is None else list(labels))
    return out


def _conjuncts(ir: IRNode) -> list[IRNode]:
    if isinstance(ir, Call) and ir.function == "and_":
        return [part for arg in ir.args for part in _conjuncts(arg)]
    return [ir]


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
class _Slot:
    """What is known of the result of one plan node, kept on the node.

    It lives as long as a plan that contains the node, so a kept result is
    freed with the last proxy that can use it.
    """

    runs: int = 0
    columns: set[str] = field(default_factory=set)  # those of ``kept``
    # the rows this is the plan of, to see whether the caller still has them
    owners: list[weakref.ref[Rows]] = field(default_factory=list)
    _kept: DataFrame | Kept | Callable[[], DataFrame] | None = None
    _source: DataFrameSource | None = None  # made of it

    def in_use(self, node: LogicalPlan) -> set[str]:
        """The columns that the caller still has, if this is of ``node``."""
        found: set[str] = set()
        for ref in self.owners:
            rows = ref()
            if rows is not None:
                found |= rows.in_use(node)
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
    """The rows of ``input`` with a column that eager pandas computed.

    Its slot keeps the column from the start, so a query always reads kept rows
    here (see ``_reuse``) and the engine never meets this node.
    """

    input: LogicalPlan
    schema: Schema  # of the column alone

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
        node = cls(ldf._plan, source.resolve_schema())
        out = type(ldf)(node, node.resolve_schema())
        _mark(out)
        slot = _slot(node)
        assert slot is not None
        slot.keep(column.columns, source.df)
        return out


@dataclass(frozen=True)
class Groups:
    """The rows of a group-by before eager's sort by key.

    ``ldf`` sorted by ``keys`` is the same rows in eager's order. No two rows
    have the same keys, so ``keys`` also settle the ties of any other sort.
    """

    ldf: LazyDataFrame
    keys: tuple[str, ...]
    computed: LazyDataFrame  # ``ldf`` before columns were added

    @classmethod
    def of(cls, ldf: LazyDataFrame, keys: Iterable[str]) -> Groups:
        _mark(ldf)
        return cls(ldf, tuple(keys), ldf)

    def with_column(self, added: Expr) -> Groups:
        ldf = self.ldf.with_columns(added)
        _mark(ldf)
        return Groups(ldf, self.keys, self.computed)


# Sorting this few groups is as fast as finding the positions of the top rows.
_MIN_GROUPS_TO_RANK = 20_000
_MAX_ROWS_TO_RANK = 64
# Few enough rows to sort as Python values.
_FEW_ROWS = 10_000


class Rows:
    """One set of rows (see the module docstring)."""

    def __init__(
        self,
        plain: LazyDataFrame,
        labelled: LazyDataFrame | Callable[[], LazyDataFrame],
        index: RowIndex,
        *,
        given: Index | None = None,
        source: DataFrame | None = None,
        groups: Groups | None = None,
    ) -> None:
        self._holders: dict[int, weakref.ref[Any]] = {}  # frames and columns
        self._plain = plain  # a source's columns are there already
        if given is None:
            self.plain = plain
        self._labelled = labelled
        self.index = index
        # the index itself, while the rows are those of a source DataFrame
        self.given = given
        self._index: Index | None = given  # the same, or once it was computed
        self._source = source
        self._count = None if given is None else len(given)
        # columns added to the plans, in order
        self._added: list[Expr | DataFrame] = []
        self._stored: dict[tuple[object, ...], str] = {}  # what ``as_column`` added
        # the rows these were filtered from, and the filter: enough to count them
        self._filtered: tuple[LazyDataFrame, Expr] | None = None
        self._numbered: LazyDataFrame | None = None
        # rows that have all of these labels, each at least as often
        self._from: Rows | None = None
        # the same rows unsorted, if they are groups in the order of their keys
        self.groups = groups
        # those and the sort, if these rows are groups sorted by something else
        self._resorted: _Resorted | None = None
        # finds the labels of a few rows at the top of such a sort
        self._top: Callable[[], DataFrame | None] | None = None
        # single values computed over the rows: by the expression, see _key
        self._computed: dict[object, object] = {}
        # tests of membership in other rows' values: flag -> (key, values)
        self._members: dict[str, tuple[Expr, LazyDataFrame]] = {}
        if given is None and not callable(labelled):
            _mark(labelled)

    @property
    def plain(self) -> LazyDataFrame:
        return self._plain

    @plain.setter
    def plain(self, ldf: LazyDataFrame) -> None:
        self._plain = ldf
        _mark(ldf)
        slot = _slot(ldf._plan)
        if slot is not None:
            slot.owners.append(weakref.ref(self))

    def held_by(self, proxy: Any) -> None:
        """``proxy`` is a frame or a column of these rows, for now."""
        self._holders[id(proxy)] = weakref.ref(proxy)

    def in_use(self, plan: LogicalPlan) -> set[str]:
        """The columns of ``plan`` that frames and columns still around have,
        if it is the plan of these rows."""
        if self._plain._plan is not plan:
            return set()
        found: set[str] = set()
        for holder in self._holders.values():
            proxy = holder()
            if proxy is not None and proxy._rows is self:
                for expr in proxy._expressions():
                    found |= get_referenced_columns(expr)
        return found

    @property
    def labelled(self) -> LazyDataFrame:
        if callable(self._labelled):
            self._labelled = self._with_added(self._labelled())
        return self._labelled

    @property
    def _one_plan(self) -> bool:
        return self._labelled is self.plain

    def _with_added(self, ldf: LazyDataFrame) -> LazyDataFrame:
        for added in self._added:
            if isinstance(added, DataFrame):
                ldf = Beside.of(ldf, added)
            else:
                ldf = self._with_flags(ldf, [added]).with_columns(added)
        _mark(ldf)
        return ldf

    @classmethod
    def of_frame(cls, df: DataFrame) -> tuple[Rows, dict[Hashable, Expr]]:
        """The rows of a DataFrame, and its columns as expressions."""
        columns = stored_names(df.columns)
        names = list(columns.values())
        if names == list(df.columns):
            data = df.copy(deep=False)
        else:
            data = df.set_axis(names, axis=1)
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
            data = data.set_axis(RangeIndex(len(data)), axis=0)
        share_statistics(df, data)
        ldf = data.lazy()  # type: ignore[no-untyped-call]
        rows = cls(ldf, ldf, index, given=given, source=data)
        return rows, {label: col(name) for label, name in columns.items()}

    @classmethod
    def unlabelled(cls, ldf: LazyDataFrame, groups: Groups | None = None) -> Rows:
        """Rows with a default index."""
        return cls(ldf, ldf, RANGE, groups=groups)

    # --- columns ---

    def add(self, name: str, expr: Expr) -> str:
        """Add a column; return the name it got.

        Columns are only ever added, so an expression built earlier over these
        rows still reads the values it was built from.
        """
        stored = self._free_name(name)
        shared = self._one_plan
        added = expr.alias(stored)
        self.plain = self._with_flags(self.plain, [added]).with_columns(added)
        _mark(self.plain)
        if shared:
            self._labelled = self.plain
        elif not callable(self._labelled):
            labelled = self._with_flags(self._labelled, [added])
            self._labelled = labelled.with_columns(added)
            _mark(self._labelled)
        self._added.append(added)
        if self.groups is not None:
            self.groups = (
                self.groups.with_column(added) if self._by_row([added]) else None
            )
        self._numbered = None
        return stored

    def _free_name(self, name: str) -> str:
        taken = {*self.plain.columns, *self.index.columns}
        stored = name
        n = 0
        while stored in taken or stored.startswith("__"):
            n += 1
            stored = f"{name.strip('_')}__v{n}"
        return stored

    def attach(self, name: str, values: Series) -> Expr:
        """Add a column of values, given in the order of the rows."""
        stored = self._free_name(name)
        column = values.to_frame(stored).set_axis(RangeIndex(len(values)), axis=0)
        shared = self._one_plan
        self.plain = Beside.of(self.plain, column)
        if shared:
            self._labelled = self.plain
        elif not callable(self._labelled):
            self._labelled = Beside.of(self._labelled, column)
        self._added.append(column)
        self.groups = self._numbered = None
        return col(stored)

    def as_column(self, name: str, expr: Expr) -> Expr:
        """``expr`` as a plain column, added once; the engine has faster windows
        over those than over computed keys."""
        if isinstance(expr._ir, FieldRef):
            return expr
        key = _key(expr._ir)
        if key is None:
            return col(self.add(name, expr))
        if key not in self._stored:
            self._stored[key] = self.add(name, expr)
        return col(self._stored[key])

    def member(self, key: Expr, values: LazyDataFrame) -> Expr:
        """Whether ``key`` is among the values of a one-column plan.

        No plan has this as an expression. A filter on it is a semi or anti
        join (see ``filter``), any other use a left join that adds a flag.
        """
        flag = f"{_MEMBER_PREFIX}{len(self._members)}"
        self._members[flag] = key, values
        return col(flag).is_not_null()

    def _flag(self, ir: IRNode) -> str | None:
        """The flag ``ir`` tests, if it is an expression of ``member``."""
        if isinstance(ir, Cast):  # to another storage of true and false
            ir = ir.arg
        if isinstance(ir, Call) and ir.function == "is_not_null":
            (arg,) = ir.args
            if isinstance(arg, FieldRef) and arg.name in self._members:
                return arg.name
        return None

    def _with_flags(self, ldf: LazyDataFrame, exprs: Iterable[Expr]) -> LazyDataFrame:
        """``ldf`` with the flags of ``member`` that ``exprs`` read."""
        if not self._members:
            return ldf
        read = set().union(*(get_referenced_columns(expr) for expr in exprs))
        for flag in self._members.keys() & read - set(ldf.columns):
            key, values = self._members[flag]
            ldf, on = self._key_column(ldf, flag, key)
            name = f"{flag}_value"  # not a name that ``ldf`` has
            values = values.select(col(values.columns[0]).alias(name))
            unique = values.distinct().with_columns(lit(1).alias(flag))
            columns = [col(c) for c in ldf.columns]
            ldf = ldf.join(unique, left_on=on, right_on=name, how="left")
            ldf = ldf.select(*columns, col(flag))
        return ldf

    @staticmethod
    def _key_column(
        ldf: LazyDataFrame, flag: str, key: Expr
    ) -> tuple[LazyDataFrame, str]:
        if isinstance(key._ir, FieldRef):
            return ldf, key._ir.name
        name = f"{flag}_key"
        return ldf.with_columns(key.alias(name)), name

    def _filtered_by(self, ldf: LazyDataFrame, mask: Expr) -> LazyDataFrame:
        """``ldf`` filtered, by joins where the mask tests membership."""
        joins: list[tuple[str, Literal["semi", "anti"]]] = []
        rest: list[Expr] = []
        for ir in _conjuncts(mask._ir):
            inverted = isinstance(ir, Call) and ir.function == "invert"
            flag = self._flag(ir.args[0] if inverted else ir)  # type: ignore[attr-defined]
            if flag is None:
                rest.append(Expr(ir))
            else:
                joins.append((flag, "anti" if inverted else "semi"))
        if rest:
            other = functools.reduce(operator.and_, rest)
            ldf = self._with_flags(ldf, [other]).filter(other)
        for flag, how in joins:
            key, values = self._members[flag]
            ldf, on = self._key_column(ldf, flag, key)
            # the values keep their name: the optimizer filters a large table
            # by the keys first, but does not look for its column behind another
            ldf = ldf.join(values, left_on=on, right_on=values.columns[0], how=how)  # type: ignore[arg-type]
        return ldf

    def reading(self, exprs: Iterable[Expr]) -> LazyDataFrame:
        """A plan of these rows with all that ``exprs`` read.

        It has the labels only if one of them does.
        """
        exprs = list(exprs)
        labels = set(self.index.columns)
        if labels and any(get_referenced_columns(expr) & labels for expr in exprs):
            return self._with_flags(self.labelled, exprs)
        return self._with_flags(self.plain, exprs)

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
        exprs = [as_output(expr, names[label]) for label, expr in columns.items()]
        new = {label: col(name) for label, name in names.items()}
        if self.index.kind == "range" and keeps_labels:
            plain = self._with_flags(self.plain, exprs)
            return Rows.unlabelled(op(plain).select(*exprs)), new
        index = self._labels_index()
        labels = [col(name) for name in index.columns]

        def with_labels() -> LazyDataFrame:
            labelled = self._with_flags(self.with_labels()[0], exprs)
            return op(labelled).select(*labels, *exprs)

        if by_label or (self.index.kind == "columns" and self._one_plan):
            one = with_labels()
            rows = Rows(one, one, index)
        else:
            plain = self._with_flags(self.plain, exprs)
            rows = Rows(op(plain).select(*exprs), with_labels, index)
        rows._from = self
        return rows, new

    @property
    def n_levels(self) -> int:
        return 1 if self.index.kind == "range" else len(self.index.columns)

    @property
    def has_unique_labels(self) -> bool:
        """Whether no two rows have the same label, as far as that is known."""
        if self.index.kind == "range":
            return True
        if self._index is not None:
            return self._index.is_unique
        return self._from is not None and self._from.has_unique_labels

    def _by_row(self, exprs: Iterable[Expr]) -> bool:
        """Whether ``exprs`` read one row at a time, and no ``member`` flag."""
        return all(
            is_row_wise(expr._ir)
            and not get_referenced_columns(expr) & self._members.keys()
            for expr in exprs
        )

    def sort(
        self, columns: dict[Hashable, Expr], by: list[str], descending: list[bool]
    ) -> tuple[Rows, dict[Hashable, Expr]]:
        """These rows sorted; ties keep their order."""
        out, new = self.derive(
            columns, lambda ldf: ldf.sort(*by, descending=descending)
        )
        groups = self.groups
        if groups is None or not self._by_row(columns.values()):
            return out, new
        # one sort instead of two: eager's order by key only settles the ties
        rest = [key for key in groups.keys if key not in by]
        order, down = [*by, *rest], [*descending, *(False for _ in rest)]
        exprs = [
            as_output(expr, name)
            for expr, name in zip(
                columns.values(), stored_names(columns).values(), strict=True
            )
        ]
        ldf = groups.ldf.sort(*order, descending=down)
        if self.index.kind == "columns":
            labels = [col(name) for name in self.index.columns]
            ldf = ldf.select(*labels, *exprs)
            return Rows(ldf, ldf, self.index), new
        rows = Rows(ldf.select(*exprs), out._labelled, out.index)
        rows._resorted = _Resorted(groups, order, down, exprs)
        return rows, new

    def slice(
        self, columns: dict[Hashable, Expr], start: int, length: int | None
    ) -> tuple[Rows, dict[Hashable, Expr]]:
        """``length`` of these rows, from position ``start``."""
        out, new = self.derive(
            columns, lambda ldf: ldf.slice(start, length), keeps_labels=start == 0
        )
        if (
            self._resorted is not None
            and not self._added
            and length is not None
            and length <= _MAX_ROWS_TO_RANK
            and self._by_row(columns.values())
        ):
            exprs = [
                as_output(expr, name)
                for expr, name in zip(
                    columns.values(), stored_names(columns).values(), strict=True
                )
            ]
            (label,) = out.index.columns
            out._top = functools.partial(
                self._resorted.top, start, length, exprs, label
            )
        return out, new

    def _labelled_to_run(self) -> LazyDataFrame:
        """``labelled``, for a query that runs now."""
        if self._top is not None and callable(self._labelled):
            top = self._top()
            if top is not None:
                self._labelled = self._with_added(top.lazy())  # type: ignore[no-untyped-call]
        return self.labelled

    def filter(
        self, columns: dict[Hashable, Expr], mask: Expr
    ) -> tuple[Rows, dict[Hashable, Expr]]:
        out, new = self.derive(columns, lambda ldf: self._filtered_by(ldf, mask))
        out._filtered = (self._with_flags(self.plain, [mask]), mask)
        return out, new

    def _labels_index(self) -> RowIndex:
        if self.index.kind != "range":
            return self.index
        return RowIndex.of([None], self.plain.columns)

    def with_labels(self) -> tuple[LazyDataFrame, RowIndex]:
        """The labelled plan with a default index written out as a column."""
        index = self._labels_index()
        if self.index.kind != "range":
            return self.labelled, index
        if self._numbered is None:
            name = index.columns[0]
            if self._source is None:
                self._numbered = self.labelled.with_row_index(name)
            else:
                # Numbering the rows in the plan would keep filters above it.
                numbers = Series(np.arange(len(self._source)), copy=False)
                data = self._source.copy(deep=False)
                data.insert(len(data.columns), name, numbers)
                share_statistics(self._source, data)
                self._numbered = self._with_added(data.lazy())  # type: ignore[no-untyped-call]
        return self._numbered, index

    # --- running ---

    def collect(self, columns: dict[Hashable, Expr]) -> DataFrame:
        """The rows as a DataFrame of ``columns``, with eager's index."""
        labels = [] if self._index is not None else list(self.index.columns)
        if not labels:
            ready = self._put_together(columns)
            if ready is not None:
                return ready
        names = [f"out{i}" for i in range(len(columns))]
        exprs = [
            as_output(expr, name)
            for name, expr in zip(names, columns.values(), strict=True)
        ]
        query = self._with_flags(self._labelled_to_run(), exprs)
        query = query.select(*(col(name) for name in labels), *exprs)
        out = run(query, of=self)
        self._keep(dict(zip(names, columns.values(), strict=True)), labels, out)
        if labels:
            out = self.index.build(out)
        else:
            out = out.copy(deep=False)  # what is kept has its own labels
            if self._index is not None:
                out.index = self._index
        self._index = out.index
        self._count = len(out)
        out.columns = Index(list(columns))
        return out

    def _put_together(self, columns: dict[Hashable, Expr]) -> DataFrame | None:
        """``collect`` without a query, if every column was computed before."""
        found = {}
        for i, expr in enumerate(columns.values()):
            node = expr._ir
            column = (
                _stored_column(self.plain._plan, node.name)
                if isinstance(node, FieldRef)
                else None
            )
            if column is None:
                return None
            found[i] = column
        if not found:
            return None
        out = DataFrame(found, copy=False)
        assert self._index is None or len(self._index) == len(out)
        if self._index is None:
            self._index = out.index
        self._count = len(out)
        out.index = self._index
        out.columns = Index(list(columns))
        return out

    def labels(self) -> Index:
        """The index alone."""
        if self._index is None:
            if self.index.kind == "range":
                return RangeIndex(self.count())
            labels = (col(name) for name in self.index.columns)
            out = run(self._labelled_to_run().select(*labels))
            self._index = self.index.build(out).index
        return self._index

    @property
    def is_ready(self) -> bool:
        """Whether the labels are known, so that values can be put beside them."""
        return self._index is not None

    def compute(self) -> None:
        """Compute every column that is still in use at once and keep them.

        For a caller that runs a step in eager pandas and is likely to go on
        with these rows. Asked one column at a time, the plan would run twice.
        """
        labels = self.index.columns
        plan = self.plain._plan
        in_use = self.in_use(plan) - {*labels}
        names = [name for name in self.plain.columns if name in in_use]
        if self._index is not None:
            names = [name for name in names if _stored_column(plan, name) is None]
        if not names:
            return
        if _is_worth_keeping(plan, {*names}) and workers_of(plan) is None:
            self.collect({name: col(name) for name in names})

    def _keep(
        self, columns: dict[str, Expr], labels: list[str], out: DataFrame
    ) -> None:
        """Let later queries over the rows start from a returned result.

        Most results are not read again, so the frame is made when one asks.
        """
        stored = {
            expr._ir.name: name
            for name, expr in columns.items()
            if isinstance(expr._ir, FieldRef)
        }
        if not stored:
            return

        def make(labels: list[str]) -> DataFrame:
            return select(out, [*labels, *stored.values()], [*labels, *stored])

        for ldf, index in ((self.labelled, labels), (self.plain, [])):
            slot = _slot(ldf._plan)
            names = {*index, *stored}
            if slot is not None and slot.columns < names:
                slot.keep(names, functools.partial(make, index))

    def has_value(self, expr: Expr) -> bool:
        """Whether ``aggregate`` knows the value already."""
        return _key(expr._ir) in self._computed

    def has_count(self) -> bool:
        return self._count is not None

    def aggregate(self, exprs: list[Expr], *, with_count: bool = False) -> list[object]:
        """One value per expression, computed over the rows.

        ``with_count``: find out the number of rows with them.

        A value asked for before is not computed again, nor is one that follows
        from known ones (see ``_FromOthers``).
        """
        others = [_share_missing(expr) or self._shifted_sum(expr) for expr in exprs]
        parts = [
            [expr] if other is None else other.parts
            for expr, other in zip(exprs, others, strict=True)
        ]
        with_count |= any(other is not None and other.takes_count for other in others)
        keys = [[_key(part._ir) or object() for part in group] for group in parts]
        missing = {
            key: part
            for group, names in zip(parts, keys, strict=True)
            for part, key in zip(group, names, strict=True)
            if key not in self._computed
        }
        known = self._computed
        if missing:
            if _has_windows(self.plain._plan):
                # The caller goes on from here, and to compute the windows for
                # one value and again for the rows costs more than to keep them.
                self.compute()
            outputs = [part.alias(f"out{i}") for i, part in enumerate(missing.values())]
            plan = self.reading(list(missing.values()))
            if with_count and self._count is None:
                one = f"{INDEX_PREFIX}one"
                outputs.append(col(one).count().alias("count"))
                plan = plan.with_columns(lit(1).alias(one))
            out = run(plan.agg(*outputs))
            if "count" in out.columns:
                self._count = int(out.pop("count").iloc[0])
            new = [out[name].iloc[0] for name in out.columns]
            known = {**known, **dict(zip(missing, new, strict=True))}
            self._computed.update(
                (key, value) for key, value in known.items() if type(key) is tuple
            )
        values = []
        for names, other in zip(keys, others, strict=True):
            value = known[names[0]]
            if other is not None:
                value = other.combine([known[name] for name in names], self._count)
            values.append(value)
        return values

    def _shifted_sum(self, expr: Expr) -> _FromOthers | None:
        """``sum(x), count(x), c`` for ``sum(x + c)`` of NumPy int64 values."""
        node = expr._ir
        if not isinstance(node, Call) or node.function != "sum" or node.kwargs:
            return None
        found = shifted(node.args[0])
        if found is None:
            return None
        base = Expr(found[0])
        schema = self.reading([base]).schema
        if infer_expr_dtype(found[0], schema).to_pandas_dtype() != np.dtype("int64"):
            return None  # narrower types wrap in the addition
        constant = found[1]

        def combine(known: list[Any], _: int | None) -> object:
            total = int(known[0]) + constant * int(known[1])
            # an int64 sum that overflows wraps around
            return np.int64((total + 2**63) % 2**64 - 2**63)

        return _FromOthers([base.sum(), base.count()], combine)

    def count(self) -> int:
        if self._count is None:
            for ldf in (self.plain, self._labelled):
                slot = None if callable(ldf) else _slot(ldf._plan)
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


@dataclass(frozen=True)
class _FromOthers:
    """A total that follows from other ones, and maybe the number of rows."""

    parts: list[Expr]
    combine: Callable[[list[Any], int | None], object]
    takes_count: bool = False


def _share_missing(expr: Expr) -> _FromOthers | None:
    """``isna().sum()`` and ``isna().mean()`` from the count of the values,
    which takes no column of flags, and for Arrow's arrays not even a look."""
    node = expr._ir
    if not isinstance(node, Call) or node.function not in ("sum", "mean"):
        return None
    flags = node.args[0]
    if (
        node.kwargs
        or not isinstance(flags, Call)
        or flags.function not in ("is_null", "is_not_null")
    ):
        return None
    of_missing, share = flags.function == "is_null", node.function == "mean"

    def combine(known: list[Any], n_rows: int | None) -> object:
        assert n_rows is not None
        found = n_rows - int(known[0]) if of_missing else int(known[0])
        if not share:
            return np.int64(found)
        return np.float64(found / n_rows if n_rows else np.nan)

    return _FromOthers([Expr(flags.args[0]).count()], combine, takes_count=True)


@dataclass(frozen=True)
class _Resorted:
    """Groups that eager sorts by key, numbers, and sorts by something else."""

    groups: Groups
    by: list[str]  # the keys come last, for the ties
    descending: list[bool]
    exprs: list[Expr]

    def top(
        self, start: int, length: int, exprs: list[Expr], label: str
    ) -> DataFrame | None:
        """Some of the first rows, numbered by their place in the order by key.

        None if there are too few groups for this to be faster than sorting
        them. Otherwise only the rows of the result are placed: by counting,
        for each, the groups whose keys come before.
        """
        from pandas.lazy.frame import LazyDataFrame

        groups, keys = self.groups.ldf, self.groups.keys
        if workers_of(groups._plan) is not None:
            return None  # they have the groups, not this process
        # the first keys may tell the groups apart, whatever the others are
        first_keys = tuple(
            itertools.takewhile(lambda key: _has_simple_order(groups.schema[key]), keys)
        )
        if not first_keys:
            return None
        read = {*self.by, *keys}.union(*map(get_referenced_columns, self.exprs))
        # kept where the plan that sorts them finds them too
        computed = self.groups.computed
        if len(_keep_columns(computed._plan, set(computed.columns))) < (
            _MIN_GROUPS_TO_RANK
        ):
            return None
        kept = _keep_columns(groups._plan, read)
        assert isinstance(kept, DataFrame)
        plan = DataFrameSource(kept)
        source = LazyDataFrame(plan, plan.resolve_schema())
        places = [f"{INDEX_PREFIX}key_{i}" for i in range(len(first_keys))]
        first = _first_rows(source, self.by, self.descending, start + length)
        out = _collect(
            first.lazy()  # type: ignore[no-untyped-call]
            .slice(start, length)
            .select(
                *(col(key).alias(p) for key, p in zip(first_keys, places, strict=True)),
                *self.exprs,
            )
            .select(*(col(p) for p in places), *exprs)
        )
        positions = _places(
            kept, first_keys, out[places], unique=len(first_keys) == len(keys)
        )
        if positions is None:
            return None
        out = out.drop(columns=places)
        out.insert(0, label, np.array(positions, dtype="int64"))
        return out


def _key(node: object) -> tuple[object, ...] | None:
    """What an expression computes, to look it up by; None if that is not plain.

    The types are part of it: ``1``, ``1.0`` and ``True`` are equal in Python.
    """
    if isinstance(node, FieldRef):
        return ("column", node.name)
    if isinstance(node, Constant) and node.dtype is None:
        node = node.value
    if isinstance(node, Cast):
        parts = [_key(node.arg)]
        head: tuple[object, ...] = ("cast", str(node.target_dtype))
    elif isinstance(node, Call):
        parts = [_key(arg) for arg in (*node.args, *node.kwargs.values())]
        head = (node.function, node.is_aggregate, len(node.args), *node.kwargs)
    elif node is None or isinstance(node, (bool, int, str, np.integer, np.bool_)):
        return (type(node), node)
    elif isinstance(node, (float, np.floating)):
        return (type(node), repr(node))  # tells 0.0 from -0.0
    else:
        return None
    return None if None in parts else (*head, *parts)


def _first_rows(
    rows: LazyDataFrame, by: list[str], descending: list[bool], n: int
) -> DataFrame:
    """The first ``n`` rows of a sort by several columns.

    Counts are often equal for most groups, and then a top-k by all columns
    sorts nearly everything. So this takes the ``n``-th value of the first
    column: rows before it are in, and only those equal to it need the rest.
    """
    top = rows.sort(*by, descending=descending).head(n)
    # missing floats come last, and compare as neither before nor equal
    dtype = rows.schema[by[0]]
    splits = _has_simple_order(dtype) or dtype.to_pandas_dtype() in ("f4", "f8")
    if len(by) == 1 or n == 0 or not splits:
        return _collect(top)
    first, down = col(by[0]), descending[0]
    values = _collect(rows.select(first).sort(by[0], descending=down).head(n + 1))
    last = values.iloc[n - 1, 0] if len(values) > n else None
    if last is None or isna(last):
        return _collect(top)
    if values.iloc[n, 0] != last:  # nothing is tied across the end
        inside = first >= last if down else first <= last
        return _collect(rows.filter(inside).sort(*by, descending=descending))
    better = first > last if down else first < last
    certain = _collect(rows.filter(better).sort(*by, descending=descending))
    # computed once: every further column would filter all rows again
    table = _collect(rows.filter(first == last))
    equal = table.lazy()  # type: ignore[no-untyped-call]
    left, by, descending = n - len(certain), by[1:], descending[1:]
    if len(table) < _FEW_ROWS:
        tied = _collect(equal.sort(*by, descending=descending).head(left))
    else:
        tied = _first_rows(equal, by, descending, left)
    return concat([certain, tied], ignore_index=True)


def _has_simple_order(dtype: LazyDtype) -> bool:
    """Whether ``<`` with a scalar orders values as a sort does."""
    kind = getattr(dtype.numpy_dtype, "kind", "O")
    return not isinstance(dtype.to_pandas_dtype(), CategoricalDtype) and (
        kind in "iu" or dtype.is_string() or dtype.is_datetime()
    )


def _places(
    table: DataFrame, keys: tuple[str, ...], rows: DataFrame, *, unique: bool
) -> list[int] | None:
    """For each of ``rows``, how many rows of ``table`` come before it by ``keys``.

    ``rows`` has a column for each key. By the first key, and then the others
    among the rows that share it. None if ``keys`` are not ``unique`` and one
    of ``rows`` turns out not to be alone.
    """
    integers = {key: _integers(table[key]) for key in keys}

    def take(key: str, at: np.ndarray | None) -> list[Any]:
        numbers = integers[key]
        if numbers is not None:
            return (numbers if at is None else numbers[at]).tolist()
        text = table[key]
        return (text if at is None else text.take(at)).tolist()

    def place(
        at: np.ndarray | None, level: int, wanted: list[tuple[Any, ...]]
    ) -> list[int] | None:
        """The places by ``keys[level:]`` among the rows ``at`` (None: all)."""
        if (len(table) if at is None else len(at)) < _FEW_ROWS:
            near: list[tuple[Any, ...]] = sorted(
                zip(*(take(key, at) for key in keys[level:]), strict=True)
            )
            first = [bisect.bisect_left(near, row) for row in wanted]
            if not unique and any(
                bisect.bisect_right(near, row) - n != 1
                for row, n in zip(wanted, first, strict=True)
            ):
                return None
            return first
        key, last = keys[level], level == len(keys) - 1
        values = list(dict.fromkeys(row[0] for row in wanted))
        numbers = integers[key]
        before: dict[Any, int]
        equal: dict[Any, np.ndarray]
        if numbers is not None:
            before, equal = _split_integers(
                numbers if at is None else numbers[at], values
            )
        else:
            text = table[key]
            before, equal = _split_text(
                text if at is None else text.take(at),
                values,
                find=not (last and unique),
            )
        if last:
            if not unique and any(len(found) != 1 for found in equal.values()):
                return None
            return [before[row[0]] for row in wanted]
        places = [0] * len(wanted)
        for value in values:
            of_value = [i for i, row in enumerate(wanted) if row[0] == value]
            found = equal[value]
            if at is not None:
                found = at[found]
            inner = place(
                None if len(found) == len(table) else found,
                level + 1,
                [wanted[i][1:] for i in of_value],
            )
            if inner is None:
                return None
            for i, n in zip(of_value, inner, strict=True):
                places[i] = before[value] + n
        return places

    columns = []
    for name in rows.columns:
        numbers = _integers(rows[name])
        columns.append((rows[name] if numbers is None else numbers).tolist())
    return place(None, 0, list(zip(*columns, strict=True))) if len(rows) else []


def _integers(values: Series) -> np.ndarray | None:
    """Integers in the order of ``values``, which has none missing.

    None for text, the other type that ``_has_simple_order`` lets through.
    """
    if getattr(values.dtype, "kind", "O") not in "iumM":
        return None
    array: Any = values.array
    if isinstance(array, BaseMaskedArray):
        array = array._data
    elif isinstance(array, (DatetimeArray, TimedeltaArray)):
        array = array.asi8
    else:
        if isinstance(array, ArrowExtensionArray) and array.dtype.kind in "mM":
            array = array.astype("int64[pyarrow]")
        array = array.to_numpy()
    return array


# values compared while they are in the processor's cache
_CHUNK = 1 << 16


def _split_integers(
    numbers: np.ndarray, values: list[int]
) -> tuple[dict[int, int], dict[int, np.ndarray]]:
    """For each value, how many ``numbers`` are below it and where it is."""
    below = dict.fromkeys(values, 0)
    equal: dict[int, list[np.ndarray]] = {value: [] for value in values}
    for start in range(0, len(numbers), _CHUNK):
        part = numbers[start : start + _CHUNK]
        for value in values:
            below[value] += int(np.count_nonzero(part < value))
            same = part == value
            if same.any():
                equal[value].append(np.flatnonzero(same) + start)
    empty = np.empty(0, dtype=np.intp)
    return below, {
        value: np.concatenate(found) if found else empty
        for value, found in equal.items()
    }


def _split_text(
    text: Series, values: list[str], *, find: bool
) -> tuple[dict[str, int], dict[str, np.ndarray]]:
    """As ``_split_integers``; without the positions unless ``find``."""
    source = text.to_frame("text").reset_index(drop=True)
    counts = [(col("text") < v).sum().alias(f"n{i}") for i, v in enumerate(values)]
    found = _collect(source.lazy().agg(*counts)).iloc[0]  # type: ignore[no-untyped-call]
    below = {value: int(n) for value, n in zip(values, found, strict=True)}
    if not find:
        return below, {}
    at = np.flatnonzero(source["text"].isin(values).to_numpy(dtype=bool))
    there = source["text"].take(at).tolist()
    return below, {
        value: at[[i for i, other in enumerate(there) if other == value]]
        for value in values
    }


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
    found = tuple(reads(query._plan))
    workers = next((read.workers for read in found if read.workers), None)
    if workers is None:
        plan = _reuse(query._plan, of)
    else:
        plan = _on_kept_rows(query._plan, _kept_or_rounds, workers, found)
    if plan is not query._plan:
        query = type(query)(plan, plan.resolve_schema())
    return _collect(query, workers, found)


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


def _collect(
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
        new = concat([out, new.set_axis(out.index, axis=0)], axis=1)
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


def _mark(ldf: LazyDataFrame) -> None:
    """Let a plan's result be kept for later queries over the same rows."""
    if not isinstance(ldf._plan, DataFrameSource):
        ldf._plan.__dict__.setdefault(_SLOT, _Slot())


def _stored_column(plan: LogicalPlan, name: str) -> Series | None:
    """A column of ``plan`` that is there already: kept, or one of a source.

    Goes down only through nodes that leave the rows as they are.
    """
    while True:
        slot = _slot(plan)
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


def _slot(plan: LogicalPlan) -> _Slot | None:
    return plan.__dict__.get(_SLOT)


def _reuse(root: LogicalPlan, of: Rows | None) -> LogicalPlan:
    """``root`` reading kept rows where an earlier query needed the same."""
    own = (None, None) if of is None else (of.plain._plan, of.labelled._plan)

    def seen_before(slot: _Slot, node: LogicalPlan, whole: bool) -> bool:
        slot.runs += 1
        if node is own[0] or node is own[1]:
            return slot.runs > 1 or bool(slot.columns)
        return slot.runs > 1 or _is_kept(slot, node, whole)

    return _on_kept_rows(root, seen_before)


def _is_kept(slot: _Slot, node: LogicalPlan, whole: bool) -> bool:
    return bool(slot.columns) or _is_wanted_later(slot, node, whole)


def _is_wanted_later(slot: _Slot, node: LogicalPlan, whole: bool) -> bool:
    """Whether to keep rows the first time: the caller still has them, and they
    cost more to compute than to keep. ``whole``: this query needs all rows."""
    in_use = slot.in_use(node)
    if not in_use:
        return False
    below = node
    while isinstance(below, (Project, Sort)):
        below = below.input
    if isinstance(below, Aggregate):
        return True
    return (
        whole
        and isinstance(node, Project)
        and any(
            _makes_text(expr._ir)
            for expr in node.exprs
            if extract_output_name(expr) in in_use
        )
    )


def _has_windows(node: LogicalPlan) -> bool:
    """Whether the rows take windows, or the like, that are not kept yet."""
    slot = _slot(node)
    if slot is not None and slot.columns:
        return False
    if isinstance(node, Project) and not all(
        is_row_wise(expr._ir) for expr in node.exprs
    ):
        return True
    return any(_has_windows(child) for child in node.children())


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


def _needs_whole(node: LogicalPlan, whole: bool) -> bool:
    """Whether a plan needs every row of what is below it, when it is needed
    ``whole`` itself."""
    if isinstance(node, Aggregate):
        return True
    return whole and isinstance(node, (Project, Sort))


def _kept_or_rounds(slot: _Slot, node: LogicalPlan, _: bool) -> bool:
    return bool(slot.columns) or bool(_rounded(node))


# Functions of several rows whose result is one of their values, or counts
# them. Any other that returns a float may add floats, and the last digits of
# a sum depend on how the workers divided the rows.
_EXACT = frozenset(
    {
        "all",
        "any",
        "bfill",
        "count",
        "cum_count",
        "cum_max",
        "cum_min",
        "dense_rank",
        "diff",
        "ffill",
        "first",
        "lag",
        "last",
        "lead",
        "max",
        "median",
        "min",
        "n_unique",
        "pct_change",
        "quantile",
        "rank",
        "rolling_argmax",
        "rolling_argmin",
        "rolling_count",
        "rolling_max",
        "rolling_median",
        "rolling_min",
        "rolling_quantile",
        "rolling_rank",
        "row_index",
        "row_number",
        "shift",
    }
)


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
            if _may_round(expr._ir, schemas[0]):
                found.add(extract_output_name(expr))
    elif isinstance(node, TimeRolling) or any(
        _may_round(expr._ir, schemas[0]) for expr in _expressions(node)
    ):
        return names
    for child in node.children():
        if _slot(child) is None and _rounded(child):
            return names
    return found


def _expressions(node: LogicalPlan) -> Iterator[Expr]:
    for f in fields(node):  # type: ignore[arg-type]
        value = getattr(node, f.name)
        if isinstance(value, Expr):
            yield value
        elif isinstance(value, tuple):
            yield from (item for item in value if isinstance(item, Expr))


def _may_round(ir: IRNode, schema: Schema) -> bool:
    if is_row_wise(ir):
        return False
    below = child_nodes(ir)
    if below is None:
        return True
    if isinstance(ir, Call) and ir.function not in ROW_WISE_FUNCTIONS | _EXACT:
        dtype = infer_expr_dtype(ir, schema).to_pandas_dtype()
        if not is_integer_dtype(dtype):
            return True
    return any(_may_round(child, schema) for child in below)


def _on_kept_rows(
    root: LogicalPlan,
    wanted: Callable[[_Slot, LogicalPlan, bool], bool],
    workers: Workers | None = None,
    asked: tuple[Read, ...] = (),
) -> LogicalPlan:
    """``root`` with the topmost nodes that are ``wanted`` computed and kept,
    by ``workers`` and there if they are given."""
    # Stand-ins without rows take the nodes' place, so that column pruning
    # tells which columns the query reads of each.
    nodes: dict[int, LogicalPlan] = {}  # id of the stand-in's frame -> node
    seen: dict[int, LogicalPlan] = {}

    def visit(node: LogicalPlan, whole: bool) -> LogicalPlan:
        if id(node) not in seen:
            slot = _slot(node)
            if slot is not None and wanted(slot, node, whole):
                ready = slot.as_source(node)
                if ready is not None:
                    seen[id(node)] = ready
                    return ready
                stand_in = _without_rows(node)
                nodes[id(stand_in.df)] = node
                seen[id(node)] = stand_in
            else:
                below = functools.partial(visit, whole=_needs_whole(node, whole))
                seen[id(node)] = _with_children(node, below)
        return seen[id(node)]

    plan = visit(root, True)
    if not nodes:
        return plan
    plan = Optimizer([ProjectionPruning()]).optimize(plan)
    read: dict[int, set[str]] = {key: set() for key in nodes}
    for source, columns in _sources(plan, None):
        if id(source.df) in read:
            read[id(source.df)] |= columns
    kept = {
        key: _keep_columns(node, read[key], workers, asked)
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
        return _with_children(node, fill)

    return fill(plan)


def _keep_columns(
    node: LogicalPlan,
    read: set[str],
    workers: Workers | None = None,
    asked: tuple[Read, ...] = (),
) -> DataFrame | Kept:
    """The rows of ``node``, computed unless they are kept; at least ``read``."""
    from pandas.lazy.frame import LazyDataFrame

    slot = _slot(node)
    assert slot is not None
    names = node.resolve_schema().names
    have = slot.columns
    if not have or not read <= have:
        # A row count reads no column, but needs one to count. Columns already
        # kept are not computed again: a plan gives its rows in one order.
        if workers is None and _has_windows(node):
            # one column at a time would compute the windows again for each
            read = read | slot.in_use(node)
        wanted = [name for name in names if name in read - have] or names[:1]
        if workers is not None and not have:
            # The others could not be computed later in the same places. The
            # rows of a group-by are few enough to have all of them.
            more = names if isinstance(node, Aggregate) else _rounded(node)
            wanted = [name for name in names if name in {*wanted, *more}]
        below = node.input if isinstance(node, Beside) else _unslotted(node)
        query = LazyDataFrame(below, below.resolve_schema()).select(*wanted)
        reusable = _is_kept if workers is None else _kept_or_rounds
        plan = _on_kept_rows(query._plan, reusable, workers, asked)
        query = LazyDataFrame(plan, plan.resolve_schema())
        old = slot.kept
        if workers is not None and old is None:
            slot.keep(wanted, _keep(query, workers, asked))
        else:
            new = _collect(query, workers, asked)
            if old is not None:
                here = old if isinstance(old, DataFrame) else old.frame()
                new = concat([here, new], axis=1)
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
    return _collect(query, workers, asked) if kept is None else kept


def _without_rows(node: LogicalPlan) -> DataFrameSource:
    schema = node.resolve_schema()
    names = tuple(schema.names)
    empty = _empty_frame(names, tuple(schema[name].to_pandas_dtype() for name in names))
    # an object of its own: nodes are told apart by it
    return DataFrameSource(empty.copy(deep=False))


@functools.lru_cache(maxsize=256)
def _empty_frame(names: tuple[str, ...], dtypes: tuple[Any, ...]) -> DataFrame:
    empty = {dtype: Series([], dtype=dtype) for dtype in set(dtypes)}
    return DataFrame(
        {name: empty[dtype] for name, dtype in zip(names, dtypes, strict=True)}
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


def _is_worth_keeping(node: LogicalPlan, names: set[str]) -> bool:
    """Whether computing one column after the other repeats much work.

    Not for rows that are kept already, or only read from a source and
    filtered: then a column that nobody asks for would cost more.
    """
    slot = _slot(node)
    if slot is not None and names and slot.columns >= names:
        return False
    if isinstance(node, (Project, Filter, Beside)):
        return _is_worth_keeping(node.children()[0], set())
    return bool(node.children())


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
