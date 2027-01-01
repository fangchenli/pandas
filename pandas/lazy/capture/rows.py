"""
The plan side of a captured frame: rows and their index.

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

from dataclasses import (
    dataclass,
    replace,
)
import functools
import itertools
import operator
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
)
import weakref

import numpy as np
import pyarrow as pa

from pandas import (
    DataFrame,
    Index,
    MultiIndex,
    RangeIndex,
    Series,
    isna,
)
from pandas.arrays import BooleanArray
from pandas.lazy.capture.columns import col
from pandas.lazy.capture.labels import (
    index_of,
    select,
    side_by_side,
    table,
)
from pandas.lazy.capture.numbered import (
    can_be_numbered,
    index_with_categories,
    needs_numbers,
    numbered,
    with_categories,
)
from pandas.lazy.capture.reads import workers_of
from pandas.lazy.capture.running import (
    Beside,
    has_windows,
    is_worth_keeping,
    mark,
    run,
    share_statistics,
    slot_of,
    stored_column,
)
from pandas.lazy.capture.top_rows import (
    MAX_ROWS_TO_RANK,
    Groups,
    Resorted,
)
from pandas.lazy.capture.unrun import (
    UNRUN,
    Unknown,
    check_may_run,
)
from pandas.lazy.expr import (
    Expr,
    lit,
)
from pandas.lazy.expr_props import (
    is_row_wise,
    split_conjuncts,
    with_child_nodes,
)
from pandas.lazy.ir import (
    Call,
    Cast,
    FieldRef,
    Literal as Constant,
)
from pandas.lazy.optimize.shifted_sums import _shifted as shifted
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.sql_writer.totals import Total
from pandas.lazy.type_inference import infer_expr_dtype

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Hashable,
        Iterable,
        Iterator,
    )

    from pandas import DatetimeIndex
    from pandas.lazy.frame import LazyDataFrame
    from pandas.lazy.ir import IRNode
    from pandas.lazy.plan import LogicalPlan
    from pandas.lazy.types import LazyDtype

INDEX_PREFIX = "__capture_index_"
_MEMBER_PREFIX = "__capture_member_"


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


def planned_dtype(rows: Rows, expr: Expr) -> LazyDtype:
    """The type of ``expr`` in a plan over ``rows``."""
    known = rows.dtypes.get(id(expr))
    if known is None:
        schema = rows.reading([expr]).schema
        if isinstance(expr._ir, FieldRef):
            dtype = schema[expr._ir.name]
        else:
            dtype = infer_expr_dtype(expr._ir, schema)
        # (the expression too, or another one could get its id)
        known = rows.dtypes[id(expr)] = expr, dtype
    return known[1]


def with_objects(df: DataFrame, at: list[int]) -> DataFrame:
    """A result of a plan with the columns ``at``, which a plan holds as masked
    booleans (``LazyDtype.object_in_eager``), as eager pandas has them: True,
    False and NaN in a column of objects, or bools if no value is missing."""
    if not at:
        return df
    out = df.copy(deep=False)
    for i in at:
        values = df.iloc[:, i].array
        if not isinstance(values, BooleanArray):
            continue  # (filled and cast since)
        if values._mask.any():
            eager = values.to_numpy(dtype=object, na_value=np.nan)
        else:
            eager = values._data
        out.isetitem(i, Series(eager, index=df.index, copy=False))
    return out


def free_names(prefix: str, taken: Iterable[Hashable]) -> Iterator[str]:
    """``prefix`` with the numbers from 0, without the names in ``taken``."""
    taken = set(taken)
    names = (f"{prefix}{i}" for i in itertools.count())
    return (name for name in names if name not in taken)


@dataclass(frozen=True)
class RowIndex:
    """Which index the rows have (see the module docstring)."""

    kind: Literal["range", "columns"]
    names: tuple[Hashable, ...] = ()
    # the plan's columns that hold the levels, for ``columns``
    columns: tuple[str, ...] = ()
    # the labels of the first level in eager's order, where that is not sorted:
    # ``unstack`` puts its rows and columns in this order
    outer: tuple[Hashable, ...] = ()
    # the labels are known to be numbers that rows once had, not data
    from_range: bool = False

    @classmethod
    def of(cls, names: Iterable[Hashable], taken: Iterable[str] = ()) -> RowIndex:
        """An index held in columns, under names that are not ``taken``."""
        names = tuple(names)
        columns = itertools.islice(free_names(INDEX_PREFIX, taken), len(names))
        return cls("columns", names, tuple(columns))

    def build(self, out: DataFrame) -> DataFrame:
        """``out`` with its index columns made the index.

        Not ``set_index``, which turns evenly spaced integers of any width
        into an int64 RangeIndex: a type would depend on the values.
        """
        index = (
            Index(out[self.columns[0]]).rename(self.names[0])
            if len(self.columns) == 1
            else MultiIndex.from_frame(
                with_categories(select(out, self.columns)), names=self.names
            )
        )
        if self.outer and isinstance(index, MultiIndex):
            outer = Index(self.outer, dtype=index.levels[0].dtype)
            place = outer.get_indexer(index.levels[0])
            index = MultiIndex(
                levels=[outer, *index.levels[1:]],
                codes=[place[index.codes[0]], *index.codes[1:]],
                names=self.names,
                verify_integrity=False,
            )
        rest = [name for name in out.columns if name not in self.columns]
        out = select(out, rest)
        out.index = index_with_categories(index)
        return out


RANGE = RowIndex("range")


def row_numbers(index: Index) -> bool:
    """Whether labels look like the numbers of rows: integers without a name.

    The keys of a group-by and other labels that are data have a name, or are
    of another type.
    """
    return (
        not isinstance(index, MultiIndex)
        and index.name is None
        and getattr(index.dtype, "kind", "O") in ("i", "u")
    )


def with_new_numbers[Result: (DataFrame, Series)](result: Result) -> Result:
    """An eager result, numbered from 0 if its labels are ``row_numbers``."""
    if row_numbers(result.index):
        result = result.copy(deep=False)
        result.index = RangeIndex(len(result))
    return result


def _outputs(columns: dict[Hashable, Expr]) -> list[Expr]:
    """``columns`` as output columns, under their ``stored_names``."""
    names = stored_names(columns)
    return [as_output(expr, names[label]) for label, expr in columns.items()]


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
        # the types of expressions over the rows, by id (see ``dtype_of``)
        self.dtypes: dict[int, tuple[Expr, LazyDtype]] = {}
        # bins of time: what they are of -> the bin of each row, and all labels
        self.time_bins: dict[Any, tuple[Expr, DatetimeIndex]] = {}
        # the rows these were filtered from, and the filter: enough to count them
        self._filtered: tuple[LazyDataFrame, Expr] | None = None
        self._numbered: LazyDataFrame | None = None
        # the column of ``plain`` that a default index became (``label_column``)
        self._label: str | None = None
        # rows that have all of these labels, each at least as often
        self._from: Rows | None = None
        # the same rows unsorted, if they are groups in the order of their keys
        self.groups = groups
        # those and the sort, if these rows are groups sorted by something else
        self._resorted: Resorted | None = None
        # finds the labels of a few rows at the top of such a sort
        self._top: Callable[[], DataFrame | None] | None = None
        self._found: set[str] = set()  # columns that were ready for ``compute``
        # single values computed over the rows: by the expression, see key_of
        self._computed: dict[object, object] = {}
        # tests of membership in other rows' values: flag -> (key, values)
        self._members: dict[str, tuple[Expr, LazyDataFrame]] = {}
        # the same for ``found_in``: values beside keys
        self._tables: set[str] = set()
        if given is None and not callable(labelled):
            mark(labelled)

    @property
    def plain(self) -> LazyDataFrame:
        return self._plain

    @plain.setter
    def plain(self, ldf: LazyDataFrame) -> None:
        self._plain = ldf
        mark(ldf)
        slot = slot_of(ldf._plan)
        if slot is not None:
            slot.owners.append(weakref.ref(self))

    def held_by(self, proxy: Any) -> None:
        """``proxy`` is a frame or a column of these rows, for now."""
        self._holders[id(proxy)] = weakref.ref(proxy)

    def in_use(self, plan: LogicalPlan, done: frozenset[int] = frozenset()) -> set[str]:
        """The columns of ``plan`` that frames and columns still around have,
        if it is the plan of these rows. Not those whose ids are ``done``."""
        if self._plain._plan is not plan:
            return set()
        found: set[str] = set()
        for holder in self._holders.values():
            proxy = holder()
            if proxy is not None and proxy._rows is self and id(proxy) not in done:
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
        mark(ldf)
        return ldf

    @classmethod
    def of_frame(cls, df: DataFrame) -> tuple[Rows, dict[Hashable, Expr]]:
        """The rows of a DataFrame, and its columns as expressions."""
        labels = list(df.columns)
        columns = stored_names(labels)
        names = list(columns.values())
        if names == labels:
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
            # (``get_level_values`` takes a number for a name, if there is one)
            levels = {
                name: Series(given._get_level_values(i), index=given)
                for i, name in enumerate(index.columns)
            }
            data = side_by_side([data, DataFrame(levels, index=given)])
            # labels were moved to columns, and the engine carries no index
            data = data.set_axis(RangeIndex(len(data)), axis=0)
            for level in levels.values():
                if needs_numbers(level.dtype) and not can_be_numbered(level.dtype):
                    raise Unsupported("an index of no categories, or of many")
        data = numbered(data)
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
        mark(self.plain)
        if shared:
            self._labelled = self.plain
        elif not callable(self._labelled):
            labelled = self._with_flags(self._labelled, [added])
            self._labelled = labelled.with_columns(added)
            mark(self._labelled)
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
        column = table([values], [stored], RangeIndex(len(values)))
        column = numbered(column)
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
        key = key_of(expr._ir)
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

    def found_in(self, key: Expr, table: LazyDataFrame) -> Expr:
        """The value beside ``key`` in ``table``, of columns key and value, in which
        no key is twice."""
        flag = f"{_MEMBER_PREFIX}{len(self._members)}"
        self._members[flag] = key, table
        self._tables.add(flag)
        return col(flag)

    def _flag(self, ir: IRNode) -> str | None:
        """The flag ``ir`` tests, if it is an expression of ``member``."""
        if isinstance(ir, Cast):  # to another storage of true and false
            ir = ir.arg
        if isinstance(ir, Call) and ir.function == "is_not_null":
            (arg,) = ir.args
            if (
                isinstance(arg, FieldRef)
                and arg.name in self._members
                and arg.name not in self._tables
            ):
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
            if flag in self._tables:
                unique = values.select(col("key").alias(name), col("value").alias(flag))
            else:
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
        for ir in split_conjuncts(mask._ir):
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
            ldf = ldf.join(values, left_on=on, right_on=values.columns[0], how=how)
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
        columns = self._ahead(columns)
        exprs = _outputs(columns)
        new = {label: col(name) for label, name in stored_names(columns).items()}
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

    def _ahead(self, columns: dict[Hashable, Expr]) -> dict[Hashable, Expr]:
        """``columns``, those that read other rows as columns of these rows.

        They would read the rows that an operation leaves, in its order.
        """
        return {
            label: expr if is_row_wise(expr._ir) else self.as_column("ahead", expr)
            for label, expr in columns.items()
        }

    def _with_stored(self, ir: IRNode) -> IRNode:
        """``ir`` that reads the columns of ``as_column`` for what they hold."""
        key = None if isinstance(ir, FieldRef) else key_of(ir)
        if key is not None and key in self._stored:
            return FieldRef(self._stored[key])
        return with_child_nodes(ir, self._with_stored)

    @property
    def n_added(self) -> int:
        """How many columns were added since these rows were made."""
        return len(self._added)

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
        exprs = _outputs(columns)
        ldf = groups.ldf.sort(*order, descending=down)
        if self.index.kind == "columns":
            labels = [col(name) for name in self.index.columns]
            ldf = ldf.select(*labels, *exprs)
            return Rows(ldf, ldf, self.index), new
        rows = Rows(ldf.select(*exprs), out._labelled, out.index)
        rows._resorted = Resorted(groups, order, down, exprs)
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
            and length <= MAX_ROWS_TO_RANK
            and self._by_row(columns.values())
        ):
            exprs = _outputs(columns)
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
        columns = self._ahead(columns)
        if not is_row_wise(mask._ir):
            mask = Expr(self._with_stored(mask._ir))
        out, new = self.derive(columns, lambda ldf: self._filtered_by(ldf, mask))
        out._filtered = (self._with_flags(self.plain, [mask]), mask)
        return out, new

    def _labels_index(self) -> RowIndex:
        if self.index.kind != "range":
            return self.index
        index = RowIndex.of([None], self.plain.columns)
        return replace(index, from_range=True)

    def with_labels(self) -> tuple[LazyDataFrame, RowIndex]:
        """The labelled plan with a default index written out as a column."""
        index = self._labels_index()
        if self.index.kind != "range":
            return self.labelled, index
        if self._numbered is None:
            name = index.columns[0]
            if self._source is None or UNRUN.get():
                self._numbered = self.labelled.with_row_index(name)
            else:
                # Numbering the rows in the plan would keep filters above it.
                numbers = Series(np.arange(len(self._source)), copy=False)
                data = self._source.copy(deep=False)
                data.insert(len(data.columns), name, numbers)
                share_statistics(self._source, data)
                self._numbered = self._with_added(data.lazy())  # type: ignore[no-untyped-call]
        return self._numbered, index

    def label_column(self) -> Expr:
        """The labels, of one level, as a column that ``plain`` has too."""
        if self.index.kind == "range":
            if self._label is None:
                self._labelled, index = self.with_labels()
                (self._label,) = index.columns
                self.plain = self._labelled
                self.groups = self._numbered = None
            return col(self._label)
        if not self._one_plan:
            missing = {*self.plain.columns} - {*self.labelled.columns}
            assert not missing
            self.plain, self.groups = self.labelled, None
        return col(self.index.columns[0])

    def renumbered(self) -> Rows:
        """These rows numbered from 0, if their labels are ``row_numbers``.

        Then nothing has to find the labels that eager gives them.
        """
        index = self.index
        if index.kind == "range" or len(index.columns) > 1:
            return self
        if self._index is not None:
            numbers = row_numbers(self._index)
        else:
            numbers = index.names[0] is None and (
                index.from_range
                or getattr(
                    self.labelled.schema[index.columns[0]].to_pandas_dtype(), "kind", ""
                )
                in ("i", "u")
            )
        if not numbers:
            return self
        rows = Rows(self.plain, self.plain, RANGE)._with_tests_of(self)
        rows._count = self._count
        return rows

    def relabelled(
        self, ldf: LazyDataFrame, index: RowIndex | None, groups: Groups | None = None
    ) -> Rows:
        """These rows as ``ldf`` has them, with another index (None: a default one)."""
        if index is None:
            return Rows.unlabelled(ldf, groups)._with_tests_of(self)
        return Rows(ldf, ldf, index)._with_tests_of(self)

    def _with_tests_of(self, other: Rows) -> Rows:
        self._members, self._tables = other._members, other._tables
        return self

    # --- running ---

    def collect(self, columns: dict[Hashable, Expr]) -> DataFrame:
        """The rows as a DataFrame of ``columns``, with eager's index."""
        check_may_run("this step")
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
        out.columns = index_of(columns)
        return self._as_eager(out, columns)

    def _as_eager(self, out: DataFrame, columns: dict[Hashable, Expr]) -> DataFrame:
        """``out`` of ``columns`` with the types that a plan held otherwise."""
        objects = [
            at
            for at, expr in enumerate(columns.values())
            if planned_dtype(self, expr).object_in_eager
        ]
        return with_objects(with_categories(out), objects)

    def _put_together(self, columns: dict[Hashable, Expr]) -> DataFrame | None:
        """``collect`` without a query, if every column was computed before."""
        found = []
        for expr in columns.values():
            node = expr._ir
            column = (
                stored_column(self.plain._plan, node.name)
                if isinstance(node, FieldRef)
                else None
            )
            if column is None:
                return None
            found.append(column)
        if not found:
            return None
        if self._index is None:
            self._index = found[0].index
        self._count = len(self._index)
        return self._as_eager(table(found, columns, self._index), columns)

    def labels(self) -> Index:
        """The index alone."""
        check_may_run("the index")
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
        return self._index is not None and not UNRUN.get()

    def has_ready(self, expr: Expr) -> bool:
        """Whether ``expr`` is a column that takes no query."""
        return (
            self.is_ready
            and isinstance(expr._ir, FieldRef)
            and stored_column(self.plain._plan, expr._ir.name) is not None
        )

    def compute(self) -> None:
        """Compute every column that is still in use at once and keep them.

        For a caller that runs a step in eager pandas and is likely to go on
        with these rows. Asked one column at a time, the plan would run twice.
        """
        if UNRUN.get():
            return
        labels = self.index.columns
        plan = self.plain._plan
        in_use = self.in_use(plan) - {*labels}
        if self._index is not None:
            in_use -= self._found
        names = [name for name in self.plain.columns if name in in_use]
        if self._index is not None:
            missing = [name for name in names if stored_column(plan, name) is None]
            self._found.update({*names} - {*missing})
            names = missing
        if not names:
            return
        if is_worth_keeping(plan, {*names}) and workers_of(plan) is None:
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
            # a column asked for may be one of the labels
            others = {name: at for name, at in stored.items() if name not in labels}
            return select(out, [*labels, *others.values()], [*labels, *others])

        for ldf, index in ((self.labelled, labels), (self.plain, [])):
            slot = slot_of(ldf._plan)
            names = {*index, *stored}
            if slot is not None and slot.columns < names:
                slot.keep(names, functools.partial(make, index))

    def has_value(self, expr: Expr) -> bool:
        """Whether ``aggregate`` knows the value already."""
        return key_of(expr._ir) in self._computed

    def has_count(self) -> bool:
        return self._count is not None

    def aggregate(self, exprs: list[Expr], *, with_count: bool = False) -> list[object]:
        """One value per expression, computed over the rows.

        ``with_count``: find out the number of rows with them.

        A value asked for before is not computed again, nor is one that follows
        from known ones (see ``_FromOthers``).
        """
        check_may_run("this step")
        others = [_share_missing(expr) or self._shifted_sum(expr) for expr in exprs]
        parts = [
            [expr] if other is None else other.parts
            for expr, other in zip(exprs, others, strict=True)
        ]
        with_count |= any(other is not None and other.takes_count for other in others)
        keys = [[key_of(part._ir) or object() for part in group] for group in parts]
        missing = {
            key: part
            for group, names in zip(parts, keys, strict=True)
            for part, key in zip(group, names, strict=True)
            if key not in self._computed
        }
        known = self._computed
        if missing:
            if has_windows(self.plain._plan):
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

    def unknown(self, reduced: Expr) -> Unknown:
        """The value of an aggregate over the rows, for code that is not run."""
        ldf = self.reading([reduced])
        if isinstance(reduced._ir, FieldRef):  # rows of which there is one
            ldf = ldf.select(reduced.alias("value"))
        else:
            ldf = ldf.agg(reduced.alias("value"))
        dtype = ldf.schema["value"]
        return Unknown(Constant(Total(ldf._plan), dtype), dtype)

    def unknown_count(self) -> Unknown:
        ldf = self.plain.agg(lit(1).count().alias("value"))
        dtype = ldf.schema["value"]
        return Unknown(Constant(Total(ldf._plan), dtype), dtype)

    def count(self) -> int:
        check_may_run("the number of rows")
        if self._count is None:
            for ldf in (self.plain, self._labelled):
                slot = None if callable(ldf) else slot_of(ldf._plan)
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


def key_of(node: object) -> tuple[object, ...] | None:
    """What an expression computes, to look it up by; None if that is not plain.

    The types are part of it: ``1``, ``1.0`` and ``True`` are equal in Python.
    """
    if isinstance(node, FieldRef):
        return ("column", node.name)
    if isinstance(node, Constant) and node.dtype is None:
        node = node.value
    if isinstance(node, Cast):
        parts = [key_of(node.arg)]
        head: tuple[object, ...] = ("cast", str(node.target_dtype))
    elif isinstance(node, Call):
        parts = [key_of(arg) for arg in (*node.args, *node.kwargs.values())]
        head = (node.function, node.is_aggregate, len(node.args), *node.kwargs)
    elif node is None or isinstance(node, (bool, int, str, np.integer, np.bool_)):
        return (type(node), node)
    elif isinstance(node, (float, np.floating)):
        return (type(node), repr(node))  # tells 0.0 from -0.0
    else:
        return None
    return None if None in parts else (*head, *parts)
