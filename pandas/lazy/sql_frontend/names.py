"""Tables, columns and scopes of a query, and the names of the columns in its plan.

Every column that a statement reads or makes has its own name in the plan
(``Column.physical``), also when two tables use the same one, or when one table
is read twice. A subquery can then be joined to the query around it without a
clash, and an expression means the same wherever it is evaluated.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import (
    dataclass,
    field,
    replace,
)
from datetime import datetime
from functools import partial
from typing import TYPE_CHECKING

from pandas import Timestamp
from pandas.lazy.expr import col
from pandas.lazy.expr_props import child_nodes
from pandas.lazy.ir import FieldRef
from pandas.lazy.sql_frontend.errors import SQLError

if TYPE_CHECKING:
    from collections.abc import Iterable

    from sqlglot import exp

    from pandas.lazy.expr import Expr
    from pandas.lazy.frame import LazyDataFrame
    from pandas.lazy.types import LazyDtype

# Whether a column may hold a missing value: known, or to be looked up when asked
Missing = bool | Callable[[], bool]


class Names:
    """The names of a statement's columns, and which may hold missing values."""

    def __init__(self) -> None:
        # the time that every ``now()`` of the statement gives
        self.now = Timestamp(datetime.now().astimezone())  # noqa: TID251
        self._missing: dict[str, Missing] = {}
        # DATE columns that are kept as timestamps
        self.dates: set[str] = set()
        # what columns of objects hold, where it is known: "date", or "nested" for
        # lists, structs and maps, which can be selected, no more
        self.held: dict[str, str] = {}
        # whether a column of a frame has missing values, by the frame's id
        self.looked_at: dict[tuple[int, str], bool] = {}

    def fresh(self, hint: str, missing: Missing, table: str | None = None) -> str:
        """A name that is not in use: ``hint`` itself if it is free."""
        name = hint
        if name in self._missing and table:
            name = f"{table}.{hint}"
        base, i = name, 1
        while name in self._missing:
            i += 1
            name = f"{base}_{i}"
        self._missing[name] = missing
        return name

    def again(self, hint: str, name: str, table: str | None = None) -> str:
        """A new name for column ``name`` as it is."""
        new = self.fresh(hint, partial(self.may_miss, name), table)
        if name in self.dates:
            self.dates.add(new)
        if name in self.held:
            self.held[new] = self.held[name]
        return new

    def holds_dates(self, expr: Expr) -> bool:
        """Whether an expression that gives objects gives dates: it is made of
        columns of dates."""
        nodes, found = [expr._ir], set()
        while nodes:
            node = nodes.pop()
            if isinstance(node, FieldRef):
                found.add(self.held.get(node.name))
            nodes += child_nodes(node) or ()
        return found == {"date"}

    def may_miss(self, name: str) -> bool:
        known = self._missing[name]
        if not isinstance(known, bool):
            known = self._missing[name] = known()
        return known

    def set_missing(self, names: Iterable[str]) -> None:
        """An outer join left rows without a value in these columns."""
        self._missing.update(dict.fromkeys(names, True))


@dataclass(frozen=True)
class Column:
    """A column as the query names it, and its name in the plan."""

    table: str | None
    name: str
    physical: str
    # a key of USING on the right: only found by its full name
    hidden: bool = False


@dataclass(frozen=True)
class Table:
    """One use of a table: which one it is, and its columns by their names in the
    plan. Two uses of the same table have the same ``origin``."""

    origin: str
    labels: dict[str, str]


@dataclass
class Relation:
    """Rows, and the columns by which a query can name their values.

    ``frame`` may have more columns than ``columns`` lists: helpers, and the
    results of subqueries joined to it.
    """

    frame: LazyDataFrame
    columns: list[Column]
    # each row has a row of each of these tables in it
    tables: list[Table] = field(default_factory=list)
    # conditions that hold for every row
    held: list[exp.Expr] = field(default_factory=list)
    # all rows of the one table for which ``held`` holds, each once
    is_whole: bool = False

    def copy(self) -> Relation:
        return replace(self, tables=list(self.tables), held=list(self.held))

    @property
    def names(self) -> set[str]:
        return set(self.frame.columns)

    def dtype(self, name: str) -> LazyDtype:
        return self.frame.schema[name]

    def filter(self, condition: Expr) -> None:
        self.frame = self.frame.filter(condition)

    def add(self, *exprs: Expr) -> None:
        if exprs:
            self.frame = self.frame.with_columns(*exprs)


@dataclass
class Output:
    """The result of a query: its rows, and ``(name, name in the plan)``."""

    frame: LazyDataFrame
    columns: list[tuple[str, str]]
    # at most one row, whatever the data (an aggregate of all rows, LIMIT 1)
    one_row: bool = False
    # and never none
    always_a_row: bool = False
    # columns that are the constant NULL, which take the type of what they meet
    untyped: set[str] = field(default_factory=set)
    uses: int = 0

    def relation(
        self, names: Names, alias: str | None, column_names: list[str] | None = None
    ) -> Relation:
        """The result as a table named ``alias``."""
        labels = [name for name, _ in self.columns]
        if column_names:
            if len(column_names) > len(labels):
                raise SQLError(
                    f"table {alias!r} has {len(labels)} columns, "
                    f"but {len(column_names)} names are given"
                )
            labels[: len(column_names)] = column_names
        physical = [name for _, name in self.columns]
        frame = self.frame
        self.uses += 1
        if self.uses > 1:
            # read again: its columns get names of their own
            physical = [
                names.again(label, name, alias)
                for label, name in zip(labels, physical, strict=True)
            ]
            frame = frame.select(
                *(
                    col(old).alias(new)
                    for (_, old), new in zip(self.columns, physical, strict=True)
                )
            )
        return Relation(
            frame,
            [Column(alias, a, b) for a, b in zip(labels, physical, strict=True)],
        )
