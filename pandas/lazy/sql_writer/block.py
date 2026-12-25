"""One SELECT, while it is being put together."""

from __future__ import annotations

from dataclasses import (
    dataclass,
    field,
)

from typing import TYPE_CHECKING

from sqlglot import exp

from pandas.lazy.sql_writer.errors import SQLWriteError

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pandas.lazy.sql_writer.pieces import Order


def names_of(keys: Iterable[exp.Expr]) -> frozenset[str]:
    return frozenset(key.sql() for key in keys)


class Column:
    """An output of a block: its expression, or why it has none.

    A column that cannot be written matters only if something reads it.
    """

    def __init__(
        self, sql: exp.Expr | None, missing: bool = True, error: str = ""
    ) -> None:
        self._sql = sql
        self.missing = missing  # may be NULL
        self.error = error

    @property
    def sql(self) -> exp.Expr:
        """A copy: a node has one place in one tree."""
        if self._sql is None:
            raise SQLWriteError(self.error)
        return self._sql.copy()

    @property
    def is_plain(self) -> bool:
        return self._sql is None or isinstance(self._sql, exp.Column)

    @property
    def size(self) -> int:
        return 0 if self._sql is None else sum(1 for _ in self._sql.walk())

    def is_same(self, sql: exp.Expr) -> bool:
        return self._sql is not None and self._sql == sql

    def with_missing(self, missing: bool) -> Column:
        return Column(self._sql, missing, self.error)


@dataclass
class Block:
    """The clauses of a SELECT, in the order in which SQL applies them."""

    columns: dict[str, Column]
    source: exp.Expr  # the first table of FROM
    joins: list[exp.Join] = field(default_factory=list)
    where: list[exp.Expr] = field(default_factory=list)
    group: list[exp.Expr] | None = None  # None: not aggregated; []: one row
    having: list[exp.Expr] = field(default_factory=list)
    windows: bool = False
    distinct: bool = False
    order: Order = field(default_factory=list)
    # Rows that tie may come in another order in each step. So a step that had
    # windows gives its row numbers to the next one, by the keys they start again at.
    ordered: list[list[exp.Expr]] = field(default_factory=list)
    places: dict[frozenset[str], exp.Expr] = field(default_factory=dict)
    limit: int | None = None
    offset: int = 0
    one_row: bool = False  # at most

    def order_within(self, keys: Iterable[exp.Expr]) -> Order:
        """The order for a window that starts again at each of ``keys``."""
        for by in (names_of(keys), frozenset[str]()):
            if by in self.places:
                return [(self.places[by], False)]
        return self.order

    @property
    def is_open(self) -> bool:
        """The output may still change: no DISTINCT or LIMIT was applied to it."""
        return not self.distinct and self.limit is None

    @property
    def is_rows(self) -> bool:
        """Still rows of tables, to which WHERE and joins can be added."""
        return self.group is None and not self.windows and self.is_open

    @property
    def is_plain(self) -> bool:
        return all(column.is_plain for column in self.columns.values())
