"""The order in which the tables of FROM are joined.

The rows of an inner join have no order in SQL, so its tables can be joined in any.
Each step takes the table that leaves the fewest rows: first those that keep only a
part (a filtered table of dates), last those that repeat rows (two large tables that
have a key in common which is unique in neither).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pandas.lazy.sql_frontend.matching import split_condition

if TYPE_CHECKING:
    from sqlglot import exp

    from pandas.lazy.sql_frontend.binder import Statement
    from pandas.lazy.sql_frontend.names import Relation

# Below this number of rows in every table, the written order is good enough.
_MANY_ROWS = 50_000
# The counts of distinct values come from a sample: a join that is estimated to keep
# more than this share of the rows is taken to keep them all.
_KEEPS_ALL = 0.8


class JoinOrder:
    """Finds the next of several ``items`` to join, by the size of the result."""

    def __init__(self, statement: Statement, items: list[Relation]) -> None:
        self.statement = statement
        self._rows: dict[int, int] = {}
        self._home: dict[str, Relation] = {}
        if len(items) < 3:
            return
        rows = {id(item): item.frame._plan.estimate_row_count() or 0 for item in items}
        if max(rows.values()) >= _MANY_ROWS:
            self._rows = rows
            self._home = {name: item for item in items for name in item.names}

    def next(
        self, current: Relation, others: list[Relation], nodes: list[exp.Expr]
    ) -> Relation | None:
        """The table to join with ``current``, of those that an equality ties to it."""
        best, least = None, float("inf")
        for other in others:
            keys = split_condition(
                self.statement, nodes, current.names, other.names
            ).keys
            if not keys:
                continue
            if not self._rows:
                return other
            growth = self._growth(other, keys)
            if growth < least:
                best, least = other, growth
        return best

    def _growth(self, other: Relation, keys: list[tuple[exp.Expr, exp.Expr]]) -> float:
        """Rows after joining ``other`` for each row before."""
        rows = self._rows[id(other)]
        together, most = 1, 1
        for here, there in keys:
            # a guess where it is not known: each value ten times
            distinct = self._distinct(there) or max(1, rows // 10)
            together *= distinct
            most = max(most, distinct, self._distinct(here) or 1)
        if len(keys) > 1:
            # as many as there are rows, if the keys are unique together
            most = max(most, min(together, rows))
        growth = rows / most
        return 1.0 if _KEEPS_ALL < growth < 1 / _KEEPS_ALL else growth

    def _distinct(self, node: exp.Expr) -> int | None:
        """The number of distinct values of a key before any filter, if known."""
        names = self.statement.references(node)
        home = self._home.get(next(iter(names))) if len(names) == 1 else None
        if home is None:
            return None
        (name,) = names
        stats = home.frame._plan.column_statistics(name)
        return stats.ndv if stats is not None else None
