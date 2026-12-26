"""FROM and WHERE: the tables of a query, joined."""

from __future__ import annotations

from dataclasses import (
    dataclass,
    field,
    replace,
)
from decimal import Decimal
from typing import TYPE_CHECKING

import numpy as np
from sqlglot import exp

from pandas import (
    DateOffset,
    Timedelta,
    Timestamp,
)
from pandas.lazy.scan import scan
from pandas.lazy.sql_frontend.asof import asof_join
from pandas.lazy.sql_frontend.binder import (
    all_of,
    column_node,
    conjuncts,
)
from pandas.lazy.sql_frontend.errors import (
    SQLError,
    only,
    text_of,
    unsupported,
)
from pandas.lazy.sql_frontend.intervals import Interval
from pandas.lazy.sql_frontend.kinds import (
    Const,
)
from pandas.lazy.sql_frontend.matching import (
    Matcher,
    split_condition,
)
from pandas.lazy.sql_frontend.names import (
    Column,
    Names,
    Relation,
)
from pandas.lazy.sql_frontend.subqueries import (
    keep_rows,
    mark_required,
)
from pandas.lazy.sql_frontend.tables import (
    as_lazy,
    find_table,
    table_relation,
    typed,
)
from pandas.lazy.sql_frontend.values import (
    Values,
)

if TYPE_CHECKING:
    from pandas.lazy.frame import LazyDataFrame
    from pandas.lazy.sql_frontend.binder import (
        Binder,
        Statement,
    )


def _is_join(node: exp.Expr) -> bool:
    """Whether what is in parentheses is a table or a join, not a query."""
    if isinstance(node, exp.Subquery):
        return bool(node.args.get("joins")) or _is_join(node.this)
    return isinstance(node, exp.Table)


def _without_parentheses(node: exp.Expr) -> exp.Expr:
    """The first table of a FROM: joins are made from the left anyway."""
    while (
        isinstance(node, exp.Subquery)
        and not node.args.get("alias")
        and not node.args.get("joins")
        and _is_join(node.this)
    ):
        node = node.this
    return node


@dataclass
class _Step:
    """A table, and how it is joined to those before it."""

    relation: Relation
    how: str
    conditions: list[exp.Expr]
    # keys of a FULL JOIN with USING: a new column, that of the left, of the right
    merged: list[tuple[str, str, str]] = field(default_factory=list)


class Sources:
    """The FROM clause of one SELECT. Makes ``binder.columns``."""

    def __init__(self, binder: Binder, select: exp.Select) -> None:
        self.binder = binder
        self.statement: Statement = binder.statement
        self.steps: list[_Step] = []
        first = select.args.get("from_")
        if first is None:
            self.steps.append(_Step(_one_row(self.statement), "inner", []))
            return
        only(first, "this")
        self._add_source(first.this, "inner")
        for join in select.args.get("joins") or []:
            self._add_join(join)

    def _add_source(self, node: exp.Expr, how: str) -> Relation:
        if not self.steps:
            node = _without_parentheses(node)
        relation = self._source(node)
        known = {c.table.lower() for c in self.binder.columns if c.table is not None}
        added = {c.table.lower() for c in relation.columns if c.table is not None}
        if known & added:
            raise SQLError(
                f"table {min(known & added)!r} is there twice; give an alias"
            )
        self.binder.columns += relation.columns
        self.steps.append(_Step(relation, how, []))
        for join in node.args.get("joins") or []:
            self._add_join(join)
        return relation

    def _add_join(self, join: exp.Join) -> None:
        only(join, "this", "on", "using", "side", "kind", "method")
        side = str(join.args.get("side") or "").upper()
        kind = str(join.args.get("kind") or "").upper()
        method = str(join.args.get("method") or "").upper()
        if method not in ("", "NATURAL", "ASOF"):
            raise unsupported(join)
        on, using = join.args.get("on"), join.args.get("using")
        if kind in ("SEMI", "ANTI"):
            if side == "RIGHT":
                raise unsupported(join)
            how = kind.lower()
        elif kind in ("", "INNER", "OUTER", "CROSS"):
            how = side.lower() or "inner"
        else:
            raise unsupported(join)
        if method == "ASOF":
            if how not in ("inner", "left"):
                raise unsupported(join)
            how = f"asof {how}"
        plain = not (on or using or method or side or kind)
        if how in ("right", "full") and any(
            step.how == "inner" and step.conditions == [] for step in self.steps[1:]
        ):
            # FROM a, b RIGHT JOIN c joins c to b alone
            raise unsupported(join, "after tables listed with commas")
        before = list(self.binder.columns)
        relation = self._add_source(join.this, how)
        step = next(step for step in self.steps if step.relation is relation)
        if on is not None:
            step.conditions = list(conjuncts(self.binder.bind(on)))
            if self.binder.outer is not None and any(
                self.statement.references(node) & self.binder.outer_references
                for node in step.conditions
            ):
                raise unsupported(join, "a column of the query around it")
        elif using or method:
            if method == "ASOF" and not using:
                raise SQLError(f"an ASOF JOIN needs ON or USING: {text_of(join)}")
            names = (
                [name.name for name in using]
                if using
                else [
                    column.name
                    for column in relation.columns
                    if any(c.name == column.name and not c.hidden for c in before)
                ]
            )
            if not names:
                raise SQLError(f"no column in common: {text_of(join)}")
            self._use(step, names, before)
        elif not plain and kind != "CROSS":
            raise SQLError(f"a join needs ON or USING: {text_of(join)}")
        if how in ("semi", "anti"):
            mine = set(relation.columns)
            self.binder.columns = [c for c in self.binder.columns if c not in mine]

    def _use(self, step: _Step, names: list[str], before: list[Column]) -> None:
        """USING: the key is one column of the result."""
        mine = step.relation.columns
        for name in names:
            left = [c for c in before if c.name == name and not c.hidden]
            right = [c for c in mine if c.name == name]
            if len(left) != 1 or len(right) != 1:
                raise SQLError(f"column {name!r} of USING must be once in each table")
            # (the last one of an ASOF JOIN is that of the nearest row)
            nearest = step.how.startswith("asof") and name == names[-1]
            step.conditions.append(
                (exp.GTE if nearest else exp.EQ)(
                    this=column_node(left[0].physical),
                    expression=column_node(right[0].physical),
                )
            )
            if step.how == "full":
                self._merge(step, left[0], right[0])
                continue
            # the side of which no row goes missing gives the value
            lost = left[0] if step.how == "right" else right[0]
            self.binder.columns = [
                replace(c, hidden=True) if c == lost else c for c in self.binder.columns
            ]

    def _merge(self, step: _Step, left: Column, right: Column) -> None:
        """A key of which either side may have the value."""
        key = self.statement.names.fresh(left.name, True)
        step.merged.append((key, left.physical, right.physical))
        columns = self.binder.columns
        at = columns.index(left)
        columns = [
            replace(c, hidden=True) if c in (left, right) else c for c in columns
        ]
        self.binder.columns = [
            *columns[:at],
            Column(None, left.name, key),
            *columns[at:],
        ]

    # ----------------------------------------------------------------------
    # one table
    # ----------------------------------------------------------------------

    def _source(self, node: exp.Expr) -> Relation:
        from pandas.lazy.sql_frontend.select import run_query

        if isinstance(node, exp.Table):
            return self._table(node)
        if isinstance(node, exp.Subquery):
            only(node, "this", "alias", "joins")
            alias, names = _alias(node)
            if _is_join(node.this):
                return self._in_parentheses(node.this, alias, names)
            output = run_query(self.statement, node.this, self.binder.ctes)
            return output.relation(self.statement.names, alias, names)
        if isinstance(node, exp.Values):
            only(node, "expressions", "alias")
            alias, names = _alias(node)
            return self._rows(node, alias or "values", names)
        raise unsupported(node)

    def _in_parentheses(
        self, node: exp.Expr, alias: str | None, names: list[str] | None
    ) -> Relation:
        """(a JOIN b ON ...): the joins in it are made before those around it."""
        binder = type(self.binder)(self.statement, self.binder.ctes, self.binder.outer)
        binder.selects_all = self.binder.selects_all
        inside = Sources(binder, exp.Select(from_=exp.From(this=node)))
        relation = inside.joined([])
        relation.columns = binder.columns
        if alias is not None:
            # (a key of USING is there once)
            shown = [column for column in binder.columns if not column.hidden]
            labels = [column.name for column in shown]
            labels[: len(names or ())] = names or []
            relation.columns = [
                Column(alias, label, column.physical)
                for label, column in zip(labels, shown, strict=True)
            ]
        return relation

    def _table(self, node: exp.Table) -> Relation:
        only(node, "this", "db", "alias", "joins")
        alias, names = _alias(node)
        name = node.name
        if isinstance(node.this, exp.Func):
            frame, origin = _read(node.this), None
            name = "file"
            if isinstance(node.this, exp.GenerateSeries):
                exclusive = node.this.args.get("is_end_exclusive")
                name = "range" if exclusive else "generate_series"
                if alias is not None and names is None:
                    # (as in DuckDB, the alias of a series is its column's name too)
                    names = [alias]
        else:
            quoted = bool(node.this.args.get("quoted"))
            if node.args.get("db") is not None:
                name = f"{node.args['db'].name}.{name}"
            cte = next(
                (
                    output
                    for key, output in self.binder.ctes.items()
                    if key.lower() == name.lower()
                ),
                None,
            )
            if cte is not None:
                return cte.relation(self.statement.names, alias or name, names)
            frame, origin = find_table(self.statement, name, quoted)
        # (the names of an alias, ``t (a, b)``, go by the position)
        read = None if names else self.binder.reads
        table = table_relation(frame, self.statement.names, alias or name, origin, read)
        if names:
            table.columns = [
                replace(c, name=names[i]) if i < len(names) else c
                for i, c in enumerate(table.columns)
            ]
        return table

    def _rows(self, node: exp.Values, alias: str, names: list[str] | None) -> Relation:
        """VALUES (...), (...)."""
        from pandas import DataFrame

        one = Values(_one_row(self.statement), self.statement.names, {})
        rows = [
            [
                one.constant(cell, "a value of VALUES", object)
                for cell in (row.expressions if isinstance(row, exp.Tuple) else [row])
            ]
            for row in node.expressions
        ]
        for column in zip(*rows, strict=False):
            kinds = {one.kind(Const(cell)) for cell in column if cell is not None}
            if len(kinds) > 1 and kinds != {"int", "float"}:
                raise SQLError(f"values of different types: {', '.join(sorted(kinds))}")
        width = len(rows[0])
        if any(len(row) != width for row in rows):
            raise SQLError(f"rows of different lengths: {text_of(node)}")
        labels = [f"col{i}" for i in range(width)]
        labels[: len(names or ())] = names or []
        plain = [
            [float(cell) if isinstance(cell, Decimal) else cell for cell in row]
            for row in rows
        ]
        frame = DataFrame(plain, columns=labels)
        return table_relation(typed(as_lazy(frame)), self.statement.names, alias)

    # ----------------------------------------------------------------------
    # all tables
    # ----------------------------------------------------------------------

    def joined(self, where: list[exp.Expr]) -> Relation:
        """The rows of all tables for which every condition of ``where`` holds."""
        for node in where:
            mark_required(self.statement.subqueries, node)
        items: list[Relation] = []
        pool: list[exp.Expr] = []
        last_outer = max(
            (i for i, s in enumerate(self.steps) if s.how in ("right", "full")),
            default=0,
        )
        for i, step in enumerate(self.steps):
            # (a copy: a query is run again for each use of a subquery)
            relation = step.relation.copy()
            if step.how == "inner":
                items.append(relation)
                pool += step.conditions
                continue
            names = {name for item in items for name in item.names}
            if step.how not in ("right", "full") and i > last_outer:
                # conditions on the tables so far can come before this join
                early = [
                    node
                    for node in where
                    if (read := self.statement.references(node))
                    and read <= names
                    and not self.statement.has_subquery(node)
                ]
                pool += early
                where = [node for node in where if not any(node is e for e in early)]
            left = self._combine(items, pool)
            pool = []
            items = [self._outer(left, relation, step)]
        return self._combine(items, [*pool, *where])

    def _outer(self, left: Relation, right: Relation, step: _Step) -> Relation:
        how, conditions = step.how, step.conditions
        if how.startswith("asof"):
            return asof_join(
                self.statement, left, right, conditions, how == "asof left"
            )
        if how == "right":
            left, right = right, left
        if how != "full":
            # a condition on the side that may be left out filters it first
            alone = [
                node
                for node in conditions
                if self.statement.references(node)
                and self.statement.references(node) <= right.names
            ]
            if alone:
                right = self._combine([right], alone)
                conditions = [n for n in conditions if not any(n is a for a in alone)]
        condition = split_condition(self.statement, conditions, left.names, right.names)
        matcher = Matcher(self.statement, left, right, condition)
        if how in ("semi", "anti"):
            matcher.keep(how)  # type: ignore[arg-type]
            left.is_whole = False
            return left
        if how != "full":
            return matcher.left_join()
        joined = matcher.full_join()
        values = Values(joined, self.statement.names, {})
        for key, *sides in step.merged:
            value = values.coalesce([column_node(name) for name in sides])
            joined.add(values.expr(value).alias(key))
        return joined

    def _combine(self, items: list[Relation], pool: list[exp.Expr]) -> Relation:
        """Inner joins of ``items`` on the conditions of ``pool``."""
        statement = self.statement
        waiting = []
        late = []
        for node in pool:
            if len(items) > 1 and any(
                not subquery.is_plain_join for subquery in statement.subqueries_in(node)
            ):
                # work for each row: better on the rows that the joins leave
                late.append(node)
                continue
            read = statement.references(node)
            home = next((item for item in items if read and read <= item.names), None)
            waiting.append((node, read, home))
        rest = []
        for item in items:
            mine = [node for node, _, home in waiting if home is item]
            self._filter(item, mine)
        rest = [(node, read) for node, read, home in waiting if home is None]
        groups: list[Relation] = []
        left = list(items)
        while left:
            current = left.pop(0)
            while True:
                following = self._tied(current, left, [node for node, _ in rest])
                if following is None:
                    break
                left.remove(following)
                current = self._inner(current, following, rest)
                self._filter_ready(current, rest)
            groups.append(current)
        current = groups[0]
        for other in groups[1:]:
            condition = split_condition(statement, [], set(), set())
            current = Matcher(statement, current, other, condition).pairs()
            self._filter_ready(current, rest)
        # conditions that read no column
        self._filter(current, [*(node for node, _ in rest), *late])
        return current

    def _tied(
        self, current: Relation, others: list[Relation], nodes: list[exp.Expr]
    ) -> Relation | None:
        """The first table that an equality ties to ``current``."""
        for other in others:
            condition = split_condition(
                self.statement, nodes, current.names, other.names
            )
            if condition.keys:
                return other
        return None

    def _inner(
        self,
        left: Relation,
        right: Relation,
        rest: list[tuple[exp.Expr, set[str]]],
    ) -> Relation:
        both = left.names | right.names
        ready = [
            node
            for node, read in rest
            if isinstance(node, exp.EQ) and read and read <= both
        ]
        condition = split_condition(self.statement, ready, left.names, right.names)
        later = condition.rest
        condition.rest = []
        rest[:] = [
            (node, read)
            for node, read in rest
            if not any(node is r for r in ready) or any(node is n for n in later)
        ]
        joined = Matcher(self.statement, left, right, condition).pairs()
        joined.tables = [*left.tables, *right.tables]
        joined.held = [*left.held, *right.held]
        return joined

    def _filter_ready(
        self, relation: Relation, rest: list[tuple[exp.Expr, set[str]]]
    ) -> None:
        names = relation.names
        ready = [node for node, read in rest if read and read <= names]
        rest[:] = [pair for pair in rest if not (pair[1] and pair[1] <= names)]
        self._filter(relation, ready)

    def _filter(self, relation: Relation, nodes: list[exp.Expr]) -> None:
        """Keep the rows for which all of ``nodes`` hold: plain conditions first,
        those with a subquery on the rows that are left."""
        statement = self.statement
        plain = [node for node in nodes if not statement.has_subquery(node)]
        values = Values(relation, statement.names, statement.subqueries)
        if plain:
            truth = values.holds(all_of(plain))
            if truth.expr is not True:
                relation.filter(truth.as_expr())
            relation.held += plain
        if len(plain) < len(nodes):
            relation.is_whole = False
        for node in nodes:
            if statement.has_subquery(node) and not keep_rows(values, node):
                relation.filter(values.holds(node).as_expr())


def factored(node: exp.Expr) -> exp.Expr:
    """``(k AND a) OR (k AND b)`` as ``k AND (a OR b)``: a join key that every
    branch repeats (TPC-H q19) is one."""
    if not isinstance(node, exp.Or):
        return node
    branches = [list(conjuncts(branch)) for branch in node.flatten()]
    shared = [
        part for part in branches[0] if all(part in others for others in branches[1:])
    ]
    if not shared:
        return node
    remains = [[p for p in branch if p not in shared] for branch in branches]
    if not all(remains):
        return all_of(shared)
    either = all_of(remains[0])
    for branch in remains[1:]:
        either = exp.Or(this=either, expression=all_of(branch))
    return exp.And(this=all_of(shared), expression=either)


def _one_row(statement: Statement) -> Relation:
    """A row without columns, for a SELECT without FROM."""
    from pandas import DataFrame

    name = statement.names.fresh("row", False)
    return Relation(as_lazy(DataFrame({name: [0]})), [])


def _alias(node: exp.Expr) -> tuple[str | None, list[str] | None]:
    alias = node.args.get("alias")
    if alias is None:
        return None, None
    columns = [column.name for column in alias.args.get("columns") or []]
    return alias.name or None, columns or None


def _read(node: exp.Expr) -> LazyDataFrame:
    """``read_parquet('path')``, ``read_csv('path')`` or ``range(10)``."""
    if isinstance(node, exp.GenerateSeries):
        return _series(node)
    if isinstance(node, exp.ReadCSV):
        only(node, "this")
        return scan(_path(node, node.this), format="csv")
    if isinstance(node, exp.ReadParquet) or (
        isinstance(node, exp.Anonymous)
        and node.name.lower() in ("read_parquet", "parquet_scan", "read_csv")
    ):
        if len(node.expressions) != 1:
            raise unsupported(node, "options of a file")
        is_csv = node.name.lower() == "read_csv"
        path = _path(node, node.expressions[0])
        return scan(path, format="csv" if is_csv else "parquet")
    raise unsupported(node)


def _series(node: exp.GenerateSeries) -> LazyDataFrame:
    """``range(start, stop, step)`` and ``generate_series``, which has the end too."""
    from pandas import (
        DataFrame,
        date_range,
    )

    only(node, "start", "end", "step", "is_end_exclusive")
    values = Values(Relation(as_lazy(DataFrame({"row": [0]})), []), Names(), {})
    given = {
        name: values.constant(part, "a bound of a series", (int, Timestamp, Interval))
        for name in ("start", "end", "step")
        if (part := node.args.get(name)) is not None
    }
    exclusive = bool(node.args.get("is_end_exclusive"))
    start, end, step = given["start"], given["end"], given.get("step", 1)
    label = "range" if exclusive else "generate_series"
    if all(type(value) is int for value in (start, end, step)):
        if step == 0:
            raise SQLError(f"a series cannot have steps of 0: {text_of(node)}")
        if not exclusive:
            end += 1 if step > 0 else -1
        return as_lazy(DataFrame({label: np.arange(start, end, step, dtype="int64")}))
    if not (
        isinstance(start, Timestamp)
        and isinstance(end, Timestamp)
        and isinstance(step, Interval)
        and step.length > Timedelta(0)
    ):
        raise unsupported(node)
    if step.months and (step.rest or start.day > 28):
        raise unsupported(node, "steps of months from the end of a month")
    if (start.tz is not None or end.tz is not None) and (step.rest != step.clock):
        raise unsupported(node, "steps of days in a time zone")
    by = DateOffset(months=step.months) if step.months else step.rest
    times = date_range(
        start, end, freq=by, inclusive="left" if exclusive else "both", unit="us"
    )
    return as_lazy(DataFrame({label: times}))


def _path(node: exp.Expr, path: exp.Expr) -> str:
    if not isinstance(path, exp.Literal) or not path.is_string:
        raise unsupported(node, "a path that is not a text")
    return path.name
