"""SELECT, UNION and WITH: a query as a lazy plan."""

from __future__ import annotations

from collections import ChainMap
from dataclasses import (
    dataclass,
    replace,
)
from functools import partial
from itertools import count
from typing import (
    TYPE_CHECKING,
)

from sqlglot import exp

from pandas.lazy.expr import (
    col,
    lit,
)
from pandas.lazy.frame import concat
from pandas.lazy.ir import FieldRef
from pandas.lazy.sql_frontend.aggregates import (
    GROUPING,
    Aggregation,
    aggregates_in,
)
from pandas.lazy.sql_frontend.binder import (
    Binder,
    bound_node,
    column_node,
    conjuncts,
    parts_of,
)
from pandas.lazy.sql_frontend.errors import (
    SQLError,
    UnsupportedSQLError,
    only,
    text_of,
    unsupported,
)
from pandas.lazy.sql_frontend.kinds import (
    NULL,
    Const,
    Val,
    null_like,
)
from pandas.lazy.sql_frontend.matching import same_rows
from pandas.lazy.sql_frontend.names import (
    Column,
    Output,
    Relation,
)
from pandas.lazy.sql_frontend.recursion import (
    reads_itself,
    recursive_query,
)
from pandas.lazy.sql_frontend.rollup import (
    Partials,
    merged,
)
from pandas.lazy.sql_frontend.series import (
    add_series,
    series_in,
)
from pandas.lazy.sql_frontend.sources import (
    Sources,
    factored,
)
from pandas.lazy.sql_frontend.subqueries import keep_rows
from pandas.lazy.sql_frontend.values import (
    Values,
)
from pandas.lazy.sql_frontend.windows import (
    SortKey,
    Windows,
    add_sort_keys,
    group_columns,
    named,
    named_like,
    sort_key,
    windows_in,
)
from pandas.lazy.sql_frontend.zones import (
    in_zone,
    zone_of,
)

if TYPE_CHECKING:
    from collections.abc import (
        Mapping,
        Sequence,
    )

    from pandas.lazy.expr import Expr
    from pandas.lazy.frame import LazyDataFrame
    from pandas.lazy.sql_frontend.binder import Statement
    from pandas.lazy.sql_frontend.kinds import (
        Value,
    )
    from pandas.lazy.sql_frontend.names import Names


def run_query(
    statement: Statement, node: exp.Expr, ctes: Mapping[str, Output]
) -> Output:
    """The result of a query that reads nothing of a query around it."""
    if isinstance(node, exp.Select):
        return SelectBuilder(statement, node, ctes).run()
    if isinstance(node, exp.SetOperation):
        return _set_operation(statement, node, ctes)
    if isinstance(node, exp.Subquery):
        only(node, "this", "with_", "order", "limit", "offset")
        ctes = with_ctes(statement, node, ctes)
        return _ordered(statement, run_query(statement, node.this, ctes), node)
    if isinstance(node, exp.Values):
        select = exp.Select(expressions=[exp.Star()], from_=exp.From(this=node))
        return SelectBuilder(statement, select, ctes).run()
    raise unsupported(node)


def with_ctes(
    statement: Statement, node: exp.Expr, ctes: Mapping[str, Output]
) -> Mapping[str, Output]:
    given = node.args.get("with_")
    if given is None:
        return ctes
    only(given, "expressions", "recursive")
    result: ChainMap[str, Output] = ChainMap({}, dict(ctes))
    for cte in given.expressions:
        only(cte, "this", "alias", "materialized")
        name = cte.alias
        labels = [column.name for column in cte.args["alias"].args.get("columns") or []]
        if given.args.get("recursive") and reads_itself(cte.this, name):
            result[name] = recursive_query(statement, cte, labels, result, run_query)
            continue
        output = run_query(statement, cte.this, result)
        if len(labels) > len(output.columns):
            raise SQLError(f"{name!r} has {len(output.columns)} columns")
        output.columns = [
            (labels[i] if i < len(labels) else label, physical)
            for i, (label, physical) in enumerate(output.columns)
        ]
        result[name] = output
    return result


@dataclass
class _Limit:
    count: int | None
    offset: int

    def of(self, frame: LazyDataFrame) -> LazyDataFrame:
        if self.offset:
            if self.count is not None:
                # (the engine finds the first rows of a sort without sorting all)
                frame = frame.limit(self.offset + self.count)
            return frame.slice(self.offset, self.count)
        return frame if self.count is None else frame.limit(self.count)


def _limit(node: exp.Expr) -> _Limit:
    limit, offset = node.args.get("limit"), node.args.get("offset")
    values: list[int | None] = [None, 0]
    if limit is not None:
        only(
            limit,
            *(
                ("expression",)
                if isinstance(limit, exp.Limit)
                else ("count", "direction")
            ),
        )
        given = (
            limit.expression if isinstance(limit, exp.Limit) else limit.args["count"]
        )
        values[0] = _whole(given, "LIMIT")
    if offset is not None:
        only(offset, "expression")
        values[1] = _whole(offset.expression, "OFFSET")
    assert values[1] is not None
    return _Limit(values[0], values[1])


def _whole(node: exp.Expr, what: str) -> int:
    if not isinstance(node, exp.Literal) or node.is_string or not node.name.isdigit():
        raise unsupported(node, f"{what} takes a whole number")
    return int(node.name)


class SelectBuilder:
    """One SELECT. Making it finds what its names mean; ``run`` makes the plan."""

    def __init__(
        self,
        statement: Statement,
        node: exp.Select,
        ctes: Mapping[str, Output],
        outer: Binder | None = None,
    ) -> None:
        only(
            node,
            *("with_", "expressions", "from_", "joins", "where", "group", "having"),
            *("qualify", "order", "limit", "offset", "distinct", "windows"),
        )
        self.node = node
        self.statement = statement
        self.names = statement.names
        ctes = with_ctes(statement, node, ctes)
        self.binder = binder = Binder(statement, ctes, outer)
        binder.selects_all = any(
            isinstance(item.this if isinstance(item, exp.Column) else item, exp.Star)
            for item in node.expressions
        )
        self.sources = Sources(binder, node)
        self.has_windows = statement.has(exp.Window)
        self._name_windows(node)
        selected = self._selected(node)
        binder.aliases = {
            name: expression for name, expression, is_alias in selected if is_alias
        }
        self.projections: list[tuple[str, exp.Expr]] = []
        for name, expression, is_alias in selected:
            # an alias does not stand for itself in its own expression
            hidden = binder.aliases.pop(name, None) if is_alias else None
            self.projections.append((name, binder.bind(expression)))
            if hidden is not None:
                binder.aliases[name] = hidden
        self.where = self._conditions("where")
        self.having = self._conditions("having")
        self.qualify = self._conditions("qualify")
        self.sets = self._grouping_sets(node.args.get("group"))
        self.order = self._order_keys(node.args.get("order"), selected)
        self.limit = _limit(node)
        distinct = node.args.get("distinct")
        if distinct is not None and distinct.args.get("on") is not None:
            self._first_of(distinct)
            distinct = None
        if distinct is not None:
            only(distinct)
        self.distinct = distinct is not None
        self._parts = [
            *(expression for _, expression in self.projections),
            *self.having,
            *self.qualify,
            *(key.node for key in self.order),
        ]
        self.is_grouped = (
            self.sets is not None
            or bool(self.having)
            or any(next(aggregates_in(part), None) is not None for part in self._parts)
        )

    def _first_of(self, distinct: exp.Distinct) -> None:
        """DISTINCT ON: the first row, in the order of the query, of each group."""
        only(distinct, "on")
        if self.qualify:
            raise unsupported(distinct, "with QUALIFY")
        on = distinct.args["on"]
        nodes = on.expressions if isinstance(on, exp.Tuple) else [on]
        order = [
            exp.Ordered(this=k.node, desc=k.descending, nulls_first=k.nulls_first)
            for k in self.order
        ]
        number = exp.Window(
            this=exp.RowNumber(),
            partition_by=[self._group_key(node) for node in nodes],
            order=exp.Order(expressions=order) if order else None,
        )
        self.qualify = [exp.EQ(this=number, expression=exp.Literal.number(1))]
        self.has_windows = True

    @property
    def is_plain_aggregate(self) -> bool:
        """An aggregate of all rows, and nothing else."""
        return (
            self.sets is None
            and not self.having
            and not self.qualify
            and not any(self._windows_in(part) for part in self._parts)
            and self.limit.count != 0
            and not self.limit.offset
        )

    @property
    def skips_rows(self) -> bool:
        return (
            bool(self.qualify)
            or bool(self.limit.offset)
            or self.limit.count == 0
            or any(self._windows_in(part) for part in self._parts)
        )

    # ----------------------------------------------------------------------
    # names
    # ----------------------------------------------------------------------

    def _windows_in(self, node: exp.Expr) -> list[exp.Window]:
        return windows_in(node) if self.has_windows else []

    def _name_windows(self, node: exp.Select) -> None:
        """Put the windows of a WINDOW clause where they are used."""
        named_windows = {w.name.lower(): w for w in node.args.get("windows") or []}
        for window in self._windows_in(node):
            alias = window.args.get("alias")
            if alias is None or window.parent_select is not node:
                continue
            if window in named_windows.values():
                continue
            found = named_windows.get(alias.name.lower())
            if found is None:
                raise SQLError(f"no window {alias.name!r}")
            for part in ("partition_by", "order", "spec"):
                if found.args.get(part) and not window.args.get(part):
                    given = found.args[part]
                    window.set(
                        part,
                        [item.copy() for item in given]
                        if isinstance(given, list)
                        else given.copy(),
                    )
            window.set("alias", None)

    def _selected(self, node: exp.Select) -> list[tuple[str, exp.Expr, bool]]:
        """``(name, expression, has an alias)`` of the select list, ``*`` written
        out."""
        result: list[tuple[str, exp.Expr, bool]] = []
        for item in node.expressions:
            star, table = item, None
            if isinstance(item, exp.Column) and isinstance(item.this, exp.Star):
                star, table = item.this, item.args.get("table")
            if isinstance(star, exp.Star):
                result += self._star(star, table)
            elif isinstance(item, exp.Alias):
                result.append((item.alias, item.this, True))
            elif isinstance(item, exp.Column):
                result.append((item.name, item, False))
            else:
                result.append((text_of(item, 200).lower(), item, False))
        if not result:
            raise SQLError("SELECT without columns")
        return result

    def _star(
        self, star: exp.Star, table: exp.Expr | None
    ) -> list[tuple[str, exp.Expr, bool]]:
        only(star, "except_", "replace", "rename")
        columns = [c for c in self.binder.columns if table is not None or not c.hidden]
        if table is not None:
            columns = self.binder.of_table(table)
            if not columns:
                raise SQLError(f"no table {table.name!r}")
        elif not columns:
            raise SQLError("SELECT * needs FROM")
        left_out = {c.name.lower() for c in star.args.get("except_") or []}
        replaced = {a.alias.lower(): a.this for a in star.args.get("replace") or []}
        renamed = {a.this.name.lower(): a.alias for a in star.args.get("rename") or []}
        known = {c.name.lower() for c in columns}
        for name in (*left_out, *replaced, *renamed):
            if name not in known:
                raise SQLError(f"no column {name!r} in {text_of(star)}")
        return [
            (
                renamed.get(c.name.lower(), c.name),
                replaced.get(c.name.lower(), bound_node(c.physical)),
                False,
            )
            for c in columns
            if c.name.lower() not in left_out
        ]

    def _conditions(self, name: str) -> list[exp.Expr]:
        clause = self.node.args.get(name)
        if clause is None:
            return []
        nodes = conjuncts(self.binder.bind(clause.this))
        return [part for node in nodes for part in conjuncts(factored(node))]

    def _by_position(self, node: exp.Expr) -> exp.Expr | None:
        """The column of the select list that a number stands for."""
        if not isinstance(node, exp.Literal) or node.is_string:
            return None
        at = int(node.name) if node.name.isdigit() else 0
        if not 1 <= at <= len(self.projections):
            raise SQLError(f"there is no column {node.name} in the select list")
        return self.projections[at - 1][1]

    def _group_key(self, node: exp.Expr) -> exp.Expr:
        found = self._by_position(node)
        return found if found is not None else self.binder.bind(node)

    def _grouping_sets(self, group: exp.Group | None) -> list[list[exp.Expr]] | None:
        """The keys of each GROUP BY to make; None without GROUP BY."""
        if group is None:
            return None
        only(group, *("expressions", "rollup", "cube", "grouping_sets", "all"))
        plain, sets = [], [[]]  # type: ignore[var-annotated]
        special = [
            *(group.args.get("rollup") or []),
            *(group.args.get("cube") or []),
            *(group.args.get("grouping_sets") or []),
        ]
        takes_all = bool(group.args.get("all"))
        for node in group.expressions:
            if isinstance(node, (exp.Rollup, exp.Cube, exp.GroupingSets)):
                special.append(node)
            elif (
                isinstance(node, exp.Column)
                and node.name.lower() == "all"
                and self.binder.find(node.this) is None
            ):
                takes_all = True
            else:
                plain.append(self._group_key(node))
        if takes_all:
            plain += [
                node
                for _, node in self.projections
                if next(aggregates_in(node), None) is None
                and not self._windows_in(node)
            ]
        for node in special:
            each = self._sets_of(node)
            sets = [[*a, *b] for a in sets for b in each]
        return [list(dict.fromkeys([*plain, *more])) for more in sets]

    def _sets_of(self, node: exp.Expr) -> list[list[exp.Expr]]:
        def keys(item: exp.Expr) -> list[exp.Expr]:
            if isinstance(item, exp.Tuple):
                return [self._group_key(part) for part in item.expressions]
            return [self._group_key(item.this if isinstance(item, exp.Paren) else item)]

        only(node, "expressions")
        items = [keys(item) for item in node.expressions]
        if isinstance(node, exp.GroupingSets):
            return items
        if isinstance(node, exp.Rollup):
            return [
                [key for item in items[:n] for key in item]
                for n in range(len(items), -1, -1)
            ]
        return [
            [key for i, item in enumerate(items) if chosen & (1 << i) for key in item]
            for chosen in range(2 ** len(items) - 1, -1, -1)
        ]

    def _order_keys(
        self, order: exp.Order | None, selected: list[tuple[str, exp.Expr, bool]]
    ) -> list[SortKey]:
        if order is None:
            return []
        only(order, "expressions")
        result = []
        for item in order.expressions:
            key = sort_key(item)
            node = key.node
            if isinstance(node, exp.Var) and node.name.upper() == "ALL":
                result += [key._replace(node=e) for _, e in self.projections]
                continue
            found = self._by_position(node)
            if found is None and isinstance(node, exp.Column) and not node.table:
                # a name of the result comes before a column of the tables
                alike = [
                    (e, not is_alias)
                    for (n, e), (_, _, is_alias) in zip(
                        self.projections, selected, strict=True
                    )
                    if n.lower() == node.name.lower()
                ]
                # (one given with AS before a column that has the name)
                found = min(alike, key=lambda pair: pair[1])[0] if alike else None
            if found is None:
                found = self.binder.bind(node)
            result.append(key._replace(node=found))
        return result

    # ----------------------------------------------------------------------
    # rows
    # ----------------------------------------------------------------------

    def rows(self) -> tuple[Relation, list[exp.Expr]]:
        """The rows of FROM and WHERE, and the conditions on the query around this
        one, which are not applied."""
        around = self.binder.outer_references
        here: list[exp.Expr] = []
        there: list[exp.Expr] = []
        for node in self.where:
            reads = self.statement.references(node)
            (there if reads & around else here).append(node)
        return self.sources.joined(here), there

    def run(self) -> Output:
        relation, around = self.rows()
        assert not around
        if self.is_grouped:
            return self._run_grouped(relation)
        values = Values(relation, self.names, self.statement.subqueries)
        return self._finish(values)

    def _run_grouped(self, relation: Relation) -> Output:
        sets = self.sets if self.sets is not None else [[]]
        if len(sets) == 1:
            values = self._grouped(relation, sets[0], not sets[0])
            return self._finish(values)
        nodes: list[exp.Expr] = []
        every_key = list(dict.fromkeys(key for keys in sets for key in keys))
        levels = self._levels(relation, sets, every_key)
        outputs = []
        for i, keys in enumerate(sets):
            part = Relation(relation.frame, relation.columns)
            absent = [key for key in every_key if key not in keys]
            values = self._grouped(
                part, keys, not keys, absent, levels[i] if levels else None
            )
            # the same keys and aggregates are known in each set
            nodes = nodes or list(values.known)
            outputs.append(
                self._project(values, [(text_of(node), node) for node in nodes])
            )
        groups = _stacked(outputs, self.names)
        names = self.names
        found: dict[exp.Expr, Value] = {
            node: Val(col(name), names.may_miss(name), name in names.dates)
            for node, (_, name) in zip(nodes, groups.columns, strict=True)
        }
        stacked = Relation(groups.frame, [])
        return self._finish(Values(stacked, names, self.statement.subqueries, found))

    def _levels(
        self,
        relation: Relation,
        sets: list[list[exp.Expr]],
        every_key: list[exp.Expr],
    ) -> list[Values] | None:
        """The groups of each grouping set, each made from those of a finer one. None
        if there is no finest set, or an aggregate needs the rows."""
        finest = max(sets, key=len)
        values = Values(relation.copy(), self.names, self.statement.subqueries)
        partials = Partials.of(self._aggregates(), values)
        if partials is None or not partials.parts or set(finest) != set(every_key):
            return None
        # by the keys of the set: its groups, and what is a column of them
        made: dict[frozenset[exp.Expr], tuple[Output, dict[exp.Expr, exp.Expr]]] = {}
        for keys in sorted(sets, key=len, reverse=True):
            finer = [level for known, level in made.items() if known >= set(keys)]
            if frozenset(keys) in made:
                continue
            if finer:
                output, columns = finer[-1]
                source = Relation(output.frame, [])
                parts = [merged(part, columns[part]) for part in partials.parts]
                by = [columns[key] for key in keys]
            else:
                source = Relation(relation.frame, relation.columns)
                parts, by = partials.parts, keys
            wanted = [found for part in parts for found in aggregates_in(part)]
            groups = self._groups(source, by, not keys, wanted)
            labels = [text_of(node) for node in (*keys, *partials.parts)]
            output = self._project(
                groups, list(zip(labels, (*by, *parts), strict=True))
            )
            columns = {
                node: column_node(name)
                for node, (_, name) in zip(
                    (*keys, *partials.parts), output.columns, strict=True
                )
            }
            made[frozenset(keys)] = output, columns
        levels = []
        for keys in sets:
            output, columns = made[frozenset(keys)]
            values = Values(
                Relation(output.frame, []), self.names, self.statement.subqueries
            )
            values.known = {
                node: values.value(result)
                for node, result in (
                    *((key, columns[key]) for key in keys),
                    *partials.results(columns).items(),
                )
            }
            levels.append(values)
        return levels

    def _aggregates(self) -> list[exp.Expr]:
        return [found for part in self._parts for found in aggregates_in(part)]

    def _grouped(
        self,
        relation: Relation,
        keys: list[exp.Expr],
        always_a_row: bool,
        absent: Sequence[exp.Expr] = (),
        groups: Values | None = None,
    ) -> Values:
        """The groups of ``relation``, with every aggregate the query uses.
        ``absent``: the keys of other grouping sets, which are NULL in this one.
        ``groups``: the groups, if they are made already."""
        values = Values(relation, self.names, self.statement.subqueries)
        known: dict[exp.Expr, Value] = {}
        for key in absent:
            dtype = values.dtype(values.column(key).expr)
            known[key] = _TypedNull(null_like(dtype), True)
        for part in self._parts if self.statement.has(*GROUPING) else ():
            for inside in parts_of(part):
                if isinstance(inside, GROUPING):
                    known[inside] = self._grouping(inside, keys, absent)
        if groups is None:
            groups = self._groups(relation, keys, always_a_row, self._aggregates())
        groups.known = {**known, **groups.known}
        self._filter(groups, self.having)
        return groups

    def _groups(
        self,
        relation: Relation,
        keys: list[exp.Expr],
        always_a_row: bool,
        aggregates: list[exp.Expr],
    ) -> Values:
        """The groups of ``relation`` by ``keys``, with ``aggregates``."""
        names = self.names
        values = Values(relation, names, self.statement.subqueries)
        known: dict[exp.Expr, Value] = {}
        # name of the key in the result, its value, the columns to group by
        columns: list[tuple[str, Val, list[str]]] = []
        for key in keys:
            value = values.value(key)
            if isinstance(value, Const):
                known[key] = value
                continue
            node = value.expr._ir
            is_column = isinstance(node, FieldRef)
            name = (
                node.name
                if isinstance(node, FieldRef)
                else names.fresh(text_of(key), value.may_miss)
            )
            if any(name == seen for seen, _, _ in columns):
                # two keys that are the same column
                known[key] = replace(value, expr=col(name))
                continue
            by = group_columns(values, value) if value.missing else []
            if not by:
                if not is_column:
                    relation.add(value.expr.alias(name))
                by = [name]
            if value.is_date:
                names.dates.add(name)
            columns.append((name, value, by))
            known[key] = replace(value, expr=col(name))
        if not columns and not always_a_row:
            # keys that are constants: still no group where there is no row
            name = names.fresh("one", False)
            relation.add(values.expr(Const(1)).alias(name))
            columns.append((name, Val(col(name), False), [name]))
        by_names = [name for _, _, by in columns for name in by]
        aggregation = Aggregation(values, by_names)
        for aggregate in aggregates:
            aggregation.add(aggregate)
        # a key kept as text beside a flag has its value back from the group
        originals = {
            name: aggregation._leaf("first", named(values, value, "key"), _first)
            for name, value, by in columns
            if len(by) == 2
            and values.kind(Val(col(by[0]), False)) != values.kind(value)
        }
        for name, expr in originals.items():
            aggregation._results.append((f"{name} of group", expr))
        frame = aggregation.run(by_names)
        final = []
        for name, _, by in columns:
            if by == [name]:
                final.append(col(name))
            elif name in originals:
                final.append(col(f"{name} of group").alias(name))
            else:
                final.append(values.only_where(~col(by[1]), col(by[0])).alias(name))
        results = [
            name for name, _ in aggregation._results if not name.endswith(" of group")
        ]
        if any(len(by) == 2 for _, _, by in columns):
            frame = frame.select(*final, *results)
        known.update(aggregation.known)
        return Values(Relation(frame, []), names, self.statement.subqueries, known)

    def _grouping(
        self, node: exp.Expr, keys: list[exp.Expr], absent: Sequence[exp.Expr]
    ) -> Const:
        """GROUPING(a, b): a bit for each column, 1 if it is not grouped by."""
        bits = 0
        for part in node.expressions:
            if part not in keys and part not in absent:
                raise SQLError(f"{text_of(part)} must be in GROUP BY for {node.key}")
            bits = bits * 2 + (part not in keys)
        return Const(bits)

    def _filter(self, values: Values, nodes: list[exp.Expr]) -> None:
        for node in nodes:
            if not keep_rows(values, node):
                truth = values.holds(node)
                if truth.expr is not True:
                    values.relation.filter(truth.as_expr())

    def _finish(self, values: Values) -> Output:
        """Window functions, the select list, DISTINCT, ORDER BY and LIMIT."""
        windows = [w for part in self._parts for w in self._windows_in(part)]
        if windows:
            Windows(values).add(windows)
            self._filter(values, self.qualify)
        elif self.qualify:
            raise SQLError("QUALIFY needs a window function")
        series = [found for part in self._parts for found in series_in(part)]
        if series:
            if len(set(series)) > 1 or self.distinct:
                raise UnsupportedSQLError("several series, or DISTINCT rows of one")
            add_series(values, series[0])
        always = (
            self.is_plain_aggregate
            and self.is_grouped
            and self.limit.count is None
            and not series
        )
        one_row = not series and (
            (self.is_grouped and self.sets is None)
            or self.limit.count == 1
            or self.node.args.get("from_") is None
        )
        selected = {node for _, node in self.projections}
        if self.distinct:
            for key in self.order:
                if key.node not in selected:
                    raise SQLError(
                        f"with DISTINCT, ORDER BY takes selected columns, "
                        f"not {text_of(key.node)}"
                    )
            output = self._project(values)
            _distinct(output, self.names)
            position = {
                node: name
                for (_, node), (_, name) in zip(
                    self.projections, output.columns, strict=True
                )
            }
            keys = [k._replace(node=column_node(position[k.node])) for k in self.order]
            output = _sorted_output(self.statement, output, keys, self.limit)
        else:
            # what is selected and what is sorted by, once
            made: dict[exp.Expr, Value] = {}
            by = []
            for key in self.order:
                value = values.value(key.node)
                if isinstance(value, Val):
                    name = named(values, value, "order")
                    value = replace(value, expr=col(name))
                    made[key.node] = value
                by.append((value, key.descending, key.nulls_first))
            values.known.update(made)
            names, descending = add_sort_keys(values, by)
            if names:
                needed = self._needed(values)
                values.relation.frame = values.relation.frame.select(
                    *dict.fromkeys([*needed, *names])
                ).sort(*names, descending=descending)
            values.relation.frame = self.limit.of(values.relation.frame)
            output = self._project(values)
        output.always_a_row = always
        output.one_row = one_row
        return output

    def _needed(self, values: Values) -> list[str]:
        """Make each selected value a column; their names."""
        needed = []
        for _, node in self.projections:
            value = values.value(node)
            if isinstance(value, Val):
                name = named(values, value, "value")
                if not isinstance(value, _TypedNull):
                    values.known[node] = replace(value, expr=col(name))
                needed.append(name)
        return needed or values.relation.frame.columns[:1]

    def _project(
        self, values: Values, selected: list[tuple[str, exp.Expr]] | None = None
    ) -> Output:
        """The select list, or the values ``selected``."""
        columns, exprs, untyped = [], [], set()
        taken: set[str] = set()
        for label, node in self.projections if selected is None else selected:
            value = values.value(node)
            is_null = value == NULL
            missing = is_null or (isinstance(value, Val) and value.may_miss)
            ir = value.expr._ir if isinstance(value, Val) else None
            if isinstance(ir, FieldRef) and ir.name not in taken:
                name = ir.name
                exprs.append(col(name))
            else:
                name = named_like(self.names, label, value, missing)
                exprs.append(values.expr(value).alias(name))
            if is_null or isinstance(value, _TypedNull):
                untyped.add(name)
            taken.add(name)
            columns.append((label, name))
        return Output(values.relation.frame.select(*exprs), columns, untyped=untyped)


class _TypedNull(Val):
    """A key that is NULL in this grouping set."""


def _first(expr: Expr) -> Expr:
    return expr.first()


# ----------------------------------------------------------------------
# results
# ----------------------------------------------------------------------


def _set_operation(
    statement: Statement, node: exp.SetOperation, ctes: Mapping[str, Output]
) -> Output:
    only(
        node,
        *("this", "expression", "distinct", "with_", "order", "limit", "offset"),
        "by_name",
    )
    ctes = with_ctes(statement, node, ctes)
    names = statement.names
    left = run_query(statement, node.this, ctes)
    right = run_query(statement, node.expression, ctes)
    if node.args.get("by_name"):
        left, right = _by_name(left, right, names)
    if len(left.columns) != len(right.columns):
        raise SQLError(
            f"{node.key.upper()} of {len(left.columns)} and "
            f"{len(right.columns)} columns"
        )
    if isinstance(node, exp.Union):
        output = _stacked([left, right], names)
        if node.args.get("distinct"):
            _distinct(output, names)
    else:
        a, b = _alike([left, right], names)
        columns = a.columns
        if node.args.get("distinct"):
            _distinct(a, names)
        else:
            # the third of three equal rows goes with the third on the other side
            a, b = (_numbered(statement, part) for part in (a, b))
        left_rows = a.frame
        if isinstance(node, exp.Intersect):
            frame = same_rows(left_rows, b.frame, "semi")
        else:
            frame = same_rows(left_rows, b.frame, "anti")
        output = Output(frame.select(*(name for _, name in columns)), columns)
    return _ordered(statement, output, node)


def _by_name(left: Output, right: Output, names: Names) -> list[Output]:
    """UNION BY NAME: both sides with the columns of either, NULL where they had
    none."""
    labels = list(
        dict.fromkeys(label for side in (left, right) for label, _ in side.columns)
    )
    result = []
    for side in (left, right):
        known = dict(side.columns)
        if len(known) < len(side.columns):
            raise SQLError("UNION BY NAME needs a name of its own for each column")
        untyped, added, columns = set(side.untyped), [], []
        for label in labels:
            if label not in known:
                known[label] = names.fresh(label, True)
                untyped.add(known[label])
                added.append(lit(None).alias(known[label]))
            columns.append((label, known[label]))
        frame = side.frame.with_columns(*added) if added else side.frame
        result.append(Output(frame, columns, untyped=untyped))
    return result


def _numbered(statement: Statement, output: Output) -> Output:
    """The rows, and for each how many equal ones came before it."""
    names = statement.names
    relation = Relation(output.frame, [])
    values = Values(relation, names, statement.subqueries)
    by: list[str | Expr] = [
        part
        for _, name in output.columns
        for part in group_columns(values, values.value(column_node(name)))
    ]
    number = names.fresh("number", False)
    counted = col(output.columns[0][1]).row_number().over(by)
    relation.add(counted.alias(number))
    columns = [*output.columns, (number, number)]
    return Output(relation.frame.select(*(name for _, name in columns)), columns)


def _check_alike(outputs: list[Output], columns: list[str], names: Names) -> None:
    """Raise if the columns that a set operation puts into one do not go together:
    a column of numbers and texts would be equal to neither."""
    kinds = {
        Values(Relation(output.frame, []), names, {}).kind(Val(col(name), True))
        for output, name in zip(outputs, columns, strict=True)
        if name not in output.untyped
    }
    if len(kinds) > 1 and not any(kinds <= alike for alike in _TOGETHER):
        raise SQLError(
            f"a set operation puts {' and '.join(sorted(kinds))} into one column; "
            "cast one of them"
        )


# kinds that a set operation can put into one column
_TOGETHER = (
    {"int", "float", "object"},
    {"time", "date", "object"},
    {"text", "object", "other"},
    {"bool", "object"},
)


def _common_zone(outputs: list[Output], columns: list[str], names: Names) -> str | None:
    """The time zone that a column of a set operation gets, if some of the times that
    go into it have none or another one."""
    zones = [
        zone_of(
            Values(Relation(output.frame, []), names, {}),
            Val(col(name), partial(names.may_miss, name)),
        )
        for output, name in zip(outputs, columns, strict=True)
        if name not in output.untyped
    ]
    if len(set(zones)) < 2:
        return None
    return next(zone for zone in zones if zone is not None)


def _alike(outputs: list[Output], names: Names) -> list[Output]:
    """The results with a NULL column typed as the others have it, and each with
    columns of its own."""
    for columns_ in zip(*(output.columns for output in outputs), strict=True):
        _check_alike(outputs, [name for _, name in columns_], names)
    zones = [
        _common_zone(outputs, [name for _, name in columns_], names)
        for columns_ in zip(*(output.columns for output in outputs), strict=True)
    ]
    result = []
    used: set[str] = set()
    for output in outputs:
        values = Values(Relation(output.frame, []), names, {})
        exprs, columns = [], []
        for i, (label, name) in enumerate(output.columns):
            expr = col(name)
            zone = zones[i]
            if name in output.untyped:
                typed = next(
                    (
                        o.frame.schema[o.columns[i][1]]
                        for o in outputs
                        if o.columns[i][1] not in o.untyped
                    ),
                    None,
                )
                expr = null_like(typed)
                zone = None
            new = name
            if name in used or name in output.untyped:
                new = names.again(label, name)
            if zone is not None:
                moment = Val(col(name), partial(names.may_miss, name))
                expr = values.expr(in_zone(values, moment, zone))
                new = names.fresh(label, moment.may_miss)
            used.add(new)
            exprs.append(expr.alias(new))
            columns.append((label, new))
        result.append(Output(values.relation.frame.select(*exprs), columns))
    return result


def _distinct(output: Output, names: Names) -> None:
    for label, name in output.columns:
        if names.held.get(name) == "nested":
            raise UnsupportedSQLError(
                f"DISTINCT rows with the lists or structs of {label!r}"
            )
    output.frame = output.frame.distinct()


def _any_misses(names: Names, columns: list[str]) -> bool:
    return any(map(names.may_miss, columns))


def _stacked(outputs: list[Output], names: Names) -> Output:
    """UNION ALL, with the names of the first."""
    parts = _alike(outputs, names)
    first = parts[0]
    new = [
        (
            label,
            names.fresh(
                label,
                partial(_any_misses, names, [part.columns[i][1] for part in parts]),
            ),
        )
        for i, (label, _) in enumerate(first.columns)
    ]
    for i, (_, name) in enumerate(new):
        olds = {part.columns[i][1] for part in parts}
        if olds <= names.dates:
            names.dates.add(name)
        held = {names.held.get(old) for old in olds}
        for kind in held if len(held) == 1 else held & {"nested"}:
            if kind is not None:
                names.held[name] = kind
    frames = [
        part.frame.select(
            *(
                col(old).alias(name)
                for (_, old), (_, name) in zip(part.columns, new, strict=True)
            )
        )
        for part in parts
    ]
    untyped = {
        name
        for i, (_, name) in enumerate(new)
        if all(o.columns[i][1] in o.untyped for o in outputs)
    }
    return Output(concat(frames), new, untyped=untyped)


def _ordered(statement: Statement, output: Output, node: exp.Expr) -> Output:
    """ORDER BY and LIMIT of a whole result."""
    order = node.args.get("order")
    keys = []
    if order is not None:
        only(order, "expressions")
        binder = Binder(statement, {})
        binder.columns = [Column(None, a, b) for a, b in output.columns]
        for item in order.expressions:
            key = sort_key(item)
            if isinstance(key.node, exp.Literal) and not key.node.is_string:
                at = int(key.node.name)
                if not 1 <= at <= len(output.columns):
                    raise SQLError(f"there is no column {at} in the result")
                keys.append(key._replace(node=column_node(output.columns[at - 1][1])))
            else:
                keys.append(key._replace(node=binder.bind(key.node)))
    limit = _limit(node)
    result = _sorted_output(statement, output, keys, limit)
    result.one_row = result.one_row or limit.count == 1
    return result


def _sorted_output(
    statement: Statement, output: Output, keys: list[SortKey], limit: _Limit
) -> Output:
    relation = Relation(output.frame, [])
    values = Values(relation, statement.names, statement.subqueries)
    names, descending = add_sort_keys(
        values, [(values.value(k.node), k.descending, k.nulls_first) for k in keys]
    )
    frame = relation.frame
    if names:
        frame = frame.sort(*names, descending=descending)
    frame = limit.of(frame)
    if keys:
        frame = frame.select(*(name for _, name in output.columns))
    return Output(frame, output.columns, output.one_row, untyped=output.untyped)


def labelled(output: Output) -> LazyDataFrame:
    """The result with the names the query gives; a second column of the same name
    gets a number."""
    taken: set[str] = set()
    exprs = []
    for label, physical in output.columns:
        name = label
        for i in count(1):
            if name not in taken:
                break
            name = f"{label}_{i}"
        taken.add(name)
        exprs.append(col(physical).alias(name))
    return output.frame.select(*exprs)
