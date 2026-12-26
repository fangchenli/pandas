"""The nodes of a plan, each added to the SELECT that is being put together.

SQL applies the clauses of a SELECT in one order: joins, WHERE, GROUP BY, HAVING,
windows, DISTINCT, ORDER BY, LIMIT. A step that comes too late for its clause
makes the block so far a CTE, and starts a new block that reads it.
"""

from __future__ import annotations

from collections import Counter
import itertools
import re
from typing import (
    TYPE_CHECKING,
    Any,
)

from sqlglot import exp

from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import (
    child_nodes,
    with_child_nodes,
)
from pandas.lazy.ir import (
    Call,
    FieldRef,
    Literal,
)
from pandas.lazy.naming import extract_output_name
from pandas.lazy.plan import (
    Aggregate,
    AsofJoin,
    Concat,
    CSVSource,
    DataFrameSource,
    Distinct,
    Filter,
    GroupByHead,
    Join,
    Limit,
    LogicalPlan,
    ParquetSource,
    Project,
    ResetIndex,
    Sort,
    TopK,
    join_merged_keys,
)
from pandas.lazy.sql_writer.all_bins import AllBins
from pandas.lazy.sql_writer.block import (
    Block,
    Column,
    names_of,
)
from pandas.lazy.sql_writer.errors import SQLWriteError
from pandas.lazy.sql_writer.pieces import (
    WINDOWS,
    both,
    cast,
    coalesce,
    conjuncts,
    constant,
    count_rows,
    every,
    fields,
    has_window,
    is_given,
    is_null,
    number,
    order_by,
    string,
    strip,
    window,
)
from pandas.lazy.sql_writer.totals import Total
from pandas.lazy.sql_writer.values import (
    Values,
    without_missing,
)
from pandas.lazy.types import Schema

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from pandas.lazy.ir import IRNode
    from pandas.lazy.sql_writer.pieces import Order
    from pandas.lazy.sql_writer.tables import (
        Source,
        Tables,
    )

# columns of a CTE that only hold the order of its rows
_ORDER, _PLACE = _HIDDEN = ("__order_", "__place_")
_LONG = 12  # an expression of more nodes is not written twice

# databases whose joins by IS NOT DISTINCT FROM compare every pair of rows, or
# that refuse them in a FULL JOIN
_SLOW_NULL_SAFE = frozenset({"postgres", "redshift", "materialize", "risingwave"})
_STAND_INS = {"i": 0, "u": 0, "f": 0, "b": False, "text": "", "c": ""}


class PlanWriter:
    """Writes one plan."""

    def __init__(self, tables: Tables) -> None:
        self.tables = tables
        self.dialect = tables.dialect
        self._ctes: list[tuple[str, exp.Expr]] = []
        # (in lower case, as most databases do not tell names apart by case)
        self._taken = {name.lower() for name in tables.plans}
        self._read: set[str] = set()  # names that stand in a FROM already
        self._uses: Counter[int] = Counter()
        self._hidden = 0  # columns made that only hold an order
        # plan nodes that are read twice: the CTE of each, and a block over it
        self._shared: dict[int, tuple[str, Block]] = {}

    def write(self, plan: LogicalPlan) -> exp.Expr:
        self._count(plan)
        return self._with_ctes(self._select(self._visit(plan), last=True))

    def _with_ctes(self, query: exp.Select) -> exp.Expr:
        self._drop_unread(query)
        if self._ctes:
            ctes = [
                exp.CTE(this=body, alias=exp.TableAlias(this=self._name(name)))
                for name, body in self._ctes
            ]
            query.set("with_", exp.With(expressions=ctes))
        return query

    def write_row(self, values: dict[str, IRNode]) -> exp.Expr:
        """A query of one row, for expressions of ``Total``s."""
        return self._with_ctes(self._row(values))

    def write_rows(
        self,
        label: str,
        labels: list[str],
        columns: dict[str, list[IRNode]],
        sort: tuple[str, bool] | None,
    ) -> exp.Expr:
        """Rows of ``Total``s: all in one row first, then one below the other."""
        cells = itertools.product(columns, range(len(labels)))
        names = {cell: f"total_{n}" for n, cell in enumerate(cells)}
        row = self._row({name: columns[c][i] for (c, i), name in names.items()})
        totals, rows = self._fresh("totals"), self._fresh("table_rows")
        self._ctes.append((totals, row))
        body: exp.Expr | None = None
        for i, text in enumerate(labels):
            shown = [
                exp.Alias(this=sql, alias=self._name(name))
                for name, sql in [
                    (label, string(text)),
                    *((c, self._column(totals, names[c, i])) for c in columns),
                    ("row_number", number(i)),
                ]
            ]
            part = exp.Select(expressions=shown).from_(self._name(totals))
            body = part if body is None else exp.Union(
                this=body, expression=part, distinct=False
            )  # fmt: skip
        assert body is not None
        self._ctes.append((rows, body))
        order: Order = [(self._column(rows, "row_number"), False)]
        if sort is not None:
            order.insert(0, (self._column(rows, sort[0]), sort[1]))
        out = exp.Select(expressions=[self._column(rows, c) for c in (label, *columns)])
        out.set("from_", exp.From(this=exp.Table(this=self._name(rows))))
        out.set("order", order_by(order))
        return self._with_ctes(out)

    def _row(self, values: dict[str, IRNode]) -> exp.Select:
        together = _in_one_query(values)
        if together is not None:
            self._count(together)
            return self._select(self._visit(together), last=True)
        if len(values) == 1:
            ((name, ir),) = values.items()
            if isinstance(ir, Literal) and isinstance(ir.value, Total):
                self._count(ir.value.plan)
                block = self._visit(ir.value.plan)
                (column,) = block.columns.values()
                block.columns = {name: column}
                return self._select(block, last=True)
        for ir in values.values():
            self._count_in(ir)
        read = Values(self, Block({}, exp.Null()), Schema({}))
        shown = [
            exp.Alias(this=read.column(ir).sql, alias=self._name(name))
            for name, ir in values.items()
        ]
        return exp.Select(expressions=shown)

    def subquery(self, total: Total) -> Column:
        block = self._visit(total.plan)
        (column,) = block.columns.values()
        query = self._select(block, last=True)
        return Column(exp.Subquery(this=query), column.missing)

    def found_by(self, key: Column, table: LogicalPlan) -> Column:
        """The value of the row of ``table``, columns key and value, with ``key``."""
        block = self._visit(table)
        if not block.is_rows:
            block = self._close(block)
        there = block.columns["key"]
        same = exp.NullSafeEQ if key.missing and there.missing else exp.EQ
        block.where.append(both(same, there.sql, key.sql))
        block.columns, block.order = {"value": block.columns["value"]}, []
        query = self._select(block, last=True)
        return Column(exp.Subquery(this=query), True)

    def _drop_unread(self, query: exp.Expr) -> None:
        """Leave out the hidden columns that nothing reads."""
        read = {column.name for column in query.find_all(exp.Column)}
        for _, body in reversed(self._ctes):
            for select in body.find_all(exp.Select):
                shown = [
                    e
                    for e in select.expressions
                    if not e.alias_or_name.startswith(_HIDDEN)
                    or e.alias_or_name in read
                ]
                select.set("expressions", shown)
            read |= {column.name for column in body.find_all(exp.Column)}

    def _count(self, node: LogicalPlan) -> None:
        self._uses[id(node)] += 1
        if self._uses[id(node)] == 1:
            for child in node.children():
                self._count(child)
            for value in vars(node).values():
                for item in value if isinstance(value, (list, tuple)) else (value,):
                    if isinstance(item, Expr):
                        self._count_in(item._ir)

    def _count_in(self, ir: IRNode) -> None:
        """The plans of the totals that an expression has."""
        for plan in _plans_in(ir):
            self._count(plan)

    # --- names and CTEs ---

    def _name(self, name: str) -> exp.Identifier:
        if not name:
            raise SQLWriteError('a column named "", which SQL has no name for')
        plain = re.fullmatch(r"[a-z_][a-z0-9_]*", name)
        quoted = not plain or name.upper() in self.tables.keywords
        return exp.to_identifier(name, quoted=quoted)

    def _column(self, table: str, name: str) -> exp.Expr:
        return exp.Column(this=self._name(name), table=self._name(table))

    def _fresh(self, base: str) -> str:
        name, n = base, 1
        while name.lower() in self._taken:
            n += 1
            name = f"{base}_{n}"
        self._taken.add(name.lower())
        return name

    def _from(self, name: str, reads: exp.Expr | None = None) -> tuple[str, exp.Expr]:
        """The table ``name`` in a FROM, under a name of its own."""
        alias = self._fresh(name) if name in self._read else name
        self._read.add(name)
        self._taken.add(name.lower())
        source = exp.Table(this=self._name(name) if reads is None else reads)
        if alias != name or reads is not None:
            source.set("alias", exp.TableAlias(this=self._name(alias)))
        return alias, source

    def _over(self, name: str, block: Block) -> Block:
        """A block that reads the CTE ``name``, whose outputs are ``block``'s."""
        alias, source = self._from(name)
        columns: dict[str, Column] = {}
        order: Order = []
        for column, c in block.columns.items():
            if not column.startswith(_HIDDEN):
                there = None if c.error else self._column(alias, column)
                columns[column] = Column(there, c.missing, c.error)
        for sql, down in block.order:
            order.append((self._column(alias, sql.name), down))
        places = {
            frozenset(self._column(alias, name).sql() for name in by): self._column(
                alias, place.name
            )
            for by, place in block.places.items()
        }
        return Block(columns, source, order=order, places=places, one_row=block.one_row)

    def _close(self, block: Block, base: str = "step") -> Block:
        """A new block over ``block``, which becomes a CTE."""
        return self._over(*self._as_cte(block, base))

    def _as_cte(self, block: Block, base: str) -> tuple[str, Block]:
        columns = dict(block.columns)
        order: Order = []
        for sql, down in block.order:
            name = next((n for n, c in columns.items() if c.is_same(sql)), None)
            if name is None:
                name = self._hide(columns, _ORDER, sql)
            order.append((exp.column(name), down))
        places = self._places_after(block, columns)
        name = self._fresh(base)
        block.columns = columns
        self._ctes.append((name, self._select(block, last=False)))
        one_row = block.one_row or block.group == [] or block.limit in (0, 1)
        return name, Block(
            columns, block.source, order=order, places=places, one_row=one_row
        )

    def _hide(self, columns: dict[str, Column], base: str, sql: exp.Expr) -> str:
        self._hidden += 1
        columns[f"{base}{self._hidden}"] = Column(sql)
        return f"{base}{self._hidden}"

    def _places_after(
        self, block: Block, columns: dict[str, Column]
    ) -> dict[frozenset[str], exp.Expr]:
        """``Block.places`` of a CTE, by the names of its columns."""
        if block.distinct or block.group is not None:
            return {}
        made = {
            names_of(by): window(exp.RowNumber(), by, block.order_within(by))
            for by in block.ordered
        }
        names = {c.sql.sql(): n for n, c in reversed(columns.items()) if not c.error}
        places: dict[frozenset[str], exp.Expr] = {}
        for by, sql in (made | block.places).items():
            if by <= names.keys():
                key = frozenset(names[text] for text in by)
                places[key] = exp.column(self._hide(columns, _PLACE, sql))
        return places

    def _select(self, block: Block, last: bool) -> exp.Select:
        shown, names = [], set()
        for name, c in block.columns.items():
            if c.error and not last:
                continue  # an error where it is read, if it is
            if name.lower() in names:
                raise SQLWriteError(f"two columns {name!r} that differ only in case")
            names.add(name.lower())
            sql = c.sql
            if not isinstance(sql, exp.Column) or sql.name != name:
                sql = exp.Alias(this=sql, alias=self._name(name))
            shown.append(sql)
        if not shown:
            shown = [exp.Alias(this=number(1), alias=self._name("one"))]
        out = exp.Select(expressions=shown)
        out.set("from_", exp.From(this=block.source.copy()))
        out.set("joins", [join.copy() for join in block.joins])
        if block.distinct:
            out.set("distinct", exp.Distinct())
        if block.where:
            out.set("where", exp.Where(this=every(e.copy() for e in block.where)))
        if block.group:
            out.set("group", exp.Group(expressions=[e.copy() for e in block.group]))
        if block.having:
            out.set("having", exp.Having(this=every(e.copy() for e in block.having)))
        if block.order and (last or block.limit is not None):
            out.set("order", order_by(block.order))
        if block.limit is not None:
            out.set("limit", exp.Limit(expression=number(block.limit)))
        if block.offset:
            out.set("offset", exp.Offset(expression=number(block.offset)))
        return out

    # --- plan nodes ---

    def _visit(self, node: LogicalPlan) -> Block:
        if id(node) in self._shared:
            return self._over(*self._shared[id(node)])
        rule = _RULES.get(type(node))
        if rule is None:
            raise SQLWriteError(f"the step {type(node).__name__}")
        block = rule(self, node)
        if self._uses[id(node)] > 1 and _computes(node):
            # Written once, and computed once: float sums of two runs may differ.
            self._shared[id(node)] = self._as_cte(block, "shared")
            return self._over(*self._shared[id(node)])
        return block

    def _source(self, node: Source) -> Block:
        if not isinstance(node, DataFrameSource) and node.predicate is not None:
            raise SQLWriteError("an optimized scan of a file")
        if getattr(node, "limit", None) is not None or (
            isinstance(node, CSVSource) and node.n_rows is not None
        ):
            raise SQLWriteError("a scan of the first rows of a file")
        name, reads = self.tables.name_of(node)
        alias, source = self._from(name, reads)
        columns = {
            c: Column(self._column(alias, c), self.tables.may_miss(node, name, c))
            for c in node.resolve_schema().names
        }
        order: Order = []
        for c in self.tables.row_order.get(name, ()):
            if c not in columns:
                raise ValueError(f"row_order: no column {c!r} in table {name!r}")
            order.append((columns[c].sql, False))
        return Block(columns, source, order=order)

    def _project(self, node: Project) -> Block:
        irs = {extract_output_name(e): strip(e._ir) for e in node.exprs}
        below, exprs = self._apart(node.input, [*irs.values()])
        if below is not node.input:
            named = [Expr(ir).alias(name) for name, ir in zip(irs, exprs, strict=True)]
            return self._project(Project(below, tuple(named)))
        block = self._visit(node.input)
        windows = any(map(has_window, irs.values()))
        reads = Counter(name for ir in irs.values() for name in fields(ir))
        if (
            block.distinct
            or (windows and (block.windows or not block.is_open))
            or any(n > 1 and block.columns[c].size > _LONG for c, n in reads.items())
        ):
            block = self._close(block)
        values = Values(self, block, node.input.resolve_schema())
        block.columns = {name: values.output(ir) for name, ir in irs.items()}
        block.windows |= windows
        return block

    def _apart(
        self, plan: LogicalPlan, irs: list[IRNode]
    ) -> tuple[LogicalPlan, list[IRNode]]:
        if self.dialect == "postgres":
            irs = [_filled_by_groups(ir, []) for ir in irs]
        return _windows_apart(plan, irs)

    def _filter(self, node: Filter) -> Block:
        below, (apart,) = self._apart(node.input, [strip(node.predicate._ir)])
        if below is not node.input:
            kept = Filter(below, Expr(apart))
            return self._project(Project(kept, _all_of(node.input)))
        block = self._visit(node.input)
        if block.windows or not block.is_open:
            block = self._close(block)
        values = Values(self, block, node.input.resolve_schema())
        test = strip(node.predicate._ir)
        if has_window(test):
            # windows come after WHERE: their result is tested a step later
            names = list(block.columns)
            passes = self._free(block, "passes")
            block.columns[passes] = values.column(test)
            block.windows = True
            block = self._close(block)
            block.where.append(block.columns[passes].sql)
            block.columns = {name: block.columns[name] for name in names}
        else:
            target = block.where if block.group is None else block.having
            target.extend(conjuncts(values.holds(test)))
        for name in without_missing(test):
            block.columns[name] = block.columns[name].with_missing(False)
        return block

    @staticmethod
    def _free(block: Block, base: str) -> str:
        taken = {name.lower() for name in block.columns}
        while base in taken:
            base += "_"
        return base

    def _aggregate(self, node: Aggregate) -> Block:
        block = self._visit(node.input)
        if not block.is_rows:
            block = self._close(block)
        elif any(
            c.sql.find(exp.WithinGroup) is not None for c in block.columns.values()
        ) or any(
            block.columns[name].size > _LONG
            for key in node.group_by
            for name in fields(key._ir)
        ):
            # a median of a column that has another in it: sqlglot confuses the two.
            # And a long key would be there three times.
            block = self._close(block)
        values = Values(self, block, node.input.resolve_schema())
        columns, group = {}, []
        for key in node.group_by:
            c = values.column(strip(key._ir))
            if c.missing:
                block.where.append(is_given(c.sql))
            columns[extract_output_name(key)] = c.with_missing(False)
            if c.sql.find(exp.Column) is not None:
                group.append(c.sql)
        for e in node.agg_exprs:
            columns[extract_output_name(e)] = values.aggregate(
                strip(e._ir), may_be_empty=not node.group_by
            )
        block.columns, block.group, block.order = columns, group, []
        block.places = {}
        if node.group_by and not group:
            # the keys are constants: no rows, no group
            block.having.append(exp.GT(this=count_rows(), expression=number(0)))
        return block

    def _sort(self, node: Sort | TopK) -> Block:
        irs = [strip(e._ir) for e in node.by]
        below, apart = self._apart(node.input, irs)
        if below is not node.input:
            by = tuple(map(Expr, apart))
            made = Sort(below, by, node.descending)
            return self._project(Project(made, _all_of(node.input)))
        block = self._visit(node.input)
        plain = all(sum(1 for _ in fields(ir)) == 1 for ir in irs)
        windows = any(map(has_window, irs))
        if (
            block.limit is not None
            or (block.distinct and not plain)
            or (windows and block.windows)
        ):
            block = self._close(block)
        values = Values(self, block, node.input.resolve_schema())
        order: Order = []
        for ir, down in zip(irs, node.descending, strict=True):
            sql = values.order_of(ir)
            if sql.find(exp.Column, exp.AggFunc) is not None:  # (not a constant)
                order.append((sql, down))
        # a stable sort: rows that tie keep the order they had
        known = [sql for sql, _ in order]
        before = block.order_within(())
        block.order = order + [o for o in before if o[0] not in known]
        block.ordered, block.places = [], {}
        block.windows |= windows
        return block

    def _top(self, node: TopK) -> Block:
        return self._limited(self._sort(node), node.k, 0)

    def _limit(self, node: Limit) -> Block:
        block = self._visit(node.input)
        if node.offset >= 0:
            return self._limited(block, node.n, node.offset)
        self._needs_order(block, "tail()")
        if block.windows or not block.is_open:
            block = self._close(block)
        # the rows after each one, counted
        row = window(exp.RowNumber(), order=block.order_within(()))
        after = both(exp.Sub, window(count_rows()), row)
        return self._places(block, after, exp.LT, node.n)

    def _limited(self, block: Block, n: int, offset: int) -> Block:
        if not (block.group == [] or block.one_row):
            self._needs_order(block, "head()")
        if block.limit is not None:
            block = self._close(block)
        if block.places:
            block.order = block.order_within(())
        block.limit, block.offset = n, offset
        return block

    @staticmethod
    def _needs_order(block: Block, what: str) -> Order:
        if not block.order:
            raise SQLWriteError(
                f"{what} without a sort before it: a table in a database has no row "
                "order (row_order= names the columns that give it)"
            )
        return block.order

    def _distinct(self, node: Distinct) -> Block:
        block = self._visit(node.input)
        if node.subset and set(node.subset) != set(block.columns):
            self._needs_order(block, "distinct() by some of the columns")
            return self._first_rows(block, list(node.subset), 1)
        shown = [c.sql for c in block.columns.values() if not c.error]
        if any(sql not in shown for sql, _ in block.order):
            # SQL cannot order distinct rows by what they do not show
            return self._first_rows(block, list(block.columns), 1)
        if not block.is_rows:
            block = self._close(block)
        block.distinct, block.places = True, {}
        return block

    def _group_head(self, node: GroupByHead) -> Block:
        block = self._visit(node.input)
        self._needs_order(block, "group_by().head()")
        return self._first_rows(
            block, [extract_output_name(k) for k in node.group_by], node.n, groups=True
        )

    def _first_rows(
        self, block: Block, keys: list[str], n: int, groups: bool = False
    ) -> Block:
        if block.windows or not block.is_open:
            block = self._close(block)
        given = [k for k in keys if groups and block.columns[k].missing]
        by = [block.columns[k].sql for k in keys]
        row = window(exp.RowNumber(), by, block.order_within(by))
        block = self._places(block, row, exp.LTE, n)
        block.where += [is_given(block.columns[k].sql) for k in given]
        return block

    def _places(
        self, block: Block, place: exp.Expr, test: type[exp.Expr], n: int
    ) -> Block:
        """The rows of ``block`` whose ``place``, a window, passes ``test`` of n."""
        names = list(block.columns)
        name = self._free(block, "place")
        block.columns[name] = Column(place, False)
        block.windows = True
        block = self._close(block)
        block.where.append(both(test, block.columns[name].sql, number(n)))
        block.columns = {name: block.columns[name] for name in names}
        return block

    def _concat(self, node: Concat) -> Block:
        names, missing = node.resolve_schema().names, set()
        body: exp.Expr | None = None
        for child in node.inputs:
            block = self._visit(child)
            if block.limit is not None:
                block = self._close(block)
            columns = {n: block.columns.get(n, Column(exp.Null())) for n in names}
            for n, c in columns.items():
                c.sql
                missing |= {n} if c.missing else set()
            if block.distinct and list(columns) != list(block.columns):
                block = self._close(block)
                columns = {n: block.columns.get(n, Column(exp.Null())) for n in names}
            block.columns = columns
            part = self._select(block, last=False)
            body = part if body is None else exp.Union(
                this=body, expression=part, distinct=False
            )  # fmt: skip
        if body is None:
            raise SQLWriteError("concat() of nothing")
        name = self._fresh("stacked")
        self._ctes.append((name, body))
        return self._over(
            name, Block({n: Column(exp.null(), n in missing) for n in names}, body)
        )

    def _reset_index(self, node: ResetIndex) -> Block:
        if not node.drop:
            raise SQLWriteError("reset_index() that makes a column of row labels")
        return self._visit(node.input)

    # --- joins ---

    def _join(self, node: Join) -> Block:
        left, right = self._visit(node.left), self._visit(node.right)
        how = node.how
        swapped = how == "right"
        if swapped:
            left, right, how = right, left, "left"
        if not left.is_rows or (how == "outer" and (left.where or not left.is_plain)):
            left = self._close(left)
        single = not right.joins and right.is_plain
        fits = (
            right.is_rows
            and {
                "inner": not any(join.side for join in right.joins),
                "cross": not any(join.side for join in right.joins),
                "left": single,
                "outer": single and not right.where,
                "semi": True,
                "anti": True,
            }[how]
        )
        if not fits:
            right = self._close(right)
        first, second = (right, left) if swapped else (left, right)
        on = self._matches(node, first, second)
        if how in ("semi", "anti"):
            inside = exp.Select(expressions=[number(1)])
            inside.set("from_", exp.From(this=right.source))
            inside.set("joins", right.joins)
            inside.set("where", exp.Where(this=every([*right.where, *on])))
            found: exp.Expr = exp.Exists(this=inside)
            left.where.append(found if how == "semi" else exp.Not(this=found))
            return left
        left.columns = _joined_columns(node, first, second)
        if how in ("inner", "cross"):
            self._add_inner(left, right, on)
            left.where += right.where
        else:
            join = exp.Join(this=right.source, on=every([*on, *right.where]))
            join.set("side", "FULL" if how == "outer" else "LEFT")
            left.joins.append(join)
        # rows of the left side in their order, and for each those of the right
        in_order = left.order and how != "outer"
        both_orders = left.order_within(()) + right.order_within(())
        left.order, left.places = both_orders if in_order else [], {}
        left.one_row = left.one_row and right.one_row and how != "outer"
        return left

    def _all_bins(self, node: AllBins) -> Block:
        block = self._visit(node.input)
        if not block.is_rows:
            block = self._close(block)
        size, unit = node.step
        ends = [
            cast(block.columns.pop(n).sql, "TIMESTAMP") for n in (node.first, node.last)
        ]
        step = exp.Interval(this=string(str(size)), unit=exp.Var(this=unit))
        if self.dialect not in ("duckdb", "postgres"):
            raise SQLWriteError("bins of time without rows in this dialect")
        bins = exp.Anonymous(this="GENERATE_SERIES", expressions=[*ends, step])
        if self.dialect == "duckdb":
            bins = exp.Anonymous(this="UNNEST", expressions=[bins])
        block.columns[node.time] = Column(bins)
        block.order, block.places = [], {}
        return self._close(block, "bins")

    def _asof_join(self, node: AsofJoin) -> Block:
        """Each row beside the last one of the other table that is not after it."""
        spec = node.spec
        if spec.strategy == "nearest" or spec.tolerance is not None:
            raise SQLWriteError("merge_asof to the nearest row, or with a tolerance")
        left, right = self._visit(node.left), self._visit(node.right)
        if not left.is_rows:
            left = self._close(left)
        if not right.is_plain or right.joins or right.where or not right.is_rows:
            right = self._close(right)
        by = []
        for a_name, b_name in zip(spec.left_by, spec.right_by, strict=True):
            a, b = left.columns[a_name], right.columns[b_name]
            same = exp.NullSafeEQ if a.missing and b.missing else exp.EQ
            by.append(both(same, a.sql, b.sql))
        a, b = left.columns[spec.left_on], right.columns[spec.right_on]
        back = spec.strategy == "backward"
        compare: type[exp.Expr] = exp.GTE if back else exp.LTE
        if not spec.allow_exact_matches:
            compare = exp.GT if back else exp.LT
        near = both(compare, a.sql, b.sql)
        merged = spec.merged_right_columns()
        overlap = (left.columns.keys() & right.columns.keys()) - merged
        others = {name: c for name, c in right.columns.items() if name not in merged}
        if self.dialect == "duckdb":
            join = exp.Join(this=right.source, on=every([*by, near]))
            join.set("method", "ASOF")
        else:
            right.where, right.columns = [*by, near], others
            right.order, right.limit = [(b.sql, back)], 1
            alias = self._fresh("nearest")
            found = exp.Lateral(
                this=exp.Subquery(this=self._select(right, last=True)),
                alias=exp.TableAlias(this=self._name(alias)),
            )
            join = exp.Join(this=found, on=exp.true())
            others = {name: Column(self._column(alias, name), True) for name in others}
        join.set("side", "LEFT")
        left.joins.append(join)
        first, second = spec.suffix
        left.columns = {
            **{n + first if n in overlap else n: c for n, c in left.columns.items()},
            **{
                n + second if n in overlap else n: c.with_missing(True)
                for n, c in others.items()
            },
        }
        return left

    def _matches(self, node: Join, left: Block, right: Block) -> list[exp.Expr]:
        on = []
        pairs = zip(
            node.on or node.left_on or (), node.on or node.right_on or (), strict=True
        )
        for left_name, right_name in pairs:
            a, b = left.columns[left_name], right.columns[right_name]
            if not (a.missing and b.missing):
                on.append(both(exp.EQ, a.sql, b.sql))
            elif self.dialect in _SLOW_NULL_SAFE:
                # pandas joins a missing key with a missing key
                kind = Values(self, left, node.left.resolve_schema()).kind_of(left_name)
                if kind == "M":
                    other = constant(_epoch())
                elif kind in _STAND_INS:
                    other = constant(_STAND_INS[kind])
                else:
                    raise SQLWriteError(f"a join by {left_name!r}, of an unknown type")
                equal = coalesce(a.sql, other), coalesce(b.sql, other.copy())
                on.append(both(exp.EQ, *equal))
                on.append(both(exp.EQ, is_null(a.sql), is_null(b.sql)))
            else:
                on.append(both(exp.NullSafeEQ, a.sql, b.sql))
        return on

    @staticmethod
    def _add_inner(left: Block, right: Block, on: list[exp.Expr]) -> None:
        """Join the tables of ``right``, each condition with the last of its
        tables."""
        new = [exp.Join(this=right.source), *right.joins]
        later = {join.this.alias_or_name for join in new}
        for join in new:
            later.discard(join.this.alias_or_name)
            here = [e for e in on if not later & _tables_in(e)]
            on = [e for e in on if e not in here]
            if join.args.get("on"):
                here = [join.args["on"], *here]
            joined = exp.Join(this=join.this)
            if here:
                joined.set("on", every(here))
            else:
                joined.set("kind", "CROSS")
            left.joins.append(joined)


def _epoch() -> object:
    from pandas import Timestamp

    return Timestamp("1970-01-01")


def _tables_in(e: exp.Expr) -> set[str]:
    return {column.table for column in e.find_all(exp.Column)}


def _computes(node: LogicalPlan) -> bool:
    if isinstance(node, Project):
        return _computes(node.input)
    return not isinstance(node, (DataFrameSource, ParquetSource, CSVSource))


def _joined_columns(node: Join, left: Block, right: Block) -> dict[str, Column]:
    """The columns of a join, named as in ``Join._resolve_schema_impl``."""
    merged = join_merged_keys(node)
    overlap = (left.columns.keys() & right.columns.keys()) - set(merged)
    out = {}
    for name, c in left.columns.items():
        if name in merged:
            other = right.columns[name]
            if node.how == "outer":
                missing = c.missing and other.missing
                out[name] = Column(coalesce(c.sql, other.sql), missing)
            else:
                out[name] = other if node.how == "right" else c
            continue
        new = name + node.suffix[0] if name in overlap else name
        out[new] = c.with_missing(c.missing or node.how in ("right", "outer"))
    for name, c in right.columns.items():
        if name not in merged:
            new = name + node.suffix[1] if name in overlap else name
            out[new] = c.with_missing(c.missing or node.how in ("left", "outer"))
    return out


_RULES: dict[type[LogicalPlan], Callable[[PlanWriter, Any], Block]] = {
    DataFrameSource: PlanWriter._source,
    ParquetSource: PlanWriter._source,
    CSVSource: PlanWriter._source,
    Project: PlanWriter._project,
    Filter: PlanWriter._filter,
    Aggregate: PlanWriter._aggregate,
    Sort: PlanWriter._sort,
    TopK: PlanWriter._top,
    Limit: PlanWriter._limit,
    Distinct: PlanWriter._distinct,
    GroupByHead: PlanWriter._group_head,
    Concat: PlanWriter._concat,
    ResetIndex: PlanWriter._reset_index,
    Join: PlanWriter._join,
    AsofJoin: PlanWriter._asof_join,
    AllBins: PlanWriter._all_bins,
}


def _in_one_query(values: dict[str, IRNode]) -> LogicalPlan | None:
    """One plan for expressions of totals, if all of these are over the same rows."""
    totals: dict[int, dict[int, tuple[LogicalPlan, IRNode]]] = {}

    def find(ir: IRNode) -> None:
        if isinstance(ir, Literal) and isinstance(ir.value, Total):
            totals[id(ir.value)] = _over_each_input(ir.value.plan)
        for child in child_nodes(ir) or ():
            find(child)

    for ir in values.values():
        find(ir)
    if not totals:
        return None
    first, *rest = totals.values()
    shared = next((at for at in first if all(at in total for total in rest)), None)
    if shared is None:
        return None
    aggregates: dict[object, Expr] = {}

    def as_column(ir: IRNode) -> IRNode:
        if isinstance(ir, Literal) and isinstance(ir.value, Total):
            return as_column(totals[id(ir.value)][shared][1])
        if not isinstance(ir, Call) or not ir.is_aggregate:
            return with_child_nodes(ir, as_column)
        name = f"total_{len(aggregates)}"
        # (the text of a plan does not tell which one it is)
        key = repr(ir), *map(id, _plans_in(ir))
        made = aggregates.setdefault(key, Expr(ir).alias(name))
        return FieldRef(extract_output_name(made))

    exprs = [Expr(as_column(ir)).alias(name) for name, ir in values.items()]
    rows = first[shared][0]
    return Project(Aggregate(rows, (), (*aggregates.values(),)), tuple(exprs))


def _all_of(plan: LogicalPlan) -> tuple[Expr, ...]:
    return tuple(Expr(FieldRef(name)) for name in plan.resolve_schema().names)


def _filled_by_groups(ir: IRNode, keys: list[str | Expr]) -> IRNode:
    """``ir`` without ``ffill`` and ``bfill``, for databases that cannot skip NULLs in
    a window: a value and the rows that it fills are a group, which has no other."""
    if isinstance(ir, Call) and ir.function == "window":
        inner = strip(ir.args[0])
        if isinstance(inner, Call) and inner.function in ("ffill", "bfill"):
            return _filled_by_groups(
                inner, [Expr(key) for key in ir.kwargs["partition_by"]]
            )
    if (
        not isinstance(ir, Call)
        or ir.function not in ("ffill", "bfill")
        or ir.kwargs.get("limit") is not None
    ):
        return with_child_nodes(ir, lambda child: _filled_by_groups(child, []))
    value = Expr(_filled_by_groups(ir.args[0], []))
    given = value.is_not_null().cast("int64")
    before = given.cum_sum().over(keys)
    group = before if ir.function == "ffill" else before - given
    return value.max().over([*keys, group])._ir


def _windows_apart(
    plan: LogicalPlan, irs: list[IRNode]
) -> tuple[LogicalPlan, list[IRNode]]:
    """``irs`` without windows of windows, which SQL lacks: the inner ones become
    columns of the plan that is read."""
    names = plan.resolve_schema().names
    made: dict[object, tuple[str, IRNode]] = {}

    def is_window(ir: IRNode) -> bool:
        return isinstance(ir, Call) and (ir.is_aggregate or ir.function in WINDOWS)

    def outside(ir: IRNode) -> IRNode:
        if not is_window(ir):
            return with_child_nodes(ir, outside)
        if not isinstance(ir, Call) or ir.function != "window":
            return with_child_nodes(ir, inside)
        ranged, *_ = ir.args
        whole = with_child_nodes(ranged, inside)
        return with_child_nodes(ir, lambda c: whole if c is ranged else inside(c))

    def inside(ir: IRNode) -> IRNode:
        if not is_window(ir):
            return with_child_nodes(ir, inside)
        # (the text of a plan does not tell which one it is)
        key = repr(ir), *map(id, _plans_in(ir))
        if key not in made:
            name = f"inner_{len(made)}"
            while name in names:
                name += "_"
            made[key] = name, ir
        return FieldRef(made[key][0])

    out = [outside(ir) for ir in irs]
    if not made:
        return plan, irs
    inner = [Expr(ir).alias(name) for name, ir in made.values()]
    return Project(plan, (*_all_of(plan), *inner)), out


def _plans_in(ir: IRNode) -> Iterator[LogicalPlan]:
    """The plans of the totals and the tables that an expression reads."""
    if isinstance(ir, Literal) and isinstance(ir.value, Total):
        yield ir.value.plan
    if isinstance(ir, Call) and ir.function == "lookup":
        yield ir.kwargs["table"]
    for child in child_nodes(ir) or ():
        yield from _plans_in(child)


def _over_each_input(plan: LogicalPlan) -> dict[int, tuple[LogicalPlan, IRNode]]:
    """What ``plan``, of one row, computes: over the rows that it aggregates, and
    over those that they are made of. By the id of the rows."""
    ir: IRNode = FieldRef(plan.resolve_schema().names[0])
    out: dict[int, tuple[LogicalPlan, IRNode]] = {}
    aggregated = False
    while isinstance(plan, Project) or (
        isinstance(plan, Aggregate) and not plan.group_by and not aggregated
    ):
        exprs = plan.exprs if isinstance(plan, Project) else plan.agg_exprs
        made = {extract_output_name(e): strip(e._ir) for e in exprs}
        if isinstance(plan, Aggregate):
            aggregated = True
        elif aggregated and any(has_window(made[name]) for name in fields(ir)):
            break
        ir = _with_columns_made(ir, made)
        plan = plan.input
        if aggregated:
            out[id(plan)] = plan, ir
    return out


def _with_columns_made(ir: IRNode, made: dict[str, IRNode]) -> IRNode:
    if isinstance(ir, FieldRef):
        return made[ir.name]
    return with_child_nodes(ir, lambda child: _with_columns_made(child, made))
