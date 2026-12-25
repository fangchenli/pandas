"""Subqueries inside an expression, as joins to the rows around them."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Literal,
)

from sqlglot import exp

from pandas.lazy.expr import (
    col,
    lit,
    when,
)
from pandas.lazy.sql_frontend.aggregates import (
    Aggregation,
    aggregates_in,
)
from pandas.lazy.sql_frontend.binder import column_node
from pandas.lazy.sql_frontend.errors import (
    SQLError,
    text_of,
    unsupported,
)
from pandas.lazy.sql_frontend.matching import (
    Matcher,
    split_condition,
)
from pandas.lazy.sql_frontend.kinds import (
    NULL,
    Const,
    Truth,
    Val,
)
from pandas.lazy.sql_frontend.values import (
    Values,
)

if TYPE_CHECKING:
    from pandas.lazy.expr import Expr
    from pandas.lazy.frame import LazyDataFrame
    from pandas.lazy.sql_frontend.binder import Binder
    from pandas.lazy.sql_frontend.names import (
        Output,
        Relation,
    )
    from pandas.lazy.sql_frontend.select import SelectBuilder
    from pandas.lazy.sql_frontend.kinds import (
        Value,
    )


def make_subquery(
    kind: str,
    query: exp.Expr,
    operand: exp.Expr | None,
    binder: Binder,
) -> Subquery:
    from pandas.lazy.sql_frontend.select import (
        SelectBuilder,
        run_query,
    )

    builder = None
    if isinstance(query, exp.Select):
        builder = SelectBuilder(binder.statement, query, binder.ctes, outer=binder)
        if not builder.binder.outer_references:
            output = builder.run()
            builder = None
        else:
            output = None
    else:
        output = run_query(binder.statement, query, binder.ctes)
    if kind == "exists":
        return Exists(binder, query, output, builder)
    if kind == "in":
        assert operand is not None
        return In(binder, query, output, builder, operand)
    return Scalar(binder, query, output, builder)


class Subquery:
    """A subquery: ``output`` if it reads nothing of the query around it, else
    ``builder``, whose rows are joined to those of that query."""

    def __init__(
        self,
        binder: Binder,
        query: exp.Expr,
        output: Output | None,
        builder: SelectBuilder | None,
    ) -> None:
        self.statement = binder.statement
        self.query = query
        self.output = output
        self.builder = builder
        self.references: set[str] = set()
        if builder is not None:
            self.references = set(builder.binder.outer_references)
        self._results: list[tuple[Relation, object]] = []

    @property
    def is_plain_join(self) -> bool:
        """Whether it only looks up keys (or is one value for all rows), so that it
        is cheap to apply before other joins."""
        return self.builder is None or all(
            isinstance(node, exp.EQ)
            for node in self.builder.where
            if self.statement.references(node) & self.references
        )

    def value(self, values: Values) -> Value:
        raise NotImplementedError

    def holds(self, values: Values, want: bool) -> Truth:
        return values.truth(self.value(values), want)

    def _matcher(self, relation: Relation, *more: exp.Expr) -> Matcher:
        """Joins the rows of a subquery that reads the query around it. (Made anew
        each time: a matcher adds columns to both sides.)"""
        assert self.builder is not None
        inner, conditions = self.builder.rows()
        inner = inner.copy()
        condition = split_condition(
            self.statement, [*conditions, *more], self.references, inner.names
        )
        self._check(relation)
        return Matcher(self.statement, relation, inner, condition)

    def _check(self, relation: Relation) -> None:
        for name in self.references - relation.names:
            raise SQLError(
                f"column {name!r} must appear in GROUP BY to be read by the "
                f"subquery {text_of(self.query)}"
            )

    def _plain_rows(self) -> None:
        """A subquery that reads the query around it must be a plain SELECT."""
        assert self.builder is not None
        if self.builder.is_grouped or self.builder.skips_rows:
            raise unsupported(
                self.query,
                "GROUP BY, an aggregate, a window function or OFFSET in a subquery "
                "that uses a column of the query around it",
            )

    def _remembered(self, relation: Relation) -> object | None:
        return next((found for at, found in self._results if at is relation), None)

    def _remember(self, relation: Relation, result: object) -> None:
        self._results.append((relation, result))


class Exists(Subquery):
    def _match(self, relation: Relation) -> Matcher:
        if self.output is not None:
            inner = self.output.relation(self.statement.names, None)
            return Matcher(
                self.statement,
                relation,
                inner,
                split_condition(self.statement, [], set(), set()),
            )
        self._plain_rows()
        return self._matcher(relation)

    def keep(self, relation: Relation, want: bool) -> None:
        self._match(relation).keep("semi" if want else "anti")

    def value(self, values: Values) -> Value:
        found = self._remembered(values.relation)
        if found is None:
            found = Val(self._match(values.relation).flag(), False)
            self._remember(values.relation, found)
        return found  # type: ignore[return-value]


class In(Subquery):
    """``operand IN (query)``."""

    def __init__(
        self,
        binder: Binder,
        query: exp.Expr,
        output: Output | None,
        builder: SelectBuilder | None,
        operand: exp.Expr,
    ) -> None:
        super().__init__(binder, query, output, builder)
        self.operand = operand
        width = (
            len(output.columns) if output is not None else len(builder.projections)  # type: ignore[union-attr]
        )
        operands = operand.expressions if isinstance(operand, exp.Tuple) else [operand]
        if width != len(operands):
            raise SQLError(
                f"IN compares {len(operands)} values with {width} columns: "
                f"{text_of(query)}"
            )
        self.operands: list[exp.Expr] = operands
        for part in operands:
            self.references |= self.statement.references(part)

    def _match(self, relation: Relation) -> tuple[Matcher, list[exp.Expr]]:
        """The matcher, and the columns that ``operands`` are looked up in."""
        if self.output is not None:
            inner = self.output.relation(self.statement.names, None)
            options: list[exp.Expr] = [
                column_node(column.physical) for column in inner.columns
            ]
            condition = split_condition(self.statement, [], set(), set())
            condition.keys = list(zip(self.operands, options, strict=True))
            return Matcher(self.statement, relation, inner, condition), options
        self._plain_rows()
        assert self.builder is not None
        options = [node for _, node in self.builder.projections]
        equal = [
            exp.EQ(this=a, expression=b)
            for a, b in zip(self.operands, options, strict=True)
        ]
        return self._matcher(relation, *equal), options

    def _nulls_matter(
        self, values: Values, matcher: Matcher, options: list[exp.Expr]
    ) -> tuple[bool, bool]:
        """Whether the operand may be NULL, and whether an option may."""
        inner = Values(
            matcher.right, self.statement.names, self.statement.subqueries, None
        )
        return (
            any(values.column(node).missing for node in self.operands),
            any(inner.column(node).missing for node in options),
        )

    def keep(self, relation: Relation, want: bool) -> None:
        values = Values(relation, self.statement.names, self.statement.subqueries)
        matcher, options = self._match(relation)
        if want:
            matcher.keep("semi")
            return
        nulls = self._nulls_matter(values, matcher, options)
        if any(nulls):
            certain = self._certain(values, matcher, options)
            matcher.keep("anti")
            relation.filter(certain)
        else:
            matcher.keep("anti")

    def _certain(
        self, values: Values, matcher: Matcher, options: list[exp.Expr]
    ) -> Expr:
        """Whether a row that matches nothing is surely not IN: there are no
        options, or neither the operand nor an option is NULL."""
        if self.output is None or len(options) > 1:
            raise unsupported(
                self.query, "NOT IN with values that may be NULL; use NOT EXISTS"
            )
        names = self.statement.names
        rows, known = names.fresh("rows", False), names.fresh("known", False)
        option = Values(matcher.right, names, {}).column(options[0]).expr
        counts = matcher.right.frame.select(
            lit(1).alias(rows), option.alias(known)
        ).agg(col(rows).count().alias(rows), col(known).count().alias(known))
        relation = values.relation
        relation.frame = relation.frame.join(counts, how="cross")
        operand = values.column(self.operands[0])
        sure = col(rows) == col(known).cast("int64")
        if operand.missing:
            sure = sure & operand.expr.is_not_null()
        return (col(rows) == 0) | sure

    def value(self, values: Values) -> Value:
        true, false = self._both(values)
        if false is None:
            return Val(true, False)
        return Val(when(true).then(True).when(false).then(False).otherwise(None), True)

    def holds(self, values: Values, want: bool) -> Truth:
        true, false = self._both(values)
        if false is None:
            return Truth(true if want else ~true)
        return Truth(true if want else false, is_exact=False)

    def _both(self, values: Values) -> tuple[Expr, Expr | None]:
        """Where it is true, and where it is false if that is not all the rest."""
        found = self._remembered(values.relation)
        if found is None:
            matcher, options = self._match(values.relation)
            nulls = any(self._nulls_matter(values, matcher, options))
            certain = self._certain(values, matcher, options) if nulls else None
            true = matcher.flag()
            found = true, (~true & certain if certain is not None else None)
            self._remember(values.relation, found)
        return found  # type: ignore[return-value]


class Scalar(Subquery):
    """A subquery that stands for one value."""

    def __init__(
        self,
        binder: Binder,
        query: exp.Expr,
        output: Output | None,
        builder: SelectBuilder | None,
    ) -> None:
        super().__init__(binder, query, output, builder)
        width = (
            len(output.columns) if output is not None else len(builder.projections)  # type: ignore[union-attr]
        )
        if width != 1:
            raise SQLError(f"a subquery used as a value has {width} columns")
        # (set by a comparison: rows without a value are dropped anyway)
        self.required = False

    @property
    def is_plain_join(self) -> bool:
        return self.builder is None

    def value(self, values: Values) -> Value:
        found = self._remembered(values.relation)
        if found is None:
            found = self._joined(values)
            self._remember(values.relation, found)
        return found  # type: ignore[return-value]

    def _joined(self, values: Values) -> Value:
        relation = values.relation
        names = self.statement.names
        if self.output is not None:
            inner = self.output.relation(names, None)
            (column,) = inner.columns
            result = names.again("value", column.physical)
            frame = inner.frame.select(col(column.physical).alias(result))
            if not self.output.one_row:
                frame = self._checked(frame, result)
                names.set_missing([result])
            elif not self.output.always_a_row:
                # no row is NULL
                frame = frame.agg(col(result).first().alias(result))
                names.set_missing([result])
            relation.frame = relation.frame.join(frame, how="cross")
            return Val(col(result), names.may_miss(result), result in names.dates)
        return self._for_each_row(values)

    def _checked(self, frame: LazyDataFrame, result: str) -> LazyDataFrame:
        """The only value of ``result``, NULL without a row. More rows are an error,
        known only when the query runs: a text that is not a number says so."""
        rows = self.statement.names.fresh("rows", False)
        problem = f"more than one row from the subquery ({text_of(self.query)})"
        frame = frame.agg(col(result).first().alias(result), lit(1).sum().alias(rows))
        is_one = when(col(rows) > 1).then(lit(problem)).otherwise(lit("1"))
        return frame.filter(is_one.cast("int64") == 1).select(col(result))

    def _for_each_row(self, values: Values) -> Value:
        """An aggregate of the rows that go with each row around it."""
        builder = self.builder
        assert builder is not None
        ((_, node),) = builder.projections
        aggregates = list(aggregates_in(node))
        if not aggregates or not builder.is_plain_aggregate:
            raise unsupported(
                self.query,
                "a subquery that uses a column of the query around it, other than "
                "one aggregate without GROUP BY",
            )
        relation = values.relation
        matcher = self._matcher(relation)
        names = self.statement.names
        if matcher.condition.rest or not matcher.left_keys:
            row, same_row = matcher._number_rows(relation)
            pairs = matcher.pairs()
            pairs.add(col(row).alias(same_row))
            inner, left_on, right_on = pairs, [row], [same_row]
        else:
            inner = matcher.right
            left_on, right_on = matcher.left_keys, matcher.right_keys
        aggregation = Aggregation(
            Values(inner, names, self.statement.subqueries), list(right_on)
        )
        for aggregate in aggregates:
            aggregation.add(aggregate)
        grouped = aggregation.run(list(right_on))
        how: Literal["inner", "left"] = "left"
        if self.required and not aggregation.counts:
            how = "inner"
        relation.frame = relation.frame.join(
            grouped, left_on=left_on, right_on=right_on, how=how
        )
        known: dict[exp.Expr, Value] = {}
        for aggregate, value in aggregation.known.items():
            assert isinstance(value, Val)
            name = value.expr._ir.name  # type: ignore[attr-defined]
            if name in aggregation.counts:
                known[aggregate] = Val(value.expr.fill_null(0).cast("int64"), False)
            else:
                known[aggregate] = Val(value.expr, True, value.is_date)
        return Values(relation, names, self.statement.subqueries, known).value(node)


def keep_rows(values: Values, node: exp.Expr) -> bool:
    """Apply ``[NOT] EXISTS`` or ``[NOT] IN`` as a condition of its own, which needs
    no column for the answer. False if ``node`` is something else."""
    want = True
    while isinstance(node, exp.Not):
        node, want = node.this, not want
    if not isinstance(node, exp.Placeholder):
        return False
    subquery = values.subqueries[node.name]
    if not isinstance(subquery, (Exists, In)):
        return False
    subquery.keep(values.relation, want)
    return True


def mark_required(subqueries: dict[str, Subquery], node: exp.Expr) -> None:
    """Note the subqueries without whose value the condition ``node`` cannot hold."""
    if not isinstance(node, (exp.EQ, exp.NEQ, exp.LT, exp.LTE, exp.GT, exp.GTE)):
        return
    stack = [node.this, node.expression]
    while stack:
        part = stack.pop()
        if isinstance(part, (exp.Add, exp.Sub, exp.Mul, exp.Div)):
            stack += [part.this, part.expression]
        elif isinstance(part, (exp.Neg, exp.Cast)):
            stack.append(part.this)
        elif isinstance(part, exp.Placeholder):
            subquery = subqueries[part.name]
            if isinstance(subquery, Scalar):
                subquery.required = True


__all__ = ["NULL", "Const", "Subquery", "keep_rows", "make_subquery", "mark_required"]
