"""
Prototype: a lazy plan as one SQL query.  Not part of the engine.

``to_sql(ldf, {"orders": orders_df}, dialect="duckdb")``.

The plan is walked once. Each node adds to a ``Block``, which is one SELECT, for
as long as SQL's fixed order of clauses allows; otherwise the block becomes a CTE
and a new one starts over it. Whatever is not known to be right raises
``CannotExport``: the contract is the same rows and values as ``collect()``, with
missing values as NULL, in the order of the last ``sort`` (ties in any order).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import (
    dataclass,
    field,
)
import math
import re

import numpy as np
from sqlglot import exp

import pandas as pd
from pandas.lazy import plan as P
from pandas.lazy.ir import (
    Alias,
    Call,
    Cast,
    FieldRef,
    Literal,
)
from pandas.lazy.naming import extract_output_name
from pandas.lazy.sql_frontend.tables import _may_miss
from pandas.lazy.type_inference import infer_expr_dtype


class CannotExport(NotImplementedError):
    pass


class Column:
    """A column of a block. One that cannot be written only matters if it is read
    (row numbers that nobody looks at, for one)."""

    def __init__(self, sql, missing=True, error=None):
        self._sql, self.missing, self.error = (
            sql,
            missing,
            error,
        )  # missing: may be NULL

    @property
    def sql(self):
        if self.error is not None:
            raise CannotExport(self.error)
        return self._sql

    @property
    def is_plain(self):
        return self.error is None and isinstance(self._sql, exp.Column)


@dataclass
class Block:
    """One SELECT being built."""

    columns: dict[str, Column]
    source: exp.Expression  # the first table of FROM
    joins: list = field(default_factory=list)
    where: list = field(default_factory=list)
    group: list | None = None  # None: not aggregated
    having: list = field(default_factory=list)
    windows: bool = False
    distinct: bool = False
    order: list = field(default_factory=list)  # (sql, descending)
    limit: int | None = None
    offset: int = 0

    @property
    def is_rows(self):
        """Still the rows of its tables: WHERE and joins may be added."""
        return self.group is None and not self.windows and self.is_open

    @property
    def is_open(self):
        return not self.distinct and self.limit is None


def ident(name):
    plain = re.fullmatch(r"[a-z_][a-z0-9_]*", name) and name not in _RESERVED
    return exp.to_identifier(name, quoted=not plain)


_RESERVED = set(
    """all and as asc between by case cast check column create cross current date day
    default desc distinct else end except exists false for from full group having hour
    in inner intersect into is join left like limit minute month natural not null
    offset on or order outer primary rank references right row rows second select
    set table then time timestamp to true union unique user using value values when
    where window with year""".split()
)


def column(table, name):
    return exp.Column(this=ident(name), table=ident(table))


def func(name, *args):
    return exp.Anonymous(this=name, expressions=list(args))


def paren(e):
    return exp.Paren(this=e) if isinstance(e, (exp.Binary, exp.Unary)) else e


def both(kind, a, b):
    return kind(this=paren(a), expression=paren(b))


def conjunction(parts):
    out = None
    for part in parts:
        part = paren(part) if isinstance(part, exp.Or) else part
        out = part if out is None else exp.And(this=out, expression=part)
    return out


def coalesce(a, b):
    return exp.Coalesce(this=a, expressions=[b])


COMPARE = {
    "equal": exp.EQ,
    "not_equal": exp.NEQ,
    "less": exp.LT,
    "less_equal": exp.LTE,
    "greater": exp.GT,
    "greater_equal": exp.GTE,
}
ARITHMETIC = {"add": exp.Add, "subtract": exp.Sub, "multiply": exp.Mul}
PARTS = {
    "dt_year": "YEAR",
    "dt_month": "MONTH",
    "dt_day": "DAY",
    "dt_hour": "HOUR",
    "dt_minute": "MINUTE",
    "dt_quarter": "QUARTER",
    "dt_dayofyear": "DOY",
}
TEXT = {
    "str_lower": exp.Lower,
    "str_upper": exp.Upper,
    "str_len": exp.Length,
}
NEEDS_ORDER = {
    "row_number", "row_index", "shift", "lag", "lead", "diff", "pct_change",
    "cum_sum", "cum_min", "cum_max", "cum_mean", "ffill", "bfill",
    *(f"rolling_{f}" for f in ("sum", "mean", "min", "max", "count", "std", "var")),
}  # fmt: skip


class Exporter:
    def __init__(self, tables, look_at_values=True):
        self.tables = tables
        self.look = look_at_values
        self.ctes = []
        self.done = {}
        self.scanned = set()
        self.taken = set(tables)  # a CTE must not hide a table
        self.notes = Counter()  # what had to be added for pandas' meaning

    # --- names, tables and CTEs ---

    def fresh(self, base):
        name, n = base, 1
        while name in self.taken:
            n += 1
            name = f"{base}_{n}"
        self.taken.add(name)
        return name

    def table_of(self, node):
        for name, df in self.tables.items():
            if node.df is df:
                return name
        # captured code reads a view of the frame, so compare what it holds
        for name, df in self.tables.items():
            if len(df) == len(node.df) and all(
                c in df or str(c).startswith("__capture") for c in node.df.columns
            ):
                return name
        extra = [
            c for c in node.df.columns if not any(c in d for d in self.tables.values())
        ]
        raise CannotExport(f"a frame that is no table (extra columns {extra[:3]})")

    def scan(self, node):
        name = self.table_of(node)
        alias = name if name not in self.scanned else self.fresh(name)
        self.scanned.add(name)
        source = exp.Table(this=ident(name))
        if alias != name:
            source.set("alias", exp.TableAlias(this=ident(alias)))
        columns = {}
        for c in node.resolve_schema().names:
            if c not in self.tables[name]:
                columns[c] = Column(
                    None, error=f"{c!r} is not in the table (row labels)"
                )
                continue
            missing = not self.look or _may_miss(node, c, {})
            columns[c] = Column(column(alias, c), missing)
        return Block(columns, source)

    def close(self, block, base="step"):
        """``block`` as a CTE, and a new block that reads it."""
        hidden = {}
        for i, (sql, descending) in enumerate(block.order):
            known = [n for n, c in block.columns.items() if c._sql == sql]
            name = known[0] if known else f"__order_{i}"
            if not known:
                if block.distinct:
                    hidden = {}
                    break
                block.columns[name] = Column(sql)
            hidden[name] = descending
        added = [n for n in hidden if n.startswith("__order_") and n in block.columns]
        name = self.fresh(base)
        self.ctes.append((name, self.select(block, keep_order=False)))
        return self.over(name, block, hidden, added)

    def over(self, name, block, hidden, added):
        alias = self.fresh(name) if name in self.done.values() else name
        source = exp.Table(this=ident(name))
        if alias != name:
            source.set("alias", exp.TableAlias(this=ident(alias)))
        columns = {
            n: Column(column(alias, n), c.missing, c.error)
            for n, c in block.columns.items()
            if n not in added
        }
        order = [(column(alias, n), d) for n, d in hidden.items()]
        return Block(columns, source, order=order)

    def select(self, block, keep_order=True):
        out = exp.Select()
        shown = []
        for name, c in block.columns.items():
            if c.error is not None and not keep_order:
                continue  # a step: raised where it is read
            sql = c.sql.copy()
            same = isinstance(sql, exp.Column) and sql.name == name
            shown.append(sql if same else exp.Alias(this=sql, alias=ident(name)))
        out.set("expressions", shown)
        out.set("from_", exp.From(this=block.source.copy()))
        out.set("joins", [j.copy() for j in block.joins])
        if block.distinct:
            out.set("distinct", exp.Distinct())
        if block.where:
            out.set(
                "where", exp.Where(this=conjunction([w.copy() for w in block.where]))
            )
        if block.group:
            out.set("group", exp.Group(expressions=[g.copy() for g in block.group]))
        if block.having:
            having = conjunction([h.copy() for h in block.having])
            out.set("having", exp.Having(this=having))
        if block.order and (keep_order or block.limit is not None):
            by = [ordered(sql.copy(), d) for sql, d in block.order]
            out.set("order", exp.Order(expressions=by))
        if block.limit is not None:
            out.set("limit", exp.Limit(expression=exp.Literal.number(block.limit)))
        if block.offset:
            out.set("offset", exp.Offset(expression=exp.Literal.number(block.offset)))
        return out

    # --- plan nodes ---

    def export(self, root):
        self.refs = Counter()
        self.count(root)
        query = self.select(self.visit(root))
        if self.ctes:
            ctes = [
                exp.CTE(this=body, alias=exp.TableAlias(this=ident(name)))
                for name, body in self.ctes
            ]
            query.set("with_", exp.With(expressions=ctes))
        return query

    def count(self, node):
        self.refs[id(node)] += 1
        if self.refs[id(node)] == 1:
            for child in node.children():
                self.count(child)

    def visit(self, node):
        if id(node) in self.done:
            return self.over(self.done[id(node)], *self.shared[id(node)])
        rule = getattr(self, "on_" + type(node).__name__, None)
        if rule is None:
            raise CannotExport(f"plan node {type(node).__name__}")
        block = rule(node)
        # what two steps read is written once (and computed once: float sums of two
        # runs may differ)
        used_twice = self.refs[id(node)] > 1
        if used_twice and not isinstance(node, P.DataFrameSource) and self.costs(node):
            before = block
            block = self.close(block, "shared")
            name = self.ctes[-1][0]
            self.done[id(node)] = name
            order = {c.name: d for c, d in block.order}
            added = [n for n in order if n not in block.columns]
            self.shared = getattr(self, "shared", {})
            self.shared[id(node)] = (before, order, added)
        return block

    def costs(self, node):
        if isinstance(node, P.Project):
            return self.costs(node.input)
        return not isinstance(node, P.DataFrameSource)

    def on_DataFrameSource(self, node):
        return self.scan(node)

    def on_Project(self, node):
        block = self.visit(node.input)
        schema = node.input.resolve_schema()
        reads = Counter()
        for e in node.exprs:
            if not isinstance(e._ir, FieldRef):
                count_reads(e._ir, reads)
        window = any(has_window(e._ir, True) for e in node.exprs)
        big = any(
            n > 1
            and c in block.columns
            and block.columns[c].error is None
            and size(block.columns[c]._sql) > 12
            for c, n in reads.items()
        )
        order_lost = window and block.windows
        if not block.is_open or order_lost or big:
            block = self.close(block)
        if window and any(
            has_window(c._sql) for c in block.columns.values() if not c.error
        ):
            block = self.close(block)
        scope = Scope(self, block, schema)
        block.columns = {
            extract_output_name(e): attempt(scope.column, e._ir) for e in node.exprs
        }
        block.windows |= window
        return block

    def on_Filter(self, node):
        block = self.visit(node.input)
        if block.windows or not block.is_open:
            block = self.close(block)
        scope = Scope(self, block, node.input.resolve_schema())
        if has_window(node.predicate._ir, True):
            # windows are computed after WHERE: test their result a step later
            names = list(block.columns)
            block.columns["passes"] = scope.column(node.predicate._ir)
            block.windows = True
            block = self.close(block)
            block.where.append(block.columns["passes"].sql)
            block.columns = {name: block.columns[name] for name in names}
            return block
        test = scope.holds(strip(node.predicate._ir))
        target = block.where if block.group is None else block.having
        target.extend(split(test))
        for name in not_missing(node.predicate._ir):
            if name in block.columns:
                c = block.columns[name]
                block.columns[name] = Column(c._sql, False, c.error)
        return block

    def on_Aggregate(self, node):
        block = self.visit(node.input)
        if not block.is_rows:
            block = self.close(block)
        scope = Scope(self, block, node.input.resolve_schema())
        columns, group = {}, []
        for key in node.group_by:
            c = scope.column(strip(key._ir))
            if c.missing:
                self.notes["group key IS NOT NULL"] += 1
                block.where.append(exp.not_(exp.Is(this=c.sql, expression=exp.Null())))
                c = Column(c.sql, False)
            columns[extract_output_name(key)] = c
            if not isinstance(c.sql, exp.Literal):
                group.append(c.sql)
        for e in node.agg_exprs:
            columns[extract_output_name(e)] = scope.aggregate(
                strip(e._ir), may_be_empty=not node.group_by
            )
        block.columns, block.group, block.order = columns, group, []
        if node.group_by and not group:  # the key is a constant: no rows, no group
            block.having.append(exp.GT(this=count_rows(), expression=number(0)))
        return block

    def on_Sort(self, node):
        block = self.visit(node.input)
        if not block.is_open and block.limit is not None:
            block = self.close(block)
        scope = Scope(self, block, node.input.resolve_schema())
        by = [
            (scope.column(strip(e._ir)).sql, d)
            for e, d in zip(node.by, node.descending, strict=True)
        ]
        # a stable sort: rows equal in the new keys keep the order they had
        block.order = by + [o for o in block.order if o[0] not in [b[0] for b in by]]
        return block

    def on_TopK(self, node):
        sort = P.Sort(node.input, node.by, node.descending)
        self.refs[id(sort)] = 1
        return self.limited(self.on_Sort(sort), node.k, 0)

    def on_Limit(self, node):
        if node.offset < 0:
            raise CannotExport("tail(): needs a row order")
        return self.limited(self.visit(node.input), node.n, node.offset)

    def limited(self, block, n, offset):
        if not block.order and not (block.group == []):
            raise CannotExport("head() of rows without a sort")
        if block.limit is not None:
            block = self.close(block)
        block.limit, block.offset = n, offset
        return block

    def on_Distinct(self, node):
        block = self.visit(node.input)
        names = list(block.columns)
        if node.subset and set(node.subset) != set(names):
            if not block.order:
                raise CannotExport("distinct() of some columns without a sort")
            keys = [block.columns[n].sql for n in node.subset]
            return self.first_rows(block, keys, 1)
        if block.group is not None or not block.is_open:
            block = self.close(block)
        block.distinct, block.order = True, []
        return block

    def on_GroupByHead(self, node):
        block = self.visit(node.input)
        if not block.order:
            raise CannotExport("group_by().head() without a sort")
        keys = [block.columns[extract_output_name(k)] for k in node.group_by]
        for key in keys:
            if key.missing:
                raise CannotExport("group_by().head() by a key with missing values")
        return self.first_rows(block, [k.sql for k in keys], node.n)

    def first_rows(self, block, keys, n):
        if block.windows or not block.is_open:
            raise CannotExport("first rows of a group over windows")
        names = list(block.columns)
        place = window(exp.RowNumber(), keys, block.order)
        block.columns["place"] = Column(place, False)
        block.windows = True
        block = self.close(block)
        block.where.append(
            exp.LTE(this=block.columns["place"].sql, expression=number(n))
        )
        block.columns = {name: block.columns[name] for name in names}
        return block

    def on_Concat(self, node):
        parts, missing = [], Counter()
        names = node.resolve_schema().names
        for child in node.inputs:
            block = self.visit(child)
            if block.limit is not None:
                block = self.close(block)
            block.columns = {n: block.columns.get(n, Column(exp.Null())) for n in names}
            missing.update(n for n, c in block.columns.items() if c.missing)
            parts.append(self.select(block, keep_order=False))
        body = parts[0]
        for part in parts[1:]:
            body = exp.Union(this=body, expression=part, distinct=False)
        name = self.fresh("stacked")
        self.ctes.append((name, body))
        columns = {n: Column(column(name, n), n in missing) for n in names}
        return Block(columns, exp.Table(this=ident(name)))

    def on_ResetIndex(self, node):
        if not node.drop:
            raise CannotExport("reset_index() that makes a column of row numbers")
        return self.visit(node.input)

    def on_Join(self, node):
        left, right = self.visit(node.left), self.visit(node.right)
        how = node.how
        if how == "right":
            left, right, how = right, left, "left"
            swapped = True
        else:
            swapped = False
        if not left.is_rows or (how == "outer" and (left.where or not plain(left))):
            left = self.close(left)
        one_table = not right.joins and plain(right)
        fits = {
            "inner": right.is_rows and all(inner(j) for j in right.joins),
            "cross": right.is_rows and all(inner(j) for j in right.joins),
            "left": right.is_rows and one_table,
            "outer": right.is_rows and one_table and not right.where,
            "semi": right.is_rows,
            "anti": right.is_rows,
        }[how]
        if not fits:
            right = self.close(right)
        first, second = (right, left) if swapped else (left, right)
        on = []
        lkeys = node.on or node.left_on or ()
        rkeys = node.on or node.right_on or ()
        for a, b in zip(lkeys, rkeys, strict=True):
            a, b = first.columns[a], second.columns[b]
            kind = exp.EQ
            if a.missing and b.missing:
                # pandas joins a missing key with a missing key
                self.notes["join key IS NOT DISTINCT FROM"] += 1
                kind = exp.NullSafeEQ
            on.append(both(kind, a.sql, b.sql))
        left.order = [] if how == "outer" else left.order
        if how in ("semi", "anti"):
            inside = exp.Select(expressions=[number(1)])
            inside.set("from_", exp.From(this=right.source))
            inside.set("joins", right.joins)
            inside.set("where", exp.Where(this=conjunction([*right.where, *on])))
            test = exp.Exists(this=inside)
            left.where.append(test if how == "semi" else exp.not_(test))
            return left
        columns = self.joined_columns(node, first, second)
        if how == "inner" or how == "cross":
            # each condition goes where its last table joins
            new = [exp.Join(this=right.source), *right.joins]
            later = {j.this.alias_or_name for j in new}
            for j in new:
                later.discard(j.this.alias_or_name)
                here = [e for e in on if not tables_in(e) & later]
                on = [e for e in on if e not in here]
                conditions = ([j.args["on"]] if j.args.get("on") else []) + here
                left.joins.append(join(j.this, conditions, ""))
            left.where += right.where
        else:
            on += right.where
            left.joins.append(
                join(right.source, on, "FULL" if how == "outer" else "LEFT")
            )
        left.columns = columns
        return left

    def joined_columns(self, node, left, right):
        merged = P.join_merged_keys(node)
        overlap = (set(left.columns) & set(right.columns)) - set(merged)
        l_miss = node.how in ("right", "outer")
        r_miss = node.how in ("left", "outer")
        out = {}
        for name, c in left.columns.items():
            if name in merged:
                other = right.columns[name]
                if node.how == "outer":
                    out[name] = Column(
                        coalesce(c.sql, other.sql), c.missing and other.missing
                    )
                else:
                    out[name] = other if node.how == "right" else c
                continue
            new = name + node.suffix[0] if name in overlap else name
            out[new] = Column(c._sql, c.missing or l_miss, c.error)
        for name, c in right.columns.items():
            if name not in merged:
                new = name + node.suffix[1] if name in overlap else name
                out[new] = Column(c._sql, c.missing or r_miss, c.error)
        return out


# --- expressions ---


class Scope:
    """Expressions over the columns of a block."""

    def __init__(self, exporter, block, schema):
        self.exporter, self.block, self.schema = exporter, block, schema

    def note(self, what):
        self.exporter.notes[what] += 1

    def dtype(self, ir):
        return infer_expr_dtype(ir, self.schema)

    def kind(self, ir):
        d = self.dtype(ir)
        n = None if d.numpy_dtype is None else np.dtype(d.numpy_dtype).kind
        return "text" if d.is_string() else n

    def column(self, ir):
        ir = strip(ir)
        if isinstance(ir, FieldRef):
            return self.block.columns[ir.name]
        if isinstance(ir, Literal):
            return literal(ir.value)
        if isinstance(ir, Cast):
            return self.cast(ir)
        if ir.is_aggregate:
            # over all rows, beside them
            c = self.aggregate(ir, may_be_empty=False)
            return Column(window(c.sql, [], []), c.missing)
        rule = getattr(self, "on_" + ir.function, None)
        if rule is not None:
            return rule(ir)
        if ir.function in NEEDS_ORDER:
            return self.ordered(ir, [])
        args = [self.column(a) for a in ir.args]
        missing = any(a.missing for a in args)
        if ir.function == "add" and self.kind(ir) == "text":
            return Column(both(exp.DPipe, args[0].sql, args[1].sql), missing)
        if ir.function in ARITHMETIC:
            return Column(
                both(ARITHMETIC[ir.function], args[0].sql, args[1].sql), missing
            )
        if ir.function in COMPARE:
            return self.truth(
                ir, both(COMPARE[ir.function], args[0].sql, args[1].sql), missing
            )
        if ir.function in PARTS:
            part = exp.Extract(
                this=exp.Var(this=PARTS[ir.function]), expression=args[0].sql
            )
            return Column(part, missing)
        if ir.function in TEXT:
            return Column(TEXT[ir.function](this=args[0].sql), missing)
        raise CannotExport(f"function {ir.function}")

    def holds(self, ir):
        """A test for WHERE, where NULL and false are alike."""
        ir = strip(ir)
        if isinstance(ir, Call) and ir.function in ("and_", "or_"):
            a, b = (self.holds(x) for x in ir.args)
            if ir.function == "and_":
                return conjunction([a, b])
            return exp.Or(this=paren_and(a), expression=paren_and(b))
        if (
            isinstance(ir, Call)
            and ir.function in COMPARE
            and ir.function != "not_equal"
        ):
            a, b = (self.column(x).sql for x in ir.args)
            return both(COMPARE[ir.function], a, b)
        sql = self.column(ir).sql
        if isinstance(sql, exp.Coalesce) and sql.expressions == [exp.false()]:
            return sql.this
        return sql

    def truth(self, ir, sql, missing):
        """The answer for a missing value: False for NumPy columns and ``str``
        (True for !=), unknown for masked and Arrow ones."""
        flavours = [
            self.dtype(a).na_semantics for a in ir.args if not isinstance(a, Literal)
        ]
        if not missing or any(f != "nan" for f in flavours):
            return Column(sql, missing)
        self.note("comparison with a missing value")
        other = exp.true() if ir.function == "not_equal" else exp.false()
        return Column(coalesce(sql, other), False)

    def on_and_(self, ir):
        return self.logic(exp.And, ir)

    def on_or_(self, ir):
        return self.logic(exp.Or, ir)

    def logic(self, kind, ir):
        a, b = (self.column(x) for x in ir.args)
        return Column(both(kind, a.sql, b.sql), a.missing or b.missing)

    def on_invert(self, ir):
        c = self.column(ir.args[0])
        if self.kind(ir.args[0]) != "b":
            raise CannotExport("~ of numbers")
        return Column(exp.Not(this=paren(c.sql)), c.missing)

    def on_negate(self, ir):
        c = self.column(ir.args[0])
        return Column(exp.Neg(this=paren(c.sql)), c.missing)

    def on_abs(self, ir):
        c = self.column(ir.args[0])
        return Column(exp.Abs(this=c.sql), c.missing)

    def on_divide(self, ir):
        a, b = (self.column(x) for x in ir.args)
        left = a.sql
        if self.kind(ir.args[0]) in "iub" and self.kind(ir.args[1]) in "iub":
            self.note("/ of integers as fractions")
            left = cast(left, "DOUBLE")
        out = both(exp.Div, left, b.sql)
        out.set("typed", False)
        out.set("safe", False)
        divisor = strip(ir.args[1])
        safe = isinstance(divisor, Literal) and divisor.value != 0
        if not safe:
            self.note("/ by a column: 0 gives inf in pandas, engines differ")
        return Column(out, a.missing or b.missing or not safe)

    def on_modulo(self, ir):
        a, b = (self.column(x) for x in ir.args)
        if self.kind(ir) not in "iu":
            raise CannotExport("% of fractions")
        self.note("% has the sign of the divisor")
        rest = both(exp.Mod, a.sql, b.sql)
        return Column(
            both(exp.Mod, both(exp.Add, rest, b.sql), b.sql), a.missing or b.missing
        )

    def on_floor_divide(self, ir):
        a, b = (self.column(x) for x in ir.args)
        self.note("// rounds down")
        divisor = strip(ir.args[1])
        safe = isinstance(divisor, Literal) and divisor.value != 0
        out = func("FLOOR", both(exp.Div, cast(a.sql, "DOUBLE"), b.sql))
        if self.kind(ir) in "iu":
            out = cast(out, "BIGINT")
        return Column(out, a.missing or b.missing or not safe)

    def on_is_null(self, ir):
        c = self.column(ir.args[0])
        return Column(exp.Is(this=paren(c.sql), expression=exp.Null()), False)

    def on_is_not_null(self, ir):
        return Column(exp.not_(self.on_is_null(ir).sql), False)

    def on_fill_null(self, ir):
        a, b = (self.column(x) for x in ir.args)
        return a if not a.missing else Column(coalesce(a.sql, b.sql), b.missing)

    def on_coalesce(self, ir):
        args = [self.column(a) for a in ir.args]
        out = exp.Coalesce(this=args[0].sql, expressions=[a.sql for a in args[1:]])
        return Column(out, all(a.missing for a in args))

    def on_isin(self, ir):
        c = self.column(ir.args[0])
        values = [literal(v) for v in ir.kwargs["values"]]
        known = [v.sql for v in values if not v.missing]
        if len(known) < len(values):
            raise CannotExport("isin() of a missing value")
        if len(known) > 1000:
            raise CannotExport("isin() of more than 1000 values")
        if not known:
            return Column(exp.false(), False)
        test = exp.In(this=c.sql, expressions=known)
        return Column(coalesce(test, exp.false()) if c.missing else test, False)

    on_is_in = on_isin

    def on_between(self, ir):
        c = self.column(ir.args[0])
        lo, hi = literal(ir.kwargs["left"]).sql, literal(ir.kwargs["right"]).sql
        how = ir.kwargs["inclusive"]
        if how == "both":
            test = exp.Between(this=c.sql, low=lo, high=hi)
        else:
            low = exp.GTE if how == "left" else exp.GT
            high = exp.LTE if how == "right" else exp.LT
            test = exp.And(this=both(low, c.sql, lo), expression=both(high, c.sql, hi))
        return self.truth(ir, test, c.missing)

    def on_clip(self, ir):
        c = self.column(ir.args[0])
        sql = c.sql
        for name, kind in (("lower", "GREATEST"), ("upper", "LEAST")):
            bound = ir.kwargs[name]
            if bound is not None:
                sql = func(kind, sql, literal(bound).sql)
        if c.missing:  # DuckDB and Postgres leave a NULL out, others give NULL
            test = exp.not_(exp.Is(this=c.sql, expression=exp.Null()))
            sql = exp.Case(ifs=[exp.If(this=test, true=sql)])
        return Column(sql, c.missing)

    def on_case_when(self, ir):
        out, missing = exp.Case(), False
        ifs = []
        for test, value in ir.kwargs["cases"]:
            value = self.column(value)
            missing |= value.missing
            ifs.append(exp.If(this=self.holds(test), true=value.sql))
        default = self.column(ir.kwargs["otherwise"])
        out.set("ifs", ifs)
        if not isinstance(default.sql, exp.Null):
            out.set("default", default.sql)
        return Column(out, missing or default.missing)

    def pattern(self, ir):
        (c, p) = (self.column(ir.args[0]), strip(ir.args[1]))
        if not isinstance(p, Literal):
            raise CannotExport("a pattern that is a column")
        return c, p.value

    def like(self, ir, c, before, text, after):
        if set(text) & set("%_\\"):
            raise CannotExport("a pattern with % or _")
        test = exp.Like(this=c.sql, expression=string(before + text + after))
        return self.truth(ir, test, c.missing)

    def on_str_startswith(self, ir):
        c, p = self.pattern(ir)
        return self.like(ir, c, "", p, "%")

    def on_str_endswith(self, ir):
        c, p = self.pattern(ir)
        return self.like(ir, c, "%", p, "")

    def on_str_contains(self, ir):
        c, p = self.pattern(ir)
        if ir.kwargs.get("regex", True):
            parts = p.split(".*")
            if any(
                re.escape(q).replace("\\ ", " ").replace("\\-", "-") != q for q in parts
            ):
                self.note("a regular expression")
                return self.truth(
                    ir, exp.RegexpLike(this=c.sql, expression=string(p)), c.missing
                )
            p = "%".join(parts)
            if "%" in p and "_" not in p:
                test = exp.Like(this=c.sql, expression=string(f"%{p}%"))
                return self.truth(ir, test, c.missing)
        return self.like(ir, c, "%", p, "%")

    def on_str_slice(self, ir):
        c = self.column(ir.args[0])
        start, stop = ir.kwargs["start"] or 0, ir.kwargs["stop"]
        if start < 0 or (stop is not None and stop < 0):
            raise CannotExport("a slice from the end of a text")
        out = exp.Substring(this=c.sql, start=number(start + 1))
        if stop is not None:
            out.set("length", number(max(stop - start, 0)))
        return Column(out, c.missing)

    def on_dt_weekday(self, ir):
        c = self.column(ir.args[0])
        day = exp.Extract(this=exp.Var(this="ISODOW"), expression=c.sql)
        return Column(exp.Sub(this=day, expression=number(1)), c.missing)

    def on_dt_floor(self, ir):
        unit = {"D": "DAY", "h": "HOUR", "min": "MINUTE", "s": "SECOND"}.get(
            ir.kwargs["unit"]
        )
        if unit is None:
            raise CannotExport(f"dt.floor({ir.kwargs['unit']!r})")
        c = self.column(ir.args[0])
        return Column(
            exp.TimestampTrunc(this=c.sql, unit=exp.Var(this=unit)), c.missing
        )

    def on_dt_normalize(self, ir):
        c = self.column(ir.args[0])
        return Column(
            exp.TimestampTrunc(this=c.sql, unit=exp.Var(this="DAY")), c.missing
        )

    def cast(self, ir):
        c = self.column(ir.arg)
        d = self.dtype(ir)
        before = self.kind(ir.arg)
        if d.numpy_dtype is None:
            raise CannotExport(f"cast to {ir.target_dtype}")
        kind, width = np.dtype(d.numpy_dtype).kind, np.dtype(d.numpy_dtype).itemsize
        if kind == "f":
            return Column(cast(c.sql, "DOUBLE" if width == 8 else "REAL"), c.missing)
        if kind == "i" and before in ("i", "b", "u"):
            name = {8: "BIGINT", 4: "INT", 2: "SMALLINT", 1: "TINYINT"}[width]
            return Column(cast(c.sql, name), c.missing)
        if kind == "i" and width == 8 and before == "f" and not c.missing:
            self.note("a cast to integer cuts the fraction off")
            return Column(cast(func("TRUNC", c.sql), "BIGINT"), False)
        if kind == "b" and before == "b":
            return c
        raise CannotExport(f"cast of {before} to {ir.target_dtype}")

    # --- aggregates and windows ---

    def aggregate(self, ir, may_be_empty):
        f = ir.function
        (arg,) = ir.args
        arg = strip(arg)
        c = self.column(arg)
        x = c.sql
        empty = c.missing or may_be_empty  # a group may have no value
        if f == "count":
            return Column(count_rows() if not c.missing else exp.Count(this=x), False)
        if f == "n_unique":
            return Column(exp.Count(this=exp.Distinct(expressions=[x])), False)
        if f == "sum":
            kind = self.kind(arg)
            if kind == "b":
                x = cast(x, "BIGINT")
            out = exp.Sum(this=x)
            if kind in "iub":
                self.note("a sum of integers as BIGINT")
                out = cast(out, "BIGINT")
            if empty:
                self.note("the sum of nothing is 0")
                out = coalesce(out, number(0))
            return Column(out, False)
        if f in ("any", "all"):
            out = func("BOOL_OR" if f == "any" else "BOOL_AND", x)
            return Column(
                coalesce(out, exp.false() if f == "any" else exp.true()), False
            )
        if f in ("std", "var"):
            ddof = ir.kwargs.get("ddof", 1)
            if ddof not in (0, 1):
                raise CannotExport("ddof")
            names = {
                "std": (exp.StddevPop, exp.StddevSamp),
                "var": (exp.VariancePop, exp.Variance),
            }
            return Column(names[f][ddof](this=x))
        if f == "median":
            return Column(exp.Median(this=x), empty)
        if f == "quantile" and ir.kwargs["interpolation"] == "linear":
            q = exp.PercentileCont(this=number(ir.kwargs["q"]))
            return Column(
                exp.WithinGroup(
                    this=q, expression=exp.Order(expressions=[ordered(x, False)])
                ),
                empty,
            )
        if f in ("first", "last"):
            if not self.block.order:
                raise CannotExport(f"{f}() without a sort")
            by = [ordered(s.copy(), d) for s, d in self.block.order]
            name = exp.First if f == "first" else exp.Last
            out = name(this=exp.Order(this=x, expressions=by))
            if c.missing:
                test = exp.not_(exp.Is(this=x, expression=exp.Null()))
                out = exp.Filter(this=out, expression=exp.Where(this=test))
            return Column(out, empty)
        kinds = {"mean": exp.Avg, "min": exp.Min, "max": exp.Max}
        if f in kinds:
            return Column(kinds[f](this=x), empty)
        raise CannotExport(f"aggregate {f}")

    def on_window(self, ir):
        inner = strip(ir.args[0])
        keys = [self.column(k) for k in ir.kwargs["partition_by"]]
        if isinstance(inner, Call) and inner.is_aggregate:
            c = self.aggregate(inner, may_be_empty=False)
            sql = c.sql
            sql.transform(lambda n: n)
            out = into_window(sql, [k.sql for k in keys])
        elif isinstance(inner, Call) and inner.function in ("rank", "dense_rank"):
            c = self.on_rank(inner, keys)
            out = c.sql
        elif isinstance(inner, Call) and inner.function in NEEDS_ORDER:
            c = self.ordered(inner, keys)
            out = c.sql
        else:
            raise CannotExport("over() of an expression")
        missing = c.missing
        for k in keys:
            if k.missing:  # rows without a key belong to no group
                self.note("a window by a missing key")
                test = exp.not_(exp.Is(this=k.sql, expression=exp.Null()))
                out, missing = exp.Case(ifs=[exp.If(this=test, true=out)]), True
        return Column(out, missing)

    def on_rank(self, ir, keys=()):
        method = ir.kwargs.get("method", "min") if ir.function == "rank" else "dense"
        if method not in ("min", "dense"):
            raise CannotExport(f"rank(method={method!r})")
        c = self.column(ir.args[0])
        f = func("RANK" if method == "min" else "DENSE_RANK")
        out = window(
            f, [k.sql for k in keys], [(c.sql, not ir.kwargs.get("ascending", True))]
        )
        if c.missing:
            test = exp.not_(exp.Is(this=c.sql, expression=exp.Null()))
            out = exp.Case(ifs=[exp.If(this=test, true=out)])
        return Column(out, c.missing)

    on_dense_rank = on_rank

    def ordered(self, ir, keys):
        """Functions of the rows around a row."""
        f, order = ir.function, self.block.order
        if not order:
            raise CannotExport(f"{f}() needs a row order: no sort before it")
        by = [k.sql for k in keys]
        if f == "row_index":
            out = window(exp.RowNumber(), by, order)
            return Column(
                exp.Add(this=out, expression=number(ir.kwargs["offset"] - 1)), False
            )
        if f == "row_number":
            return Column(window(exp.RowNumber(), by, order), False)
        c = self.column(ir.args[0])
        if f in ("shift", "lag", "lead", "diff"):
            n = ir.kwargs.get("periods", ir.kwargs.get("n", 1))
            fill = ir.kwargs.get("fill_value", ir.kwargs.get("default"))
            if fill is not None:
                raise CannotExport(f"{f}() with a value to fill")
            n = -n if f == "lead" else n
            name = "LAG" if n >= 0 else "LEAD"
            out = window(func(name, c.sql, number(abs(n))), by, order)
            if f == "diff":
                out = exp.Sub(this=paren(c.sql), expression=out)
            return Column(out, True)
        if f.startswith("cum_"):
            size, least = None, 1
        else:
            size = ir.kwargs.get("window")
            if not isinstance(size, int):
                raise CannotExport(f"{f} with {ir.kwargs}")
            least = ir.kwargs.get("min_periods")
            least = (0 if f == "rolling_count" else size) if least is None else least
        kinds = {"sum": exp.Sum, "mean": exp.Avg, "min": exp.Min, "max": exp.Max, "count": exp.Count,
                 "std": exp.StddevSamp, "var": exp.Variance}  # fmt: skip
        kind = kinds.get(f.split("_")[1])
        if kind is None or ir.kwargs.get("ddof", 1) != 1:
            raise CannotExport(f)
        out = window(kind(this=c.sql), by, order, rows=size)
        if size is None:
            if c.missing:
                test = exp.not_(exp.Is(this=c.sql, expression=exp.Null()))
                out = exp.Case(ifs=[exp.If(this=test, true=out)])
            return Column(out, c.missing)
        enough = window(exp.Count(this=c.sql), by, order, rows=size)
        test = exp.GTE(this=enough, expression=number(least))
        return Column(exp.Case(ifs=[exp.If(this=test, true=out)]), True)


# --- pieces of SQL ---


def strip(ir):
    while isinstance(ir, Alias):
        ir = ir.arg
    return ir


def attempt(make, ir):
    try:
        return make(strip(ir))
    except CannotExport as err:
        return Column(None, error=str(err))


def number(v):
    return exp.Literal.number(v)


def string(v):
    return exp.Literal.string(v)


def cast(e, name):
    return exp.Cast(this=e, to=exp.DataType.build(name, dialect="duckdb"))


def count_rows():
    return exp.Count(this=exp.Star())


def literal(v):
    if isinstance(v, (Literal, Alias)):
        v = strip(v).value
    if (
        v is None
        or v is pd.NaT
        or v is pd.NA
        or (isinstance(v, (float, np.floating)) and math.isnan(v))
    ):
        return Column(exp.Null(), True)
    if isinstance(v, (bool, np.bool_)):
        return Column(exp.true() if v else exp.false(), False)
    if isinstance(v, (int, np.integer)):
        v = int(v)
        return Column(number(v) if v >= 0 else exp.Neg(this=number(-v)), False)
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if math.isinf(v):
            raise CannotExport("infinity")
        text = repr(abs(v))
        return Column(number(text) if v >= 0 else exp.Neg(this=number(text)), False)
    if isinstance(v, str):
        return Column(string(v), False)
    if isinstance(v, (pd.Timedelta, np.timedelta64)):
        seconds = pd.Timedelta(v).total_seconds()
        days = seconds % 86400 == 0
        amount = string(str(int(seconds // 86400) if days else seconds))
        unit = exp.Var(this="DAY" if days else "SECOND")
        return Column(exp.Interval(this=amount, unit=unit), False)
    if isinstance(v, (pd.Timestamp, np.datetime64)) or hasattr(v, "isoformat"):
        t = pd.Timestamp(v)
        if t.tz is not None:
            raise CannotExport("a time with a zone")
        if t == t.normalize():
            return Column(cast(string(str(t.date())), "DATE"), False)
        return Column(cast(string(str(t)), "TIMESTAMP"), False)
    raise CannotExport(f"a value of type {type(v).__name__}")


def ordered(sql, descending):
    # pandas has missing values last, whichever way it sorts
    return exp.Ordered(this=sql, desc=bool(descending), nulls_first=False)


def window(sql, keys, order, rows=False):
    out = exp.Window(this=sql, partition_by=[k.copy() for k in keys])
    if order:
        out.set(
            "order", exp.Order(expressions=[ordered(s.copy(), d) for s, d in order])
        )
    if rows is not False:
        start = "UNBOUNDED" if rows is None else number(rows - 1)
        out.set(
            "spec",
            exp.WindowSpec(
                kind="ROWS", start=start, start_side="PRECEDING", end="CURRENT ROW"
            ),
        )
    return out


def into_window(sql, keys):
    """The aggregates in ``sql`` as windows over ``keys``."""
    if isinstance(sql, exp.AggFunc) or isinstance(sql, exp.Anonymous):
        return window(sql, keys, [])
    out = sql.copy()
    for agg in list(out.find_all(exp.AggFunc, exp.Anonymous)):
        agg.replace(window(agg.copy(), keys, []))
    return out


def join(source, on, side):
    out = exp.Join(this=source)
    if side:
        out.set("side", side)
    if on:
        out.set("on", conjunction(on))
    else:
        out.set("kind", "CROSS")
    return out


def tables_in(e):
    return {c.table for c in e.find_all(exp.Column)}


def inner(j):
    return not j.args.get("side")


def plain(block):
    return all(c.is_plain or c.error for c in block.columns.values())


def paren_and(e):
    return paren(e) if isinstance(e, exp.And) else e


def split(e):
    if isinstance(e, exp.And):
        return split(e.this) + split(e.expression)
    return [e]


def size(e):
    return sum(1 for _ in e.walk())


def children_of(ir):
    if isinstance(ir, (Alias, Cast)):
        return [ir.arg]
    if isinstance(ir, Call):
        out = list(ir.args)
        for case in ir.kwargs.get("cases", ()):
            out += case
        if ir.function == "case_when":
            out.append(ir.kwargs["otherwise"])
        return out + list(ir.kwargs.get("partition_by", ()))
    return []


def count_reads(ir, reads):
    if isinstance(ir, FieldRef):
        reads[ir.name] += 1
    for child in children_of(ir):
        count_reads(child, reads)


def has_window(e, is_ir=False):
    if not is_ir:
        return e.find(exp.Window) is not None
    if isinstance(e, Call) and (
        e.is_aggregate or e.function in NEEDS_ORDER | {"window", "rank", "dense_rank"}
    ):
        return True
    return any(has_window(c, True) for c in children_of(e))


def not_missing(ir):
    """Columns that a test leaves without missing values."""
    ir = strip(ir)
    if not isinstance(ir, Call):
        return []
    if ir.function == "and_":
        return [n for a in ir.args for n in not_missing(a)]
    if ir.function in {"is_not_null", "isin", "between", *COMPARE} - {"not_equal"}:
        return [a.name for a in map(strip, ir.args) if isinstance(a, FieldRef)]
    return []


def to_sql(
    query, tables, dialect="duckdb", optimized=False, look_at_values=True, notes=None
):
    # row labels are not columns of a table: SQL has no place for them
    names = [c for c in query.columns if not c.startswith("__capture")]
    if len(names) < len(query.columns):
        query = query.select(*names)
    plan = query._get_optimized_plan() if optimized else query._plan
    exporter = Exporter(tables, look_at_values)
    out = exporter.export(plan)
    if notes is not None:
        notes.update(exporter.notes)
        notes["CTEs"] += len(exporter.ctes)
    return out.sql(dialect=dialect, pretty=True)
