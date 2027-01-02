"""Expressions of a plan as SQL, with pandas' answer for missing values."""

from __future__ import annotations

import datetime
from decimal import Decimal
import math
import re
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import pyarrow as pa
from sqlglot import (
    exp,
    parse_one,
)

from pandas import (
    StringDtype,
    Timedelta,
    Timestamp,
)
from pandas.lazy.ir import (
    Call,
    Cast,
    FieldRef,
    IRNode,
    Literal,
    Total,
    unaliased,
)
from pandas.lazy.sql_writer.block import Column
from pandas.lazy.sql_writer.errors import SQLWriteError
from pandas.lazy.sql_writer.pieces import (
    OF_THE_ORDER,
    TITLE,
    both,
    cast,
    coalesce,
    constant,
    count_rows,
    every,
    is_given,
    is_null,
    number,
    only_if,
    ordered,
    paren,
    string,
    window,
)
from pandas.lazy.type_inference import (
    TEXT_AS_CATEGORIES,
    infer_expr_dtype,
)

from pandas.tseries.frequencies import to_offset

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
        Sequence,
    )

    from pandas.lazy.sql_writer.block import Block
    from pandas.lazy.sql_writer.pieces import Order
    from pandas.lazy.sql_writer.plans import PlanWriter
    from pandas.lazy.types import (
        LazyDtype,
        Schema,
    )

_COMPARE: dict[str, type[exp.Expr]] = {
    "equal": exp.EQ,
    "not_equal": exp.NEQ,
    "less": exp.LT,
    "less_equal": exp.LTE,
    "greater": exp.GT,
    "greater_equal": exp.GTE,
}
_ARITHMETIC: dict[str, type[exp.Expr]] = {
    "add": exp.Add,
    "subtract": exp.Sub,
    "multiply": exp.Mul,
}
_PARTS = {
    "dt_year": "YEAR",
    "dt_month": "MONTH",
    "dt_day": "DAY",
    "dt_hour": "HOUR",
    "dt_minute": "MINUTE",
    "dt_quarter": "QUARTER",
    "dt_dayofyear": "DOY",
}
_OF_TEXT: dict[str, type[exp.Expr]] = {
    "str_lower": exp.Lower,
    "str_upper": exp.Upper,
    "str_len": exp.Length,
    "str_reverse": exp.Reverse,
}
_UNITS = {
    **dict.fromkeys(("D", "d"), "DAY"),
    **dict.fromkeys(("h", "H"), "HOUR"),
    **dict.fromkeys(("min", "T"), "MINUTE"),
    **dict.fromkeys(("s", "S"), "SECOND"),
}
_INTEGERS = {8: "BIGINT", 4: "INT", 2: "SMALLINT", 1: "TINYINT"}
_TYPES = {
    "i": "BIGINT",
    "f": "DOUBLE",
    "b": "BOOLEAN",
    "M": "TIMESTAMP",
    "text": "TEXT",
}
_BLANKS = " \t\n\r\x0b\x0c"
# parts of a regular expression that databases read differently, or not at all
_NOT_COMMON = re.compile(r"\(\?(?!:)|\\[bBAZzpPkKgGQE1-9]")
# a regular expression for the whole text, of plain characters, ``.`` and ``.*``
_LIKE = re.compile(r"\\A\(\?s:((?:\.\*|\.|\\[^\w%\\]|[^\\^$*+?{}\[\]|()%_.])*)\)\\[Zz]")
_PART = re.compile(r"\.\*|\\.|.", re.DOTALL)
_LIKE_PARTS = {".*": "%", ".": "_"}
_MOST_VALUES = 1000  # of an IN list


def without_missing(ir: IRNode) -> Iterator[str]:
    """Columns that have no missing value where the test ``ir`` holds."""
    ir = unaliased(ir)
    if not isinstance(ir, Call):
        return
    if ir.function == "and_":
        for arg in ir.args:
            yield from without_missing(arg)
    elif ir.function in {"is_not_null", "between", *_COMPARE} - {"not_equal"}:
        for arg in map(unaliased, ir.args):
            if isinstance(arg, FieldRef):
                yield arg.name


def _as_time(c: Column) -> Column:
    sql = c.sql
    if isinstance(sql, exp.Cast) and sql.to.is_type("DATE"):
        sql = sql.this
    return Column(cast(sql, "TIMESTAMP"), c.missing)


def _of_all_scripts(pattern: str) -> str:
    """``pattern`` for RE2 with the letters and digits that Python's ``\\w`` and
    ``\\d`` match, not only those of English."""
    classes = {r"\w": r"\p{L}\p{N}_", r"\d": r"\p{Nd}"}

    def put(found: re.Match[str]) -> str:
        part = found[0]
        if part[0] != "[":
            return f"[{classes[part]}]" if part in classes else part
        return re.sub(r"\\.", lambda inner: classes.get(inner[0], inner[0]), part)

    if re.search(r"\\[WDSs]", pattern):
        raise SQLWriteError(f"the regular expression {pattern!r} in str.extract")
    return re.sub(r"\\.|\[(?:\\.|[^\]])*\]", put, pattern, flags=re.DOTALL)


def _put(e: exp.Expr, name: str, value: exp.Expr) -> exp.Expr:
    """``value`` in the place of the column ``name``."""
    return value.copy() if isinstance(e, exp.Column) and e.name == name else e


def _function(name: str, *args: exp.Expr) -> exp.Expr:
    return exp.Anonymous(this=name, expressions=[arg.copy() for arg in args])


def _texts_of(ir: IRNode) -> set[object]:
    """All texts that ``when / then`` of constants can give, or something that is
    no category."""
    ir = unaliased(ir)
    if isinstance(ir, Literal):
        return set() if ir.value is None else {ir.value}
    if isinstance(ir, Call) and ir.function == "case_when":
        chosen = [value for _, value in ir.kwargs["cases"]]
        return set().union(*map(_texts_of, [*chosen, ir.kwargs["otherwise"]]))
    return {None}


def _floats(width: int) -> str:
    return "REAL" if width == 4 else "DOUBLE"


def _check_decimals(ir: Call, kinds: list[str]) -> None:
    """Refuse a float constant that a database would read as another number.

    Python compares a Decimal with the float 0.05 exactly, and that float is a little
    more than 0.05. To a database it is 0.05.
    """
    if "decimal" not in kinds:
        return
    for arg in ir.args:
        value = unaliased(arg)
        if not isinstance(value, Literal) or not isinstance(value.value, float):
            continue
        given = float(value.value)
        if math.isfinite(given) and Decimal(given) != Decimal(repr(given)):
            raise SQLWriteError(
                f"a Decimal beside the float {given!r}, which is not exactly "
                f"{given!r}: use Decimal({str(given)!r})"
            )


class Values:
    """Expressions over the columns of a block."""

    def __init__(self, writer: PlanWriter, block: Block, schema: Schema) -> None:
        self.writer = writer
        self.dialect = writer.dialect
        self.block = block
        self.schema = schema

    # --- types ---

    def _dtype(self, ir: IRNode) -> LazyDtype:
        return infer_expr_dtype(ir, self.schema)

    def _kind(self, ir: IRNode) -> str:
        """The NumPy kind of a value ("i", "u", "f", "b", "M", "m", "O") or "text".

        "c" is text of known categories, which sorts by their order. "decimal" and
        "date" are columns of Python's objects, from DECIMAL and DATE.
        """
        dtype = self._dtype(ir)
        if dtype.objects is not None:
            return dtype.objects
        if dtype.categorical is not None:
            if not isinstance(dtype.categorical.categories.dtype, StringDtype):
                raise SQLWriteError("categories that are not text")
            return "c"
        if dtype.arrow_type is not None and pa.types.is_dictionary(dtype.arrow_type):
            if dtype.arrow_type != TEXT_AS_CATEGORIES.arrow_type:
                raise SQLWriteError("categories that are not known")
            return "c"
        if dtype.is_string():
            return "text"
        if dtype.is_datetime():
            return "M"
        if dtype.arrow_type is not None and pa.types.is_duration(dtype.arrow_type):
            return "m"
        if dtype.numpy_dtype is None:
            return "O"
        kind = np.dtype(dtype.numpy_dtype).kind
        if kind == "O" and dtype.pandas_dtype is not None:
            raise SQLWriteError(f"values of type {dtype.pandas_dtype}")
        return kind

    def kind_of(self, name: str) -> str:
        return self._kind(FieldRef(name))

    # --- expressions ---

    def output(self, ir: IRNode) -> Column:
        """``column``, with an error kept for whoever reads it."""
        try:
            return self.column(ir)
        except SQLWriteError as err:
            return Column(None, error=str(err))

    def column(self, ir: IRNode) -> Column:
        ir = unaliased(ir)
        if isinstance(ir, FieldRef):
            return self.block.columns[ir.name]
        if isinstance(ir, Literal) and isinstance(ir.value, Total):
            return self.writer.subquery(ir.value)
        if isinstance(ir, Literal):
            sql = constant(ir.value)
            return Column(sql, isinstance(sql, exp.Null))
        if isinstance(ir, Cast):
            return self._cast(ir)
        if not isinstance(ir, Call):
            raise SQLWriteError(f"the expression {type(ir).__name__}")
        if ir.is_aggregate:
            # one value for all rows, beside each of them
            return self.aggregate(ir, over=[])
        rule = _RULES.get(ir.function)
        if rule is not None:
            return rule(self, ir)
        if ir.function in OF_THE_ORDER:
            return self._of_the_order(ir, [])
        args = [self.column(arg) for arg in ir.args]
        missing = any(arg.missing for arg in args)
        if ir.function in _PARTS:
            part = exp.Var(this=_PARTS[ir.function])
            return Column(exp.Extract(this=part, expression=args[0].sql), missing)
        if ir.function in _OF_TEXT:
            return Column(_OF_TEXT[ir.function](this=args[0].sql), missing)
        raise SQLWriteError(f"the function {ir.function}")

    def holds(self, ir: IRNode) -> exp.Expr:
        """``ir`` as a test, for which NULL is as good as false."""
        ir = unaliased(ir)
        if isinstance(ir, Call) and ir.function in ("and_", "or_"):
            a, b = (self.holds(arg) for arg in ir.args)
            if ir.function == "and_":
                return every([a, b])
            return exp.Or(
                this=paren(a) if isinstance(a, exp.And) else a,
                expression=paren(b) if isinstance(b, exp.And) else b,
            )
        sql = self.column(ir).sql
        # (what a missing value would answer is false already)
        if isinstance(sql, exp.Coalesce) and sql.expressions == [exp.false()]:
            return sql.this
        return sql

    def _answer(self, ir: Call, sql: exp.Expr, missing: bool) -> Column:
        """What a test says of a missing value: False in NumPy and ``str`` columns
        (True for !=), and unknown in masked and Arrow ones."""
        kinds = [
            self._dtype(arg).na_semantics
            for arg in ir.args
            if not isinstance(unaliased(arg), Literal)
        ]
        if not missing or any(kind != "nan" for kind in kinds):
            return Column(sql, missing)
        other = exp.true() if ir.function == "not_equal" else exp.false()
        return Column(coalesce(sql, other), False)

    def _numbers(self, ir: Call) -> tuple[list[Column], list[str]]:
        """The operands of arithmetic, with true and false as 1 and 0."""
        columns, kinds = [], []
        for arg in ir.args:
            c, kind = self.column(arg), self._kind(arg)
            if kind == "b":
                c, kind = Column(cast(c.sql, "INT"), c.missing), "i"
            columns.append(c)
            kinds.append(kind)
        return columns, kinds

    def _arithmetic(self, ir: Call) -> Column:
        (a, b), kinds = self._numbers(ir)
        missing = a.missing or b.missing
        if "text" in kinds:
            if ir.function != "add" or kinds != ["text", "text"]:
                raise SQLWriteError(f"{ir.function} of text")
            return Column(both(exp.DPipe, a.sql, b.sql), missing)
        _check_decimals(ir, kinds)
        if "date" in kinds:
            raise SQLWriteError(
                "arithmetic with a DATE: pandas.to_datetime(column) gives times"
            )
        if ir.function == "subtract" and kinds == ["M", "M"]:
            # (DATE values give a number of days)
            a, b = _as_time(a), _as_time(b)
        return Column(both(_ARITHMETIC[ir.function], a.sql, b.sql), missing)

    def _lengths(self, ir: Call) -> tuple[exp.Expr, bool] | None:
        """How often a length of time, the constant that is divided by, is in the
        lengths of a column. None if they are numbers."""
        a, b = ir.args[0], unaliased(ir.args[1])
        if self._kind(a) != "m":
            return None
        if not isinstance(b, Literal) or not isinstance(
            b.value, (datetime.timedelta, np.timedelta64)
        ):
            raise SQLWriteError("a length of time divided by something else")
        c = self.column(a)
        seconds = exp.Extract(this=exp.Var(this="EPOCH"), expression=c.sql)
        unit = float(Timedelta(b.value).total_seconds())
        out = cast(seconds, "DOUBLE")
        if unit != 1:
            whole = int(unit) if unit.is_integer() else unit
            out = both(exp.Div, out, number(whole))
        return out, c.missing

    def _lookup(self, ir: Call) -> Column:
        """The value beside a key in another table: a subquery for each row. The
        database raises if there are two, as pandas does."""
        key, table = self.column(ir.args[0]), ir.kwargs["table"]
        return self.writer.found_by(key, table)

    def _comparison(self, ir: Call) -> Column:
        a, b = (self.column(arg) for arg in ir.args)
        kinds = [self._kind(arg) for arg in ir.args]
        if "b" in kinds and kinds != ["b", "b"]:
            (a, b), _ = self._numbers(ir)
        if "c" in kinds and ir.function not in ("equal", "not_equal"):
            raise SQLWriteError("< or > of categories")
        _check_decimals(ir, kinds)
        test = both(_COMPARE[ir.function], a.sql, b.sql)
        return self._answer(ir, test, a.missing or b.missing)

    def _logic(self, ir: Call) -> Column:
        kind = exp.And if ir.function == "and_" else exp.Or
        if any(self._kind(arg) != "b" for arg in ir.args):
            raise SQLWriteError("& and | of numbers")
        a, b = (self.column(arg) for arg in ir.args)
        return Column(both(kind, a.sql, b.sql), a.missing or b.missing)

    def _invert(self, ir: Call) -> Column:
        if self._kind(ir.args[0]) != "b":
            raise SQLWriteError("~ of numbers")
        c = self.column(ir.args[0])
        return Column(exp.Not(this=paren(c.sql)), c.missing)

    def _negate(self, ir: Call) -> Column:
        (c,), _ = self._numbers(ir)
        return Column(exp.Neg(this=paren(c.sql)), c.missing)

    def _abs(self, ir: Call) -> Column:
        (c,), _ = self._numbers(ir)
        return Column(exp.Abs(this=c.sql), c.missing)

    def _number_function(self, ir: Call) -> Column:
        """NULL where there is no answer, for which databases raise. That is also
        so for the logarithm of 0, where pandas has minus infinity."""
        (c,), (kind,) = self._numbers(ir)
        x, f = c.sql, ir.function
        if f in ("floor", "ceil"):
            if kind in "iu":
                return c
            return Column((exp.Floor if f == "floor" else exp.Ceil)(this=x), c.missing)
        x = cast(x, "DOUBLE") if kind in "iu" else x
        if f == "exp":
            return Column(exp.Exp(this=x), c.missing)
        if f == "sqrt":
            root = only_if(both(exp.GTE, x, number(0)), exp.Sqrt(this=x.copy()))
            return Column(root, True)
        x = both(exp.Add, x, number(1)) if f == "log1p" else x
        log = self._logarithm(f, x.copy())
        return Column(only_if(both(exp.GT, x, number(0)), log), True)

    def _logarithm(self, f: str, x: exp.Expr) -> exp.Expr:
        if f == "log10" and self.dialect in ("duckdb", "postgres"):
            return exp.Anonymous(this="LOG10", expressions=[x])
        if f == "log2" and self.dialect == "duckdb":
            return exp.Anonymous(this="LOG2", expressions=[x])
        base = {"log2": 2, "log10": 10}.get(f)
        if base is None:
            return exp.Ln(this=x)
        return both(exp.Div, exp.Ln(this=x), exp.Ln(this=number(base)))

    def _divisor(self, ir: Call, b: Column) -> Column:
        """NULL for zero. Databases raise, or give NULL or infinity (as pandas)."""
        divisor = unaliased(ir.args[1])
        if (
            isinstance(divisor, Literal)
            and not isinstance(divisor.value, Total)
            and divisor.value != 0
        ):
            return b
        return Column(exp.Nullif(this=b.sql, expression=number(0)), True)

    def _divide(self, ir: Call) -> Column:
        lengths = self._lengths(ir)
        if lengths is not None:
            return Column(*lengths)
        (a, b), kinds = self._numbers(ir)
        b = self._divisor(ir, b)
        left = a.sql
        if not {*kinds} - set("iu"):
            left = cast(left, "DOUBLE")
        out = both(exp.Div, left, b.sql)
        out.set("typed", False)
        out.set("safe", False)
        return Column(out, a.missing or b.missing)

    def _by(self, ir: Call) -> tuple[Column, Column, bool]:
        """The operands of // and %, and whether they are integers."""
        (a, b), kinds = self._numbers(ir)
        whole = not {*kinds} - set("iu")
        if not whole and ({*kinds} - set("iuf") or self.dialect != "duckdb"):
            raise SQLWriteError("// or % of fractions (written for DuckDB only)")
        return a, self._divisor(ir, b), whole

    @staticmethod
    def _rest(a: Column, b: Column) -> exp.Expr:
        # the sign is the divisor's in pandas, and the other one's in SQL
        rest = both(exp.Mod, a.sql, b.sql)
        return both(exp.Mod, both(exp.Add, rest, b.sql), b.sql)

    @staticmethod
    def _other_sign(a: Column, b: Column, value: exp.Expr) -> exp.Expr:
        """``value`` where SQL's rest has not the sign of the divisor, else 0."""
        sign = both(exp.Mul, both(exp.Mod, a.sql, b.sql), b.sql)
        test = both(exp.LT, sign, number(0))
        return exp.Case(ifs=[exp.If(this=test, true=value)], default=number(0))

    def _modulo(self, ir: Call) -> Column:
        a, b, whole = self._by(ir)
        if whole:
            out = self._rest(a, b)
        else:
            more = self._other_sign(a, b, b.sql)
            out = both(exp.Add, both(exp.Mod, a.sql, b.sql), more)
        return Column(out, a.missing or b.missing)

    def _floor_divide(self, ir: Call) -> Column:
        lengths = self._lengths(ir)
        if lengths is not None:
            share, missing = lengths
            return Column(cast(exp.Floor(this=share), "BIGINT"), missing)
        a, b, whole = self._by(ir)
        if whole:
            # rounded down, where SQL cuts off: so divide what divides exactly
            exact = both(exp.Sub, a.sql, self._rest(a, b))
            out = cast(both(exp.IntDiv, exact, b.sql), "BIGINT")
        else:
            # as NumPy does it: ``1.0 // 0.1`` is 9
            exact = both(exp.Sub, a.sql, both(exp.Mod, a.sql, b.sql))
            times = exp.Round(this=both(exp.Div, exact, b.sql))
            out = both(exp.Sub, times, self._other_sign(a, b, number(1)))
        return Column(out, a.missing or b.missing)

    def _power(self, ir: Call) -> Column:
        (a, b), _ = self._numbers(ir)
        out: exp.Expr = exp.Pow(this=cast(a.sql, "DOUBLE"), expression=b.sql)
        if self._kind(ir) in "iu":
            out = cast(out, "BIGINT")
        return Column(out, a.missing or b.missing)

    def _is_null(self, ir: Call) -> Column:
        return Column(is_null(self.column(ir.args[0]).sql), False)

    def _is_not_null(self, ir: Call) -> Column:
        return Column(is_given(self.column(ir.args[0]).sql), False)

    def _coalesce(self, ir: Call) -> Column:
        args = [self.column(arg) for arg in ir.args]
        if not args[0].missing:
            return args[0]
        out = coalesce(args[0].sql, *(arg.sql for arg in args[1:]))
        return Column(out, all(arg.missing for arg in args))

    def _isin(self, ir: Call) -> Column:
        c = self.column(ir.args[0])
        values = [constant(value) for value in ir.kwargs["values"]]
        if any(isinstance(value, exp.Null) for value in values):
            raise SQLWriteError("isin() of a missing value")
        if len(values) > _MOST_VALUES:
            raise SQLWriteError(f"isin() of more than {_MOST_VALUES} values")
        if not values:
            return Column(exp.false(), False)
        test = exp.In(this=paren(c.sql), expressions=values)
        return Column(coalesce(test, exp.false()) if c.missing else test, False)

    def _between(self, ir: Call) -> Column:
        c = self.column(ir.args[0])
        low, high = constant(ir.kwargs["left"]), constant(ir.kwargs["right"])
        inclusive = ir.kwargs["inclusive"]
        test: exp.Expr
        if inclusive == "both":
            test = exp.Between(this=paren(c.sql), low=low, high=high)
        else:
            above = exp.GTE if inclusive == "left" else exp.GT
            below = exp.LTE if inclusive == "right" else exp.LT
            test = exp.And(
                this=both(above, c.sql, low), expression=both(below, c.sql, high)
            )
        return self._answer(ir, test, c.missing)

    def _clip(self, ir: Call) -> Column:
        (c,), _ = self._numbers(ir)
        out = c.sql
        for name, kind in (("lower", exp.Greatest), ("upper", exp.Least)):
            bound = constant(ir.kwargs[name])
            if not isinstance(bound, exp.Null):
                # (``ignore_nulls``: what a NULL gives is said below)
                out = kind(this=out, expressions=[bound], ignore_nulls=True)
        return Column(only_if(is_given(c.sql), out) if c.missing else out, c.missing)

    def _round(self, ir: Call) -> Column:
        """Halves go to the even digit, and what is a half is decided as NumPy does:
        by the value times 10, 100, ..."""
        (c,), (kind,) = self._numbers(ir)
        decimals = ir.kwargs["decimals"]
        if kind in "iu" and decimals >= 0:
            return c
        if kind != "f" or decimals < 0:
            raise SQLWriteError(f"round({decimals}) of values of kind {kind}")
        name = {"duckdb": "ROUND_EVEN", "postgres": "ROUND"}.get(self.dialect)
        if name is None:
            raise SQLWriteError(f"round() in the dialect {self.dialect}")
        shift = number(f"{10**decimals}.0")
        value = cast(c.sql, "DOUBLE")
        args = [both(exp.Mul, value, shift) if decimals else value]
        if self.dialect == "duckdb":
            args.append(number(0))
        out: exp.Expr = exp.Anonymous(this=name, expressions=args)
        if decimals:
            out = both(exp.Div, out, cast(shift.copy(), "DOUBLE"))
            out.set("typed", False)
            out.set("safe", False)
        return Column(out, c.missing)

    def _round_away(self, ir: Call) -> Column:
        """Halves go away from zero, also where ``ROUND`` of a DOUBLE does not."""
        (c,), _ = self._numbers(ir)
        decimals = ir.kwargs["decimals"]
        shift = cast(number(f"{10 ** abs(decimals)}.0"), "DOUBLE")
        times, over = (exp.Mul, exp.Div) if decimals > 0 else (exp.Div, exp.Mul)
        x = cast(c.sql, "DOUBLE")
        x = both(times, x, shift) if decimals else x
        if self.dialect == "duckdb":
            out: exp.Expr = exp.Anonymous(this="ROUND", expressions=[x])
        else:
            whole = exp.Anonymous(this="TRUNC", expressions=[x])
            rest = exp.Abs(this=both(exp.Sub, x.copy(), whole))
            further = both(exp.Add, whole.copy(), exp.Sign(this=x.copy()))
            is_half = both(exp.GTE, rest, number(0.5))
            out = exp.Case(
                ifs=[exp.If(this=is_half, true=further)], default=whole.copy()
            )
        out = both(over, out, shift.copy()) if decimals else out
        for part in out.find_all(exp.Div):
            part.set("typed", False)
            part.set("safe", False)
        return Column(out, c.missing)

    def _case_when(self, ir: Call) -> Column:
        ifs, missing = [], False
        for test, value in ir.kwargs["cases"]:
            c = self.column(value)
            missing |= c.missing
            ifs.append(exp.If(this=self.holds(test), true=c.sql))
        out = exp.Case(ifs=ifs)
        default = self.column(ir.kwargs["otherwise"])
        if not isinstance(default.sql, exp.Null):
            out.set("default", default.sql)
        return Column(out, missing or default.missing)

    # --- text ---

    def _format(self, ir: Call) -> Column:
        c, form = self.column(ir.args[0]), ir.kwargs["format"]
        if re.sub("%[YmdHMSABaby]", "", form).count("%"):
            raise SQLWriteError(f"dt.strftime({form!r})")
        return Column(exp.TimeToStr(this=c.sql, format=string(form)), c.missing)

    def _pattern(self, ir: Call) -> tuple[Column, str]:
        pattern = unaliased(ir.args[1])
        if not isinstance(pattern, Literal) or not isinstance(pattern.value, str):
            raise SQLWriteError(f"{ir.function} with a pattern that is not a text")
        return self.column(ir.args[0]), pattern.value

    def _regex(self, pattern: str) -> str:
        if _NOT_COMMON.search(pattern) or self.dialect not in ("duckdb", "postgres"):
            raise SQLWriteError(f"the regular expression {pattern!r}")
        if self.dialect == "postgres":
            if re.search(r"[*+?}]\?", pattern):
                raise SQLWriteError(f"the regular expression {pattern!r}")
            # there a dot matches the end of a line too
            pattern = re.sub(
                r"\\.|\[(?:\\.|[^\]])*\]|\.",
                lambda found: r"[^\n]" if found[0] == "." else found[0],
                pattern,
                flags=re.DOTALL,
            )
        return pattern

    def _affix(self, ir: Call) -> Column:
        c, text = self._pattern(ir)
        test: exp.Expr
        starts = ir.function == "str_startswith"
        if not set(text) & set("%_\\"):
            like = f"{text}%" if starts else f"%{text}"
            test = exp.Like(this=paren(c.sql), expression=string(like))
        elif starts:
            test = exp.StartsWith(this=c.sql, expression=string(text))
        else:
            end = exp.Right(this=c.sql, expression=number(len(text)))
            test = both(exp.EQ, end, string(text))
        return self._answer(ir, test, c.missing)

    def _contains(self, ir: Call) -> Column:
        c, text = self._pattern(ir)
        test: exp.Expr
        like = _LIKE.fullmatch(text) if ir.kwargs.get("regex", True) else None
        if like is not None:
            # (what ``pandas.lazy.sql`` makes of LIKE)
            text = "".join(_LIKE_PARTS.get(p, p[-1:]) for p in _PART.findall(like[1]))
            test = exp.Like(this=paren(c.sql), expression=string(text))
        elif ir.kwargs.get("regex", True) and re.search(r"[.^$*+?{}\[\]\\|()]", text):
            pattern = string(self._regex(text))
            test = exp.RegexpLike(this=paren(c.sql), expression=pattern)
        elif not set(text) & set("%_\\"):
            test = exp.Like(this=paren(c.sql), expression=string(f"%{text}%"))
        else:
            place = exp.StrPosition(this=c.sql, substr=string(text))
            test = both(exp.GT, place, number(0))
        return self._answer(ir, test, c.missing)

    def _replace(self, ir: Call) -> Column:
        c, text = self._pattern(ir)
        new = unaliased(ir.args[2])
        if not isinstance(new, Literal) or not isinstance(new.value, str):
            raise SQLWriteError("str.replace() by something that is not a text")
        if ir.kwargs.get("regex", True) and re.search(r"[.^$*+?{}\[\]\\|()]", text):
            longest = self.dialect == "postgres" and "|" in text  # (not the first)
            if longest or re.search(r"\\(?![1-9])", new.value):
                raise SQLWriteError(f"the replacement {new.value!r}")
            args = [c.sql, string(self._regex(text)), string(new.value), string("g")]
            return Column(
                exp.Anonymous(this="REGEXP_REPLACE", expressions=args), c.missing
            )
        if not text:
            raise SQLWriteError("str.replace() of an empty text")
        args = [c.sql, string(text), string(new.value.replace("\\\\", "\\"))]
        return Column(exp.Anonymous(this="REPLACE", expressions=args), c.missing)

    def _title(self, ir: Call) -> Column:
        """The first of the letters that stand together in upper case."""
        c = self.column(ir.args[0])
        if ir.function == "str_capitalize":
            start, rest = (
                exp.Substring(this=c.sql.copy(), start=number(at)) for at in (1, 2)
            )
            start.set("length", number(1))
            return Column(
                exp.DPipe(this=exp.Upper(this=start), expression=exp.Lower(this=rest)),
                c.missing,
            )
        if self.dialect != "duckdb":
            # (INITCAP takes "1a" for one word)
            raise SQLWriteError("str.title() (written for DuckDB only)")
        out = parse_one(TITLE, dialect="duckdb")
        return Column(out.transform(lambda e: _put(e, "text", c.sql)), c.missing)

    def _part(self, ir: Call) -> Column:
        """A part of a split text, which may have fewer."""
        c, by, at = self.column(ir.args[0]), string(ir.kwargs["by"]), ir.kwargs["at"]
        place = exp.StrPosition(this=c.sql, substr=by)
        if at == 0:
            return Column(_function("SPLIT_PART", c.sql, by, number(1)), c.missing)
        if ir.kwargs["in_two"]:
            if at > 1:
                raise SQLWriteError("more parts than str.split(n=1) gives")
            start = both(exp.Add, place, number(len(ir.kwargs["by"])))
            rest = exp.Substring(this=c.sql.copy(), start=start)
            return Column(only_if(both(exp.GT, place, number(0)), rest), True)
        without = _function("REPLACE", c.sql, by, string(""))
        gone = both(exp.Sub, exp.Length(this=c.sql), exp.Length(this=without))
        there = both(exp.GTE, gone, number(at * len(ir.kwargs["by"])))
        part = _function("SPLIT_PART", c.sql, by, number(at + 1))
        return Column(only_if(there, part), True)

    def _group(self, ir: Call) -> Column:
        """What a group of a regular expression matches."""
        c, at = self.column(ir.args[0]), ir.kwargs["at"] + 1
        text = self._regex(ir.kwargs["pattern"])
        if self.dialect == "duckdb":
            text = _of_all_scripts(text)
        pattern = string(text)
        # (Python has made the match, not Arrow as in str.contains)
        if self.dialect == "postgres":
            matched = exp.Paren(this=_function("REGEXP_MATCH", c.sql, pattern))
            return Column(exp.Bracket(this=matched, expressions=[number(at)]), True)
        there = exp.RegexpLike(this=paren(c.sql), expression=pattern)
        found = _function("REGEXP_EXTRACT", c.sql, pattern, number(at))
        return Column(only_if(there, found), True)

    def _correlation(self, ir: Call) -> Column:
        if any(self._kind(arg) not in ("i", "u", "f") for arg in ir.args):
            raise SQLWriteError("a correlation of values that are not numbers")
        a, b = (self.column(arg) for arg in ir.args)
        # of a constant there is none, but databases give NaN or a rounding error
        differ = []
        for x, other in [(a, b)] if a.sql == b.sql else [(a, b), (b, a)]:
            used = only_if(is_given(other.sql), x.sql) if other.missing else x.sql
            differ.append(both(exp.LT, exp.Min(this=used), exp.Max(this=used.copy())))
        out = _function("CORR", cast(a.sql, "DOUBLE"), cast(b.sql, "DOUBLE"))
        return Column(only_if(every(differ), out), True)

    def _slice(self, ir: Call) -> Column:
        c = self.column(ir.args[0])
        start, stop = ir.kwargs["start"] or 0, ir.kwargs["stop"]
        if start < 0 or (stop is not None and stop < 0):
            raise SQLWriteError("a slice that counts from the end of a text")
        out = exp.Substring(this=c.sql, start=number(start + 1))
        if stop is not None:
            out.set("length", number(max(stop - start, 0)))
        return Column(out, c.missing)

    def _strip(self, ir: Call) -> Column:
        c = self.column(ir.args[0])
        out = exp.Trim(this=c.sql, expression=string(_BLANKS))
        side = {"str_lstrip": "LEADING", "str_rstrip": "TRAILING"}.get(ir.function)
        if side is not None:
            out.set("position", side)
        return Column(out, c.missing)

    def _len_bytes(self, ir: Call) -> Column:
        c = self.column(ir.args[0])
        out = exp.Anonymous(this="OCTET_LENGTH", expressions=[c.sql])
        if self.dialect == "duckdb":
            out = exp.Anonymous(this="STRLEN", expressions=[c.sql])
        return Column(out, c.missing)

    # --- times ---

    def _second(self, ir: Call) -> Column:
        c = self.column(ir.args[0])
        part = exp.Extract(this=exp.Var(this="SECOND"), expression=c.sql)
        # (some databases count the fraction in)
        return Column(cast(exp.Floor(this=part), "INT"), c.missing)

    def _weekday(self, ir: Call) -> Column:
        c = self.column(ir.args[0])
        day = exp.Extract(this=exp.Var(this="ISODOW"), expression=c.sql)
        return Column(both(exp.Sub, day, number(1)), c.missing)

    def _time_floor(self, ir: Call) -> Column:
        length = ir.kwargs.get("unit", "D")
        unit = _UNITS.get(length)
        c = self.column(ir.args[0])
        if unit is None:
            name = {"duckdb": "TIME_BUCKET", "postgres": "DATE_BIN"}.get(self.dialect)
            step = Timedelta(to_offset(length))
            if name is None or step % Timedelta(seconds=1):
                raise SQLWriteError(f"dt.floor({length!r})")
            parts = [constant(step), cast(c.sql, "TIMESTAMP"), constant(Timestamp(0))]
            return Column(exp.Anonymous(this=name, expressions=parts), c.missing)
        # (of a DATE some databases give a DATE)
        out = exp.TimestampTrunc(this=c.sql, unit=exp.Var(this=unit))
        return Column(out, c.missing)

    def _truncate(self, ir: Call) -> Column:
        c = self.column(ir.args[0])
        unit = exp.Var(this=ir.kwargs["unit"].upper())
        return Column(exp.TimestampTrunc(this=c.sql, unit=unit), c.missing)

    def _month_end(self, ir: Call) -> Column:
        c = self.column(ir.args[0])
        start = exp.TimestampTrunc(this=c.sql, unit=exp.Var(this="MONTH"))
        month, day = (
            exp.Interval(this=string("1"), unit=exp.Var(this=unit))
            for unit in ("MONTH", "DAY")
        )
        return Column(both(exp.Sub, both(exp.Add, start, month), day), c.missing)

    def order_of(self, ir: IRNode) -> exp.Expr:
        """What sorts as the values of ``ir`` do."""
        sql = self.column(ir).sql
        categorical = self._dtype(ir).categorical
        if categorical is None or self._kind(ir) != "c":
            return sql
        names = categorical.categories.tolist()
        if names == sorted(names):
            return sql
        places = [
            exp.If(this=string(name), true=number(at)) for at, name in enumerate(names)
        ]
        return exp.Case(this=sql, ifs=places)

    def _as_category(self, ir: Cast, c: Column) -> Column:
        """A text that is no category becomes a missing value."""
        known = {*self._dtype(ir).categorical.categories}  # type: ignore[union-attr]
        if _texts_of(ir.arg) <= known:
            return c
        names = [string(name) for name in sorted(known)]
        test = exp.In(this=c.sql.copy(), expressions=names)
        return Column(only_if(test, c.sql), True)

    def _cast(self, ir: Cast) -> Column:
        c, before, dtype = self.column(ir.arg), self._kind(ir.arg), self._dtype(ir)
        after = self._kind(ir)
        if after == "c" and before in ("text", "c"):
            return self._as_category(ir, c)
        if after == "text" and before == "c":
            return c
        if isinstance(c.sql, exp.Null) and after in _TYPES:
            return Column(cast(c.sql, _TYPES[after]), True)
        width = 0
        if dtype.numpy_dtype is not None:
            width = np.dtype(dtype.numpy_dtype).itemsize
        if after == before and after in ("text", "M", "b"):
            return c
        if after == "f" and before in ("i", "u", "f", "b", "text"):
            sql = cast(c.sql, "INT") if before == "b" else c.sql
            return Column(cast(sql, _floats(width)), c.missing)
        if before == "decimal" and after in ("f", "i"):
            sql = exp.Trunc(this=c.sql) if after == "i" else c.sql
            to = _INTEGERS[width] if after == "i" else _floats(width)
            return Column(cast(sql, to), c.missing)
        if before == "date" and after in ("M", "text"):
            to = "TIMESTAMP" if after == "M" else "TEXT"
            return Column(cast(c.sql, to), c.missing)
        if after == "M" and before == "text":
            return Column(cast(c.sql, "TIMESTAMP"), c.missing)
        if after == "i" and before in ("i", "u", "b", "text"):
            # (PostgreSQL has a cast from a boolean to INT only)
            sql = cast(c.sql, "INT") if before == "b" and width != 4 else c.sql
            return Column(cast(sql, _INTEGERS[width]), c.missing)
        if after == "i" and before == "f":
            # pandas cuts the fraction off, where SQL rounds
            return Column(cast(exp.Trunc(this=c.sql), _INTEGERS[width]), c.missing)
        if before == "O" and str(ir.target_dtype) == "boolean":
            # (true, false and None in a NumPy column)
            return Column(cast(c.sql, "BOOLEAN"), c.missing)
        arg = unaliased(ir.arg)
        part_of_time = isinstance(arg, Call) and arg.function.startswith("dt_")
        # (the year of a time that may be missing is a float in pandas)
        if after == "text" and (before in ("i", "u") or part_of_time):
            return Column(cast(c.sql, "TEXT"), c.missing)
        raise SQLWriteError(f"a cast to {ir.target_dtype} of values of kind {before}")

    # --- aggregates ---

    def aggregate(
        self,
        ir: IRNode,
        may_be_empty: bool = False,
        over: Sequence[exp.Expr] | None = None,
    ) -> Column:
        """An aggregate, or a window ``over`` the rows with equal keys."""
        if isinstance(ir, Call) and ir.function == "corr" and over is None:
            return self._correlation(ir)
        if not isinstance(ir, Call) or len(ir.args) != 1:
            raise SQLWriteError("an aggregate of several columns")
        f, arg = ir.function, unaliased(ir.args[0])

        def make(e: exp.Expr) -> exp.Expr:
            return e if over is None else window(e, over)

        c, kind = self.column(arg), self._kind(arg)
        if kind == "c" and f not in ("count", "n_unique", "first", "last"):
            raise SQLWriteError(f"{f}() of categories")
        empty = c.missing or may_be_empty  # no value may be left to aggregate
        x = c.sql
        if f == "count":
            return Column(make(exp.Count(this=x) if c.missing else count_rows()), False)
        if f == "n_unique":
            return Column(make(exp.Count(this=exp.Distinct(expressions=[x]))), False)
        if f in ("any", "all") or (f in ("min", "max") and kind == "b"):
            if kind != "b":
                raise SQLWriteError(f"{f}() of values that are not true or false")
            some = f in ("any", "max")
            out = make((exp.LogicalOr if some else exp.LogicalAnd)(this=x))
            if f in ("min", "max"):
                return Column(out, empty)
            nothing = exp.false() if some else exp.true()
            return Column(coalesce(out, nothing) if empty else out, False)
        if kind == "b":
            x = cast(x, "INT")
        if f == "sum":
            if kind not in ("i", "u", "f", "b", "decimal"):
                raise SQLWriteError("sum() of values that are not numbers")
            out = make(exp.Sum(this=x))
            if kind not in ("f", "decimal"):  # (databases give a wider type)
                out = cast(out, "BIGINT")
            return Column(coalesce(out, number(0)) if empty else out, False)
        if f in ("std", "var"):
            ddof = ir.kwargs.get("ddof", 1)
            kinds: dict[tuple[str, int], type[exp.Expr]] = {
                ("std", 0): exp.StddevPop,
                ("std", 1): exp.StddevSamp,
                ("var", 0): exp.VariancePop,
                ("var", 1): exp.Variance,
            }
            if (f, ddof) not in kinds:
                raise SQLWriteError(f"{f}(ddof={ddof})")
            return Column(make(kinds[f, ddof](this=x)))
        if f in ("median", "quantile"):
            if ir.kwargs.get("interpolation", "linear") != "linear":
                raise SQLWriteError("a quantile that is one of the values")
            if kind == "M" and (over is not None or self.dialect != "duckdb"):
                raise SQLWriteError("a quantile of times (written for DuckDB only)")
            if kind in ("f", "decimal") and self.dialect == "duckdb":
                # (of a DECIMAL, such as w * 1.5, it has no more digits than that)
                x = cast(x, "DOUBLE")
            share = exp.PercentileCont(this=number(ir.kwargs.get("q", 0.5)))
            by = exp.Order(expressions=[exp.Ordered(this=x, nulls_first=False)])
            return Column(make(exp.WithinGroup(this=share, expression=by)), empty)
        if f in ("first", "last"):
            if over is None:
                return self._end(f, c, empty)
            if self.dialect == "postgres":
                raise SQLWriteError(f"{f}() beside each row, in PostgreSQL")
            end = exp.FirstValue if f == "first" else exp.LastValue
            value = exp.IgnoreNulls(this=end(this=x))
            order = self._order(f"{f}()", over)
            return Column(window(value, over, order, (None, -1)), c.missing)
        simple: dict[str, type[exp.Expr]] = {
            "mean": exp.Avg,
            "min": exp.Min,
            "max": exp.Max,
        }
        if f not in simple:
            raise SQLWriteError(f"the aggregate {f}()")
        return Column(make(simple[f](this=x)), empty)

    def _end(self, f: str, c: Column, empty: bool) -> Column:
        """The first or last value that is not missing."""
        if self.block.one_row:
            return Column(exp.Max(this=c.sql), empty)
        order = self._order(f"{f}()", ())
        if f == "last":
            by = [ordered(e.copy(), not down, nulls_first=True) for e, down in order]
        else:
            by = [ordered(e.copy(), down) for e, down in order]
        inside = exp.Order(this=c.sql, expressions=by)
        if self.dialect == "duckdb":
            out: exp.Expr = exp.First(this=inside)
        elif self.dialect == "postgres":
            out = exp.ArrayAgg(this=inside)
        else:
            raise SQLWriteError(f"{f}() in the dialect {self.dialect}")
        if c.missing:
            given = exp.Where(this=is_given(c.sql))
            out = exp.Filter(this=out, expression=given)
        if self.dialect == "postgres":
            out = exp.Bracket(this=exp.Paren(this=out), expressions=[number(1)])
            out.set("offset", 1)
        return Column(out, empty)

    def _order(self, what: str, by: Sequence[exp.Expr]) -> Order:
        if not self.block.order:
            raise SQLWriteError(
                f"{what} without a sort before it: a table in a database has no row "
                "order (row_order= names the columns that give it)"
            )
        self.block.ordered.append(list(by))
        return self.block.order_within(by)

    # --- windows ---

    def _window(self, ir: Call) -> Column:
        inner = unaliased(ir.args[0])
        keys = [self.column(key) for key in ir.kwargs["partition_by"]]
        by = [key.sql for key in keys]
        if not isinstance(inner, Call):
            raise SQLWriteError("over() of a plain column")
        if inner.is_aggregate:
            c = self.aggregate(inner, over=by)
        elif inner.function in ("rank", "dense_rank"):
            c = self._rank(inner, by)
        elif inner.function in OF_THE_ORDER:
            c = self._of_the_order(inner, by)
        else:
            raise SQLWriteError(f"over() of the function {inner.function}")
        given = [is_given(key.sql) for key in keys if key.missing]
        if not given:
            return c
        # a row without a key has no group: no value, and no neighbour either
        out, fill = only_if(every(given), c.sql), self._fill(inner)
        if fill is not None:
            out.set("default", fill)
        return Column(out)

    def _fill(self, ir: Call) -> exp.Expr | None:
        """What ``ir`` gives for a row without a neighbour, if not NULL."""
        fill = ir.kwargs.get("fill_value", ir.kwargs.get("default"))
        if fill is None:
            return None
        return self.column(fill if isinstance(fill, IRNode) else Literal(fill)).sql

    def _rank(self, ir: Call, by: Sequence[exp.Expr] = ()) -> Column:
        method = "dense"
        if ir.function == "rank":
            method = ir.kwargs.get("method", "min")
        c = self.column(ir.args[0])
        order = [(self.order_of(ir.args[0]), not ir.kwargs.get("ascending", True))]
        name = "DENSE_RANK" if method == "dense" else "RANK"
        out = window(exp.Anonymous(this=name), by, order)
        if method in ("average", "max"):
            # those that tie take the places after the first one
            more = both(exp.Sub, window(count_rows(), [*by, c.sql]), number(1))
            if method == "average":
                more = both(exp.Div, more, number("2.0"))
            out = both(exp.Add, out, more)
        if c.missing:
            out = only_if(is_given(c.sql), out)
        return Column(out, c.missing)

    def _of_the_order(self, ir: Call, by: Sequence[exp.Expr]) -> Column:
        f = ir.function
        order = self._order(f"{f}()", by)
        if f == "row_index":
            row = window(exp.RowNumber(), by, order)
            before = 1 - ir.kwargs.get("offset", 0)
            return Column(both(exp.Sub, row, constant(before)), False)
        if f == "row_number":
            return Column(window(exp.RowNumber(), by, order), False)
        c = self.column(ir.args[0])
        if f == "rolling_time":
            return self._rolling_time(ir, c.sql, by, order)
        if f in ("ffill", "bfill"):
            if ir.kwargs.get("limit") is not None or self.dialect == "postgres":
                raise SQLWriteError(f"{f}() with a limit, or in PostgreSQL")
            end = exp.LastValue if f == "ffill" else exp.FirstValue
            rows = (None, 0) if f == "ffill" else (0, -1)
            out = window(exp.IgnoreNulls(this=end(this=c.sql)), by, order, rows)
            return Column(out, c.missing)
        if f in ("shift", "lag", "lead", "diff"):
            return self._neighbour(ir, c, by, order)
        if self._kind(ir.args[0]) == "b":
            c = Column(cast(c.sql, "INT"), c.missing)
        kinds: dict[str, type[exp.Expr]] = {
            "sum": exp.Sum,
            "mean": exp.Avg,
            "min": exp.Min,
            "max": exp.Max,
            "count": exp.Count,
            "std": exp.StddevSamp,
            "var": exp.Variance,
        }
        running, _, what = f.partition("_")
        size: Any = ir.kwargs.get("window")
        if ir.kwargs.get("ddof", 1) != 1 or (
            running == "rolling" and type(size) is not int
        ):
            raise SQLWriteError(f"{f}() with {ir.kwargs}")
        value = kinds[what](this=c.sql)
        if running == "cum":
            out = window(value, by, order, (None, 0))
            if what == "sum" and self._kind(ir) in "iu":
                out = cast(out, "BIGINT")
            return Column(
                only_if(is_given(c.sql), out) if c.missing else out, c.missing
            )
        least: Any = ir.kwargs.get("min_periods")
        if least is None:
            least = 0 if what == "count" else size
        rows = (size - 1, 0)
        out = window(value, by, order, rows)
        if least == 0 and what != "count":
            raise SQLWriteError(f"{f}(min_periods=0)")
        known = window(exp.Count(this=c.sql), by, order, rows)
        if what == "count":
            # (of rows that are there, missing or not)
            known = window(count_rows(), by, order, rows)
        if least <= (1 if what != "count" else 0):
            return Column(out)
        return Column(only_if(both(exp.GTE, known, number(least)), out))

    def _rolling_time(
        self, ir: Call, x: exp.Expr, by: Sequence[exp.Expr], order: Order
    ) -> Column:
        """The rows less than ``length`` before the time of the row, up to the row.

        RANGE has the rows after it at the same time too. So two windows: of the
        times before, and of the rows with this time up to the row.
        """
        time = self.column(ir.args[1])
        first = [item for item in self.block.order if item[0] not in by][:1]
        if first != [(time.sql, False)]:
            raise SQLWriteError(
                "a window by time of rows that are not sorted by that time first"
            )
        what, length = ir.kwargs["function"], ir.kwargs["length"]
        least = ir.kwargs["min_periods"]

        def both_windows(value: exp.Expr) -> tuple[exp.Expr, exp.Expr]:
            earlier = window(value, by, [(time.sql, False)], length)
            return earlier, window(value.copy(), [*by, time.sql], order, (None, 0))

        def total(value: exp.Expr) -> exp.Expr:
            parts = both_windows(value)
            return both(exp.Add, *(coalesce(part, number(0)) for part in parts))

        n = total(exp.Count(this=x))
        if what == "count":
            out, n = n, total(count_rows())
        elif what == "sum":
            out = total(exp.Sum(this=x))
        elif what == "mean":
            given = exp.Nullif(this=n, expression=number(0))
            out = both(exp.Div, total(exp.Sum(this=x)), given)
        else:
            kind, pick = {
                "min": (exp.Min, exp.Least),
                "max": (exp.Max, exp.Greatest),
            }[what]
            earlier, here = both_windows(kind(this=x))
            out = pick(this=earlier, expressions=[here], ignore_nulls=True)
        if least is None:
            least = 0 if what == "count" else 1
        tests = [both(exp.GTE, n, number(least))] if least > 0 else []
        if time.missing:
            tests.append(is_given(time.sql))
        return Column(only_if(every(tests), out) if tests else out)

    def _neighbour(
        self,
        ir: Call,
        c: Column,
        by: Sequence[exp.Expr],
        order: Order,
    ) -> Column:
        f = ir.function
        n = ir.kwargs.get("periods", ir.kwargs.get("n", 1))
        n = -n if f == "lead" else n
        x = c.sql
        if f == "diff" and self._kind(ir.args[0]) == "b":
            x = cast(x, "INT")
        name = "LAG" if n >= 0 else "LEAD"
        args = [x, number(abs(n))]
        fill = self._fill(ir)
        if fill is not None:
            args.append(fill)
        out = window(exp.Anonymous(this=name, expressions=args), by, order)
        if f == "diff":
            out = both(exp.Sub, x.copy(), out)
        return Column(out, True)


_RULES: dict[str, Callable[[Values, Call], Column]] = {
    **dict.fromkeys(_ARITHMETIC, Values._arithmetic),
    **dict.fromkeys(_COMPARE, Values._comparison),
    "and_": Values._logic,
    "or_": Values._logic,
    "invert": Values._invert,
    "negate": Values._negate,
    "abs": Values._abs,
    "divide": Values._divide,
    "modulo": Values._modulo,
    "floor_divide": Values._floor_divide,
    "power": Values._power,
    "is_null": Values._is_null,
    "is_not_null": Values._is_not_null,
    "fill_null": Values._coalesce,
    "coalesce": Values._coalesce,
    "isin": Values._isin,
    "is_in": Values._isin,
    "between": Values._between,
    "clip": Values._clip,
    "round": Values._round,
    "round_away": Values._round_away,
    **dict.fromkeys(
        ("sqrt", "exp", "log", "log2", "log10", "log1p", "floor", "ceil"),
        Values._number_function,
    ),
    "lookup": Values._lookup,
    "dt_truncate": Values._truncate,
    "dt_month_end": Values._month_end,
    "case_when": Values._case_when,
    "str_startswith": Values._affix,
    "str_endswith": Values._affix,
    "str_contains": Values._contains,
    "str_replace": Values._replace,
    "str_slice": Values._slice,
    "str_title": Values._title,
    "str_capitalize": Values._title,
    "as_category": lambda self, ir: self.column(ir.args[0]),
    "text_part": Values._part,
    "text_group": Values._group,
    "str_strip": Values._strip,
    "str_lstrip": Values._strip,
    "str_rstrip": Values._strip,
    "str_len_bytes": Values._len_bytes,
    "dt_strftime": Values._format,
    "dt_second": Values._second,
    "dt_weekday": Values._weekday,
    "dt_floor": Values._time_floor,
    "dt_normalize": Values._time_floor,
    "window": Values._window,
    "rank": Values._rank,
    "dense_rank": Values._rank,
}
