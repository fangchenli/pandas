"""SQL's row functions and casts, as lazy expressions."""

from __future__ import annotations

from decimal import (
    ROUND_HALF_UP,
    Decimal,
    localcontext,
)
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
    Timedelta,
    Timestamp,
)
from pandas.lazy.expr import (
    Expr,
    lit,
    when,
)
from pandas.lazy.sql_frontend.binder import RoundEven
from pandas.lazy.sql_frontend.errors import (
    SQLError,
    UnsupportedSQLError,
    only,
    text_of,
    unsupported,
)
from pandas.lazy.sql_frontend.intervals import (
    Interval,
    make_interval,
)
from pandas.lazy.sql_frontend.kinds import (
    NULL,
    Const,
    Span,
    Truth,
    Val,
    any_missing,
    as_time,
    constant_for,
    stored_as,
)
from pandas.lazy.sql_frontend.zones import (
    UTC,
    in_one_zone,
    in_utc,
    moved_to,
    offset_text,
    read_in,
    wall_time,
    zone_named,
    zone_of,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.sql_frontend.kinds import (
        Value,
    )
    from pandas.lazy.sql_frontend.values import (
        Values,
    )

_DAY = Timedelta(days=1)


# --------------------------------------------------------------------------
# text
# --------------------------------------------------------------------------


def as_text(values: Values, value: Value) -> Value:
    kind = values.kind(value)
    if value == NULL or kind == "text":
        return value
    if isinstance(value, Const):
        constant = value.value
        if isinstance(constant, bool):
            return Const("true" if constant else "false")
        if isinstance(constant, (Interval, Timedelta)):
            raise SQLError("an interval cannot be made text")
        if isinstance(constant, Timestamp):
            day, time = constant.strftime("%Y-%m-%d"), constant.strftime("%H:%M:%S.%f")
            if value.is_date:
                return Const(day)
            whole, _, rest = time.partition(".")
            rest = rest.rstrip("0")
            zone = "" if constant.tz is None else _offset_of(constant)
            return Const(f"{day} {whole}{f'.{rest}' if rest else ''}{zone}")
        if isinstance(constant, Decimal):
            return Const(f"{constant:f}")
        return Const(str(constant))
    if kind == "bool":
        names = when(value.expr).then(lit("true")).otherwise(lit("false"))
        if value.missing:
            names = when(value.expr.is_not_null()).then(names).otherwise(None)
        return Val(names, value.may_miss)
    if kind in ("duration", "other", "nested"):
        raise SQLError(f"a column of kind {kind} cannot be made text")
    if value.is_date or kind == "date":
        return Val(values.moment(value).dt.strftime("%Y-%m-%d"), value.may_miss)
    if kind == "time" and zone_of(values, value) is not None:
        local = as_text(values, wall_time(values, value))
        assert isinstance(local, Val)
        return Val(local.expr + offset_text(value.expr), value.may_miss)
    if kind == "time":
        # (as pandas writes them depends on the other rows)
        written = _written(values, value.expr, "%Y-%m-%d %H:%M:%S.%f")
        written = written.str.replace(r"\.0+$", "", regex=True)
        written = written.str.replace(r"(\.\d*[1-9])0+$", r"\1", regex=True)
        return Val(written, value.may_miss)
    x = value.expr
    if kind == "int" and value.missing:
        # (NumPy columns hold them as floats, which would be written "1.0")
        x = x.cast("Int64")
    return Val(x.cast("str"), value.may_miss)


def _offset_of(time: Timestamp) -> str:
    """How far the clocks of a time are ahead of UTC: +02, -03:30."""
    offset = time.strftime("%z")
    return offset[:3] if offset[3:] == "00" else f"{offset[:3]}:{offset[3:5]}"


def _written(values: Values, time: Expr, pattern: str) -> Expr:
    """A column of times as text."""
    arrow = values.dtype(time).arrow_type
    if arrow is not None:
        # Arrow has no %f: its %S has as many decimals as the type
        if "%S.%f" in pattern:
            time, pattern = time.cast(_arrow_times("us")), pattern.replace(".%f", "")
        elif "%S" in pattern:
            time = time.dt.floor("s").cast(_arrow_times("s"))
        if "%f" in pattern:
            raise UnsupportedSQLError("%f in a time format, other than after %S.")
    return time.dt.strftime(pattern)


def _arrow_times(unit: str) -> str:
    return f"timestamp[{unit}][pyarrow]"


def _text_arg(values: Values, node: exp.Expr) -> Value:
    value = values.value(node)
    if values.kind(value) not in ("text", "object", "null"):
        raise SQLError(f"{text_of(node)} is not text")
    return value


def _on_text(
    on_column: Callable[[Expr], Expr], on_constant: Callable[[str], str | int]
) -> Callable[..., Value]:
    """A function of one text."""

    def apply(values: Values, node: exp.Expr) -> Value:
        only(node, "this")
        value = _text_arg(values, node.this)
        if value == NULL:
            return NULL
        if isinstance(value, Const):
            return Const(on_constant(value.value))
        return Val(on_column(value.expr), value.may_miss)

    return apply


_characters = _on_text(lambda x: x.str.len(), len)
_bytes = _on_text(lambda x: x.str.len_bytes(), lambda text: len(text.encode()))


def _length(values: Values, node: exp.Length) -> Value:
    only(node, "this", "binary")
    # (LENGTH of some dialects, such as MySQL, counts bytes)
    count = _bytes if node.args.get("binary") else _characters
    return count(values, exp.Length(this=node.this))


def _sliced(
    values: Values, node: exp.Expr, start: int | None, stop: int | None
) -> Value:
    value = _text_arg(values, node)
    if value == NULL:
        return NULL
    if isinstance(value, Const):
        return Const(value.value[start:stop])
    return Val(value.expr.str.slice(start, stop), value.may_miss)


def _substring(values: Values, node: exp.Substring) -> Value:
    only(node, "this", "start", "length")
    after = _after_text(values, node)
    if after is not None:
        return after
    start = values.constant(node.args.get("start"), "the start of a substring", int)
    length = node.args.get("length")
    count = None
    if length is not None:
        count = values.constant(length, "the length of a substring", int)
        if count < 0:
            raise unsupported(node, "a negative length")
    if start < 0:
        # counted from the end
        if count is not None and start + count < 0:
            return _sliced(values, node.this, start, start + count)
        return _sliced(values, node.this, start, None)
    stop = None if count is None else max(start - 1 + count, 0)
    return _sliced(values, node.this, max(start - 1, 0), stop)


def _after_text(values: Values, node: exp.Substring) -> Value | None:
    """SUBSTRING(x, STRPOS(x, 'by') + 2): what comes after the first ``by``. A text
    without one starts at 2."""
    start = node.args.get("start")
    if (
        not isinstance(start, exp.Add)
        or not isinstance(start.this, exp.StrPosition)
        or start.this.this != node.this
        or node.args.get("length") is not None
    ):
        return None
    only(start.this, "this", "substr")
    by = values.constant(start.this.args["substr"], "the text of STRPOS", str)
    count = values.constant(start.expression, "the start of a substring", int)
    if not by or count != len(by):
        return None
    value = _text_arg(values, node.this)
    if value == NULL:
        return NULL
    if isinstance(value, Const):
        return Const(value.value[max(value.value.find(by), 0) + count - 1 :])
    x = value.expr
    after = x.str.replace(rf"(?s)\A.*?{re.escape(by)}", "", regex=True)
    if count > 1:
        found = x.str.contains(by, regex=False)
        after = when(found).then(after).otherwise(x.str.slice(count - 1, None))
    return Val(after, value.may_miss)


def _array_to_string(values: Values, node: exp.ArrayToString) -> Value:
    """Arrays are read in one text only: what ``to_query`` writes for
    ``str.title``."""
    inside = node.find(exp.RegexpExtractAll)
    if inside is None or node != _title_of(inside.this):
        raise unsupported(node)
    title = _on_text(lambda x: x.str.title(), str.title)
    return title(values, exp.Upper(this=inside.this))


def _title_of(x: exp.Expr) -> exp.Expr:
    from pandas.lazy.sql_writer.pieces import TITLE

    title = parse_one(TITLE, dialect="duckdb")
    return title.transform(
        lambda e: x.copy() if isinstance(e, exp.Column) and e.name == "text" else e
    )


def _left(values: Values, node: exp.Left) -> Value:
    count = values.constant(node.expression, "the length of LEFT", int)
    return _sliced(values, node.this, 0, count)


def _right(values: Values, node: exp.Right) -> Value:
    count = values.constant(node.expression, "the length of RIGHT", int)
    if count <= 0:
        raise unsupported(node)
    return _sliced(values, node.this, -count, None)


def _trim(values: Values, node: exp.Trim) -> Value:
    """TRIM, LTRIM and RTRIM, of spaces or of the characters given."""
    only(node, "this", "position", "expression")
    side = str(node.args.get("position") or "BOTH").upper()
    value = _text_arg(values, node.this)
    given = " "
    if node.expression is not None:
        given = values.constant(node.expression, "the characters to TRIM", str)
    if value == NULL:
        return NULL
    if isinstance(value, Const):
        name = {"BOTH": "strip", "LEADING": "lstrip", "TRAILING": "rstrip"}[side]
        return Const(getattr(value.value, name)(given)) if given else value
    if not given:
        return value
    end = values.end_of_text(value.expr)
    some = "[" + "".join(map(_in_brackets, dict.fromkeys(given))) + "]+"
    pattern = {
        "BOTH": rf"\A{some}|{some}{end}",
        "LEADING": rf"\A{some}",
        "TRAILING": f"{some}{end}",
    }[side]
    return Val(value.expr.str.replace(pattern, "", regex=True), value.may_miss)


def _in_brackets(character: str) -> str:
    """A character in the brackets of a regular expression, for RE2 and Python."""
    if character.isascii() and not character.isalnum():
        return f"\\x{ord(character):02x}"
    return character


def _replace(values: Values, node: exp.Replace) -> Value:
    only(node, "this", "expression", "replacement")
    old = values.constant(node.expression, "what REPLACE looks for", str)
    new = values.constant(node.args.get("replacement"), "what REPLACE puts", str)
    value = _text_arg(values, node.this)
    if value == NULL:
        return NULL
    if not old:
        return value
    if isinstance(value, Const):
        return Const(value.value.replace(old, new))
    return Val(value.expr.str.replace(old, new, regex=False), value.may_miss)


def _regexp_extract(values: Values, node: exp.RegexpExtract) -> Value:
    """The part of a text that the first match of a pattern has in one of its groups
    (0: all of it), and "" without a match."""
    only(node, "this", "expression", "group", "null_if_pos_overflow")
    if not node.args.get("null_if_pos_overflow"):
        raise unsupported(node, "in this dialect")
    pattern = values.constant(node.expression, "a regular expression", str)
    group = 0
    if node.args.get("group") is not None:
        group = values.constant(node.args["group"], "the number of a group", int)
    value = _text_arg(values, node.this)
    if value == NULL:
        return NULL
    try:
        # (Python has no classes of Unicode, such as those that to_query writes)
        known = re.compile(re.sub(r"\\[pP](\{\w+\}|\w)", "a", pattern))
    except re.error as err:
        raise unsupported(node, f"the regular expression ({err})") from None
    if not 0 <= group <= known.groups:
        raise SQLError(f"{text_of(node)}: there is no group {group}")
    if isinstance(value, Const):
        found = re.search(pattern, value.value)
        return Const((found[group] or "") if found else "")
    # all of the text becomes the group: the fewest characters before a match
    # that there can be, and the rest behind it
    inside = f"(?:{pattern})" if group else f"({pattern})"
    end = values.end_of_text(value.expr)
    whole = rf"\A(?s:.*?){inside}(?s:.*){end}"
    x = value.expr
    matches = x.str.contains(pattern, regex=True)
    if value.missing:
        matches = matches.fill_null(False)
    part = x.str.replace(whole, rf"\{group or 1}", regex=True)
    result = when(matches).then(part).otherwise(lit(""))
    if value.missing:
        result = when(x.is_not_null()).then(result).otherwise(None)
    return Val(result, value.may_miss)


def _regexp_replace(values: Values, node: exp.RegexpReplace) -> Value:
    only(node, "this", "expression", "replacement", "modifiers", "single_replace")
    pattern = values.constant(node.expression, "a regular expression", str)
    new = values.constant(node.args.get("replacement"), "the replacement", str)
    flags = node.args.get("modifiers")
    given = values.constant(flags, "the options", str) if flags is not None else ""
    if set(given) - {"g", "i", "c"}:
        raise unsupported(node, f"the options {given!r}")
    if "i" in given:
        pattern = f"(?i){pattern}"
    value = _text_arg(values, node.this)
    if value == NULL:
        return NULL
    everywhere = "g" in given or not node.args.get("single_replace")
    if isinstance(value, Const):
        return Const(re.sub(pattern, new, value.value, count=0 if everywhere else 1))
    if not everywhere and not _starts_at_the_start(pattern):
        raise unsupported(
            node, "replacing only the first match; add 'g' to replace them all"
        )
    return Val(value.expr.str.replace(pattern, new, regex=True), value.may_miss)


def _starts_at_the_start(pattern: str) -> bool:
    """Whether a pattern can match once only, at the start of the text."""
    return pattern.startswith(("^", r"\A")) and "|" not in pattern


def _concat(values: Values, node: exp.Concat | exp.ConcatWs) -> Value:
    """CONCAT, which passes over missing values."""
    only(node, "expressions", "safe", "coalesce")
    parts = [as_text(values, values.value(part)) for part in node.expressions]
    result: Value = Const("")
    for part in parts:
        if part == NULL:
            continue
        if isinstance(part, Val) and part.missing:
            part = Val(part.expr.fill_null(""), False)
        if isinstance(result, Const) and isinstance(part, Const):
            result = Const(result.value + part.value)
        elif result == Const(""):
            result = part
        elif part != Const(""):
            result = Val(values.expr(result) + values.expr(part), False)
    return result


def _concat_ws(values: Values, node: exp.ConcatWs) -> Value:
    """CONCAT_WS, which leaves out missing values and their separators."""
    only(node, "expressions", "safe", "coalesce")
    between = values.constant(node.expressions[0], "the separator", str)
    parts = [as_text(values, values.value(part)) for part in node.expressions[1:]]
    parts = [part for part in parts if part != NULL]
    if any(isinstance(part, Val) and part.missing for part in parts):
        # (each with a separator before it, of which the first goes)
        joined: Value = Const("")
        for part in parts:
            if isinstance(part, Const):
                part = Const(between + part.value)
            else:
                part = Val((lit(between) + part.expr).fill_null(""), False)
            joined = _joined(values, joined, part)
        assert isinstance(joined, Val)
        return Val(joined.expr.str.slice(len(between), None), False)
    joined = parts[0] if parts else Const("")
    for part in parts[1:]:
        joined = _joined(values, _joined(values, joined, Const(between)), part)
    return joined


def _joined(values: Values, left: Value, right: Value) -> Value:
    if isinstance(left, Const) and isinstance(right, Const):
        return Const(left.value + right.value)
    if Const("") in (left, right):
        return right if left == Const("") else left
    return Val(values.expr(left) + values.expr(right), False)


def _split_part(values: Values, node: exp.SplitPart) -> Value:
    only(node, "this", "delimiter", "part_index")
    between = values.constant(node.args["delimiter"], "the separator", str)
    at = values.constant(node.args["part_index"], "the number of a part", int)
    value = _text_arg(values, node.this)
    if value == NULL:
        return NULL
    if at < 1 or not between:
        raise unsupported(node)
    if isinstance(value, Const):
        parts = value.value.split(between)
        return Const(parts[at - 1] if at <= len(parts) else "")
    # what is after the separators before it, up to the next one
    sep = re.escape(between)
    end = values.end_of_text(value.expr)
    before = rf"\A(?:(?s:.*?){sep}){{{at - 1}}}"
    there = value.expr.str.contains(before, regex=True)
    rest = value.expr.str.replace(before, "", regex=True)
    part = rest.str.replace(rf"(?s:{sep}.*){end}", "", regex=True)
    result = when(values._never_na(Truth(there))).then(part).otherwise("")
    if value.missing:
        result = when(value.expr.is_not_null()).then(result).otherwise(None)
    return Val(result, value.may_miss)


def _pad(values: Values, node: exp.Pad) -> Value:
    """LPAD and RPAD, which also cut a longer text."""
    only(node, "this", "expression", "fill_pattern", "is_left")
    width = values.constant(node.expression, "the length of a text", int)
    fill = node.args.get("fill_pattern")
    char = values.constant(fill, "the filling", str) if fill is not None else " "
    if len(char) != 1:
        raise unsupported(node, "a filling that is not one character")
    value = _text_arg(values, node.this)
    if value == NULL:
        return NULL
    width, left = max(width, 0), bool(node.args.get("is_left"))
    if isinstance(value, Const):
        text = value.value[:width]
        return Const(text.rjust(width, char) if left else text.ljust(width, char))
    cut = value.expr.str.slice(0, width)
    side = "left" if left else "right"
    return Val(cut.str.pad(width, side=side, fillchar=char), value.may_miss)


def _strpos(values: Values, node: exp.StrPosition) -> Value:
    only(node, "this", "substr")
    part = values.constant(node.args.get("substr"), "the text looked for", str)
    value = _text_arg(values, node.this)
    if value == NULL:
        return NULL
    if isinstance(value, Const):
        return Const(value.value.find(part) + 1)
    return Val(value.expr.str.find(part) + 1, value.may_miss)


def _repeat(values: Values, node: exp.Repeat) -> Value:
    count = values.constant(node.args.get("times"), "the count of REPEAT", int)
    value = _text_arg(values, node.this)
    if value == NULL:
        return NULL
    if isinstance(value, Const):
        return Const(value.value * count)
    return Val(value.expr.str.repeat(max(count, 0)), value.may_miss)


def text_test(
    values: Values, node: exp.Expr, want: bool, escape: str | None = None
) -> Truth:
    """LIKE, ILIKE and the other tests of a text. ``escape``: the character that
    makes a wildcard after it an ordinary one."""
    only(node, "this", "expression", "negate")
    pattern = values.value(node.expression)
    value = _text_arg(values, node.this)
    if NULL in (pattern, value):
        return Truth(False, is_exact=False)
    if not isinstance(pattern, Const) or not isinstance(pattern.value, str):
        raise unsupported(node, "a pattern that is not a constant text")
    what = pattern.value
    if isinstance(value, Const):
        return Truth(_test_constant(node, value.value, what, escape) is want)
    text = value.expr
    if isinstance(node, (exp.Like, exp.ILike)):
        pieces = _like_pieces(what, escape)
        if isinstance(node, exp.ILike):
            text = text.str.lower()
            pieces = [[char and char.lower() for char in piece] for piece in pieces]
        test = _like(text, pieces, values.end_of_text(text))
    elif isinstance(node, exp.StartsWith):
        test = text.str.startswith(what)
    elif isinstance(node, exp.EndsWith):
        test = text.str.endswith(what)
    elif isinstance(node, exp.Contains):
        test = text.str.contains(what, regex=False)
    else:
        test = text.str.contains(what, regex=True)
    if want:
        return Truth(test, lambda: values._keeps_na(value.expr) or not value.missing)
    if values._keeps_na(value.expr) or not value.missing:
        return Truth(~test)
    return Truth(~test & value.expr.is_not_null(), is_exact=False)


def _test_constant(node: exp.Expr, text: str, what: str, escape: str | None) -> bool:
    if isinstance(node, exp.StartsWith):
        return text.startswith(what)
    if isinstance(node, exp.EndsWith):
        return text.endswith(what)
    if isinstance(node, exp.Contains):
        return what in text
    if isinstance(node, exp.RegexpLike):
        return re.search(what, text) is not None
    flags = re.IGNORECASE if isinstance(node, exp.ILike) else 0
    pattern = _like_pattern(_like_pieces(what, escape), r"\Z")
    return re.search(pattern, text, flags) is not None


def _like_pieces(pattern: str, escape: str | None) -> list[list[str | None]]:
    """The parts of a LIKE pattern between its ``%``, each a list of characters,
    where None is a ``_``."""
    pieces: list[list[str | None]] = [[]]
    chars = iter(pattern)
    for char in chars:
        if char == escape:
            literal = next(chars, None)
            if literal is None:
                raise SQLError(f"a LIKE pattern ends in its ESCAPE: {pattern!r}")
            pieces[-1].append(literal)
        elif char == "%":
            pieces.append([])
        else:
            pieces[-1].append(None if char == "_" else char)
    return pieces


def _like(text: Expr, pieces: list[list[str | None]], end: str) -> Expr:
    """LIKE, by the cheapest test that gives the answer."""
    if any(None in piece for piece in pieces):
        return text.str.contains(_like_pattern(pieces, end), regex=True)
    first, *others = ["".join(filter(None, piece)) for piece in pieces]
    if not others:
        return text == first
    last = others.pop()
    inner = [piece for piece in others if piece]
    if not first and not last and len(inner) == 1:
        return text.str.contains(inner[0], regex=False)
    if first and not inner and not last:
        return text.str.startswith(first)
    if last and not inner and not first:
        return text.str.endswith(last)
    if not first and not last and inner:
        # one text after the other: the engine has a kernel for this form
        chain = ".*".join(map(re.escape, inner))
        return text.str.contains(f"(?s){chain}", regex=True)
    return text.str.contains(_like_pattern(pieces, end), regex=True)


def _like_pattern(pieces: list[list[str | None]], end: str) -> str:
    body = ".*".join(
        "".join("." if char is None else re.escape(char) for char in piece)
        for piece in pieces
    )
    return rf"\A(?s:{body}){end}"


# --------------------------------------------------------------------------
# numbers
# --------------------------------------------------------------------------


def _number_arg(values: Values, node: exp.Expr) -> Value:
    return values._number(values.value(node), node)


def _abs(values: Values, node: exp.Abs) -> Value:
    value = _number_arg(values, node.this)
    if isinstance(value, Const):
        return value if value.value is None else Const(abs(value.value))
    return Val(abs(values._wide(value, node)), value.may_miss)


def _floor(values: Values, node: exp.Floor | exp.Ceil) -> Value:
    only(node, "this")
    value = _number_arg(values, node.this)
    up = isinstance(node, exp.Ceil)
    if isinstance(value, Const):
        if value.value is None:
            return value
        return Const(math.ceil(value.value) if up else math.floor(value.value))
    if values.kind(value) == "int":
        return value
    return Val(-((-value.expr) // 1) if up else value.expr // 1, value.may_miss)


def _round(values: Values, node: exp.Round) -> Value:
    only(node, "this", "decimals")
    digits = 0
    if node.args.get("decimals") is not None:
        digits = values.constant(node.args["decimals"], "the digits of ROUND", int)
    return rounded(values, _number_arg(values, node.this), digits)


def _round_even(values: Values, node: RoundEven) -> Value:
    """To the nearest number, a half to the even one, as Python and NumPy do."""
    digits = 0
    if node.args.get("decimals") is not None:
        digits = values.constant(node.args["decimals"], "the digits of ROUND", int)
    value = _number_arg(values, node.this)
    if isinstance(value, Const):
        return value if value.value is None else Const(round(value.value, digits))
    if values.kind(value) == "int" and digits >= 0:
        return value
    return Val(value.expr.round(digits), value.may_miss)


def rounded(values: Values, value: Value, digits: int) -> Value:
    """To ``digits`` decimals, a half away from zero."""
    if isinstance(value, Const):
        if value.value is None:
            return value
        exact = Decimal(str(value.value))
        if not exact.is_finite():
            return value
        with localcontext(prec=100):
            return Const(exact.quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP))
    if values.kind(value) == "int" and digits >= 0:
        return value
    scale = 10.0 ** abs(digits)
    x = value.expr
    size = abs(x) * scale if digits > 0 else abs(x) / scale if digits else abs(x)
    whole = (size + 0.5) // 1
    # (0.49999999999999994 + 0.5 is 1.0)
    whole = when(whole - size > 0.5).then(whole - 1).otherwise(whole)
    size = whole / scale if digits > 0 else whole * scale if digits else whole
    return Val(when(x < 0).then(-size).otherwise(size), value.may_miss)


def _trunc(values: Values, node: exp.Trunc) -> Value:
    """Without the digits after the point."""
    only(node, "this")
    value = _number_arg(values, node.this)
    if isinstance(value, Const):
        return value if value.value is None else Const(math.trunc(value.value))
    if values.kind(value) == "int":
        return value
    x = value.expr
    return Val(when(x < 0).then(-(-x // 1)).otherwise(x // 1), value.may_miss)


def _exp(values: Values, node: exp.Exp) -> Value:
    return _power(values, exp.Pow(this=_E, expression=node.this))


_E = exp.Literal.number(repr(math.e))


def _sqrt(values: Values, node: exp.Sqrt) -> Value:
    value = _number_arg(values, node.this)
    if isinstance(value, Const):
        if value.value is None:
            return value
        if value.value < 0:
            raise SQLError(f"the square root of {value.value}")
        return Const(math.sqrt(value.value))
    return Val(values.as_float(value).expr ** 0.5, True)


_LOGARITHMS = {None: Expr.log, 2: Expr.log2, 10: Expr.log10}


def _ln(values: Values, node: exp.Ln) -> Value:
    only(node, "this")
    return _logarithm(values, node.this, None)


def _log(values: Values, node: exp.Log) -> Value:
    """LOG(x), to the base 10, and LOG(base, x)."""
    only(node, "this", "expression")
    if node.expression is None:
        return _logarithm(values, node.this, 10)
    base = values.constant(node.this, "the base of a logarithm", int)
    if base not in _LOGARITHMS:
        raise unsupported(node, "this base")
    return _logarithm(values, node.expression, base)


def _logarithm(values: Values, node: exp.Expr, base: int | None) -> Value:
    """NULL for numbers that have none, of which databases raise an error."""
    value = _number_arg(values, node)
    if value == NULL:
        return NULL
    if isinstance(value, Const):
        number = float(value.value)
        if number <= 0:
            raise SQLError(f"the logarithm of {value.value}")
        return Const({None: math.log, 2: math.log2, 10: math.log10}[base](number))
    x = values.as_float(value).expr
    return Val(_LOGARITHMS[base](values.only_where(x > 0, x)), True)


def _power(values: Values, node: exp.Pow) -> Value:
    base, power = (
        _number_arg(values, node.this),
        _number_arg(values, node.expression),
    )
    if NULL in (base, power):
        return NULL
    if isinstance(base, Const) and isinstance(power, Const):
        with np.errstate(all="ignore"):
            result = float(np.float64(base.value) ** np.float64(power.value))
        return NULL if math.isnan(result) else Const(result)

    def as_float(value: Value) -> Expr:
        if isinstance(value, Const):
            return lit(float(value.value))
        dtype = values.dtype(value.expr)
        return value.expr.cast(
            stored_as(dtype, "float64", "Float64", "double[pyarrow]")
        )

    return Val(as_float(base) ** as_float(power), True)


def _sign(values: Values, node: exp.Sign) -> Value:
    value = _number_arg(values, node.this)
    if isinstance(value, Const):
        if value.value is None:
            return value
        return Const((value.value > 0) - (value.value < 0))
    x = value.expr
    result = when(x > 0).then(1).when(x < 0).then(-1)
    if not value.missing:
        return Val(result.otherwise(0), False)
    return Val(result.when(x == 0).then(0).otherwise(None), True)


# --------------------------------------------------------------------------
# choices
# --------------------------------------------------------------------------


def _coalesce(values: Values, node: exp.Coalesce) -> Value:
    return values.coalesce([node.this, *node.expressions])


def _nullif(values: Values, node: exp.Nullif) -> Value:
    value, other = values.value(node.this), values.value(node.expression)
    equal = values.compare("eq", value, other)
    if isinstance(equal.expr, bool):
        return NULL if equal.expr else value
    return values.pick([(~values._never_na(equal), value)], NULL)


def _greatest(values: Values, node: exp.Greatest | exp.Least) -> Value:
    """GREATEST and LEAST, which pass over missing values."""
    only(node, "this", "expressions", "ignore_nulls")
    ignore = node.args.get("ignore_nulls") is not False
    op = "ge" if isinstance(node, exp.Greatest) else "le"
    given = [values.value(arg) for arg in (node.this, *node.expressions)]
    if not ignore and NULL in given:
        return NULL
    given = [value for value in given if value != NULL]
    if not given:
        return NULL
    kinds = {values.kind(value) for value in given} - {"text"}
    if len(kinds) == 1:
        # (a text among numbers is one)
        (kind,) = kinds
        given = [
            Const(constant_for(v.value, kind)) if isinstance(v, Const) else v
            for v in given
        ]
    best = given[0]
    for value in given[1:]:
        first = values._never_na(values.compare(op, best, value))
        for side, wins in ((value, True), (best, False)):
            if isinstance(side, Val) and side.missing:
                nothing = side.expr.is_null()
                first = first | nothing if wins else first & ~nothing
        if not ignore:
            raise unsupported(node, "in this dialect")
        both = all(isinstance(v, Val) and v.missing for v in (best, value))
        best = values.pick([(first, best)], value)
        if isinstance(best, Val):
            best = Val(best.expr, both)
    return best


# --------------------------------------------------------------------------
# times
# --------------------------------------------------------------------------


def _time_arg(values: Values, node: exp.Expr) -> Value:
    """An argument that is a time: what the clocks show, if it has a zone."""
    return wall_time(values, _moment_arg(values, node))


def _moment_arg(values: Values, node: exp.Expr) -> Value:
    value = values.value(node)
    kind = values.kind(value)
    if kind == "text" and isinstance(value, Const):
        return Const(as_time(value.value))
    if kind not in ("time", "date", "object", "null"):
        raise SQLError(f"{text_of(node)} is not a time")
    return value


# (the expression, the same of a Timestamp)
_PARTS: dict[str, tuple[Callable[[Expr], Expr], Callable[[Timestamp], int]]] = {
    "year": (lambda x: x.dt.year, lambda t: t.year),
    "month": (lambda x: x.dt.month, lambda t: t.month),
    "day": (lambda x: x.dt.day, lambda t: t.day),
    "hour": (lambda x: x.dt.hour, lambda t: t.hour),
    "minute": (lambda x: x.dt.minute, lambda t: t.minute),
    "second": (lambda x: x.dt.second, lambda t: t.second),
    "quarter": (lambda x: x.dt.quarter, lambda t: t.quarter),
    "doy": (lambda x: x.dt.dayofyear, lambda t: t.dayofyear),
    "isodow": (lambda x: x.dt.weekday + 1, lambda t: t.weekday() + 1),
    # Sunday is 0
    "dow": (lambda x: (x.dt.weekday + 1) % 7, lambda t: (t.weekday() + 1) % 7),
}
_PART_NAMES = {
    "dayofyear": "doy",
    "dayofweek": "dow",
    "weekday": "dow",
    "years": "year",
    "months": "month",
    "days": "day",
    "hours": "hour",
    "minutes": "minute",
    "seconds": "second",
    "quarters": "quarter",
}


def _part(values: Values, node: exp.Expr, name: str, of: exp.Expr) -> Value:
    name = _PART_NAMES.get(name.lower(), name.lower())
    if name == "epoch":
        return _epoch(values, exp.TimeToUnix(this=of))
    if name not in _PARTS:
        raise unsupported(node, f"the part {name}")
    value = _time_arg(values, of)
    if value == NULL:
        return NULL
    on_column, on_constant = _PARTS[name]
    if isinstance(value, Const):
        return Const(on_constant(value.value))
    x = value.expr
    if name in ("hour", "minute", "second") and values.kind(value) == "date":
        x = values.moment(value)
    return Val(on_column(x), value.may_miss)


def _extract(values: Values, node: exp.Extract) -> Value:
    only(node, "this", "expression")
    return _part(values, node, node.name, node.expression)


def _part_function(name: str) -> Callable[..., Value]:
    return lambda values, node: _part(values, node, name, node.this)


def _day_of_week(values: Values, node: exp.DayOfWeek) -> Value:
    value = _part(values, node, "dow", node.this)
    if node.args.get("zero_based") or value == NULL:
        return value
    if isinstance(value, Const):
        return Const(value.value + 1)
    return Val(value.expr + 1, value.may_miss)


def _truncate(values: Values, node: exp.Expr) -> Value:
    only(node, "this", "unit")
    unit = node.args["unit"].name.lower().rstrip("s")
    return _truncated(values, _moment_arg(values, node.this), unit, node)


def _truncated(values: Values, value: Value, unit: str, node: exp.Expr) -> Value:
    """The first moment of the unit (a day, a month, ...) that a time is in."""
    if value == NULL:
        return NULL
    zone = zone_of(values, value)
    if zone is not None:
        local = wall_time(values, value)
        start = _truncated(values, local, unit, node)
        if unit not in _FLOORS or unit == "day":
            return read_in(values, start, zone)
        # (not from what the clocks show: they show an hour twice)
        if isinstance(value, Const):
            assert isinstance(local, Const) and isinstance(start, Const)
            return Const(value.value - (local.value - start.value))
        assert isinstance(local, Val) and isinstance(start, Val)
        return Val(value.expr - (local.expr - start.expr), value.may_miss)
    if isinstance(value, Const):
        periods = {"week": "W", "month": "M", "quarter": "Q", "year": "Y"}
        if unit in periods:
            return Const(value.value.to_period(periods[unit]).start_time)
        if unit in _FLOORS:
            return Const(value.value.floor(_FLOORS[unit]))
        raise unsupported(node, f"the unit {unit}")
    x = value.expr
    if unit in _FLOORS:
        return Val(x.dt.floor(_FLOORS[unit]), value.may_miss)
    day = x.dt.floor("D")
    if unit == "week":
        first = day - x.dt.weekday * _DAY
    elif unit == "month":
        first = _month_start(day)
    elif unit == "year":
        first = day - (x.dt.dayofyear - 1) * _DAY
    elif unit == "quarter":
        first = _month_start(day)
        for left in (2, 1):
            # one month back, as often as the month is past the quarter's first
            back = _month_start(first - _DAY)
            first = when((x.dt.month - 1) % 3 >= 3 - left).then(back).otherwise(first)
    else:
        raise unsupported(node, f"the unit {unit}")
    return Val(first, value.may_miss)


_FLOORS = {"day": "D", "hour": "h", "minute": "min", "second": "s"}


def _month_start(day: Expr) -> Expr:
    return day - (day.dt.day - 1) * _DAY


def _date_diff(values: Values, node: exp.DateDiff) -> Value:
    """The number of boundaries of the unit between two times."""
    only(node, "this", "expression", "unit", "date_part_boundary")
    unit = (
        node.args["unit"].name.lower().rstrip("s") if node.args.get("unit") else "day"
    )
    late, early = in_one_zone(
        values,
        [_moment_arg(values, node.this), _moment_arg(values, node.expression)],
        of_one_type=True,
    )
    if NULL in (late, early):
        return NULL
    missing = any_missing(late, early)
    both_known = isinstance(late, Const) and isinstance(early, Const)

    def read(value: Value, part: str) -> int | Expr:
        on_column, on_constant = _PARTS[part]
        if isinstance(value, Const):
            return on_constant(value.value)
        return on_column(value.expr)

    if unit == "day":
        # (a day can have 23 or 25 hours)
        late, early = wall_time(values, late), wall_time(values, early)
    if unit in _FLOORS:
        step = Timedelta(1, unit)
        a, b = (
            v.value if isinstance(v, Const) else v.expr
            for v in (_truncated(values, given, unit, node) for given in (late, early))
        )
        apart = (a - b) // step
        return Const(apart) if both_known else Val(apart, missing)
    late, early = wall_time(values, late), wall_time(values, early)
    per_year = {"month": 12, "quarter": 4, "year": 1}.get(unit)
    if per_year is None:
        raise unsupported(node, f"the unit {unit}")
    result = read(late, "year") - read(early, "year")
    if per_year > 1:
        result = result * per_year + (read(late, unit) - read(early, unit))
    if isinstance(result, int):
        return Const(result)
    return Val(result, missing)


def _to_days(values: Values, node: exp.ToDays) -> Value:
    only(node, "this")
    return values.value(exp.Interval(this=node.this, unit=exp.var("day")))


def _date_add(values: Values, node: exp.DateAdd | exp.DateSub) -> Value:
    only(node, "this", "expression", "unit")
    sign = -1 if isinstance(node, (exp.DateSub, exp.TimestampSub)) else 1
    amount = values.value(node.expression)
    value = _moment_arg(values, node.this)
    if NULL in (value, amount):
        return NULL
    if values.kind(amount) == "int":
        unit = node.args.get("unit")
        name = unit.name if unit is not None else "day"
        if isinstance(amount, Const):
            amount = Const(make_interval(str(amount.value), name, node))
        else:
            amount = values.interval_of(amount, name, node)
    if values.kind(amount) != "duration":
        raise unsupported(node, "an interval of another kind")
    return values.shifted(value, amount, sign, node)


def _strftime(values: Values, node: exp.TimeToStr) -> Value:
    only(node, "this", "format")
    pattern = values.constant(node.args.get("format"), "a time format", str)
    for code in re.findall(r"%-?(.)", pattern):
        if code not in "aAbBdfHIjmMpSUwWyY%":
            # (databases differ in the others)
            raise unsupported(node, f"%{code} in a time format")
    value = _time_arg(values, node.this)
    if value == NULL:
        return NULL
    if isinstance(value, Const):
        return Const(value.value.strftime(pattern))
    return Val(_written(values, values.moment(value), pattern), value.may_miss)


def _epoch(values: Values, node: exp.TimeToUnix) -> Value:
    """Seconds since 1970, or those of an interval."""
    only(node, "this")
    second = Timedelta(seconds=1)
    given = values.value(node.this)
    if values.kind(given) == "duration":
        if isinstance(given, Span) or (
            isinstance(given, Const)
            and isinstance(given.value, Interval)
            and given.value.months
        ):
            raise unsupported(node, "of an interval of months")
        if isinstance(given, Val):
            return Val(given.expr / second, given.may_miss)
        length = given.value
        return Const((length.rest if isinstance(length, Interval) else length) / second)
    value = _moment_arg(values, node.this)
    if value == NULL:
        return NULL
    if zone_of(values, value) is not None:
        value = in_utc(values, value)
    if isinstance(value, Const):
        return Const((value.value - Timestamp(0)) / second)
    return Val((values.moment(value) - Timestamp(0)) / second, value.may_miss)


# where TIME_BUCKET starts to count: a Monday
_FIRST_BUCKET = Timestamp("2000-01-03")


def _time_bucket(values: Values, node: exp.DateBin) -> Value:
    """TIME_BUCKET(width, time, origin): when the bucket of a time starts."""
    only(node, "this", "expression", "unit")
    width = values.constant(node.this, "the width of the buckets", Interval)
    if width.months or width.rest <= Timedelta(0):
        raise unsupported(node, "buckets of months")
    value = _moment_arg(values, node.expression)
    if zone_of(values, value) is not None:
        raise unsupported(node, "a time with a zone")
    origin = _FIRST_BUCKET
    if node.args.get("unit") is not None:
        origin = values.constant(node.args["unit"], "the origin", Timestamp)
    if value == NULL:
        return NULL
    if isinstance(value, Const):
        return Const(origin + (value.value - origin) // width.rest * width.rest)
    # (dt.floor counts from 1970)
    ahead = (origin - Timestamp(0)) % width.rest
    second = Timedelta(seconds=1)
    step = f"{width.rest // Timedelta(microseconds=1)}us"
    if width.rest % second == Timedelta(0):
        # (Arrow takes no large numbers here)
        step = f"{width.rest // second}s"
    floor = (values.moment(value) - ahead).dt.floor(step) + ahead
    return Val(floor, value.may_miss)


def _today(values: Values, node: exp.Expr) -> Value:
    return Const(values.names.now.tz_localize(None).normalize(), is_date=True)


def _now(values: Values, node: exp.Expr) -> Value:
    return Const(values.names.now)


def _local_now(values: Values, node: exp.Expr) -> Value:
    return Const(values.names.now.tz_localize(None))


def _at_time_zone(values: Values, node: exp.AtTimeZone) -> Value:
    """What the clocks in a zone show at a time, or when they show a time that has no
    zone itself."""
    only(node, "this", "zone")
    zone = zone_named(values.constant(node.args["zone"], "a time zone", str))
    value = _moment_arg(values, node.this)
    if value == NULL:
        return NULL
    if zone_of(values, value) is None:
        return read_in(values, value, zone)
    return wall_time(values, moved_to(values, value, zone))


# --------------------------------------------------------------------------
# casts
# --------------------------------------------------------------------------

_T = exp.DataType.Type
INTEGERS = {
    _T.TINYINT: "int8",
    _T.SMALLINT: "int16",
    _T.INT: "int32",
    _T.BIGINT: "int64",
    _T.UTINYINT: "uint8",
    _T.USMALLINT: "uint16",
    _T.UINT: "uint32",
    _T.UBIGINT: "uint64",
}
# What a number of a kind is cast to without an error (or to no integer at all)
_SAFE = {"int": ("int", "int64"), "float": ("float",)}
FLOATS = {_T.FLOAT: "float32", _T.DOUBLE: "float64"}
TEXTS = {_T.TEXT, _T.VARCHAR, _T.CHAR, _T.NVARCHAR, _T.NCHAR}
TIMES = {_T.TIMESTAMP, _T.DATETIME, _T.TIMESTAMPNTZ}


def cast(values: Values, node: exp.Cast) -> Value:
    only(node, "this", "to", "_type")
    to = node.args["to"]
    target = to.this
    value = values.value(node.this)
    if target is _T.BOOLEAN:
        return _to_bool(values, value, node)
    if value == NULL:
        return NULL
    kind = values.kind(value)
    if isinstance(value, Val) and (
        (kind == "text" and target not in TEXTS)
        or (kind in ("int", "float") and INTEGERS.get(target, kind) not in _SAFE[kind])
    ):
        value = values.where_reached(value)
    if target in TEXTS:
        if to.expressions and target in (_T.CHAR, _T.NCHAR):
            raise unsupported(node, "CHAR(n)")
        return as_text(values, value)
    if target in INTEGERS:
        return to_integer(values, value, INTEGERS[target], node)
    if target in FLOATS:
        return to_float(values, value, FLOATS[target], node)
    if target is _T.DECIMAL:
        # there is no decimal type in the engine: a float of so many digits
        digits = 0
        if len(to.expressions) > 1:
            digits = int(to.expressions[1].name)
        elif not to.expressions:
            digits = 3
        if not isinstance(value, Const):
            value = to_float(values, value, "float64", node)
        elif not isinstance(value.value, (int, Decimal)):
            number = constant_for(value.value, "float")
            if not isinstance(number, (int, float, Decimal)):
                raise SQLError(f"{text_of(node.this)} is not a number")
            value = Const(number)
        return rounded(values, value, digits)
    if target is _T.TIMESTAMPTZ:
        if kind not in ("text", "time", "date"):
            raise SQLError(f"{text_of(node.this)} is not a time")
        if to.expressions:
            raise unsupported(node, "a number of digits of a time")
        if kind == "text" and isinstance(value, Val):
            raise unsupported(node, "a column of text as times with a zone")
        if zone_of(values, value) is not None:
            return value
        return read_in(values, value, UTC)
    if target is _T.DATE or target in TIMES:
        if kind not in ("text", "time", "date", "object"):
            raise SQLError(f"{text_of(node.this)} is not a time")
        if to.expressions:
            raise unsupported(node, "a number of digits of a time")
        value = wall_time(values, value)
        if isinstance(value, Const):
            # (without a time zone that the text may name)
            moment = as_time(value.value).tz_localize(None)
            if target is _T.DATE:
                return Const(moment.normalize(), is_date=True)
            return Const(moment)
        x = value.expr
        if kind == "text":
            x = x.cast("datetime64[us]")
        if target is _T.DATE:
            return (
                value
                if kind == "date"
                # (fails when run for objects that are no dates)
                else Val(x.dt.floor("D"), value.may_miss, is_date=True)
            )
        return Val(values.moment(Val(x, value.may_miss)), value.may_miss)
    raise unsupported(node, f"the type {to.sql(dialect='duckdb')}")


def to_integer(values: Values, value: Value, name: str, node: exp.Cast) -> Value:
    kind = values.kind(value)
    if isinstance(value, Const):
        number = constant_for(value.value, "int")
        if isinstance(number, bool):
            return Const(int(number))
        if not isinstance(number, (int, float, Decimal)):
            raise SQLError(f"{text_of(node.this)} is not a number")
        if not math.isfinite(number):
            raise SQLError(f"{text_of(node.this)} is not a whole number")
        if isinstance(number, float):
            return Const(round(number))
        whole = rounded(values, Const(number), 0)
        assert isinstance(whole, Const)
        return Const(int(whole.value))
    if kind not in ("int", "float", "bool", "text"):
        raise SQLError(f"{text_of(node.this)} is not a number")
    if kind == "float":
        value = to_nearest(values, value)
    dtype = values.dtype(value.expr)
    masked = name.replace("int", "Int").replace("uI", "UI")
    plain = masked if value.missing else name
    x = value.expr
    held = dtype.numpy_dtype
    if kind in ("int", "float") and not (held is not None and np.can_cast(held, name)):
        # (Arrow raises for a number that is too large, where NumPy wraps around)
        x = x.cast(f"{name}[pyarrow]")
    return Val(
        x.cast(stored_as(dtype, plain, masked, f"{name}[pyarrow]")),
        value.may_miss,
    )


def to_nearest(values: Values, value: Val) -> Val:
    """The nearest whole number, as a cast finds it: half of a float goes to the
    even one, half of a decimal away from zero."""
    arrow = values.dtype(value.expr).arrow_type
    whole = rounded(values, value, 0)
    assert isinstance(whole, Val)
    if arrow is not None and pa.types.is_decimal(arrow):
        return whole
    x, up = value.expr, whole.expr
    half = (abs(up - x) == 0.5) & (abs(up) % 2 == 1)
    towards_zero = when(x < 0).then(up + 1).otherwise(up - 1)
    return Val(when(half).then(towards_zero).otherwise(up), value.may_miss)


def to_float(values: Values, value: Value, name: str, node: exp.Cast) -> Value:
    kind = values.kind(value)
    if isinstance(value, Const):
        number = constant_for(value.value, "float")
        if not isinstance(number, (int, float, Decimal)):
            raise SQLError(f"{text_of(node.this)} is not a number")
        plain = float(number if name == "float64" else np.float32(number))
        # (NaN is a missing value in pandas)
        return NULL if math.isnan(plain) else Const(plain)
    if kind not in ("int", "float", "bool", "text"):
        raise SQLError(f"{text_of(node.this)} is not a number")
    dtype = values.dtype(value.expr)
    arrow = {"float32": "float[pyarrow]", "float64": "double[pyarrow]"}[name]
    if np.dtype(dtype.numpy_dtype) == name if dtype.numpy_dtype is not None else False:
        return value
    return Val(
        value.expr.cast(stored_as(dtype, name, name.capitalize(), arrow)),
        value.may_miss,
    )


def _to_bool(values: Values, value: Value, node: exp.Cast) -> Value:
    if value == NULL:
        return NULL
    kind = values.kind(value)
    if kind == "bool":
        return value
    if isinstance(value, Const):
        constant = constant_for(value.value, "bool")
        return Const(bool(constant))
    if kind not in ("int", "float"):
        raise unsupported(node)
    return values._truth_value(
        exp.NEQ(this=node.this, expression=exp.Literal.number(0))
    )


def _try_cast(values: Values, node: exp.TryCast) -> Value:
    from pandas.lazy.sql_frontend.try_cast import try_cast

    return try_cast(values, node)


FUNCTIONS: dict[type[exp.Expr], Callable[[Values, Any], Value]] = {
    exp.Abs: _abs,
    exp.ByteLength: _bytes,
    exp.Cast: cast,
    exp.Ceil: _floor,
    exp.Coalesce: _coalesce,
    exp.Concat: _concat,
    exp.ConcatWs: _concat_ws,
    exp.CurrentDate: _today,
    exp.CurrentTimestamp: _now,
    exp.Localtimestamp: _local_now,
    exp.AtTimeZone: _at_time_zone,
    exp.DateAdd: _date_add,
    exp.DateSub: _date_add,
    exp.TimestampAdd: _date_add,
    exp.TimestampSub: _date_add,
    exp.ToDays: _to_days,
    exp.ArrayToString: _array_to_string,
    exp.DateBin: _time_bucket,
    exp.DateDiff: _date_diff,
    exp.TimestampDiff: _date_diff,
    exp.DateTrunc: _truncate,
    exp.TimestampTrunc: _truncate,
    exp.DayOfWeek: _day_of_week,
    exp.Exp: _exp,
    exp.Extract: _extract,
    exp.Floor: _floor,
    exp.Greatest: _greatest,
    exp.Least: _greatest,
    exp.Left: _left,
    exp.Length: _length,
    exp.Ln: _ln,
    exp.Log: _log,
    exp.Lower: _on_text(lambda x: x.str.lower(), str.lower),
    exp.Nullif: _nullif,
    exp.Pad: _pad,
    exp.Pow: _power,
    exp.RegexpExtract: _regexp_extract,
    exp.RegexpReplace: _regexp_replace,
    exp.Repeat: _repeat,
    exp.Replace: _replace,
    exp.Reverse: _on_text(lambda x: x.str.reverse(), lambda text: text[::-1]),
    exp.Right: _right,
    exp.Round: _round,
    RoundEven: _round_even,
    exp.Sign: _sign,
    exp.SplitPart: _split_part,
    exp.Sqrt: _sqrt,
    exp.StrPosition: _strpos,
    exp.Substring: _substring,
    exp.TimeToStr: _strftime,
    exp.TimeToUnix: _epoch,
    exp.Trim: _trim,
    exp.Trunc: _trunc,
    exp.TryCast: _try_cast,
    exp.Upper: _on_text(lambda x: x.str.upper(), str.upper),
    **{
        node: _part_function(name)
        for node, name in (
            (exp.Year, "year"),
            (exp.Quarter, "quarter"),
            (exp.Month, "month"),
            (exp.Day, "day"),
            (exp.DayOfMonth, "day"),
            (exp.DayOfYear, "doy"),
            (exp.DayOfWeekIso, "isodow"),
            (exp.Hour, "hour"),
            (exp.Minute, "minute"),
            (exp.Second, "second"),
        )
    },
}

# Functions that are NULL if an argument is
STRICT = FUNCTIONS.keys() - {
    exp.Cast,
    exp.Coalesce,
    exp.Concat,
    exp.ConcatWs,
    exp.Greatest,
    exp.Least,
    exp.Nullif,
}
