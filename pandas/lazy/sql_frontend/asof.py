"""``ASOF JOIN``: each row on the left goes with the nearest row on the right."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlglot import exp

from pandas.lazy.expr import col
from pandas.lazy.sql_frontend.binder import (
    all_of,
    column_node,
)
from pandas.lazy.sql_frontend.errors import (
    SQLError,
    text_of,
    unsupported,
)
from pandas.lazy.sql_frontend.matching import (
    SWAPPED,
    Condition,
    Matcher,
    as_arrow_times,
    split_condition,
)
from pandas.lazy.sql_frontend.names import Relation
from pandas.lazy.sql_frontend.kinds import (
    Val,
)

if TYPE_CHECKING:
    from typing import Literal

    from pandas.lazy.expr import Expr
    from pandas.lazy.frame import LazyDataFrame
    from pandas.lazy.sql_frontend.binder import Statement
    from pandas.lazy.sql_frontend.values import (
        Values,
    )

# Whether the nearest row is looked for before or after, and may be equal
_NEAREST: dict[type[exp.Expr], tuple[Literal["backward", "forward"], bool]] = {
    exp.GTE: ("backward", True),
    exp.GT: ("backward", False),
    exp.LTE: ("forward", True),
    exp.LT: ("forward", False),
}
# What two keys become if their types differ
_ARROW_TYPES = {
    "int": "int64[pyarrow]",
    "float": "double[pyarrow]",
    "bool": "bool[pyarrow]",
    "text": "string[pyarrow]",
    "object": "string[pyarrow]",
}


def asof_join(
    statement: Statement,
    left: Relation,
    right: Relation,
    conditions: list[exp.Expr],
    keep_left: bool,
) -> Relation:
    """``left ASOF [LEFT] JOIN right``. The number of the right row is found for each
    left row by its keys alone; the columns of both are then put together."""
    condition = split_condition(statement, conditions, left.names, right.names)
    order = None
    # what a row must fulfil to go with one of the other side
    of_left, of_right = [], []
    for node in condition.rest:
        read = statement.references(node)
        if statement.has_subquery(node):
            raise unsupported(node, "a subquery in the condition of an ASOF JOIN")
        if read <= left.names:
            of_left.append(node)
        elif read <= right.names:
            of_right.append(node)
        elif type(node) not in _NEAREST:
            raise unsupported(node, "this condition in an ASOF JOIN")
        elif order is not None:
            raise SQLError(f"an ASOF JOIN has one inequality: {text_of(node)}")
        else:
            order = node
    if order is None:
        raise SQLError("an ASOF JOIN needs a condition such as a.time >= b.time")
    here, there = order.this, order.expression
    comparison = type(order)
    if statement.references(here) <= right.names:
        here, there, comparison = there, here, SWAPPED[comparison]
    if not (
        statement.references(here) <= left.names
        and statement.references(there) <= right.names
    ):
        raise unsupported(order, "an ASOF JOIN on this condition")
    direction, may_be_equal = _NEAREST[comparison]

    matcher = Matcher(statement, left, right, Condition(condition.keys, []))
    names = statement.names
    of_a, of_b = matcher.values(left), matcher.values(right)
    alike = [
        _of_one_type(
            of_a, of_a.column(column_node(a)), of_b, of_b.column(column_node(b))
        )
        for a, b in zip(matcher.left_keys, matcher.right_keys, strict=True)
    ]
    alike.append(_nearest_by(of_a, of_b, here, there))
    row, matching = names.fresh("row", False), names.fresh("row", False)
    number, matched = names.fresh("row", False), names.fresh("row", True)
    left.frame = left.frame.with_row_index(row)
    right.frame = right.frame.with_row_index(number)
    keys = [names.fresh("key", False) for _ in alike]
    *by, at = keys

    def rows(
        side: Relation, nodes: list[exp.Expr], values: list[Val], id_: Expr
    ) -> LazyDataFrame:
        """The keys of the rows that may match, in the order of the last key."""
        frame = side.frame
        if nodes:
            frame = frame.filter(matcher.values(side).definite(all_of(nodes)))
        for value in values:
            if value.missing:
                frame = frame.filter(value.expr.is_not_null())
        columns = (x.expr.alias(key) for x, key in zip(values, keys, strict=True))
        return frame.select(id_, *columns).sort(at)

    pairs = (
        rows(left, of_left, [x for x, _ in alike], col(row).alias(matching))
        .join_asof(
            rows(right, of_right, [y for _, y in alike], col(number).alias(matched)),
            on=at,
            by=by or None,
            strategy=direction,
            allow_exact_matches=may_be_equal,
        )
        .select(matching, matched)
        .filter(col(matched).is_not_null())
        .with_columns(col(matched).cast("int64").alias(matched))
    )
    frame = left.frame.join(
        pairs.join(right.frame, left_on=matched, right_on=number),
        left_on=row,
        right_on=matching,
        how="left" if keep_left else "inner",
    )
    if keep_left:
        names.set_missing(right.frame.columns)
    return Relation(frame, [*left.columns, *right.columns])


def _nearest_by(
    left: Values, right: Values, here: exp.Expr, there: exp.Expr
) -> tuple[Val, Val]:
    """What the rows are nearest by, both sides in one type."""
    x, y = left.column(here), right.column(there)
    kinds = {left.kind(x), right.kind(y)}
    if kinds == {"int", "float"}:
        x, y = left.as_float(x), right.as_float(y)
    elif not (kinds <= {"int", "float"} or kinds <= {"time", "date"}):
        raise unsupported(here, "an ASOF JOIN on other than numbers or times")
    elif "date" in kinds:
        x = Val(left.moment(x), x.may_miss)
        y = Val(right.moment(y), y.may_miss)
    return _of_one_type(left, x, right, y)


def _of_one_type(left: Values, x: Val, right: Values, y: Val) -> tuple[Val, Val]:
    """pandas looks for the nearest row only among keys of the very same type."""
    if left.dtype(x.expr) == right.dtype(y.expr):
        return x, y
    kind = left.kind(x)
    if kind in ("time", "date"):
        x, y = as_arrow_times((left, x), (right, y))
        return x, y
    name = _ARROW_TYPES.get(kind)
    if name is None:
        raise SQLError(f"cannot join {kind} with {right.kind(y)}")
    return Val(x.expr.cast(name), x.may_miss), Val(y.expr.cast(name), y.may_miss)
