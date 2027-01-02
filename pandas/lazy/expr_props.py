"""
Central expression properties for the lazy engine.

Every execution decision that depends on what an expression *is*
(may it run per morsel? does it observe row order?) goes through this
module, so a new function or IR node type cannot silently slip past one
of several hand-rolled walkers.

The classification fails closed: an unknown function name or IR node
type is treated as neither row-wise nor order-transparent. Adding a new
row-wise function means listing it in :data:`ROW_WISE_FUNCTIONS`.

Properties
----------
row-wise
    Output row ``i`` depends only on input row ``i``. Safe to evaluate
    independently on any partition of the rows (morsels, a pre-gathered
    subset, a prefiltered join chain).
order-transparent
    The result does not depend on the order in which rows are fed in,
    up to the same permutation of the output. Row-wise expressions are
    order-transparent; so are order-free aggregates such as ``sum``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import (
    TYPE_CHECKING,
    Any,
)

from pandas.lazy.ir import (
    Alias,
    Call,
    Cast,
    FieldRef,
    IRNode,
    Literal,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

# Functions whose output row i depends only on input row i.
ROW_WISE_FUNCTIONS = frozenset(
    {
        # arithmetic
        "add",
        "subtract",
        "multiply",
        "divide",
        "floor_divide",
        "modulo",
        "power",
        "negate",
        "abs",
        "clip",
        "round",
        "round_away",
        *("sqrt", "exp", "log", "log2", "log10", "log1p", "floor", "ceil"),
        # comparison / logic
        "equal",
        "not_equal",
        "less",
        "less_equal",
        "greater",
        "greater_equal",
        "between",
        "and_",
        "or_",
        "invert",
        "isin",
        # nulls / conditionals
        "is_null",
        "is_not_null",
        "fill_null",
        "coalesce",
        "case_when",
        # strings
        "str_capitalize",
        "str_center",
        "str_contains",
        "str_count",
        "str_endswith",
        "str_find",
        "str_get",
        "str_is_alnum",
        "str_is_alpha",
        "str_is_decimal",
        "str_is_digit",
        "str_is_lower",
        "str_is_numeric",
        "str_is_space",
        "str_is_title",
        "str_is_upper",
        "str_len",
        "str_len_bytes",
        "str_ljust",
        "str_lower",
        "str_lstrip",
        "str_match",
        "str_normalize",
        "str_pad",
        "str_repeat",
        "str_replace",
        "str_reverse",
        "str_rjust",
        "str_rsplit",
        "str_rstrip",
        "str_slice",
        "str_split",
        "str_startswith",
        "str_strip",
        "str_swapcase",
        "str_title",
        "str_upper",
        "str_zfill",
        "text_group",
        "text_part",
        # datetimes
        "dt_ceil",
        "dt_date",
        "dt_day",
        "dt_dayofyear",
        "dt_days_in_month",
        "dt_floor",
        "dt_truncate",
        "dt_month_end",
        "dt_hour",
        "dt_is_month_end",
        "dt_is_month_start",
        "dt_is_year_end",
        "dt_is_year_start",
        "dt_minute",
        "dt_month",
        "dt_normalize",
        "dt_quarter",
        "dt_round",
        "dt_second",
        "dt_strftime",
        "dt_time",
        "dt_tz_convert",
        "dt_tz_localize",
        "dt_weekday",
        "dt_year",
    }
)

# Aggregates whose value does not depend on input row order. (Floating
# point sums can differ in the last bits; the engine already accepts
# that for parallel partial aggregation.)
ORDER_FREE_AGGREGATES = frozenset(
    {
        "sum",
        "mean",
        "min",
        "max",
        "count",
        "std",
        "var",
        "median",
        "quantile",
        "n_unique",
        "product",
        "any",
        "all",
    }
)

# Functions known to depend on row order or position. Informational:
# the classifiers below fail closed on anything not allowlisted, so this
# set only documents (and lets tests pin) the known order-sensitive
# vocabulary.
ORDER_SENSITIVE_FUNCTIONS = frozenset(
    {
        "shift",
        "lag",
        "lead",
        "diff",
        "pct_change",
        "rank",
        "dense_rank",
        "row_number",
        "row_index",
        "cum_sum",
        "cum_max",
        "cum_min",
        "cum_prod",
        "cum_mean",
        "ffill",
        "bfill",
        "interpolate_linear",
        "first",
        "last",
        "rolling_apply",
        "rolling_argmax",
        "rolling_argmin",
        "rolling_corr",
        "rolling_count",
        "rolling_cov",
        "rolling_kurt",
        "rolling_max",
        "rolling_mean",
        "rolling_median",
        "rolling_min",
        "rolling_quantile",
        "rolling_rank",
        "rolling_skew",
        "rolling_std",
        "rolling_sum",
        "rolling_var",
    }
)

_LEAVES = (FieldRef, Literal)


def _kwarg_nodes(value: Any) -> Iterator[IRNode]:
    """Yield IR nodes nested anywhere in a Call kwarg value."""
    if isinstance(value, IRNode):
        yield value
    elif isinstance(value, (tuple, list)):
        for v in value:
            yield from _kwarg_nodes(v)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _kwarg_nodes(v)


def _call_children(ir: Call) -> Iterator[IRNode]:
    yield from ir.args
    for v in ir.kwargs.values():
        yield from _kwarg_nodes(v)


def child_nodes(ir: IRNode) -> tuple[IRNode, ...] | None:
    """Child IR nodes, or None for an unknown node type."""
    if isinstance(ir, _LEAVES):
        return ()
    if isinstance(ir, (Alias, Cast)):
        return (ir.arg,)
    if isinstance(ir, Call):
        return tuple(_call_children(ir)) if ir.kwargs else ir.args
    return None


def with_child_nodes(ir: IRNode, visit: Callable[[IRNode], IRNode]) -> IRNode:
    """``ir`` over the result of ``visit`` for each of its ``child_nodes``;
    ``ir`` itself when none changed."""
    if isinstance(ir, (Alias, Cast)):
        arg = visit(ir.arg)
        return ir if arg is ir.arg else replace(ir, arg=arg)
    if not isinstance(ir, Call):
        return ir
    args = tuple(map(visit, ir.args))
    kwargs = {key: _with_kwarg_nodes(value, visit) for key, value in ir.kwargs.items()}
    if all(new is old for new, old in zip(args, ir.args, strict=True)) and all(
        kwargs[key] is value for key, value in ir.kwargs.items()
    ):
        return ir
    return replace(ir, args=args, kwargs=kwargs)


def _with_kwarg_nodes(value: object, visit: Callable[[IRNode], IRNode]) -> object:
    if isinstance(value, IRNode):
        return visit(value)
    if isinstance(value, (tuple, list)):
        items = [_with_kwarg_nodes(item, visit) for item in value]
        changed = any(new is not old for new, old in zip(items, value, strict=True))
        return type(value)(items) if changed else value
    if isinstance(value, dict):
        new = {key: _with_kwarg_nodes(item, visit) for key, item in value.items()}
        return new if any(new[key] is not value[key] for key in value) else value
    return value


def split_operands(ir: IRNode, function: str) -> list[IRNode]:
    """The operands of a tree of ``function`` calls (``and_``, ``or_``)."""
    if isinstance(ir, Call) and ir.function == function and not ir.kwargs:
        return [c for a in ir.args for c in split_operands(a, function)]
    return [ir]


def split_conjuncts(ir: IRNode) -> list[IRNode]:
    """The conditions that ``ir`` joins with ``&``."""
    return split_operands(ir, "and_")


def is_row_wise(ir: IRNode) -> bool:
    """
    True if output row i of ``ir`` depends only on input row i.

    Fails closed: unknown functions, aggregates, window functions and
    unknown IR node types are not row-wise.
    """
    if isinstance(ir, Call):
        if ir.is_aggregate or ir.function not in ROW_WISE_FUNCTIONS:
            return False
        return _kept(ir, "_row_wise", is_row_wise)
    return _of_children(ir, is_row_wise)


def _of_children(ir: IRNode, holds: Callable[[IRNode], bool]) -> bool:
    children = child_nodes(ir)
    return children is not None and all(map(holds, children))


def _kept(ir: Call, name: str, holds: Callable[[IRNode], bool]) -> bool:
    """``_of_children``, kept with the call: a plan's expressions are asked again and
    again (TPC-DS q2: 6,000 times)."""
    known = ir.__dict__.get(name)
    if known is None:
        known = _of_children(ir, holds)
        object.__setattr__(ir, name, known)
    return known


def is_cheap(ir: IRNode) -> bool:
    """
    True if ``ir`` is row-wise and costs about as much as reading its columns:
    arithmetic, comparisons and parts of dates, not work on text.
    """
    if isinstance(ir, Call) and (
        ir.is_aggregate
        or ir.function not in ROW_WISE_FUNCTIONS
        or ir.function.startswith(_DEAR)
    ):
        return False
    children = child_nodes(ir)
    return children is not None and all(map(is_cheap, children))


# Row-wise functions that make or read a text or an object for each row
_DEAR = ("str_", "dt_strftime", "dt_date", "dt_time")


def is_order_transparent(ir: IRNode) -> bool:
    """
    True if evaluating ``ir`` cannot observe input row order.

    Row-wise functions and order-free aggregates qualify; ``window``
    (a grouped broadcast) qualifies when its inner expression and
    partition keys do. Unknown functions and node types do not.
    """
    if isinstance(ir, Call):
        fn = ir.function
        if not (
            fn in ROW_WISE_FUNCTIONS or fn in ORDER_FREE_AGGREGATES or fn == "window"
        ):
            return False
        if ir.is_aggregate and fn not in ORDER_FREE_AGGREGATES:
            return False
        return _kept(ir, "_order_transparent", is_order_transparent)
    return _of_children(ir, is_order_transparent)
