"""Sums of one integer expression shifted by constants.

``sum(x + 1), sum(x + 2), ..., sum(x + k)`` is ``k`` passes over ``x``, each
after an addition that writes a row-sized temporary. For an ``int64``
expression ``x`` and an integer constant ``c``

    sum(x + c) == sum(x) + c * count(x)

exactly, wherever the sums fit 64 bits: missing values drop out of the sum
and of the count alike. The pass rewrites
an aggregate with two or more such sums of the same ``x`` to one ``sum(x)``
and one ``count(x)``, and the projection above it to the arithmetic.

Only ``int64`` qualifies. A narrower integer column adds in its own width
(``int16 + 1`` can wrap where the sum would not), and a float sum is not
exact under reassociation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import with_child_nodes
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
    IRNode,
    Literal,
)
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.plan import (
    Aggregate,
    Project,
)
from pandas.lazy.type_inference import infer_expr_dtype
from pandas.lazy.types import Schema

if TYPE_CHECKING:
    from pandas.lazy.plan import LogicalPlan
    from pandas.lazy.types import LazyDtype

_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1


@dataclass(frozen=True)
class _ShiftedSum:
    """Aggregate output ``name`` is ``sum(base + shift)``."""

    name: str
    base: IRNode
    shift: int


def _int_constant(node: IRNode) -> int | None:
    if not isinstance(node, Literal) or node.dtype is not None:
        return None
    value = node.value
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        return None
    value = int(value)
    return value if _INT64_MIN <= value <= _INT64_MAX else None


def _shifted(node: IRNode) -> tuple[IRNode, int] | None:
    """``(base, shift)`` when ``node`` is ``base + c``, ``c + base`` or
    ``base - c`` for an integer constant ``c``."""
    if not isinstance(node, Call) or node.kwargs or len(node.args) != 2:
        return None
    left, right = node.args
    if node.function == "add":
        shift = _int_constant(right)
        if shift is not None:
            return left, shift
        shift = _int_constant(left)
        if shift is not None:
            return right, shift
    elif node.function == "subtract":
        shift = _int_constant(right)
        if shift is not None and -shift <= _INT64_MAX:
            return left, -shift
    return None


def _is_int64(dtype: LazyDtype) -> bool:
    if dtype.categorical is not None:
        return False
    if dtype.arrow_type is not None:
        return bool(dtype.arrow_type == pa.int64())
    return dtype.numpy_dtype is not None and np.dtype(dtype.numpy_dtype) == np.int64


def _plain_sum_of(ir: IRNode) -> tuple[str, str] | None:
    """``(output, column)`` for ``sum(column)`` with no arguments."""
    if not isinstance(ir, Alias) or not isinstance(ir.arg, Call):
        return None
    call = ir.arg
    if (
        call.function != "sum"
        or not call.is_aggregate
        or call.kwargs
        or len(call.args) != 1
        or not isinstance(call.args[0], FieldRef)
    ):
        return None
    return ir.name, call.args[0].name


def _replace_fields(node: IRNode, replacements: dict[str, IRNode]) -> IRNode:
    if isinstance(node, FieldRef):
        return replacements.get(node.name, node)
    return with_child_nodes(node, lambda child: _replace_fields(child, replacements))


def _fresh(prefix: str, taken: set[str]) -> str:
    i = 0
    while f"{prefix}{i}__" in taken:
        i += 1
    name = f"{prefix}{i}__"
    taken.add(name)
    return name


class ShiftedSumRewrite(PlanVisitor):
    """``sum(x + c)`` for several constants ``c``: one sum and one count."""

    def visit_project(self, plan: Project) -> LogicalPlan:
        visited = super().visit_project(plan)
        if not isinstance(visited, Project):
            return visited
        rewritten = self._rewrite(visited)
        return visited if rewritten is None else rewritten

    def _rewrite(self, top: Project) -> LogicalPlan | None:
        aggregate = top.input
        if not isinstance(aggregate, Aggregate):
            return None
        below = aggregate.input
        if not isinstance(below, Project):
            return None
        computed = {
            e._ir.name: e._ir.arg for e in below.exprs if isinstance(e._ir, Alias)
        }
        groups = _shifted_sum_groups(aggregate, computed)
        if not groups:
            return None
        old_schema = aggregate.resolve_schema()
        new_aggregate, replacements = _one_sum_and_count(aggregate, computed, groups)
        try:
            new_schema = new_aggregate.resolve_schema()
            # the arithmetic must give the type the sum had; its type
            # depends on the shift's sign only through being an int
            # literal, so one check a form (q30: 90 shifts, one form)
            checked: dict[tuple[str, ...], LazyDtype] = {}
            for name, replacement in replacements.items():
                form = _form(replacement)
                if form not in checked:
                    checked[form] = infer_expr_dtype(replacement, new_schema)
                if checked[form] != old_schema[name]:
                    return None
        except (KeyError, TypeError, ValueError):
            return None
        new_exprs = tuple(Expr(_replace_fields(e._ir, replacements)) for e in top.exprs)
        if not all(
            _passes_through(old, replacements)
            or _same_output(Schema.from_exprs((new,), new_schema), old, old_schema)
            for new, old in zip(new_exprs, top.exprs, strict=True)
        ):
            return None
        return Project(new_aggregate, new_exprs)


def _shifted_sum_groups(
    aggregate: Aggregate, computed: dict[str, IRNode]
) -> list[list[_ShiftedSum]]:
    """The plain sums of shifted int64 expressions computed below
    ``aggregate``, grouped by the unshifted expression when it has two or
    more of them."""
    assert isinstance(aggregate.input, Project)
    source_schema = aggregate.input.input.resolve_schema()
    # (an IR call holds a dict and does not hash: its repr is the key)
    by_base: dict[str, list[_ShiftedSum]] = {}
    for expr in aggregate.agg_exprs:
        plain = _plain_sum_of(expr._ir)
        if plain is None or plain[1] not in computed:
            continue
        parts = _shifted(computed[plain[1]])
        if parts is None:
            continue
        base, shift = parts
        try:
            if not _is_int64(infer_expr_dtype(base, source_schema)):
                continue
        except (KeyError, TypeError, ValueError):
            continue
        by_base.setdefault(repr(base), []).append(_ShiftedSum(plain[0], base, shift))
    return [sums for sums in by_base.values() if len(sums) >= 2]


def _one_sum_and_count(
    aggregate: Aggregate,
    computed: dict[str, IRNode],
    groups: list[list[_ShiftedSum]],
) -> tuple[Aggregate, dict[str, IRNode]]:
    """``aggregate`` with each group's sums replaced by one sum and one
    count of the unshifted expression, and the arithmetic over those that
    stands for each dropped sum."""
    below = aggregate.input
    assert isinstance(below, Project)
    below_names = below.resolve_schema()
    taken = (
        set(below.input.resolve_schema().names)
        | set(below_names.names)
        | set(aggregate.resolve_schema().names)
    )
    dropped = {s.name for sums in groups for s in sums}
    pre_exprs = list(below.exprs)
    agg_exprs = [
        e
        for e in aggregate.agg_exprs
        if not (isinstance(e._ir, Alias) and e._ir.name in dropped)
    ]
    # the expression or its plain sum may be there already (``sum(x)``
    # beside ``sum(x + 1)``)
    already_computed = {repr(ir): name for name, ir in computed.items()}
    plain_sums: dict[str, str] = {}
    for e in agg_exprs:
        plain = _plain_sum_of(e._ir)
        if plain is not None:
            plain_sums.setdefault(plain[1], plain[0])
    replacements: dict[str, IRNode] = {}
    for sums in groups:
        base = sums[0].base
        if isinstance(base, FieldRef) and base.name in below_names:
            column = base.name
        elif repr(base) in already_computed:
            column = already_computed[repr(base)]
        else:
            column = _fresh("__pre_shift_", taken)
            pre_exprs.append(Expr(Alias(base, column)))
        if column in plain_sums:
            total = plain_sums[column]
        else:
            total = _fresh("__agg_shift_sum_", taken)
            agg_exprs.append(
                Expr(Alias(Call("sum", (FieldRef(column),), {}, True), total))
            )
        count = _fresh("__agg_shift_count_", taken)
        agg_exprs.append(
            Expr(Alias(Call("count", (FieldRef(column),), {}, True), count))
        )
        for s in sums:
            if s.shift == 0:
                replacements[s.name] = FieldRef(total)
            else:
                replacements[s.name] = (
                    Expr(FieldRef(total)) + Expr(FieldRef(count)) * s.shift
                )._ir

    # helper columns only the dropped sums read are no longer computed
    still_read: set[str] = set()
    for e in (*aggregate.group_by, *agg_exprs):
        still_read |= get_referenced_columns(e)
    pre_exprs = [
        e
        for e in pre_exprs
        if not (
            isinstance(e._ir, Alias)
            and e._ir.name in computed
            and e._ir.name.startswith("__pre_")
            and e._ir.name not in still_read
        )
    ]
    new_below = Project(below.input, tuple(pre_exprs))
    return Aggregate(new_below, aggregate.group_by, tuple(agg_exprs)), replacements


def _form(replacement: IRNode) -> tuple[str, ...]:
    """What the type of a replacement depends on: its columns, and whether
    a shift is added (``total`` or ``total + count * shift``)."""
    if isinstance(replacement, FieldRef):
        return (replacement.name,)
    return tuple(sorted(get_referenced_columns(Expr(replacement))))


def _passes_through(old: Expr, replacements: dict[str, IRNode]) -> bool:
    """Whether ``old`` only renames or reads a replaced sum, whose
    replacement was checked to keep the sum's type."""
    ir = old._ir
    if isinstance(ir, Alias):
        ir = ir.arg
    return isinstance(ir, FieldRef) and ir.name in replacements


def _same_output(new: Schema, old: Expr, old_schema: Schema) -> bool:
    before = Schema.from_exprs((old,), old_schema)
    return before.names == new.names and all(
        before[name] == new[name] for name in before.names
    )
