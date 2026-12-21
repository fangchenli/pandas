"""Functional dependencies between group-by keys (planner analysis).

TPC-H q10 groups by ``c_custkey`` and six more columns that ``c_custkey``
determines (other customer columns, and ``n_name`` through the nation join).
Grouping on all seven hashes every string key; grouping on ``c_custkey`` and
gathering the others at each group's first row gives the same groups.

A dependency comes from a source frame whose integer column is a key (no
duplicates): it determines every column of that frame, and inner joins carry
the determined values along (an equi-join also makes its two key columns
equal row by row). Plan time only picks candidates from sampled statistics;
each source key it relies on is returned as a guard that execution checks
for exact uniqueness before taking the reduced path.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
)
from pandas.lazy.ir import (
    Literal as IRLiteral,
)
from pandas.lazy.plan import (
    DataFrameSource,
    Filter,
    Join,
    LogicalPlan,
    Project,
)

if TYPE_CHECKING:
    from pandas import DataFrame
    from pandas.lazy.ir import IRNode

# (determinant column, determined columns, guards)
_FD = tuple[str, frozenset[str], tuple[Any, ...]]


def _source_fds(node: DataFrameSource, candidates: set[str]) -> list[_FD]:
    df = node.df
    n = len(df)
    names = frozenset(str(c) for c in df.columns)
    out: list[_FD] = []
    for c in candidates & names:
        dtype = df[c].dtype
        if not isinstance(dtype, np.dtype) or dtype.kind not in "iu":
            continue
        stats = node.column_statistics(c)
        if stats is None or not stats.ndv or stats.ndv < 0.9 * n:
            continue  # clearly not a key
        out.append((c, names, ((df, c),)))
    return out


def _fds(plan: LogicalPlan, candidates: set[str]) -> list[_FD] | None:
    """Dependencies holding on ``plan``'s output, or None (unknown node)."""
    if isinstance(plan, DataFrameSource):
        return _source_fds(plan, candidates)
    if isinstance(plan, Filter):
        return _fds(plan.input, candidates)
    if isinstance(plan, Project):
        inner = _fds(plan.input, candidates)
        if inner is None:
            return None
        rename: dict[str, str] = {}  # input name -> output name
        # (input column, output name) of columns computed from one column
        computed: list[tuple[str, str]] = []
        for e in plan.exprs:
            ir = e._ir
            out_name = ir.name if isinstance(ir, Alias) else None
            if isinstance(ir, Alias):
                ir = ir.arg
            if isinstance(ir, FieldRef):
                rename.setdefault(ir.name, out_name or ir.name)
            elif out_name is not None:
                source = _shifted_int_column(ir, plan.input)
                if source is not None:
                    computed.append((source, out_name))
        # a dropped column stays as a hidden name (unique to this node, so
        # it cannot meet an output name): a projection may drop the join
        # keys a dependency chain runs through
        hidden = f"\0{id(plan)}:"

        def name(c: str) -> str:
            return rename.get(c, hidden + c)

        out = [
            (name(det), frozenset(name(d) for d in deps), guards)
            for det, deps, guards in inner
        ]
        # a column computed from one other column is determined by it
        # exactly (no guard needed)
        out.extend((name(src), frozenset({dst}), ()) for src, dst in computed)
        return out
    if isinstance(plan, Join):
        if plan.how != "inner":
            return None
        left = _fds(plan.left, candidates)
        right = _fds(plan.right, candidates)
        if left is None or right is None:
            return None
        lnames = set(plan.left.resolve_schema().names)
        rnames = set(plan.right.resolve_schema().names)
        merged = set(plan.on) if plan.on is not None else set()
        if (lnames & rnames) - merged:
            return None  # suffixed names: keep it simple
        out = left + right
        if plan.on is None and plan.left_on and plan.right_on:
            for lk, rk in zip(plan.left_on, plan.right_on, strict=True):
                out.append((lk, frozenset({rk}), ()))
                out.append((rk, frozenset({lk}), ()))
        return out
    return None


def _shifted_int_column(ir: IRNode, input_plan: LogicalPlan) -> str | None:
    """The column ``c`` of ``c + k``, ``k + c`` or ``c - k`` for an integer
    column and an integer literal (ClickBench q36 groups by ``ClientIP``,
    ``ClientIP - 1``, ...): determined by ``c`` and missing exactly where
    ``c`` is, so it drops the same rows from a group-by. None otherwise."""
    if not isinstance(ir, Call) or ir.function not in ("add", "subtract"):
        return None
    if len(ir.args) != 2 or ir.kwargs:
        return None
    left, right = ir.args
    if isinstance(left, FieldRef) and isinstance(right, IRLiteral):
        field, literal = left, right
    elif (
        ir.function == "add"
        and isinstance(left, IRLiteral)
        and isinstance(right, FieldRef)
    ):
        field, literal = right, left
    else:
        return None
    value = literal.value
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        return None
    schema = input_plan.resolve_schema()
    if field.name not in schema:
        return None
    dtype = schema[field.name]
    kind = dtype.numpy_dtype.kind if dtype.numpy_dtype is not None else None
    if kind not in ("i", "u"):
        return None
    return field.name


def _closure(det: str, fds: list[_FD]) -> tuple[set[str], list[tuple[DataFrame, str]]]:
    """Columns ``det`` determines, and the guards that relies on."""
    closure = {det}
    guards: list[tuple[DataFrame, str]] = []
    changed = True
    while changed:
        changed = False
        for d, deps, g in fds:
            if d in closure and not deps <= closure:
                closure |= deps
                guards.extend(g)
                changed = True
    return closure, guards


def _join_keys(plan: LogicalPlan, acc: set[str]) -> set[str]:
    if isinstance(plan, Join):
        for keys in (plan.on, plan.left_on, plan.right_on):
            acc.update(keys or ())
    for c in plan.children():
        _join_keys(c, acc)
    return acc


def dependent_group_keys(
    plan: LogicalPlan, group_names: list[str]
) -> tuple[tuple[str, ...], tuple[tuple[DataFrame, str], ...]] | None:
    """(dependent keys, guards) for grouping ``plan`` by ``group_names``:
    one key determines all the others. None when no such key is found."""
    if len(group_names) < 2 or len(set(group_names)) != len(group_names):
        return None
    candidates = set(group_names) | _join_keys(plan, set())
    fds = _fds(plan, candidates)
    if not fds:
        return None
    wanted = set(group_names)
    for det in group_names:
        closure, guards = _closure(det, fds)
        if not wanted <= closure:
            continue
        # drop guards the cover does not need (each costs a uniqueness
        # check, and a sampled "key" such as l_orderkey would fail it)
        for guard in list(dict.fromkeys((id(df), c) for df, c in guards)):
            trial = [fd for fd in fds if not any((id(d), c) == guard for d, c in fd[2])]
            t_closure, t_guards = _closure(det, trial)
            if wanted <= t_closure:
                fds, guards = trial, t_guards
        deps_out = tuple(c for c in group_names if c != det)
        unique_guards = tuple({(id(df), c): (df, c) for df, c in guards}.values())
        return deps_out, unique_guards
    return None
