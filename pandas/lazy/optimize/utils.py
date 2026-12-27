"""
Utility functions for query optimization.

This module provides helper functions for:
- Column reference analysis
- Expression substitution
- Output name extraction
- Lineage tracking for predicate pushdown
- Join column mapping analysis
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from pandas.lazy.expr_props import (
    child_nodes,
    with_child_nodes,
)
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
    IRNode,
    unaliased,
)
from pandas.lazy.naming import (
    extract_output_name,
    renamed_column,
)
from pandas.lazy.plan import Project

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
    )

    from pandas.lazy.expr import Expr
    from pandas.lazy.plan import (
        Join,
        LogicalPlan,
    )
    from pandas.lazy.types import Schema


# =============================================================================
# Column Reference Analysis
# =============================================================================


def get_referenced_columns(expr: Expr) -> set[str]:
    """
    Extract all column names referenced in an expression.

    Parameters
    ----------
    expr : Expr
        The expression to analyze. Must be an Expr object, not raw IRNode.

    Returns
    -------
    set[str]
        Set of column names referenced in the expression.

    Examples
    --------
    >>> from pandas.lazy import col
    >>> get_referenced_columns(col("a"))
    {'a'}
    >>> get_referenced_columns(col("a") + col("b"))
    {'a', 'b'}

    Raises
    ------
    TypeError
        If expr is not an Expr object.
    """
    if not hasattr(expr, "_ir"):
        raise TypeError(
            f"get_referenced_columns expects Expr, got {type(expr).__name__}. "
            "If you have an IRNode, wrap it with Expr() first or use "
            "collect_columns() directly."
        )

    columns: set[str] = set()
    pair = renamed_column(expr)
    if pair is not None:
        return {pair[1]}
    collect_columns(expr._ir, columns)
    return columns


def collect_columns(node: IRNode, columns: set[str]) -> None:
    """Add the columns ``node`` reads to ``columns`` (keyword values too:
    a window's keys, a case_when's pairs, any node in a dict or list)."""
    stack = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, FieldRef):
            columns.add(current.name)
            continue
        children = child_nodes(current)
        if children:
            stack.extend(children)


def counted_column(ir: IRNode) -> str | None:
    """The column of ``count(col)`` (aliased or not); None for anything
    else."""
    inner = ir.arg if isinstance(ir, Alias) else ir
    if (
        isinstance(inner, Call)
        and inner.function == "count"
        and not inner.kwargs
        and len(inner.args) == 1
        and isinstance(inner.args[0], FieldRef)
    ):
        return inner.args[0].name
    return None


def substitute_columns(node: IRNode, mapping: dict[str, str]) -> IRNode:
    """
    Rename column references in an expression tree.

    Parameters
    ----------
    node : IRNode
        The expression to transform.
    mapping : dict[str, str]
        Mapping from old column names to new column names.

    Returns
    -------
    IRNode
        New expression with column names substituted (``node`` itself when
        no name changes).
    """
    if isinstance(node, FieldRef):
        new_name = mapping.get(node.name, node.name)
        return FieldRef(new_name) if new_name != node.name else node
    return with_child_nodes(node, lambda child: substitute_columns(child, mapping))


def replace_columns(node: IRNode, by: Mapping[str, IRNode]) -> IRNode:
    """``node`` with expressions in place of the columns that ``by`` names."""
    if isinstance(node, FieldRef):
        return by.get(node.name, node)
    return with_child_nodes(node, lambda child: replace_columns(child, by))


# =============================================================================
# Lineage Tracking (for predicate pushdown)
# =============================================================================


def build_project_lineage(project: Project) -> dict[str, IRNode]:
    """
    Build mapping from output column names to their source expressions.

    This is used for predicate pushdown to determine if a column is:
    - A pass-through column (FieldRef with same name)
    - A renamed column (FieldRef with different name via Alias)
    - A computed column (any other expression)

    Parameters
    ----------
    project : Project
        The Project node to analyze.

    Returns
    -------
    dict[str, IRNode]
        Mapping from output column name to source expression.
        The source expression has Alias unwrapped.
    """
    lineage: dict[str, IRNode] = {}
    for expr in project.exprs:
        lineage[extract_output_name(expr._ir)] = unaliased(expr._ir)
    return lineage


def get_source_column_name(lineage: dict[str, IRNode], col_name: str) -> str | None:
    """
    Get the source column name for a column that is pass-through or renamed.

    Parameters
    ----------
    lineage : dict[str, IRNode]
        Lineage mapping from build_project_lineage.
    col_name : str
        Output column name to trace.

    Returns
    -------
    str or None
        The source column name if the column is pass-through or a simple rename,
        None if the column is computed or doesn't exist.
    """
    if col_name not in lineage:
        return None

    source = lineage[col_name]
    if isinstance(source, FieldRef):
        return source.name
    return None


def is_pass_through_column(lineage: dict[str, IRNode], col_name: str) -> bool:
    """
    Check if a column is a pass-through (unchanged from input).

    A column is pass-through if:
    - It's in the lineage
    - Its source is a FieldRef with the same name

    Parameters
    ----------
    lineage : dict[str, IRNode]
        Lineage mapping from build_project_lineage.
    col_name : str
        Column name to check.

    Returns
    -------
    bool
        True if the column is pass-through.
    """
    if col_name not in lineage:
        return False
    source = lineage[col_name]
    return isinstance(source, FieldRef) and source.name == col_name


def can_push_predicate_through_project(
    predicate_cols: set[str],
    lineage: dict[str, IRNode],
) -> tuple[bool, dict[str, str]]:
    """
    Determine if a predicate can be pushed through a Project.

    A predicate can be pushed if ALL referenced columns are either:
    - Pass-through columns (same name in input)
    - Simple renames (FieldRef with different name)

    Parameters
    ----------
    predicate_cols : set[str]
        Column names referenced in the predicate.
    lineage : dict[str, IRNode]
        Lineage mapping from build_project_lineage.

    Returns
    -------
    tuple[bool, dict[str, str]]
        (can_push, column_mapping)
        - can_push: True if predicate can be pushed
        - column_mapping: Mapping from predicate column names to input column names
    """
    column_mapping: dict[str, str] = {}

    for col in predicate_cols:
        source_name = get_source_column_name(lineage, col)
        if source_name is None:
            # Column is computed, cannot push
            return False, {}
        column_mapping[col] = source_name

    return True, column_mapping


def rewrite_predicate_through_project(
    predicate_ir: IRNode,
    lineage: dict[str, IRNode],
    max_complexity: int = 20,
) -> IRNode | None:
    """
    Rewrite a predicate by substituting computed column references.

    This enables pushing predicates through Projects even when columns are computed.
    For example:
        Project: a_plus_b = col("a") + col("b")
        Filter: a_plus_b > 10
    Becomes:
        Filter: col("a") + col("b") > 10
        Project: a_plus_b = col("a") + col("b")

    Parameters
    ----------
    predicate_ir : IRNode
        The predicate to rewrite.
    lineage : dict[str, IRNode]
        Lineage mapping from build_project_lineage.
    max_complexity : int, default 20
        Maximum number of nodes in the rewritten predicate.
        This prevents expression blowup.

    Returns
    -------
    IRNode or None
        The rewritten predicate, or None if:
        - Complexity exceeds limit
        - Column references an aggregate or window function
        - Any other reason rewriting isn't safe
    """
    # Count the complexity (number of nodes)
    complexity = [0]  # Use list for mutable counter in nested function

    class _Declined(Exception):
        pass

    def count(node: IRNode) -> None:
        complexity[0] += 1
        if complexity[0] > max_complexity:
            raise _Declined
        for child in child_nodes(node) or ():
            count(child)

    def rewrite_node(node: IRNode) -> IRNode:
        if isinstance(node, FieldRef):
            source_expr = lineage.get(node.name, node)
            # Don't substitute aggregates or complex functions
            if _contains_aggregate(source_expr):
                raise _Declined
            # (as it is: its names are those of the input, also one that another
            # column of the projection has)
            count(source_expr)
            return source_expr
        complexity[0] += 1
        if complexity[0] > max_complexity:
            raise _Declined
        if isinstance(node, Call) and node.is_aggregate:
            # Don't rewrite through aggregates
            raise _Declined
        # every operand, keyword ones too (a case_when's cases and
        # otherwise, a window's keys)
        return with_child_nodes(node, rewrite_node)

    try:
        return rewrite_node(predicate_ir)
    except _Declined:
        return None


def _contains_aggregate(node: IRNode) -> bool:
    """Check if an IR node contains any aggregate functions."""
    if isinstance(node, Call) and node.is_aggregate:
        return True
    return any(_contains_aggregate(child) for child in child_nodes(node) or ())


# =============================================================================
# Join Column Mapping (for predicate pushdown through joins)
# =============================================================================


@dataclass
class JoinColumnMapping:
    """
    Tracks where columns in a Join output come from.

    Used by optimizer to:
    - Push predicates to correct side
    - Prune columns from correct input
    """

    left_columns: dict[str, str]  # output_name -> left_input_name
    right_columns: dict[str, str]  # output_name -> right_input_name
    join_columns: set[str]  # columns used for join (appear once)


def build_join_column_mapping(join: Join) -> JoinColumnMapping:
    """The mapping from join output columns to their source (not to be changed: it
    is kept with the join)."""
    left_schema = join.left.resolve_schema()
    right_schema = join.right.resolve_schema()
    known = join._cached_origins
    if known is not None and known[0] is left_schema and known[1] is right_schema:
        return known[2]
    mapping = _origins(join, left_schema, right_schema)
    join._cached_origins = left_schema, right_schema, mapping
    return mapping


def _origins(
    join: Join, left_schema: Schema, right_schema: Schema
) -> JoinColumnMapping:
    from pandas.lazy.plan import join_merged_keys

    left_cols: dict[str, str] = {}
    right_cols: dict[str, str] = {}
    join_cols = set(join_merged_keys(join))
    if join.how in ("semi", "anti"):
        # the rows of the left side as they are
        return JoinColumnMapping({n: n for n in left_schema.names}, {}, join_cols)

    # Map left columns
    for name in left_schema.names:
        if name in right_schema and name not in join_cols:
            # Overlapping -> gets suffix
            output_name = name + join.suffix[0]
        else:
            output_name = name
        left_cols[output_name] = name

    # Map right columns
    for name in right_schema.names:
        if name in join_cols:
            continue  # Skip, already from left
        if name in left_schema:
            output_name = name + join.suffix[1]
        else:
            output_name = name
        right_cols[output_name] = name

    return JoinColumnMapping(left_cols, right_cols, join_cols)


def can_push_predicate_through_join(
    predicate_cols: set[str],
    join_mapping: JoinColumnMapping,
    join_how: str = "inner",
) -> tuple[bool, bool, set[str], set[str]]:
    """
    Determine if/how predicate can be pushed through join.

    Parameters
    ----------
    predicate_cols : set[str]
        Column names referenced in the predicate.
    join_mapping : JoinColumnMapping
        Column mapping from build_join_column_mapping.
    join_how : str, default "inner"
        The join type: "inner", "left", "right", "outer", "cross".

    Returns
    -------
    tuple[bool, bool, set[str], set[str]]
        (can_push_left, can_push_right, left_cols, right_cols)

    Join-Type Aware Rules:
    ----------------------
    The key insight is that outer joins produce NULL values for non-matching
    rows on the "extended" side. Pushing a null-rejecting predicate (like
    `col > 0`) to that side before the join changes semantics.

    - inner: Can push to either side if predicate references only that side
    - left: Can push predicates referencing ONLY left columns
             (right side is null-extended, pushing there changes semantics)
    - right: Can push predicates referencing ONLY right columns
             (left side is null-extended, pushing there changes semantics)
    - outer/full: Cannot push to either side (both are null-extended)
    - cross: Can push to either side (no null extension)

    Example of why this matters:
        SELECT * FROM left LEFT JOIN right ON ...
        WHERE right.col > 0

    If we push `right.col > 0` into right before the join, we filter out rows
    that would have matched. But after a LEFT JOIN, unmatched left rows have
    NULL for right.col, so `right.col > 0` is False and those rows are
    filtered out post-join. This effectively converts it to an inner-like join.
    The semantics are different!

    Conservative MVP: We don't analyze if predicates are null-rejecting vs
    null-accepting (e.g., IS NULL, COALESCE). We assume all predicates are
    null-rejecting and use the safe rules above.
    """
    left_refs: set[str] = set()
    right_refs: set[str] = set()

    for col in predicate_cols:
        if col in join_mapping.join_columns:
            # Join column exists in both - can push to either
            left_refs.add(col)
            right_refs.add(col)
        elif col in join_mapping.left_columns:
            left_refs.add(join_mapping.left_columns[col])
        elif col in join_mapping.right_columns:
            right_refs.add(join_mapping.right_columns[col])
        else:
            # Column doesn't exist in join output
            return (False, False, set(), set())

    # Determine which columns come from which side (excluding join columns)
    has_left_only = len(left_refs - join_mapping.join_columns) > 0
    has_right_only = len(right_refs - join_mapping.join_columns) > 0

    # Check if predicate uses only columns from one side
    only_left_cols = not has_right_only
    only_right_cols = not has_left_only

    # Apply join-type aware rules
    can_push_left = False
    can_push_right = False

    if join_how == "inner":
        # Inner join: can push to either side if predicate references only that side
        can_push_left = only_left_cols
        can_push_right = only_right_cols

    elif join_how in ("left", "semi", "anti"):
        # Left join: only push predicates on left columns (a semi or anti join
        # gives rows of the left side)
        # Right side is null-extended, so pushing there changes semantics
        can_push_left = only_left_cols
        can_push_right = False

    elif join_how == "right":
        # Right join: only push predicates on right columns
        # Left side is null-extended, so pushing there changes semantics
        can_push_left = False
        can_push_right = only_right_cols

    elif join_how in ("outer", "full"):
        # Outer/full join: cannot push to either side
        # Both sides are null-extended
        can_push_left = False
        can_push_right = False

    elif join_how == "cross":
        # Cross join: can push to either side (no null extension)
        can_push_left = only_left_cols
        can_push_right = only_right_cols

    else:
        # Unknown join type - be conservative
        can_push_left = False
        can_push_right = False

    return (can_push_left, can_push_right, left_refs, right_refs)


def is_plain_int_key(plan: LogicalPlan, name: str) -> bool:
    """Is column ``name`` of ``plan`` a non-nullable NumPy integer: a key
    the integer join and group-by kernels take as it is?"""
    dt = plan.resolve_schema().fields.get(name)
    return (
        dt is not None
        and dt.arrow_type is None
        and not dt.nullable
        and dt.numpy_dtype is not None
        and np.dtype(dt.numpy_dtype).kind in "iu"
        and not plan.may_hide_missing()
    )


def rewritten(
    exprs: tuple[Expr, ...], rewrite: Callable[[Expr], Expr]
) -> tuple[Expr, ...]:
    """``rewrite`` of each expression; ``exprs`` itself if it changes none of them
    (it gives the same object back then: ``==`` of two expressions is a comparison
    of columns)."""
    new = tuple(map(rewrite, exprs))
    for a, b in zip(new, exprs, strict=True):
        if a is not b:
            return new
    return exprs


def sources_of_columns(plan: LogicalPlan) -> dict[str, str] | None:
    """The column that each output of a Project holds, if it only selects and renames
    columns; None for others."""
    if not isinstance(plan, Project):
        return None
    pairs = [renamed_column(e) for e in plan.exprs]
    if any(pair is None or "*" in pair for pair in pairs):
        return None
    return dict(pair for pair in pairs if pair is not None)


def reads_no_star(exprs: tuple[Expr, ...]) -> bool:
    """No entry of ``exprs`` reads every column (``*``), which would see
    the columns an inner selection dropped."""
    return not any("*" in get_referenced_columns(e) for e in exprs)
