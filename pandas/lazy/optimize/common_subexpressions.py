"""Optimizer pass: an expression that a projection has twice is computed once."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)

from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import child_nodes
from pandas.lazy.ir import (
    Alias,
    Call,
    Cast,
    FieldRef,
    IRNode,
    Literal,
    unaliased,
)
from pandas.lazy.naming import renamed_column
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.plan import (
    LogicalPlan,
    Project,
    with_fields,
)

if TYPE_CHECKING:
    from collections.abc import Set as AbstractSet


# Volatile functions that should never be CSE'd because they may return
# different values each time they're called, even with the same inputs.
VOLATILE_FUNCTIONS = frozenset(
    {
        "row_index",  # Returns position, changes per row
        "row_number",  # Window function, context-dependent
        "random",  # Non-deterministic
        "now",  # Time-dependent
        "today",  # Date-dependent
        "uuid",  # Unique per call
    }
)


def _is_volatile(ir: IRNode) -> bool:
    """
    Check if an IR node contains any volatile (non-deterministic) functions.

    Volatile functions should never be CSE'd because they may return different
    values each time they're called.
    """
    if isinstance(ir, Call) and ir.function in VOLATILE_FUNCTIONS:
        return True
    # every operand, keyword ones too (a case_when's branches)
    return any(_is_volatile(child) for child in child_nodes(ir) or ())


class CommonSubexpressionElimination(PlanVisitor):
    """
    Identify and eliminate common subexpressions.

    When the same expression appears multiple times in a Project node,
    we can compute it once and reuse the result.

    Implementation uses a two-stage projection pattern:
        Stage 1: Project(input, cse_defs + passthrough_cols_needed_for_final)
        Stage 2: Project(stage1, original_exprs_rewritten_to_use_cse_refs)

    This ensures that internal __cse_* columns never leak to user-visible output.

    Volatile functions (row_index, random, now, etc.) are excluded from CSE
    because they may return different values each time they're called.

    Note: This is a simplified CSE that works within a single Project node.
    A more sophisticated version could track expressions across nodes.
    """

    def __init__(self) -> None:
        self._cse_counter = 0

    def _next_cse_name(self, reserved: AbstractSet[str] = frozenset()) -> str:
        """Generate a CSE temp column name not present in ``reserved``.

        Without the reserved check a ``__cse_N`` name can collide with an
        existing user column that is passed through stage 1, so the CSE ref
        would resolve to the user's column instead of the computed value.
        """
        while True:
            name = f"__cse_{self._cse_counter}"
            self._cse_counter += 1
            if name not in reserved:
                return name

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        self._cse_counter = 0  # Reset counter for each optimization run
        return super().optimize(plan)

    def visit_project(self, plan: Project) -> LogicalPlan:
        new_input = self.visit(plan.input)
        result = self._eliminate_cse_in_project(new_input, plan.exprs)
        if result is not None:
            return result
        return with_fields(plan, input=new_input)

    def _eliminate_cse_in_project(
        self, input_plan: LogicalPlan, exprs: tuple[Expr, ...]
    ) -> LogicalPlan | None:
        """
        Find and eliminate common subexpressions using two-stage projection.

        Returns a new plan if CSE was applied, or None if no CSE was found.

        Two-stage approach:
        1. Stage 1: Compute CSE values + passthrough columns needed by final exprs
        2. Stage 2: Project the final user-visible columns using CSE refs

        This ensures __cse_* columns are internal and never leak to output.
        """
        if sum(renamed_column(expr) is None for expr in exprs) < 2:
            return None

        # Build a map of IR node fingerprints to their occurrences
        ir_to_exprs: dict[str, list[tuple[int, Expr, IRNode]]] = {}

        for i, expr in enumerate(exprs):
            core_ir = unaliased(expr._ir)

            # Only consider non-trivial expressions
            if isinstance(core_ir, (FieldRef, Literal)):
                continue

            # Skip volatile functions - they must not be CSE'd
            if _is_volatile(core_ir):
                continue

            fingerprint = self._fingerprint_ir(core_ir)
            if fingerprint not in ir_to_exprs:
                ir_to_exprs[fingerprint] = []
            ir_to_exprs[fingerprint].append((i, expr, core_ir))

        # Find duplicates (expressions that appear more than once)
        duplicates = {
            fp: occurrences
            for fp, occurrences in ir_to_exprs.items()
            if len(occurrences) > 1
        }

        if not duplicates:
            return None

        # Build CSE definitions and track which columns from input we need
        cse_defs: list[Expr] = []  # __cse_N = expr definitions
        cse_mapping: dict[str, str] = {}  # fingerprint -> __cse_N name
        input_cols_needed: set[str] = set()

        reserved = set(input_plan.resolve_schema().names)
        for fingerprint, occurrences in duplicates.items():
            cse_name = self._next_cse_name(reserved)
            cse_mapping[fingerprint] = cse_name

            # Use the core IR from the first occurrence
            _, _, core_ir = occurrences[0]
            cse_def = Expr(Alias(core_ir, cse_name))
            cse_defs.append(cse_def)

            # Track input columns needed by this CSE expression
            input_cols_needed |= get_referenced_columns(cse_def)

        # Build the final (Stage 2) expressions by rewriting CSE occurrences
        final_exprs: list[Expr] = []
        for i, expr in enumerate(exprs):
            ir = expr._ir
            if isinstance(ir, Alias):
                core_ir = ir.arg
                output_name = ir.name
            else:
                core_ir = ir
                output_name = None

            # Check if this expression matches a CSE'd subexpression
            if not isinstance(core_ir, (FieldRef, Literal)) and not _is_volatile(
                core_ir
            ):
                fingerprint = self._fingerprint_ir(core_ir)
                if fingerprint in cse_mapping:
                    cse_name = cse_mapping[fingerprint]
                    if output_name is not None:
                        # Preserve the original alias: __cse_N -> original_name
                        final_exprs.append(Expr(Alias(FieldRef(cse_name), output_name)))
                    else:
                        # No alias, just reference the CSE column
                        final_exprs.append(Expr(FieldRef(cse_name)))
                    continue

            # Not a CSE'd expression - keep original and track its input deps
            final_exprs.append(expr)
            input_cols_needed |= get_referenced_columns(expr)

        # Stage 1: Compute CSE values + passthrough columns needed by final
        # We need to pass through input columns that final_exprs reference
        stage1_exprs: list[Expr] = list(cse_defs)

        # Add passthrough columns for non-CSE expressions in final
        input_schema = input_plan.resolve_schema()
        stage1_exprs.extend(
            Expr(FieldRef(col_name))
            for col_name in sorted(input_cols_needed)
            if col_name in input_schema
        )

        stage1 = Project(input_plan, tuple(stage1_exprs))

        # Stage 2: Project final user-visible columns
        stage2 = Project(stage1, tuple(final_exprs))

        return stage2

    def _fingerprint_ir(self, ir: IRNode) -> str:
        """Create a fingerprint string for an IR node."""
        if isinstance(ir, FieldRef):
            return f"FieldRef({ir.name})"
        elif isinstance(ir, Literal):
            return f"Literal({ir.value!r})"
        elif isinstance(ir, Alias):
            return f"Alias({self._fingerprint_ir(ir.arg)},{ir.name})"
        elif isinstance(ir, Call):
            args_fp = ",".join(self._fingerprint_ir(a) for a in ir.args)
            # kwargs must be part of the fingerprint: case_when carries its
            # branches (cases/otherwise) entirely in kwargs with empty args, so
            # ignoring kwargs makes two different case_when expressions collide
            # and CSE wrongly merges them. is_aggregate likewise distinguishes
            # e.g. sum(x) from x.
            kwargs_fp = ",".join(
                f"{k}={self._fingerprint_value(ir.kwargs[k])}"
                for k in sorted(ir.kwargs)
            )
            return (
                f"Call({ir.function},[{args_fp}],{{{kwargs_fp}}},agg={ir.is_aggregate})"
            )
        elif isinstance(ir, Cast):
            return f"Cast({self._fingerprint_ir(ir.arg)},{ir.target_dtype},{ir.rounds})"
        else:
            return repr(ir)

    def _fingerprint_value(self, value: Any) -> str:
        """Fingerprint a kwargs value, which may be an IR node, a (nested)
        tuple/list of values, or a plain Python value."""
        if isinstance(value, IRNode):
            return self._fingerprint_ir(value)
        if isinstance(value, (tuple, list)):
            return "(" + ",".join(self._fingerprint_value(v) for v in value) + ")"
        return repr(value)
