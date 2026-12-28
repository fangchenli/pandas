"""Optimizer pass: shorter expressions with the same values."""

from __future__ import annotations

import dataclasses
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import pyarrow as pa

from pandas.lazy.ir import (
    Alias,
    Call,
    Cast,
    FieldRef,
    IRNode,
    Literal,
)
from pandas.lazy.optimize.base import ExpressionPass
from pandas.lazy.type_inference import (
    infer_expr_dtype,
    may_miss_by_value,
)

if TYPE_CHECKING:
    from pandas.lazy.plan import LogicalPlan
    from pandas.lazy.types import Schema


class ExpressionSimplification(ExpressionPass):
    """
    Simplify algebraic expressions to reduce runtime computation.

    Every rewrite below is applied only when the result keeps the original
    expression's dtype (``int / 1`` is float, ``bool + 0`` is int, an Arrow
    ``int8 * 1`` is int64), see ``_keeps_dtype``.

    Identity-with-Literal Transformations:
        x * 1 -> x           x / 1 -> x
        x + 0 -> x           x - 0 -> x
        x ** 1 -> x          x ** 0 -> 1
        (x * 0 -> 0 is never applied: NaN * 0 is NaN.)

    Logical Transformations (always safe with boolean literals):
        x & True -> x        x & False -> False
        x | False -> x       x | True -> True
        !!x -> x             --x -> x (double negation)

    De Morgan's Laws:
        !(a & b) -> !a | !b
        !(a | b) -> !a & !b

    Self-referential Transformations (only for non-nullable integer types):
        x - x -> 0           (safe for non-nullable integers, no NaN)
        x == x -> True       (safe for non-nullable integers)
        x != x -> False      (safe for non-nullable integers)
        x < x -> False       (safe for non-nullable integers)
        x > x -> False       (safe for non-nullable integers)
        x <= x -> True       (safe for non-nullable integers)
        x >= x -> True       (safe for non-nullable integers)
        x & x -> x           (safe for non-nullable booleans)
        x | x -> x           (safe for non-nullable booleans)

    Note: Self-referential patterns are NOT safe for:
        - Floating-point types (NaN behavior)
        - Nullable types (pd.NA behavior)
        - x / x (even integers: 0/0 is undefined)

    This pass complements ConstantFolding, which only handles
    expressions where ALL operands are constants.
    """

    def __init__(self) -> None:
        self._current_schema: Schema | None = None
        self._plan: LogicalPlan | None = None

    def optimize(self, plan: LogicalPlan) -> LogicalPlan:
        self._plan = plan
        return super().optimize(plan)

    def reads(self, source: LogicalPlan) -> None:
        self._current_schema = source.resolve_schema()

    def rewrite_ir(self, node: IRNode) -> IRNode:
        """Recursively simplify an IR node."""
        if isinstance(node, (Literal, FieldRef)):
            return node

        elif isinstance(node, Alias):
            new_arg = self.rewrite_ir(node.arg)
            if new_arg is not node.arg:
                return Alias(new_arg, node.name)
            return node

        elif isinstance(node, Cast):
            new_arg = self.rewrite_ir(node.arg)
            if new_arg is not node.arg:
                return dataclasses.replace(node, arg=new_arg)
            return node

        elif isinstance(node, Call):
            # First, simplify children
            new_args = tuple(self.rewrite_ir(arg) for arg in node.args)

            if new_args != node.args:
                node = Call(node.function, new_args, node.kwargs, node.is_aggregate)

            comparisons = self._between_as_comparisons(node)
            if comparisons is not None and self._keeps_dtype(node, comparisons):
                return comparisons

            # Try algebraic simplification
            simplified = self._simplify_call(node.function, new_args, node.kwargs)
            # The unary rewrites (double negation, De Morgan) keep the dtype by
            # construction; a binary identity can change it.
            if simplified is not None and (
                len(new_args) != 2 or self._keeps_dtype(node, simplified)
            ):
                return simplified
            return node

        return node

    _BETWEEN = {
        "both": ("greater_equal", "less_equal"),
        "neither": ("greater", "less"),
        "left": ("greater_equal", "less"),
        "right": ("greater", "less_equal"),
    }

    def _between_as_comparisons(self, node: Call) -> IRNode | None:
        """``x.between(a, b)`` of a number column and number bounds as the
        two comparisons it is (eager computes it so). The filter kernels
        know comparisons (a range test over 6M rows: 3 ms against 18 for
        the ``between`` kernel)."""
        if node.function != "between" or len(node.args) != 1:
            return None
        (arg,) = node.args
        kwargs = node.kwargs
        tests = self._BETWEEN.get(kwargs.get("inclusive", "both"))
        bounds = (kwargs.get("left"), kwargs.get("right"))
        if (
            tests is None
            or not isinstance(arg, FieldRef)
            or not all(
                isinstance(b, (int, float, np.integer, np.floating))
                and not isinstance(b, (bool, np.bool_))
                for b in bounds
            )
            or not self._is_plain_number(arg)
        ):
            return None
        low = Call(tests[0], (arg, Literal(bounds[0])), {})
        high = Call(tests[1], (arg, Literal(bounds[1])), {})
        return Call("and_", (low, high), {})

    def _keeps_dtype(self, original: Call, replacement: IRNode) -> bool:
        """True if ``replacement`` is typed as ``original`` is.

        The identities are only value identities: ``int / 1`` is float,
        ``bool + 0`` is int, ``int8[pyarrow] * 1`` is ``int64[pyarrow]`` and
        ``float ** 0`` is float, so each rewrite must keep the call's dtype.
        Nullability only matters where it selects the storage (masked
        ints and bools); a float or datetime column stores its nulls as
        NaN/NaT either way.
        """
        if self._current_schema is None:
            return False
        try:
            before = infer_expr_dtype(original, self._current_schema)
            after = infer_expr_dtype(replacement, self._current_schema)
        except (KeyError, TypeError, ValueError):
            return False
        if before == after:
            return True
        np_dtype = before.numpy_dtype
        return (
            before.arrow_type is None
            and np_dtype is not None
            and np_dtype.kind in "fmMO"
            and dataclasses.replace(before, nullable=False)
            == dataclasses.replace(after, nullable=False)
        )

    def _is_plain_number(self, node: IRNode) -> bool:
        """Whether ``node`` is known to be an integer or float column (not
        a boolean, a datetime, a timedelta or text)."""
        if self._current_schema is None:
            return False
        try:
            dtype = infer_expr_dtype(node, self._current_schema)
        except (KeyError, TypeError, ValueError):
            return False
        if dtype.arrow_type is not None:
            return pa.types.is_integer(dtype.arrow_type) or pa.types.is_floating(
                dtype.arrow_type
            )
        return dtype.numpy_dtype is not None and np.dtype(dtype.numpy_dtype).kind in (
            "iuf"
        )

    def _simplify_call(
        self, function: str, args: tuple[IRNode, ...], kwargs: dict[Any, Any]
    ) -> IRNode | None:
        """Try to simplify a function call algebraically."""
        if len(args) != 2:
            # Also handle unary simplifications
            if len(args) == 1:
                return self._simplify_unary(function, args[0])
            return None

        left, right = args

        # Check for self-referential patterns (x op x)
        # Only safe for non-nullable, non-floating-point types
        if self._ir_equal(left, right):
            result = self._simplify_self_op(function, left)
            if result is not None:
                return result

        # Check for identity patterns with literals
        left_is_lit = isinstance(left, Literal)
        right_is_lit = isinstance(right, Literal)

        if not (left_is_lit or right_is_lit):
            return None

        if function in ("multiply", "divide", "add", "subtract", "power"):
            # ``x * 1`` is ``x`` for a number only: eager refuses a datetime
            # times 1, and ``True`` is not the number 1 to a timedelta
            literal, other = (left, right) if left_is_lit else (right, left)
            value = literal.value if isinstance(literal, Literal) else None
            if isinstance(value, (bool, np.bool_)) or not (
                isinstance(other, Literal) or self._is_plain_number(other)
            ):
                return None

        # Multiplication simplifications. Note: x * 0 -> 0 is intentionally NOT
        # applied — it is unsafe for floating/nullable columns, where
        # NaN * 0 == NaN and inf * 0 == NaN (and NA * 0 == NA), not 0.
        if function == "multiply":
            if isinstance(right, Literal):
                if right.value == 1:
                    return left  # x * 1 -> x
            if isinstance(left, Literal):
                if left.value == 1:
                    return right  # 1 * x -> x

        # Division simplifications
        elif function == "divide":
            if isinstance(right, Literal) and right.value == 1:
                return left  # x / 1 -> x

        # Addition simplifications
        elif function == "add":
            if isinstance(right, Literal) and right.value == 0:
                return left  # x + 0 -> x
            if isinstance(left, Literal) and left.value == 0:
                return right  # 0 + x -> x

        # Subtraction simplifications
        elif function == "subtract":
            if isinstance(right, Literal) and right.value == 0:
                return left  # x - 0 -> x

        # Power simplifications
        elif function == "power":
            if isinstance(right, Literal):
                if right.value == 1:
                    return left  # x ** 1 -> x
                if right.value == 0:
                    return Literal(1)  # x ** 0 -> 1

        # Logical AND simplifications
        elif function == "and_":
            if isinstance(right, Literal):
                if right.value is True:
                    return left  # x & True -> x
                if right.value is False:
                    return Literal(False)  # x & False -> False
            if isinstance(left, Literal):
                if left.value is True:
                    return right  # True & x -> x
                if left.value is False:
                    return Literal(False)  # False & x -> False

        # Logical OR simplifications
        elif function == "or_":
            if isinstance(right, Literal):
                if right.value is False:
                    return left  # x | False -> x
                if right.value is True:
                    return Literal(True)  # x | True -> True
            if isinstance(left, Literal):
                if left.value is False:
                    return right  # False | x -> x
                if left.value is True:
                    return Literal(True)  # True | x -> True

        return None

    def _simplify_unary(self, function: str, arg: IRNode) -> IRNode | None:
        """Simplify unary operations."""
        # Double negation elimination: !!x -> x
        if function == "invert":
            if (
                isinstance(arg, Call)
                and arg.function == "invert"
                and len(arg.args) == 1
            ):
                return arg.args[0]

            # De Morgan's Laws: !(a & b) -> !a | !b, !(a | b) -> !a & !b
            if isinstance(arg, Call) and len(arg.args) == 2:
                if arg.function == "and_":
                    # !(a & b) -> !a | !b
                    left_inverted = Call("invert", (arg.args[0],))
                    right_inverted = Call("invert", (arg.args[1],))
                    return Call("or_", (left_inverted, right_inverted))
                elif arg.function == "or_":
                    # !(a | b) -> !a & !b
                    left_inverted = Call("invert", (arg.args[0],))
                    right_inverted = Call("invert", (arg.args[1],))
                    return Call("and_", (left_inverted, right_inverted))

        # Double negate elimination: --x -> x
        elif function == "negate":
            if (
                isinstance(arg, Call)
                and arg.function == "negate"
                and len(arg.args) == 1
            ):
                return arg.args[0]

        return None

    def _simplify_self_op(self, function: str, operand: IRNode) -> IRNode | None:
        """
        Simplify operations where both operands are the same (x op x).

        SAFETY: Only applies to non-nullable, non-floating-point types.
        This is critical because:
            - NaN - NaN = NaN (not 0)
            - NaN / NaN = NaN (not 1)
            - NaN == NaN = False (not True)
            - pd.NA has similar 3-valued logic issues

        Patterns (when safe):
            x - x -> 0           (NOT x / x, since 0/0 is undefined)
            x == x -> True
            x != x -> False
            x < x -> False
            x > x -> False
            x <= x -> True
            x >= x -> True
            x & x -> x           (boolean idempotence)
            x | x -> x           (boolean idempotence)
        """
        # Check if the operand type is safe for self-referential optimization
        if not self._is_safe_for_self_op(operand, function):
            return None

        # Arithmetic self-cancellation (NOT division - 0/0 is undefined)
        if function == "subtract":
            return Literal(0)  # x - x -> 0

        # Comparison tautologies/contradictions
        elif function == "equal":
            return Literal(True)  # x == x -> True

        elif function == "not_equal":
            return Literal(False)  # x != x -> False

        elif function == "less":
            return Literal(False)  # x < x -> False

        elif function == "greater":
            return Literal(False)  # x > x -> False

        elif function == "less_equal":
            return Literal(True)  # x <= x -> True

        elif function == "greater_equal":
            return Literal(True)  # x >= x -> True

        # Logical idempotence (for non-nullable booleans)
        elif function == "and_":
            return operand  # x & x -> x

        elif function == "or_":
            return operand  # x | x -> x

        return None

    def _is_safe_for_self_op(self, node: IRNode, function: str) -> bool:
        """
        Check if a node's dtype is safe for self-referential optimization.

        Safe types are:
        - Non-nullable integer types (no NaN, no pd.NA)
        - Non-nullable boolean types (for logical operations)

        Unsafe types are:
        - Floating-point types (can have NaN)
        - Nullable types (can have pd.NA)
        - String types (comparison semantics may vary)
        - Object types (unknown behavior)
        """

        # Need schema context to determine dtype
        if self._current_schema is None or self._plan is None:
            return False
        if self._plan.may_hide_missing():
            return False
        if may_miss_by_value(node, self._current_schema):
            return False

        try:
            dtype = infer_expr_dtype(node, self._current_schema)
        except (KeyError, TypeError):
            # Cannot determine dtype - not safe
            return False

        # Reject nullable types
        if dtype.nullable:
            return False

        # For logical operations, require boolean type
        if function in {"and_", "or_"}:
            return dtype.is_boolean()

        # For arithmetic/comparison operations, require non-float numeric
        if dtype.is_numeric() and dtype.numpy_dtype is not None:
            # Only allow integer types (no NaN possible)
            return np.issubdtype(dtype.numpy_dtype, np.integer)

        return False

    def _ir_equal(self, a: IRNode, b: IRNode) -> bool:
        """
        Check if two IR nodes are structurally equal.

        This is a conservative equality check that returns True only when
        the nodes are guaranteed to produce the same result.
        """
        if type(a) is not type(b):
            return False

        if isinstance(a, Literal) and isinstance(b, Literal):
            return a.value == b.value

        elif isinstance(a, FieldRef) and isinstance(b, FieldRef):
            return a.name == b.name

        elif isinstance(a, Alias) and isinstance(b, Alias):
            return a.name == b.name and self._ir_equal(a.arg, b.arg)

        elif isinstance(a, Cast) and isinstance(b, Cast):
            same = a.target_dtype == b.target_dtype and a.rounds == b.rounds
            return same and self._ir_equal(a.arg, b.arg)

        elif isinstance(a, Call) and isinstance(b, Call):
            if (
                a.function != b.function
                or len(a.args) != len(b.args)
                or a.kwargs != b.kwargs
            ):
                return False
            return all(
                self._ir_equal(aa, bb) for aa, bb in zip(a.args, b.args, strict=True)
            )

        return False
