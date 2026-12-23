"""
NumExpr expression fusion for lazy pandas.

JIT-compiles arithmetic expressions for significant speedups on large arrays.

Benefits:
- Multi-threaded execution (uses all CPU cores)
- Reduced memory bandwidth (fused operations avoid intermediate arrays)
- Cache-friendly computation
- 2-10x speedup for complex arithmetic expressions

Supported ops: +, -, *, /, **, ==, !=, <, <=, >, >=, &, |, ~
NOT supported: //, % (use numpy for these)

Usage
-----
    from pandas.lazy.backends.numexpr_fusion import can_fuse_expression, fuse_expression

    if can_fuse_expression(ir_node):
        result = fuse_expression(ir_node, arrays)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pandas.lazy.ir import Alias, Call, FieldRef, Literal

if TYPE_CHECKING:
    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.ir import IRNode


# Minimum array size for NumExpr to be beneficial (default value)
# Below this threshold, NumPy is faster due to numexpr overhead.
# Overridable via the ``compute.lazy.numexpr_min_elements`` option.
MIN_ELEMENTS_FOR_NUMEXPR = 100_000
# Above this size memory bandwidth dominates and fusion helps more.
LARGE_ARRAY_FOR_NUMEXPR = 1_000_000


def get_numexpr_min_elements() -> int:
    """The ``compute.lazy.numexpr_min_elements`` option."""
    from pandas._config import get_option

    return int(get_option("compute.lazy.numexpr_min_elements"))


# NumPy dtypes supported by NumExpr
NUMEXPR_SUPPORTED_DTYPES = frozenset(
    {
        # Only the types whose results numexpr computes as NumPy does.
        # numexpr has its own promotion rules: a float literal is a double
        # (a float32 column compared with 0.1 was compared in float64, where
        # NumPy compares in float32), uint32 / uint64 arithmetic comes out
        # int64, int32 + float32 is float64, and int8 / int16 / uint8 /
        # uint16 are upcast to int32 (no wraparound). Measured against NumPy
        # over every pair of these types and literals.
        "int64",
        "float64",
        "bool",
    }
)

_INT64 = np.iinfo(np.int64)

# IR function names that can be fused with NumExpr
FUSEABLE_OPS = frozenset(
    {
        # Arithmetic
        "add",
        "subtract",
        "multiply",
        "divide",
        # "power" is intentionally excluded: numexpr's ** returns 0 for negative
        # integer exponents where NumPy raises, a silent semantic divergence.
        "negate",
        "abs",
        # Comparison
        "equal",
        "not_equal",
        "less",
        "less_equal",
        "greater",
        "greater_equal",
        # Logical
        "and_",
        "or_",
        "invert",
    }
)

# Mapping from IR function names to NumExpr operators
OP_TO_NUMEXPR = {
    # Binary arithmetic
    "add": "+",
    "subtract": "-",
    "multiply": "*",
    "divide": "/",
    "power": "**",
    # Unary
    "negate": "-",
    "abs": "abs",
    # Comparison
    "equal": "==",
    "not_equal": "!=",
    "less": "<",
    "less_equal": "<=",
    "greater": ">",
    "greater_equal": ">=",
    # Logical
    "and_": "&",
    "or_": "|",
    "invert": "~",
}


_NUMEXPR_AVAILABLE: bool | None = None


def is_numexpr_available() -> bool:
    """Check if NumExpr is installed and available (checked once: a failing
    import searches the whole path again on every call)."""
    global _NUMEXPR_AVAILABLE
    if _NUMEXPR_AVAILABLE is None:
        try:
            import numexpr

            _NUMEXPR_AVAILABLE = numexpr is not None
        except ImportError:
            _NUMEXPR_AVAILABLE = False
    return _NUMEXPR_AVAILABLE


def _unaliased(node: IRNode) -> IRNode:
    while isinstance(node, Alias):
        node = node.arg
    return node


def _result_kind(node: Call, kinds: list[str]) -> str | None:
    """The kind of ``node``'s result from its arguments' kinds, None where
    numexpr and NumPy part ways."""
    func = node.function
    if func in ("add", "subtract", "multiply", "negate"):
        # numexpr does arithmetic on booleans its own way
        if "b" in kinds:
            return None
        return "f" if "f" in kinds else "i"
    if func == "divide":
        # a constant divisor becomes a multiplication by its reciprocal
        # (the last bit differs from NumPy's division)
        if "b" in kinds or any(isinstance(_unaliased(a), Literal) for a in node.args):
            return None
        return "f"
    if func == "abs":
        return "f" if kinds == ["f"] else None  # abs of an int64 is a double
    if func in ("equal", "not_equal"):
        same = kinds[0] == kinds[1] or ("b" not in kinds)
        return "b" if same else None
    if func in ("less", "less_equal", "greater", "greater_equal"):
        return "b" if "b" not in kinds else None
    if func in ("and_", "or_", "invert"):
        if func != "invert" and isinstance(_unaliased(node.args[0]), Literal):
            return None  # numexpr's parser cannot start ``&`` with a constant
        return "b" if all(k == "b" for k in kinds) else None  # not bitwise
    return None


def _fused_kind(n: IRNode, arrays: ArrayDict | None, ops: list[int]) -> str | None:
    """The kind ("b" boolean, "i" integer, "f" float) of ``n``'s result
    when numexpr computes it as NumPy does, None otherwise; ``ops[0]``
    counts the operations seen.

    (A module function, not a closure that calls itself: such a closure is
    a reference cycle, which kept every batch's ``arrays`` alive until the
    cyclic garbage collector ran, 2.5 GB of a streamed TPC-H SF-10 scan.)"""
    if isinstance(n, FieldRef):
        # Check dtype if arrays provided
        if arrays is not None and n.name in arrays:
            arr = arrays[n.name]
            if isinstance(arr, np.ndarray):
                if arr.dtype.name not in NUMEXPR_SUPPORTED_DTYPES:
                    return None
                return arr.dtype.kind
            # Not a NumPy array (Arrow) - can't fuse
            return None
        return None  # its type is unknown

    elif isinstance(n, Literal):
        value = n.value
        if isinstance(value, (bool, np.bool_)):
            return "b"
        if isinstance(value, int) and _INT64.min <= value <= _INT64.max:
            return "i"
        if isinstance(value, float):
            return "f"
        return None

    elif isinstance(n, Alias):
        return _fused_kind(n.arg, arrays, ops)

    elif isinstance(n, Call):
        if n.function not in FUSEABLE_OPS:
            return None
        if all(isinstance(_unaliased(a), Literal) for a in n.args):
            # numexpr types a constant expression its own way (an int
            # literal is int32); constant folding is the place for it
            return None
        ops[0] += 1
        kinds = [_fused_kind(arg, arrays, ops) for arg in n.args]
        known = [k for k in kinds if k is not None]
        if len(known) != len(kinds):
            return None
        return _result_kind(n, known)

    else:
        return None


def can_fuse_expression(node: IRNode, arrays: ArrayDict | None = None) -> bool:
    """
    Check if an IR expression tree can be fused with NumExpr.

    Parameters
    ----------
    node : IRNode
        The root of the expression tree.
    arrays : ArrayDict, optional
        Current arrays to check dtypes and sizes.
        If provided, also checks that arrays meet size threshold.

    Returns
    -------
    bool
        True if the expression can be fused.
    """

    if not is_numexpr_available():
        return False

    # Count operations and check if all are fuseable
    ops = [0]
    if _fused_kind(node, arrays, ops) is None:
        return False

    # Need at least 2 operations to benefit from fusion
    if ops[0] < 2:
        return False

    # Check array sizes if arrays provided
    if arrays is not None:
        # Get size from first array
        min_elements = get_numexpr_min_elements()
        for arr in arrays.values():
            if isinstance(arr, np.ndarray):
                if len(arr) < min_elements:
                    return False
                break

    return True


def build_numexpr_string(node: IRNode, var_map: dict[str, str]) -> str:
    """
    Build a NumExpr expression string from an IR tree.

    Parameters
    ----------
    node : IRNode
        The root of the expression tree.
    var_map : dict[str, str]
        Mapping from IR FieldRef names to NumExpr variable names.
        Updated in place with new mappings.

    Returns
    -------
    str
        The NumExpr expression string.
    """

    if isinstance(node, FieldRef):
        if node.name not in var_map:
            # Create a safe variable name (v0, v1, v2, ...)
            var_map[node.name] = f"v{len(var_map)}"
        return var_map[node.name]

    elif isinstance(node, Literal):
        val = node.value
        if isinstance(val, bool):
            return "True" if val else "False"
        elif isinstance(val, (int, float)):
            return repr(val)
        else:
            raise ValueError(f"Unsupported literal type for NumExpr: {type(val)}")

    elif isinstance(node, Alias):
        return build_numexpr_string(node.arg, var_map)

    elif isinstance(node, Call):
        func = node.function
        op = OP_TO_NUMEXPR[func]
        args = node.args

        if len(args) == 1:
            # Unary operation
            arg_str = build_numexpr_string(args[0], var_map)
            if func == "abs":
                return f"abs({arg_str})"
            else:
                return f"({op}{arg_str})"

        elif len(args) == 2:
            # Binary operation
            left_str = build_numexpr_string(args[0], var_map)
            right_str = build_numexpr_string(args[1], var_map)
            return f"({left_str} {op} {right_str})"

        else:
            raise ValueError(f"Unexpected argument count for {func}: {len(args)}")

    else:
        raise ValueError(f"Unsupported node type for NumExpr: {type(node)}")


def fuse_expression(node: IRNode, arrays: ArrayDict) -> np.ndarray:
    """
    Evaluate a fused expression using NumExpr.

    Parameters
    ----------
    node : IRNode
        The root of the expression tree.
    arrays : ArrayDict
        Dictionary mapping column names to NumPy arrays.

    Returns
    -------
    np.ndarray
        The result of the fused expression.

    Raises
    ------
    ImportError
        If NumExpr is not available.
    ValueError
        If the expression cannot be fused.
    """
    import numexpr as ne

    # Build the expression string and collect variable mappings
    var_map: dict[str, str] = {}
    expr_str = build_numexpr_string(node, var_map)

    # Build the local_dict for NumExpr
    local_dict = {}
    for col_name, var_name in var_map.items():
        arr = arrays[col_name]
        if not isinstance(arr, np.ndarray):
            raise ValueError(f"Expected NumPy array for {col_name}, got {type(arr)}")
        local_dict[var_name] = arr

    # Execute the fused expression
    return ne.evaluate(expr_str, local_dict=local_dict)


def count_fuseable_ops(node: IRNode) -> int:
    """
    Count the number of fuseable operations in an expression tree.

    Parameters
    ----------
    node : IRNode
        The root of the expression tree.

    Returns
    -------
    int
        Number of fuseable operations.
    """

    count = 0

    def visit(n: IRNode) -> None:
        nonlocal count
        if isinstance(n, Call):
            if n.function in FUSEABLE_OPS:
                count += 1
            for arg in n.args:
                visit(arg)
        elif isinstance(n, Alias):
            visit(n.arg)

    visit(node)
    return count
