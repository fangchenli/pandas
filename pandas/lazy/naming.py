"""Column names: an expression's output name, and names for the columns
the engine adds for its own bookkeeping.

An operator that puts a helper column beside user columns (a row number
to restore group order, a partial sum, a sort key) must not take a name
that is in use: column labels are the user's, and ``"__first_row__"`` is
as valid a label as any. ``fresh_name`` gives a name that is free.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
)

if TYPE_CHECKING:
    from collections.abc import (
        Container,
        Iterable,
    )

    from pandas.lazy.expr import Expr
    from pandas.lazy.ir import IRNode


def extract_output_name(expr: Expr | IRNode) -> str:
    """
    The output column name of an expression (or of its IR node): the alias,
    or the column a bare reference names.

    Raises
    ------
    ValueError
        If the expression is computed and has no alias.
    """
    node = getattr(expr, "_ir", expr)
    if isinstance(node, (Alias, FieldRef)):
        return node.name
    if isinstance(node, Call):
        raise ValueError(
            f"Computed expression requires .alias(): {node.function}(...). "
            f"Use .alias('name') to give this expression an output name."
        )
    raise ValueError(f"Cannot determine output name for {type(node).__name__}")


def renamed_column(expr: Expr | IRNode) -> tuple[str, str] | None:
    """``(output name, source column)`` of a column as it is, renamed or
    not (``col(x)`` or ``col(x).alias(y)``); None for anything computed."""
    node = getattr(expr, "_ir", expr)
    if isinstance(node, FieldRef):
        return node.name, node.name
    if isinstance(node, Alias) and isinstance(node.arg, FieldRef):
        return node.name, node.arg.name
    return None


def fresh_name(base: str, taken: Container[str]) -> str:
    """``base``, or ``base`` with a number appended, whichever is first not
    in ``taken``."""
    if base not in taken:
        return base
    i = 1
    while f"{base}{i}" in taken:
        i += 1
    return f"{base}{i}"


def fresh_names(bases: Iterable[str], taken: Iterable[str]) -> list[str]:
    """A free name for each of ``bases``, also distinct from one another."""
    used = set(taken)
    out = []
    for base in bases:
        name = fresh_name(base, used)
        used.add(name)
        out.append(name)
    return out
