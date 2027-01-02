"""
Intermediate Representation (IR) nodes for lazy expressions.

These nodes form the expression tree that represents computations
before they are executed.
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    field,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

if TYPE_CHECKING:
    from pandas.lazy.plan import LogicalPlan
    from pandas.lazy.types import LazyDtype


@dataclass(frozen=True, slots=True)
class IRNode:
    """Base class for all IR nodes."""


@dataclass(frozen=True, slots=True)
class FieldRef(IRNode):
    """Reference to a column by name."""

    name: str

    def __repr__(self) -> str:
        return f"FieldRef({self.name!r})"


@dataclass(frozen=True, slots=True)
class Literal(IRNode):
    """A constant/literal value."""

    value: Any
    dtype: LazyDtype | None = None  # If None, inferred from value

    def __repr__(self) -> str:
        if self.dtype is not None:
            return f"Literal({self.value!r}, dtype={self.dtype})"
        return f"Literal({self.value!r})"


@dataclass(eq=False)
class Total:
    """The one value of a plan of one column and at most one row; missing without a row.

    An expression has it as the value of a ``Literal``. It is computed before the query
    runs (``pandas.lazy.totals``), and a subquery where the query is written as SQL.
    """

    plan: LogicalPlan
    # all edges of the bins that it is one of: a query with two equal ones raises
    edges: list[Total] | None = None

    def __repr__(self) -> str:
        return f"<the value of {self.plan!r}>"


@dataclass(frozen=True, slots=True)
class Alias(IRNode):
    """Named expression for output column naming."""

    arg: IRNode
    name: str

    def __repr__(self) -> str:
        return f"Alias({self.arg!r}, name={self.name!r})"


def unaliased(node: IRNode) -> IRNode:
    """``node`` without the names given to it."""
    while isinstance(node, Alias):
        node = node.arg
    return node


@dataclass(frozen=True)
class Call(IRNode):
    """
    Function call node.

    Uses canonical function names that map to backend implementations.
    """

    function: str  # Canonical name, e.g., "add", "str_contains"
    args: tuple[IRNode, ...] = ()
    kwargs: dict[str, Any] = field(default_factory=dict)
    is_aggregate: bool = False

    def __repr__(self) -> str:
        args_str = ", ".join(repr(a) for a in self.args)
        if self.kwargs:
            kwargs_str = ", ".join(f"{k}={v!r}" for k, v in self.kwargs.items())
            args_str = f"{args_str}, {kwargs_str}" if args_str else kwargs_str
        agg_marker = ", agg=True" if self.is_aggregate else ""
        return f"Call({self.function!r}, ({args_str}){agg_marker})"


@dataclass(frozen=True, slots=True)
class Cast(IRNode):
    """Explicit type cast."""

    arg: IRNode
    target_dtype: Any  # Can be LazyDtype or string
    # integers that a float cannot hold are rounded, which Arrow refuses otherwise
    rounds: bool = False
    # the line of captured code that an error is to name
    line: str = field(default="", compare=False)

    def note(self, err: Exception) -> None:
        """Say in ``err``, which the cast raised, where the cast was made."""
        if self.line and self.line not in getattr(err, "__notes__", ()):
            err.add_note(self.line)

    def __repr__(self) -> str:
        rounds = ", rounds=True" if self.rounds else ""
        return f"Cast({self.arg!r}, {self.target_dtype!r}{rounds})"
