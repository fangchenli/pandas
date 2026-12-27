"""Walks over the nodes of a plan, a logical or a physical one."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
    )

    from pandas.lazy.physical.base import PhysicalPlan
    from pandas.lazy.plan import LogicalPlan


def each_node[Node: (LogicalPlan, PhysicalPlan)](
    plan: Node, below: Callable[[Node], Iterable[Node]] | None = None
) -> Iterator[Node]:
    """``plan`` and every node below it, each once, however many read it.

    A node comes before its inputs. They are looked up before it is handed out: if
    the caller gives it others, those are not visited. ``below`` gives the inputs, if
    these are not all of ``children()``.
    """
    seen: dict[int, Node] = {}  # (the nodes too, so that no other gets their id)
    stack = [plan]
    while stack:
        node = stack.pop()
        if id(node) not in seen:
            seen[id(node)] = node
            stack.extend(node.children() if below is None else below(node))
            yield node


def reader_counts[Node: (LogicalPlan, PhysicalPlan)](plan: Node) -> Counter[int]:
    """How many nodes of ``plan`` read each of its nodes, by id."""
    return Counter(id(child) for node in each_node(plan) for child in node.children())
