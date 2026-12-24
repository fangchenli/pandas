"""Rebuilding a physical node over new children."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from pandas.lazy.physical.fused import (
    PhysicalFusedFilterAgg,
    PhysicalFusedJoinAgg,
)
from pandas.lazy.physical.join.chain import PhysicalJoinChain
from pandas.lazy.physical.join.grace import PhysicalSortMergeJoin
from pandas.lazy.physical.join.hash_join import PhysicalHashJoin
from pandas.lazy.physical.reshape import PhysicalConcat

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Sequence,
    )

    from pandas.lazy.physical.base import PhysicalPlan


def with_inputs(node: PhysicalPlan, inputs: Sequence[PhysicalPlan]) -> PhysicalPlan:
    """A copy of ``node`` over ``inputs``, which stand for ``node.children()``
    one for one."""
    if isinstance(node, PhysicalFusedJoinAgg) and len(inputs) > 2:
        return dataclasses.replace(
            node, left=inputs[0], right=inputs[1], reducer=inputs[2]
        )
    if isinstance(
        node, (PhysicalHashJoin, PhysicalSortMergeJoin, PhysicalFusedJoinAgg)
    ):
        return dataclasses.replace(node, left=inputs[0], right=inputs[1])
    if isinstance(node, PhysicalJoinChain):
        return dataclasses.replace(node, bases=tuple(inputs))
    if isinstance(node, PhysicalFusedFilterAgg):
        return dataclasses.replace(node, scan=inputs[0])
    if isinstance(node, PhysicalConcat):
        return dataclasses.replace(node, inputs=tuple(inputs))
    # every other node with a child has exactly one, named ``input``
    return dataclasses.replace(node, input=inputs[0])  # type: ignore[call-arg]


def with_rewritten_children(
    node: PhysicalPlan, rewrite: Callable[[PhysicalPlan], PhysicalPlan]
) -> PhysicalPlan:
    """``node`` with ``rewrite`` applied to each child; ``node`` itself when
    no child changed."""
    children = node.children()
    new_children = [rewrite(c) for c in children]
    if all(n is o for n, o in zip(new_children, children, strict=True)):
        return node
    return with_inputs(node, new_children)
