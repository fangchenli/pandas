"""
The outputs of projections above a source, split into the columns that they pass on
and the ones that they compute (row by row).

A join chain computes the second kind for the rows of a morsel (engine/morsel) or of
one of its tables (join/table_keys.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas.compat._optional import import_optional_dependency

from pandas.lazy.backends.array_eval import ArrayEvaluator
from pandas.lazy.backends.convert import broadcast_scalar
from pandas.lazy.expr_props import is_row_wise
from pandas.lazy.ir import (
    FieldRef,
    unaliased,
)
from pandas.lazy.naming import extract_output_name
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.physical.fused import projected_schema
from pandas.lazy.repeated_parts import repeated_parts

if TYPE_CHECKING:
    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.expr import Expr
    from pandas.lazy.ir import IRNode
    from pandas.lazy.physical.base import ProjectionLevels
    from pandas.lazy.types import Schema

pa = import_optional_dependency("pyarrow")


@dataclass
class ProjectionPlan:
    final_names: list[str]
    # final name -> the input column it passes through unchanged
    passthrough: dict[str, str]
    # the input columns the computed outputs read
    inputs: list[str]
    # per level: (expressions to evaluate as (name, ir), the level's input
    # schema, the parts that they have more than once)
    steps: list[tuple[list[tuple[str, Expr]], Schema | None, dict[int, IRNode]]]
    computed: list[str]

    def evaluate(self, local: ArrayDict, n: int) -> ArrayDict:
        """The computed outputs for ``n`` rows whose input columns are
        ``local``."""

        for exprs, schema, repeated in self.steps:
            evaluator = ArrayEvaluator(local, schema=schema, repeated=repeated)
            out: ArrayDict = {}
            out_schema = None
            for name, expr in exprs:
                value = evaluator.evaluate(expr._ir)
                if not isinstance(value, (np.ndarray, pa.Array, pa.ChunkedArray)):
                    if out_schema is None:
                        out_schema = projected_schema(
                            tuple(e for _, e in exprs), schema
                        )
                    field = out_schema.fields.get(name) if out_schema else None
                    value = broadcast_scalar(value, n, field)
                out[name] = value
            local = out
        return local


def _by_name(levels: ProjectionLevels) -> list[dict[str, Expr]] | None:
    """The expressions of each level by their outputs; None if two have one name."""
    maps = []
    for exprs in levels:
        by_name = {extract_output_name(e): e for e in exprs}
        if len(by_name) != len(exprs):
            return None
        maps.append(by_name)
    return maps


def _passed_through(maps: list[dict[str, Expr]], available: set[str]) -> dict[str, str]:
    """The outputs of the last level that are columns of the source as they are."""

    def source(name: str, k: int) -> str | None:
        expr = maps[k].get(name)
        if expr is None:
            return None
        ir = unaliased(expr._ir)
        if not isinstance(ir, FieldRef):
            return None
        if k == 0:
            return ir.name if ir.name in available else None
        return source(ir.name, k - 1)

    found = {name: source(name, len(maps) - 1) for name in maps[-1]}
    return {name: src for name, src in found.items() if src is not None}


def passed_through(levels: ProjectionLevels, available: set[str]) -> dict[str, str]:
    """The outputs of ``levels`` that are columns of the source (``available``) as
    they are, and those columns."""
    maps = _by_name(levels)
    return {} if maps is None else _passed_through(maps, available)


def plan_projection(
    levels: ProjectionLevels,
    schema: Schema | None,
    available: set[str],
    selects: bool = False,
) -> ProjectionPlan | None:
    """Split the outputs of ``levels`` over a source with columns
    ``available`` (and ``schema``) into passed-through and computed; None
    when nothing is computed (unless ``selects``) or an expression is not row-wise."""

    maps = _by_name(levels)
    if maps is None:
        return None
    last = len(levels) - 1
    final_names = list(maps[last])
    passthrough = _passed_through(maps, available)
    computed = [n for n in final_names if n not in passthrough]
    if not computed:
        return ProjectionPlan(final_names, passthrough, [], [], []) if selects else None

    schemas = [schema]
    for exprs in levels[:-1]:
        nxt = None if schemas[-1] is None else projected_schema(exprs, schemas[-1])
        schemas.append(nxt)

    steps: list[Any] = []
    need = computed
    for k in range(last, -1, -1):
        named = [(n, maps[k][n]) for n in need]
        refs: set[str] = set()
        for _, e in named:
            if not is_row_wise(e._ir):
                return None
            refs |= get_referenced_columns(e)
        merged, repeated = repeated_parts(e for _, e in named)
        named = [(n, e) for (n, _), e in zip(named, merged, strict=True)]
        steps.append((named, schemas[k], repeated))
        need = sorted(refs)
        if k and not refs <= set(maps[k - 1]):
            return None
    if not set(need) <= available:
        return None
    steps.reverse()
    return ProjectionPlan(final_names, passthrough, need, steps, computed)
