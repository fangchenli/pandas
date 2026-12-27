"""
Query optimization for lazy pandas.

Rules that rewrite a logical plan, one after the other: each is a pass with a module
of its own, and ``Optimizer`` in ``base`` has their order and its reasons
(lazy_dev/docs/OPTIMIZER.md describes them all).

There is no backend-selection pass: storage decides which kernels run, so the
plan never converts columns between NumPy and Arrow.
"""

from pandas.lazy.optimize.aggregate_pushdown import AggregatePushdown
from pandas.lazy.optimize.base import (
    OptimizationPass,
    Optimizer,
    PlanVisitor,
)
from pandas.lazy.optimize.common_subexpressions import CommonSubexpressionElimination
from pandas.lazy.optimize.constant_folding import ConstantFolding
from pandas.lazy.optimize.dead_code import DeadCodeElimination
from pandas.lazy.optimize.filter_pushdown import (
    FilterFusion,
    PredicatePushdown,
)
from pandas.lazy.optimize.limit_pushdown import (
    LimitPushdown,
    SortLimitToTopK,
)
from pandas.lazy.optimize.projection_pruning import ProjectionPruning
from pandas.lazy.optimize.simplify import ExpressionSimplification
from pandas.lazy.optimize.utils import (
    JoinColumnMapping,
    build_join_column_mapping,
    build_project_lineage,
    can_push_predicate_through_join,
    can_push_predicate_through_project,
    extract_output_name,
    get_referenced_columns,
    get_source_column_name,
    is_pass_through_column,
    rewrite_predicate_through_project,
    substitute_columns,
)

__all__ = [
    "AggregatePushdown",
    "CommonSubexpressionElimination",
    "ConstantFolding",
    "DeadCodeElimination",
    "ExpressionSimplification",
    "FilterFusion",
    "JoinColumnMapping",
    "LimitPushdown",
    "OptimizationPass",
    "Optimizer",
    "PlanVisitor",
    "PredicatePushdown",
    "ProjectionPruning",
    "SortLimitToTopK",
    "build_join_column_mapping",
    "build_project_lineage",
    "can_push_predicate_through_join",
    "can_push_predicate_through_project",
    "extract_output_name",
    "get_referenced_columns",
    "get_source_column_name",
    "is_pass_through_column",
    "rewrite_predicate_through_project",
    "substitute_columns",
]
