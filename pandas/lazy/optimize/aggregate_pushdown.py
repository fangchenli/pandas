"""Optimizer pass: an aggregate reads through a projection that only selects."""

from __future__ import annotations

from pandas.lazy.expr import Expr
from pandas.lazy.ir import (
    Alias,
    FieldRef,
)
from pandas.lazy.optimize.base import PlanVisitor
from pandas.lazy.optimize.utils import (
    build_project_lineage,
    extract_output_name,
    get_referenced_columns,
    get_source_column_name,
    reads_no_star,
    sources_of_columns,
    substitute_columns,
)
from pandas.lazy.plan import (
    Aggregate,
    Filter,
    LogicalPlan,
    Project,
    with_fields,
)


class AggregatePushdown(PlanVisitor):
    """
    Push aggregations closer to data sources where safe.

    Transforms:
        Aggregate(Project(source, exprs), group_by, aggs)
        -> Project(Aggregate(source, group_by', aggs'), exprs')
        (when group_by and agg columns are pass-through in Project)

        Filter(Project(Aggregate), test) -> Project(Filter(Aggregate, test'))
        (the Project that the first one leaves; a test of a distinct count is part
        of the group-by when it is right above it)
    """

    def visit_filter(self, plan: Filter) -> LogicalPlan:
        new_input = self.visit(plan.input)
        sources = sources_of_columns(new_input)
        if (
            sources is not None
            and isinstance(new_input, Project)
            and isinstance(new_input.input, Aggregate)
            and reads_no_star((plan.predicate,))
        ):
            test = Expr(substitute_columns(plan.predicate._ir, sources))
            return Project(Filter(new_input.input, test), new_input.exprs)
        return with_fields(plan, input=new_input)

    def visit_aggregate(self, plan: Aggregate) -> LogicalPlan:
        new_input = self.visit(plan.input)

        # Try to push aggregate through Project
        if isinstance(new_input, Project):
            pushed = self._push_aggregate_through_project(
                new_input, plan.group_by, plan.agg_exprs
            )
            if pushed is not None:
                return pushed

        return with_fields(plan, input=new_input)

    def _push_aggregate_through_project(
        self,
        project: Project,
        group_by: tuple[Expr, ...],
        agg_exprs: tuple[Expr, ...],
    ) -> LogicalPlan | None:
        """Try to push an Aggregate through a Project."""

        lineage = build_project_lineage(project)

        # Collect all columns needed by group_by and agg_exprs
        needed_cols: set[str] = set()
        col_mapping: dict[str, str] = {}

        # Check group_by columns
        for expr in group_by:
            cols = get_referenced_columns(expr)
            for col_name in cols:
                source_name = get_source_column_name(lineage, col_name)
                if source_name is None:
                    return None
                col_mapping[col_name] = source_name
                needed_cols.add(source_name)

        # Check agg_exprs columns
        for expr in agg_exprs:
            cols = get_referenced_columns(expr)
            for col_name in cols:
                source_name = get_source_column_name(lineage, col_name)
                if source_name is None:
                    return None
                col_mapping[col_name] = source_name
                needed_cols.add(source_name)

        # All columns are pass-through or simple renames - we can push!
        new_group_by = tuple(
            Expr(substitute_columns(e._ir, col_mapping)) for e in group_by
        )
        new_agg_exprs = tuple(
            Expr(substitute_columns(e._ir, col_mapping)) for e in agg_exprs
        )

        # A renamed key is named after its source below the Project, so
        # it can clash with an aggregate's output name or with another key
        # read from the same source column: leave such an aggregate above.
        key_names = [extract_output_name(e) for e in new_group_by]
        pushed_names = key_names + [extract_output_name(e) for e in new_agg_exprs]
        if len(set(pushed_names)) != len(pushed_names):
            return None

        pushed_agg = Aggregate(project.input, new_group_by, new_agg_exprs)

        # Build output Project for renaming
        output_exprs: list[Expr] = []
        needs_rename = False

        for orig_expr, pushed_name in zip(group_by, key_names, strict=True):
            orig_name = extract_output_name(orig_expr)
            if orig_name != pushed_name:
                needs_rename = True
                output_exprs.append(Expr(Alias(FieldRef(pushed_name), orig_name)))
            else:
                output_exprs.append(Expr(FieldRef(orig_name)))

        for orig_expr in agg_exprs:
            orig_name = extract_output_name(orig_expr)
            output_exprs.append(Expr(FieldRef(orig_name)))

        if needs_rename:
            return Project(pushed_agg, tuple(output_exprs))
        return pushed_agg
