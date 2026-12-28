"""A plain selection between two joins is lifted above the outer join
(optimize/project_lift.py), and a sort under a join's right side that no
order shows is dropped (optimize/unseen_sort.py), without changing the
result."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.optimize.project_lift import ProjectAboveJoin
from pandas.lazy.optimize.unseen_sort import (
    UnseenSortRemoval,
    unique_on,
)
from pandas.lazy.plan import (
    Join,
    Project,
    Sort,
)

MODES = [
    {"use_physical_planner": False},
    {"use_physical_planner": True},
]


@pytest.fixture(params=MODES, ids=["default", "physical"])
def mode(request):
    return request.param


rng = np.random.default_rng(5)
A = pd.DataFrame({"a": np.arange(30), "x": rng.integers(0, 5, 30), "v": rng.random(30)})
B = pd.DataFrame(
    {"b": np.arange(60) % 30, "k": np.arange(60), "x": rng.integers(0, 5, 60)}
)
C = pd.DataFrame({"k": np.arange(0, 120, 2), "w": rng.random(60), "x": 1})


def _inner(how="inner"):
    return A.lazy().join(B.lazy(), left_on="a", right_on="b", how=how)


CASES = {
    # drops x_x / x_y, which C does not have under those names
    "select_keys": lambda how: (
        _inner().select("k", "v").join(C.lazy(), on="k", how=how)
    ),
    "select_reordered": lambda how: (
        _inner().select("v", "k", "a").join(C.lazy(), on="k", how=how)
    ),
    "select_all": lambda how: (
        _inner()
        .select("a", "x_x", "v", "b", "k", "x_y")
        .join(C.lazy(), on="k", how=how)
    ),
    # C has x: dropping x_x / x_y is fine, the kept names do not clash
    "right_side": lambda how: C.lazy().join(_inner().select("k", "v"), on="k", how=how),
    # an inner join that is not inner
    "left_inner_join": lambda how: (
        _inner("left").select("k", "v").join(C.lazy(), on="k", how=how)
    ),
    "three_joins": lambda how: (
        _inner()
        .select("k", "v")
        .join(C.lazy(), on="k", how=how)
        .select("k", "w")
        .join(
            B.lazy().select(col("k").alias("k2"), col("b").alias("b2")),
            left_on="k",
            right_on="k2",
        )
    ),
    "four_joins": lambda how: (
        _inner()
        .select("k", "v", "a")
        .join(C.lazy(), on="k", how=how)
        .select("k", "w", "a")
        .join(
            B.lazy().select(col("k").alias("k2"), col("b").alias("b2")),
            left_on="k",
            right_on="k2",
        )
        .select("a", "w", "b2")
        .join(
            A.lazy().select(col("a").alias("a3"), col("v").alias("v3")),
            left_on="b2",
            right_on="a3",
        )
    ),
    "aliased": lambda how: (
        _inner()
        .select(col("k").alias("k"), col("v").alias("v"))
        .join(C.lazy(), on="k", how=how)
    ),
    "then_filter": lambda how: (
        _inner().select("k", "v").join(C.lazy(), on="k", how=how).filter(col("v") > 0.3)
    ),
    "then_group": lambda how: (
        _inner()
        .select("k", "x_x")
        .join(C.lazy(), on="k", how=how)
        .group_by("x_x")
        .agg(col("w").sum().alias("s"))
        .sort("x_x")
    ),
}


@pytest.mark.parametrize("how", ["inner", "left", "right", "outer"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_same_result(case, how, mode):
    query = CASES[case](how)
    expected = query.collect(optimize=False, use_physical_planner=False)
    result = query.collect(**mode)
    if how in ("right", "outer") or case == "then_group":
        sort = list(expected.columns)
        expected = expected.sort_values(sort).reset_index(drop=True)
        result = result.sort_values(sort).reset_index(drop=True)
    tm.assert_frame_equal(result, expected)


def _has_project_between_joins(plan):
    if isinstance(plan, Join):
        for side in (plan.left, plan.right):
            while isinstance(side, Project):
                side = side.input
                if isinstance(side, Join):
                    return True
    return any(_has_project_between_joins(c) for c in plan.children())


def test_selection_is_lifted():
    plan = CASES["select_keys"]("inner")._plan
    assert _has_project_between_joins(plan)
    lifted = ProjectAboveJoin().optimize(plan)
    assert not _has_project_between_joins(lifted)
    assert isinstance(lifted, Project)
    assert lifted.resolve_schema() == plan.resolve_schema()


def test_three_joins_are_one_chain():
    plan = CASES["three_joins"]("inner")._plan
    lifted = ProjectAboveJoin().optimize(plan)
    assert not _has_project_between_joins(lifted)
    assert lifted.resolve_schema().names == plan.resolve_schema().names


@pytest.mark.parametrize("case", ["three_joins", "four_joins", "aliased"])
def test_every_selection_of_a_chain_is_lifted(case):
    plan = CASES[case]("inner")._plan
    assert _has_project_between_joins(plan)
    lifted = ProjectAboveJoin().optimize(plan)
    assert not _has_project_between_joins(lifted)
    assert lifted.resolve_schema() == plan.resolve_schema()


def test_a_renaming_alias_is_not_a_selection():
    query = (
        _inner()
        .select(col("k").alias("kk"), "v")
        .join(C.lazy(), left_on="kk", right_on="k")
    )
    lifted = ProjectAboveJoin().optimize(query._plan)
    assert _has_project_between_joins(lifted)


def test_a_dropped_name_on_the_other_side_stays():
    # C has "x"; keep a dropped column called x: lifting would suffix it
    inner = A.lazy().join(B.lazy().select("b", "k"), left_on="a", right_on="b")
    query = inner.select("k", "v").join(C.lazy(), on="k")
    lifted = ProjectAboveJoin().optimize(query._plan)
    assert _has_project_between_joins(lifted)
    tm.assert_frame_equal(
        query.collect(use_physical_planner=True),
        query.collect(optimize=False, use_physical_planner=False),
    )


def test_a_rename_stays():
    query = (
        _inner()
        .select(col("k").alias("kk"), "v")
        .join(C.lazy(), left_on="kk", right_on="k")
    )
    lifted = ProjectAboveJoin().optimize(query._plan)
    assert _has_project_between_joins(lifted)


def test_semi_join_is_left_alone():
    query = _inner().select("k", "v").join(C.lazy(), on="k", how="semi")
    lifted = ProjectAboveJoin().optimize(query._plan)
    assert _has_project_between_joins(lifted)
    tm.assert_frame_equal(
        query.collect(use_physical_planner=True),
        query.collect(optimize=False, use_physical_planner=False),
    )


# -- a sort under a join's right side that no order shows ---------------------


def _sorts(plan):
    own = 1 if isinstance(plan, Sort) else 0
    return own + sum(_sorts(c) for c in plan.children())


GROUPED = (
    B.lazy().group_by("b").agg(col("k").sum().alias("ks")).sort("ks", descending=True)
)
SORT_CASES = {
    # one row per key: the sort cannot show
    "grouped": (lambda how: A.lazy().join(GROUPED, left_on="a", right_on="b", how=how)),
    "grouped_renamed": (
        lambda how: A.lazy().join(
            GROUPED.select(col("b").alias("bb"), "ks"),
            left_on="a",
            right_on="bb",
            how=how,
        )
    ),
    "distinct": (
        lambda how: A.lazy().join(
            B.lazy().select("b").distinct().sort("b", descending=True),
            left_on="a",
            right_on="b",
            how=how,
        )
    ),
    # several rows per key: the sort orders a left row's matches
    "not_unique": (
        lambda how: A.lazy().join(
            B.lazy().sort("k", descending=True), left_on="a", right_on="b", how=how
        )
    ),
}


@pytest.mark.parametrize("how", ["inner", "left", "right", "outer", "semi", "anti"])
@pytest.mark.parametrize("case", sorted(SORT_CASES))
def test_sort_removal_keeps_the_result(case, how, mode):
    query = SORT_CASES[case](how)
    tm.assert_frame_equal(
        query.collect(**mode), query.collect(optimize=False, use_physical_planner=False)
    )


@pytest.mark.parametrize(
    "case, how, removed",
    [
        ("grouped", "inner", True),
        ("grouped", "left", True),
        ("grouped_renamed", "inner", True),
        ("distinct", "left", True),
        ("grouped", "right", False),
        ("grouped", "outer", False),
        ("not_unique", "inner", False),
        ("not_unique", "semi", True),
        ("not_unique", "anti", True),
    ],
)
def test_which_sorts_go(case, how, removed):
    plan = SORT_CASES[case](how)._plan
    after = UnseenSortRemoval().optimize(plan)
    assert _sorts(after) == _sorts(plan) - (1 if removed else 0)


def test_unique_on():
    plan = GROUPED._plan
    assert unique_on(plan, frozenset({"b"}))
    assert unique_on(plan, frozenset({"b", "ks"}))
    assert not unique_on(plan, frozenset({"ks"}))
    assert not unique_on(B.lazy()._plan, frozenset({"b"}))
    other = B.lazy().select("b")
    for how in ("semi", "anti"):
        assert unique_on(GROUPED.join(other, on="b", how=how)._plan, frozenset({"b"}))
        none = B.lazy().join(GROUPED, on="b", how=how)
        assert not unique_on(none._plan, frozenset({"b"}))
    assert unique_on(GROUPED.head(2)._plan, frozenset({"b"}))


def test_stacked_selection_merged_after_lift(mode):
    # what a lift leaves under a computed projection: merged into one
    from pandas.lazy.optimize.base import Optimizer

    query = (
        _inner()
        .select("k", "v", "x_x")
        .join(C.lazy(), on="k")
        .select("k", "v", "w", "x_x")
        .select("x_x", (col("v") * col("w")).alias("vw"))
        .group_by("x_x")
        .agg(col("vw").sum().alias("s"))
        .sort("x_x")
    )
    plan = Optimizer().optimize(query._plan)

    def stacked(node):
        if isinstance(node, Project) and isinstance(node.input, Project):
            return True
        return any(stacked(c) for c in node.children())

    assert not stacked(plan)
    tm.assert_frame_equal(
        query.collect(**mode), query.collect(optimize=False, use_physical_planner=False)
    )
