"""With the index preserved, an aggregate's keys become the result's index
(as eager ``groupby(...).agg(...)``), and operations above the aggregate can
still read them by name (pandas/lazy/index_keys.py)."""

import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.index_keys import group_keys_placed
from pandas.lazy.plan import SetIndex

MODES = [
    {"use_physical_planner": False},
    {"use_physical_planner": False, "optimize": False},
    {"use_physical_planner": True},
    {"use_physical_planner": True, "optimize": False},
]


@pytest.fixture(params=MODES, ids=["default", "plain", "physical", "physical-plain"])
def mode(request):
    return request.param


@pytest.fixture
def frame():
    return pd.DataFrame(
        {
            "g": ["b", "a", "b", "c", "a", "b"],
            "h": [1, 2, 1, 1, 2, 2],
            "v": [1, 2, 3, 4, 5, 6],
        }
    )


def _agg(frame):
    return frame.lazy().group_by("g").agg(col("v").sum().alias("v"))


def _eager(frame):
    return frame.groupby("g", sort=False).agg(v=("v", "sum"))


CASES = {
    "agg": (lambda a: a, lambda e: e),
    "sort": (lambda a: a.sort("g"), lambda e: e.sort_values("g")),
    "set_index": (lambda a: a.set_index("g"), lambda e: e),
    "sort_set_index": (
        lambda a: a.sort("g").set_index("g"),
        lambda e: e.sort_index(),
    ),
    "sort_set_index_select": (
        lambda a: a.sort("g").set_index("g").select("v"),
        lambda e: e.sort_index()[["v"]],
    ),
    "set_index_with_columns": (
        lambda a: a.set_index("g").with_columns((col("v") + 1).alias("w")),
        lambda e: e.assign(w=e["v"] + 1),
    ),
    "filter_key": (
        lambda a: a.filter(col("g") != "a"),
        lambda e: e[e.index != "a"],
    ),
    "sort_then_select_values": (
        lambda a: a.sort("g").select("v"),
        lambda e: e.sort_index()[["v"]],
    ),
    "computed_from_key": (
        lambda a: a.with_columns((col("g") + "x").alias("gx")),
        lambda e: e.assign(gx=e.index + "x"),
    ),
    "select_values": (lambda a: a.select("v"), lambda e: e[["v"]]),
    "head": (lambda a: a.head(2), lambda e: e.head(2)),
    "reset": (lambda a: a.reset_index(), lambda e: e.reset_index()),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_preserved_index_matches_eager(case, frame, mode):
    lazy_op, eager_op = CASES[case]
    result = lazy_op(_agg(frame)).collect(preserve_index=True, **mode)
    expected = eager_op(_eager(frame))
    tm.assert_frame_equal(result, expected, check_dtype=False)


@pytest.mark.parametrize("case", sorted(CASES))
def test_without_preserved_index_keys_stay_columns(case, frame, mode):
    lazy_op, _ = CASES[case]
    query = lazy_op(_agg(frame))
    default = query.collect(use_physical_planner=False)
    tm.assert_frame_equal(query.collect(**mode), default)


def test_two_keys_sorted_by_one(frame, mode):
    result = (
        frame.lazy()
        .group_by("g", "h")
        .agg(col("v").sum().alias("v"))
        .sort("h", "g")
        .collect(preserve_index=True, **mode)
    )
    expected = (
        frame.groupby(["g", "h"], sort=False)
        .agg(v=("v", "sum"))
        .sort_values(["h", "g"])
    )
    tm.assert_frame_equal(result, expected, check_dtype=False)


def test_regroup_reads_the_keys(frame, mode):
    result = (
        _agg(frame)
        .group_by("g")
        .agg(col("v").max().alias("m"))
        .collect(preserve_index=True, **mode)
    )
    expected = _eager(frame).groupby("g", sort=False).agg(m=("v", "max"))
    tm.assert_frame_equal(result, expected, check_dtype=False)


class TestPlacement:
    def test_nothing_reads_the_keys(self, frame):
        plan = _agg(frame).select("v")._plan
        placed, keep = group_keys_placed(plan)
        assert placed is plan
        assert not keep

    def test_index_set_after_the_last_reader(self, frame):
        plan = _agg(frame).sort("g").select("v")._plan
        placed, keep = group_keys_placed(plan)
        assert len(keep) == 1
        # select <- set_index(g) <- sort <- aggregate
        assert isinstance(placed.children()[0], SetIndex)
        assert placed.children()[0].keys == ("g",)

    def test_keys_computed_on_then_dropped(self, frame, mode):
        # the index is set where ``g`` is last read, before the selection
        # drops it, as eager's ``assign(...)[[...]]`` keeps the index
        result = (
            _agg(frame)
            .with_columns((col("g") + "x").alias("gx"))
            .select("gx", "v")
            .filter(col("gx") != "ax")
            .collect(preserve_index=True, **mode)
        )
        eager = _eager(frame).assign(gx=lambda e: e.index + "x")[["gx", "v"]]
        expected = eager[eager["gx"] != "ax"]
        tm.assert_frame_equal(result, expected, check_dtype=False)
