"""``sum(x + c)`` for several constants is one sum and one count
(``ShiftedSumRewrite``), and gives what the plain plan gives."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col

MODES = [
    {"use_physical_planner": False},
    {"use_physical_planner": False, "optimize": False},
    {"use_physical_planner": True},
    {"use_physical_planner": True, "optimize": False},
]


@pytest.fixture(params=MODES, ids=["default", "plain", "physical", "physical-plain"])
def mode(request):
    return request.param


def _frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    wide = rng.integers(-1000, 1000, n)
    return pd.DataFrame(
        {
            "g": rng.integers(0, 7, n),
            "wide": wide,
            "narrow": rng.integers(0, 100, n).astype(np.int16),
            "masked": pd.array(
                [None if i % 5 == 0 else int(v) for i, v in enumerate(wide)],
                dtype="Int64",
            ),
            "arrow": pd.array(
                [None if i % 3 == 0 else int(v) for i, v in enumerate(wide)],
                dtype="int64[pyarrow]",
            ),
            "f": rng.normal(size=n),
        }
    )


def _rewritten(query):
    return "__agg_shift_count_" in query.explain()


def _check(query, mode, by=None):
    result = query.collect(**mode)
    expected = query.collect(optimize=False, use_physical_planner=False)
    if by is not None:
        result = result.sort_values(by).reset_index(drop=True)
        expected = expected.sort_values(by).reset_index(drop=True)
    tm.assert_frame_equal(result, expected)


@pytest.mark.parametrize("column", ["wide", "masked", "arrow"])
class TestRewritten:
    def test_whole_frame(self, column, mode):
        query = (
            _frame()
            .lazy()
            .agg(*((col(column) + i).sum().alias(f"s{i}") for i in range(6)))
        )
        assert _rewritten(query)
        _check(query, mode)

    def test_grouped(self, column, mode):
        query = (
            _frame()
            .lazy()
            .group_by("g")
            .agg(
                (col(column) + 3).sum().alias("plus"),
                (10 + col(column)).sum().alias("swapped"),
                (col(column) - 4).sum().alias("minus"),
                col(column).sum().alias("plain"),
                col("f").mean().alias("other"),
            )
        )
        assert _rewritten(query)
        _check(query, mode, by="g")

    def test_arithmetic_on_the_sums(self, column, mode):
        query = (
            _frame()
            .lazy()
            .group_by("g")
            .agg(
                ((col(column) + 1).sum() * 2 - (col(column) + 5).sum()).alias("mix"),
                (col(column) + 1).mean().alias("mean"),
            )
        )
        assert _rewritten(query)
        _check(query, mode, by="g")

    def test_a_group_of_missing_values(self, column, mode):
        frame = _frame()
        if column != "wide":
            frame.loc[frame["g"] == 2, column] = None
        query = (
            frame.lazy()
            .group_by("g")
            .agg((col(column) + 1).sum().alias("a"), (col(column) + 2).sum().alias("b"))
        )
        _check(query, mode, by="g")

    def test_no_rows(self, column, mode):
        query = (
            _frame()
            .iloc[:0]
            .lazy()
            .agg((col(column) + 1).sum().alias("a"), (col(column) + 2).sum().alias("b"))
        )
        _check(query, mode)


def test_a_cast_to_int64_qualifies(mode):
    wide = col("narrow").cast("int64")
    query = _frame().lazy().agg(*((wide + i).sum().alias(f"s{i}") for i in range(5)))
    assert _rewritten(query)
    _check(query, mode)
    result = query.collect(**mode)
    total = int(_frame()["narrow"].sum())
    assert result.iloc[0].tolist() == [total + 400 * i for i in range(5)]


def test_an_expression_under_the_shift(mode):
    base = col("wide") * 2 + col("g")
    query = (
        _frame()
        .lazy()
        .group_by("g")
        .agg((base + 1).sum().alias("a"), (base + 2).sum().alias("b"))
    )
    assert _rewritten(query)
    _check(query, mode, by="g")


@pytest.mark.parametrize(
    "build",
    [
        # a narrow column adds in its own width
        lambda: [
            (col("narrow") + 1).sum().alias("a"),
            (col("narrow") + 2).sum().alias("b"),
        ],
        # a float sum is not exact under reassociation
        lambda: [(col("f") + 1).sum().alias("a"), (col("f") + 2).sum().alias("b")],
        lambda: [
            (col("wide") + 1.5).sum().alias("a"),
            (col("wide") + 2.5).sum().alias("b"),
        ],
        lambda: [
            (col("wide") + True).sum().alias("a"),
            (col("wide") + False).sum().alias("b"),
        ],
        # one shifted sum alone gains nothing
        lambda: [(col("wide") + 1).sum().alias("a"), col("f").sum().alias("b")],
        # other aggregates of a shifted column
        lambda: [
            (col("wide") + 1).max().alias("a"),
            (col("wide") + 2).max().alias("b"),
        ],
        lambda: [
            (col("wide") * 2).sum().alias("a"),
            (col("wide") * 3).sum().alias("b"),
        ],
    ],
    ids=["narrow", "float", "float-shift", "bool-shift", "single", "max", "multiply"],
)
def test_left_alone(build, mode):
    query = _frame().lazy().group_by("g").agg(*build())
    assert not _rewritten(query)
    _check(query, mode, by="g")


def test_helper_names_do_not_clash(mode):
    frame = _frame().rename(columns={"f": "__agg_shift_sum_0__"})
    query = (
        frame.lazy()
        .group_by("g")
        .agg(
            (col("wide") + 1).sum().alias("a"),
            (col("wide") + 2).sum().alias("b"),
            col("__agg_shift_sum_0__").max().alias("__agg_shift_count_0__"),
        )
    )
    _check(query, mode, by="g")
