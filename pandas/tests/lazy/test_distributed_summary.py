"""Functions that read other rows, on partitions that hold a part of them."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    cost,
    scan,
    when,
)

pytest.importorskip("pyarrow")

from pandas.lazy.distributed import plan_distributed
from pandas.lazy.distributed.simulate import simulate

N = 80
# and "f32", which is compared less closely
NUMBERS = ["x", "i", "i32", "b", "I", "w", "B"]
OTHERS = ["s", "t"]

FUNCTIONS = {
    "shift": lambda c: c.shift(1),
    "shift_back": lambda c: c.shift(-2),
    # further than a partition is long
    "shift_far": lambda c: c.shift(20),
    "lag": lambda c: c.lag(2),
    "lead": lambda c: c.lead(3),
    "cum_max": lambda c: c.cum_max(),
    "cum_min": lambda c: c.cum_min(),
    "ffill": lambda c: c.ffill(),
    "bfill": lambda c: c.bfill(),
    "ffill_limit": lambda c: c.ffill(2),
    "bfill_limit": lambda c: c.bfill(1),
    "row_number": lambda c: c.row_number(),
    "min": lambda c: c.min(),
    "max": lambda c: c.max(),
    "first": lambda c: c.first(),
    "last": lambda c: c.last(),
    "count": lambda c: c.count(),
}
OF_NUMBERS = {
    "diff": lambda c: c.diff(),
    "diff_back": lambda c: c.diff(-3),
    "cum_sum": lambda c: c.cum_sum(),
    "cum_prod": lambda c: c.cum_prod(),
    "cum_mean": lambda c: c.cum_mean(),
    "cum_sum_over_all": lambda c: c.cum_sum().over(),
    "rolling_sum": lambda c: c.rolling_sum(4),
    "rolling_mean": lambda c: c.rolling_mean(15, min_periods=1),
    "rolling_max": lambda c: c.rolling_max(4),
    "rolling_median": lambda c: c.rolling_median(3),
    "sum": lambda c: c.sum(),
    "mean": lambda c: c.mean(),
    "std": lambda c: c.std(),
    "centred": lambda c: c.cast("float64") - c.mean(),
}


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    rng = np.random.default_rng(1)
    x = pd.Series(rng.normal(size=N)).round(2)
    # the first partitions, and one in the middle, have no value at all
    x[rng.random(N) < 0.3] = np.nan
    x[:9] = np.nan
    x[30:45] = np.nan
    df = pd.DataFrame(
        {
            "id": np.arange(N),
            "k": rng.integers(0, 9, N),
            "x": x,
            "i": rng.integers(-5, 50, N),
            "i32": rng.integers(1, 50, N).astype("int32"),
            "f32": x.astype("float32"),
            "b": rng.random(N) > 0.5,
            "I": (x * 10).round().astype("Int64"),
            "w": x.astype("double[pyarrow]"),
            "B": (x > 0).astype("boolean").mask(x.isna()),
            "s": pd.Series(rng.choice(["a", "bb", "c", None], N)),
            "t": pd.to_datetime(rng.integers(0, 10**6, N), unit="s"),
            "inf": 1.0,
        }
    )
    df.loc[rng.random(N) < 0.2, "t"] = pd.NaT
    df.loc[20, "inf"], df.loc[50, "inf"] = np.inf, -np.inf
    path = tmp_path_factory.mktemp("summary")
    df.to_parquet(path / "t.parquet", row_group_size=6)
    dim = pd.DataFrame({"k": np.arange(9), "q": 1})
    dim.to_parquet(path / "dim.parquet", row_group_size=2)
    return path


@pytest.fixture
def frame(table):
    return scan(str(table / "t.parquet"))


@pytest.fixture
def shuffled(table, frame, monkeypatch):
    """The rows after a join that hashes them: apart from their neighbours."""
    monkeypatch.setattr(cost, "BROADCAST_MAX_ROWS", 0)
    monkeypatch.setattr(cost, "MERGE_ON_ONE_MAX_ROWS", 0)
    return frame.join(scan(str(table / "dim.parquet")), on="k")


def check(query, split=True, rtol=1e-9, atol=1e-9):
    whole = query.collect(use_physical_planner=True)
    plan = plan_distributed(query._get_optimized_plan())
    assert (not plan.fallbacks) is split
    for n in (1, 3, 20):
        result = simulate(plan, n)
        tm.assert_frame_equal(result, whole, rtol=rtol, atol=atol)


@pytest.mark.parametrize("name", [*FUNCTIONS, *OF_NUMBERS])
def test_function(frame, shuffled, name):
    # one function a query: another one could ask for the rows this one needs
    function = {**FUNCTIONS, **OF_NUMBERS}[name]
    columns = NUMBERS + OTHERS if name in FUNCTIONS else list(NUMBERS)
    if name == "cum_sum_over_all":
        # the engine has no running total of a masked bool over a window
        columns.remove("B")
    values = [function(col(column)).alias(f"{column}_o") for column in columns]
    single = function(col("f32")).alias("o")
    for rows in (frame, shuffled):
        check(rows.select("id", *values))
        check(rows.select("id", single), rtol=1e-5, atol=1e-5)


EXPRESSIONS = {
    "fill_value": col("i").shift(2, fill_value=0),
    "two_columns": col("x").rolling_cov(col("i"), 5),
    "share": col("i").cum_sum() / col("i").sum(),
    "change": col("i") / col("i").shift(1) - 1,
    "computed_argument": (col("i") * 2 + 1).cum_sum(),
    "both_sides": col("x").ffill().fill_null(0) + col("i").shift(-1),
    "several": (col("i").shift(1) + col("i").cum_max() * 2 - col("i").min()),
    "condition": when(col("i") > col("i").mean()).then(col("x").ffill()).otherwise(0.0),
    "since_first": col("t") - col("t").min(),
    "nan_total": col("inf").cum_sum(),
    "inf_window": col("inf").rolling_sum(3),
}


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
@pytest.mark.parametrize("name", list(EXPRESSIONS))
def test_expression(frame, shuffled, name):
    check(frame.select("id", EXPRESSIONS[name].alias("o")))
    check(shuffled.select(EXPRESSIONS[name].alias("o")))


@pytest.mark.parametrize(
    "predicate",
    [
        col("x") > col("x").mean(),
        col("i").cum_sum() > 500,
        col("i") > col("i").shift(1),
        (col("x").ffill() > 0) & (col("i") < col("i").max()),
    ],
)
def test_filter(frame, shuffled, predicate):
    check(frame.filter(predicate))
    check(shuffled.filter(predicate).select("id", "x"))
    # rows that no longer are evenly spread, or none
    check(frame.filter(predicate).with_columns(col("i").cum_sum().alias("c")))
    empty = frame.filter(col("id") < 0)
    check(empty.filter(predicate))


def test_row_index_and_slice(frame, shuffled):
    check(frame.with_row_index("n", offset=5))
    check(frame.filter(col("b")).slice(7, 30))
    check(frame.gather_every(7, 3))
    check(shuffled.reverse().select("id"))


@pytest.mark.parametrize(
    "expr", [col("s").cum_sum(), col("t").mean(), col("x").median(), col("x").rank()]
)
def test_without_a_summary_on_one_worker(frame, expr):
    check(frame.select("id", expr.alias("o")), split=False)
