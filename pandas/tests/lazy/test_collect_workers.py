"""``collect(workers=...)``."""

import warnings

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    cost,
    scan,
)
from pandas.lazy.backends.convert import (
    LazyFallbackWarning,
    StrictModeError,
)
from pandas.lazy.backends.spill import SpillConfig

pytest.importorskip("pyarrow")

from pandas.lazy.distributed import (
    LocalWorkers,
    plan_distributed,
)
from pandas.lazy.distributed.simulate import simulate


@pytest.fixture(scope="module")
def workers():
    with LocalWorkers(2, threads=1, n_partitions=3) as pool:
        yield pool


@pytest.fixture
def ldf(tmp_path):
    n = 600
    rng = np.random.default_rng(2)
    frame = pd.DataFrame(
        {"k": rng.integers(0, 9, n), "x": rng.normal(size=n), "id": np.arange(n)}
    )
    frame["s"] = rng.choice(list("abcd"), n)
    frame.to_parquet(tmp_path / "t.parquet", row_group_size=50)
    return scan(tmp_path / "t.parquet")


def test_same_as_here(workers, ldf):
    query = ldf.filter(col("x") > 0).group_by("k").agg(col("id").sum().alias("s"))
    with tm.assert_produces_warning(None):
        result = query.collect(workers=workers)
    tm.assert_frame_equal(result, query.collect(use_physical_planner=False))
    assert {run.partition for run in workers.stage_runs} == {0, 1, 2}
    # the pool can be used again
    tm.assert_frame_equal(
        ldf.collect(workers=workers), ldf.collect(use_physical_planner=False)
    )
    tm.assert_frame_equal(
        query.collect(workers=workers, optimize=False),
        query.collect(use_physical_planner=False),
    )


@pytest.mark.parametrize(
    "option",
    [
        {"engine": "numpy"},
        {"streaming": True},
        {"preserve_index": True},
        {"spill_config": SpillConfig(enabled=True)},
    ],
)
def test_options_it_does_not_have(workers, ldf, option):
    (name,) = option
    with pytest.raises(ValueError, match=f"workers cannot be combined with {name}"):
        ldf.collect(workers=workers, **option)


@pytest.mark.parametrize("reason", ["refused", "lambda"])
def test_query_that_cannot_be_distributed(workers, ldf, reason, monkeypatch):
    monkeypatch.setattr(cost, "MERGE_ON_ONE_MAX_ROWS", 0)
    if reason == "refused":
        query, match = ldf.set_index("k"), "an index carried"
    else:
        largest = col("x").rolling_apply(3, lambda values: values.max())
        query, match = ldf.select("id", largest.alias("m")), "cannot be sent"
    expected = query.collect(use_physical_planner=True)
    with tm.assert_produces_warning(LazyFallbackWarning, match=match):
        result = query.collect(workers=workers)
    tm.assert_frame_equal(result, expected)
    with pytest.raises(StrictModeError, match=match):
        query.collect(workers=workers, strict=True)


def test_other_errors_are_not_hidden(workers, ldf, tmp_path):
    query = ldf.filter(col("x") > 0)
    (tmp_path / "t.parquet").unlink()
    with pytest.raises(OSError, match="t.parquet"):
        query.collect(workers=workers)


def test_frames_in_memory_stay_here(ldf):
    class NotUsed:
        def run(self, plan):
            raise AssertionError

    frame = pd.DataFrame({"k": [2, 1, 2], "x": [1, 2, 3]})
    query = frame.lazy().group_by("k").agg(col("x").sum().alias("s"))
    expected = query.collect(use_physical_planner=True)
    tm.assert_frame_equal(query.collect(workers=NotUsed()), expected)


def test_strict_reaches_the_workers(workers, ldf):
    # evaluated by eager pandas: there is no kernel for both together
    query = ldf.group_by("k").agg(
        col("s").max().alias("m"), col("x").median().alias("f")
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LazyFallbackWarning)
        expected = query.collect(use_physical_planner=True)
    try:
        query.collect(use_physical_planner=True, strict=True)
    except StrictModeError:
        with pytest.raises(StrictModeError):
            query.collect(workers=workers, strict=True)
    else:
        pytest.skip("no longer a fallback: use another function here")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LazyFallbackWarning)
        tm.assert_frame_equal(query.collect(workers=workers), expected)


def test_relaxed_order_moves_no_positions(workers, ldf, tmp_path, monkeypatch):
    monkeypatch.setattr(cost, "BROADCAST_MAX_ROWS", 0)
    other = pd.DataFrame({"k": np.arange(9), "name": list("abcdefghi")})
    other.to_parquet(tmp_path / "o.parquet", row_group_size=2)
    query = ldf.join(scan(tmp_path / "o.parquet"), on="k")
    expected = query.collect(use_physical_planner=False)
    result = query.collect(workers=workers, order="relaxed")
    result = result.sort_values("id", ignore_index=True)
    tm.assert_frame_equal(result, expected.sort_values("id", ignore_index=True))
    assert not any(e.with_positions for e in workers.last_plan.exchanges)
    tm.assert_frame_equal(query.collect(workers=workers), expected)
    assert any(e.with_positions for e in workers.last_plan.exchanges)


@pytest.mark.parametrize("n", [1, 2, 5])
def test_relaxed_order_keeps_a_last_sort(ldf, n, monkeypatch):
    monkeypatch.setattr(cost, "MERGE_ON_ONE_MAX_ROWS", 0)
    for query in (ldf.sort("k"), ldf.sort("x").head(20), ldf.sort("x").tail(9)):
        plan = plan_distributed(query._get_optimized_plan(), ordered=False)
        key = (
            "k"
            if query.collect(use_physical_planner=False)["k"].is_monotonic_increasing
            else "x"
        )
        result = simulate(plan, n)
        tm.assert_series_equal(
            result[key], query.collect(use_physical_planner=False)[key]
        )
