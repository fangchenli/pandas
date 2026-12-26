"""Group-bys of Arrow columns that Arrow itself does not run: by places for each
combination of the keys (physical/groupby/places.py), or on numbered keys where there
are many groups (physical/groupby/coded.py)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.physical.groupby import (
    acero,
    aggregate,
    coded,
    gates,
    places,
)

pa = pytest.importorskip("pyarrow")

AGGS = ["sum", "count", "mean", "min", "max"]


@pytest.fixture(params=[1, 1 << 40], ids=["threads", "one"])
def low_gates(request, monkeypatch):
    monkeypatch.setattr(places, "_SHARED_ROWS", request.param)
    monkeypatch.setattr(places, "_ROWS_PER_PLACE", 0.01)
    monkeypatch.setattr(gates, "PARALLEL_GROUPBY_MIN_ROWS", 10)


@pytest.fixture
def no_acero(monkeypatch):
    def taken(*args):
        raise AssertionError("grouped by Arrow")

    monkeypatch.setattr(acero, "group_table", taken)


def _frame(n, seed, missing, backend="pyarrow", chunked=False):
    rng = np.random.default_rng(seed)
    days = pd.Timestamp("2024-02-28") + pd.to_timedelta(rng.integers(0, 4, n), "D")
    frame = pd.DataFrame(
        {
            "small": rng.integers(-3, 4, n).astype("int8"),
            "large": rng.integers(0, 5, n) * 10**12,
            "many": rng.integers(0, 10**9, n),
            "truth": rng.random(n) < 0.5,
            "time": days,
            "whole": rng.integers(-100, 100, n),
            "short": rng.integers(0, 200, n).astype("uint8"),
            "part": rng.integers(-100, 100, n) / 4,
        }
    )
    frame = frame.convert_dtypes(dtype_backend=backend)
    if backend == "pyarrow":
        frame["small"] = frame["small"].astype("int8[pyarrow]")
        frame["short"] = frame["short"].astype("uint8[pyarrow]")
        frame["date"] = frame["time"].astype("date32[pyarrow]")
    frame = frame.mask(rng.random(frame.shape) < missing)
    if chunked:
        # (chunks that are slices, so that their bits do not start a byte)
        frame = pd.concat([frame[3:51], frame[51:52], frame[60:]], ignore_index=True)
    return frame


def _query(frame, keys, filtered):
    source = frame.lazy()
    if filtered:
        source = source.filter(col("part") < 10)
    return source.group_by(*keys).agg(
        *(
            getattr(col(name), func)().alias(f"{name} {func}")
            for name in ("whole", "short", "part")
            for func in AGGS
        )
    )


def _check(query):
    result = query.collect()
    expected = query.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(result, expected, rtol=1e-12)
    return result


@pytest.mark.parametrize(
    "keys",
    [
        ["small"],
        ["truth"],
        ["time"],
        ["small", "truth"],
        ["date", "small", "truth"],
    ],
)
@pytest.mark.parametrize("missing", [0, 0.2])
@pytest.mark.parametrize("filtered", [False, True])
@pytest.mark.parametrize("chunked", [False, True])
def test_places(low_gates, request, keys, missing, filtered, chunked):
    if not missing or "time" not in keys:
        request.getfixturevalue("no_acero")
    _check(_query(_frame(2000, 0, missing, chunked=chunked), keys, filtered))


@pytest.mark.parametrize("missing", [0, 0.2])
@pytest.mark.parametrize("keys", [["many"], ["truth", "many"], ["many", "time"]])
@pytest.mark.parametrize("filtered", [False, True])
def test_many_groups(low_gates, no_acero, missing, keys, filtered):
    _check(_query(_frame(2000, 1, missing), keys, filtered))


@pytest.mark.parametrize("missing", [0, 0.2])
@pytest.mark.parametrize("keys", [["small"], ["truth", "small"]])
def test_masked_columns(low_gates, no_acero, missing, keys):
    _check(_query(_frame(2000, 2, missing, backend="numpy_nullable"), keys, False))


@pytest.mark.parametrize("name", ["whole", "part", "small"])
def test_nothing_but_missing_values(low_gates, name):
    frame = _frame(300, 3, 0)
    dropped = frame["small"] != 1 if name != "small" else frame["small"].notna()
    frame[name] = frame[name].mask(dropped)
    result = _check(_query(frame, ["small"], False))
    if name == "whole":
        assert result["whole min"].isna().sum() == len(result) - 1
        assert (result["whole sum"] == 0).sum() == len(result) - 1


def test_infinities(low_gates, no_acero):
    values = [np.inf, -np.inf, np.inf, 1.0, None, -np.inf]
    frame = pd.DataFrame({"small": [0, 0, 1, 1, 2, 3], "part": values})
    frame = frame.convert_dtypes(dtype_backend="pyarrow")
    query = frame.lazy().group_by("small")
    _check(query.agg(*(getattr(col("part"), f)().alias(f) for f in AGGS)))


def test_large_integers(low_gates):
    # sums that a float does not hold, with and without missing values
    n = 400
    whole = pd.Series(2**53 + np.arange(n), dtype="int64[pyarrow]")
    for keys in (np.arange(n) % 3, np.arange(n) * 10**10 // 2):
        frame = pd.DataFrame({"k": keys, "whole": whole})
        frame = frame.convert_dtypes(dtype_backend="pyarrow")
        for data in (frame, frame.apply(lambda c: c.mask(np.arange(n) % 7 == 0))):
            query = (
                data.lazy()
                .group_by("k")
                .agg(col("whole").sum().alias("s"), col("k").count().alias("n"))
            )
            _check(query)


def test_range_of_an_int64(low_gates):
    ends = [np.iinfo("int64").min, np.iinfo("int64").max, None, 0]
    frame = pd.DataFrame({"k": pd.array(ends * 100, dtype="int64[pyarrow]"), "v": 1})
    frame = frame.convert_dtypes(dtype_backend="pyarrow")
    aggs = col("v").sum().alias("sum"), col("k").max().alias("max")
    _check(frame.lazy().group_by("k").agg(*aggs))


def test_which_way(monkeypatch):
    monkeypatch.setattr(gates, "PARALLEL_GROUPBY_MIN_ROWS", 10)
    frame = _frame(5000, 4, 0.1)
    specs = [("s", "whole", "sum")]
    data = {name: frame[name].array._pa_array for name in frame}
    assert coded._coded_beats_acero(data, ["many"], specs)
    assert not coded._coded_beats_acero(data, ["large"], specs)
    assert not coded._coded_beats_acero(data, ["part"], specs)
    assert not coded._coded_beats_acero(data, ["many"], [("s", "whole", "std")])
    # counts are Arrow columns like the sums beside them
    node = frame.lazy().group_by("small").agg(col("whole").count().alias("n"))
    found = []
    whole = aggregate.PhysicalHashAggregate._coded_result
    monkeypatch.setattr(
        aggregate.PhysicalHashAggregate,
        "_coded_result",
        lambda *args: found.append(whole(*args)) or found[-1],
    )
    node.collect()
    assert found and isinstance(found[0]["n"], pa.Array)
