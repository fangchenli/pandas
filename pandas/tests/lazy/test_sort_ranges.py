"""
Sorts larger than their budget by ranges of the first key
(pandas/lazy/physical/sort/ranges.py).
"""

import numpy as np
import pyarrow as pa
import pytest

from pandas._libs.lazy_rows import ranges_of

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.physical.sort import (
    ranges as sort_ranges,
    stream as sort_stream,
)
from pandas.lazy.physical.sort.ranges import Cuts

BUDGET = 200_000


@pytest.mark.parametrize("n_bounds", [0, 1, 2, 3, 4, 7, 8, 255, 256])
def test_ranges_of(n_bounds):
    rng = np.random.default_rng(n_bounds)
    ends = [np.iinfo(np.int64).min, np.iinfo(np.int64).max]
    bounds = np.unique(rng.integers(-500, 500, n_bounds))
    for cuts in (bounds, np.unique(np.append(bounds, ends[1]))):
        values = np.concatenate([rng.integers(-600, 600, 1_000), cuts, ends])
        out = np.full(len(values), -1, dtype=np.intp)
        ranges_of(values, cuts, out, 0, 10)
        assert (out[10:] == -1).all()
        ranges_of(values, cuts, out, 10, len(values))
        tm.assert_numpy_array_equal(out, np.searchsorted(cuts, values, side="right"))
    with pytest.raises(ValueError, match="range"):
        ranges_of(values, cuts, out, 0, len(values) + 1)


def _keys():
    rng = np.random.default_rng(2)
    n = 4_000
    ints = rng.integers(-300, 300, n)
    floats = np.round(rng.normal(size=n), 2)
    floats[rng.random(n) < 0.1] = np.nan
    special = rng.choice([0.0, -0.0, np.inf, -np.inf, 1e-300, -1e-300, np.nan], n)
    days = pd.Timestamp("1970-01-05") + pd.to_timedelta(ints, unit="h")
    days = days.to_numpy().copy()
    days[rng.random(n) < 0.1] = np.datetime64("NaT", "ns")
    none = rng.random(n) < 0.1
    text = [f"{'é' if i % 5 == 0 else ''}{i}" for i in ints]
    return {
        "int64": ints,
        "int8": (ints % 100).astype(np.int8),
        "uint64": ints.astype(np.uint64),
        "wide": rng.integers(-(2**63), 2**63 - 1, n, endpoint=True),
        "bool": ints > 0,
        "float": floats,
        "float32": floats.astype(np.float32),
        "special": special,
        "datetime": days,
        "timedelta": days - np.datetime64("1970-01-01", "ns"),
        "arrow_int": pa.array(ints, mask=none),
        "arrow_float": pa.array(floats, mask=none),
        "arrow_bool": pa.array(ints > 0, mask=none),
        "arrow_date": pa.array(ints, mask=none).cast(pa.int32()).cast(pa.date32()),
        "arrow_time": pa.array(ints, mask=none).cast(pa.timestamp("us")),
        "text": pa.array(text, mask=none),
        "large_text": pa.array(text, mask=none, type=pa.large_string()),
    }


class TestCuts:
    @pytest.mark.parametrize("name", _keys())
    @pytest.mark.parametrize("descending", [False, True])
    def test_in_the_order_of_the_sort(self, name, descending):
        key = _keys()[name]
        half = len(key) // 2
        cuts = Cuts.of([key[:half], key[half:]], descending, 9)
        ranges = cuts(key)
        assert ranges.min() >= 0
        assert 1 < len(np.unique(ranges)) <= cuts.n_ranges <= 9
        values = pd.Series(key if isinstance(key, np.ndarray) else key.to_pylist())
        if name == "uint64":
            values = values.astype("uint64")
        rank = values.rank(method="dense", ascending=not descending).to_numpy()
        frame = pd.DataFrame({"rank": rank, "range": ranges})
        missing = frame["rank"].isna()
        assert (frame["range"][missing] == cuts.n_ranges - 1).all()
        spans = frame[~missing].groupby("rank")["range"].agg(["min", "max"])
        # equal values are in one range, and later ones in none before it
        assert (spans["min"] == spans["max"]).all()
        assert spans["min"].is_monotonic_increasing

    def test_batches_of_another_type(self):
        ints = np.arange(1_000) % 91
        cuts = Cuts.of([ints], False, 8)
        halves = np.array([-np.inf, 0.5, 10.0, 90.5, 1e300, np.nan])
        got = cuts(halves)
        assert got[0] == got[1] == cuts(np.array([0]))[0]
        assert got[2] == cuts(np.array([10]))[0]
        assert (got[3:] == cuts.n_ranges - 1).all()
        cuts = Cuts.of([ints / 2], True, 8)
        tm.assert_numpy_array_equal(cuts(ints), cuts(ints.astype(float)))

    @pytest.mark.parametrize(
        "keys",
        [
            # all one value, or none
            [np.full(100, np.nan)],
            [pa.nulls(100, pa.string())],
            # in order already, or the other way round
            [np.arange(100), np.arange(100, 200)],
            [np.arange(200, 100, -1), np.arange(100, 0, -1)],
            # no order known here, or not one type
            [np.array(["a", "b"], dtype=object)],
            [pa.array([b"a", b"b"])],
            [np.arange(100), pa.array(["a"] * 100)],
        ],
    )
    def test_none(self, keys):
        cuts = Cuts.of(keys, False, 8)
        assert cuts is None or cuts.n_ranges == 2


def make_frame(n=20_000):
    rng = np.random.default_rng(8)
    frame = pd.DataFrame(
        {
            "k": rng.integers(-(10**9), 10**9, n),
            "few": rng.integers(0, 4, n),
            "x": np.where(rng.random(n) < 0.1, np.nan, rng.normal(size=n)),
            "one": np.where(rng.random(n) < 0.97, 7, rng.integers(0, 99, n)),
            "drift": np.arange(n) // 3 + rng.integers(0, 50, n),
            "row": np.arange(n),
        }
    )
    frame["t"] = pd.Series([f"text {k % 5000}" for k in frame["k"]], dtype="str")
    frame.loc[rng.random(n) < 0.1, "t"] = None
    return frame


@pytest.fixture(scope="module")
def frame():
    return make_frame()


@pytest.fixture(scope="module")
def path(frame, tmp_path_factory):
    path = tmp_path_factory.mktemp("sort_ranges") / "f.parquet"
    frame.to_parquet(path, index=False, row_group_size=1_000)
    return path


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(sort_ranges, "_SMALL_RANGE", 1)


@pytest.fixture
def calls(monkeypatch):
    seen = []
    for name in ("sorted_ranges", "_merge"):
        original = getattr(sort_stream, name)

        def noted(*args, name=name, original=original):
            seen.append(name)
            return original(*args)

        monkeypatch.setattr(sort_stream, name, noted)
    return seen


@pytest.mark.parametrize("n_ranges", [2, 256])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize(
    "by, merged",
    [
        (["k"], False),
        (["x", "k"], False),
        (["t"], False),
        (["few", "x"], True),
        (["few"], True),
        (["one"], True),
    ],
)
def test_sort(
    frame, path, tmp_path, small, calls, monkeypatch, by, merged, descending, n_ranges
):
    monkeypatch.setattr(sort_ranges, "_RANGES", n_ranges)
    query = scan(path).sort(*by, descending=descending)
    query.sink_parquet(tmp_path / "out", memory_budget=BUDGET)
    result = pd.read_parquet(tmp_path / "out")
    expected = frame.sort_values(by, ascending=not descending, kind="stable")
    tm.assert_frame_equal(result, expected.reset_index(drop=True))
    assert calls[0] == "sorted_ranges"
    if merged:
        # (some range is larger than what is sorted at once)
        assert "_merge" in calls or calls.count("sorted_ranges") > 1


def test_input_about_in_order_is_merged(frame, path, tmp_path, calls):
    query = scan(path).sort("drift")
    query.sink_parquet(tmp_path / "out", memory_budget=BUDGET)
    expected = frame.sort_values("drift", kind="stable", ignore_index=True)
    tm.assert_frame_equal(pd.read_parquet(tmp_path / "out"), expected)
    assert calls == ["_merge"]


def test_batches_go_on_as_they_are_sorted(frame, path, small, calls):
    query = scan(path).sort("k").with_columns(col("row").cum_sum().alias("c"))
    result = query.collect(memory_budget=BUDGET)
    expected = frame.sort_values("k", ignore_index=True)
    expected["c"] = expected["row"].cumsum()
    tm.assert_frame_equal(result, expected)
    assert calls[0] == "sorted_ranges"
