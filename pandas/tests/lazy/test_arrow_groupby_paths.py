"""Group-bys of Arrow columns that Arrow itself does not run: by places for each
combination of the keys (physical/groupby/places.py), or on numbered keys where there
are many groups (physical/groupby/coded.py)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.backends.arrow import groupby as arrow_groupby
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
    monkeypatch.setattr(places, "_SHARED_ROWS_PER_PLACE", 0.01)
    monkeypatch.setattr(places, "_ROWS_PER_SHARED_PLACE", 0.01)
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


@pytest.mark.parametrize("text", [True, False])
@pytest.mark.parametrize("dtype", ["double[pyarrow]", "float[pyarrow]"])
def test_float_keys_of_few_digits(text, dtype, monkeypatch):
    # such floats differ in their highest bits only: a hash that keeps the lower ones
    # merged groups (with a text key) or took a second for 30,000 rows (without)
    monkeypatch.setattr(gates, "PARALLEL_GROUPBY_MIN_ROWS", 1_000)
    monkeypatch.setattr(gates, "PARALLEL_FACTORIZE_MIN_ROWS", 1_000)
    rng = np.random.default_rng(0)
    n = 30_000
    frame = pd.DataFrame(
        {name: rng.integers(-30, 30, n) * 0.5 for name in ("x", "y", "z")}
    ).astype(dtype)
    frame["t"] = pd.Series(rng.choice(["a", "b"], n), dtype="str")
    frame["v"] = pd.Series(np.arange(n), dtype="int64[pyarrow]")
    names = ["x", "y", "z", "t"] if text else ["x", "y", "z"]
    query = frame.lazy().group_by(*names).agg(col("v").sum().alias("s"))
    got = query.collect()
    want = frame.groupby(names, sort=False)["v"].sum().reset_index(name="s")
    tm.assert_frame_equal(got, want, check_dtype=False)
    assert got["x"].dtype == dtype


class TestFloatKeysInArrow:
    def _group(self, table, keys, aggregations):
        from pandas.lazy.backends.arrow.groupby import arrow_group_by

        return arrow_group_by(table, keys, aggregations)

    @pytest.mark.parametrize("kind", [pa.float64(), pa.float32()])
    def test_keys_come_back(self, kind):
        values = [0.5, -0.0, None, 0.0, float("nan"), float("inf"), 0.5, -1.25]
        column = pa.chunked_array(
            [pa.array(values[:3], kind), pa.array([], kind), pa.array(values[3:], kind)]
        )
        # (a chunk that starts within its buffers)
        column = pa.chunked_array([*column.slice(1).chunks, pa.array([0.5], kind)])
        table = pa.table({"x": column, "i": range(8)})
        got = self._group(
            table, ["x"], [("n", "i", "count"), ("s", "x", "sum"), ("m", "x", "max")]
        )
        assert got.column_names == ["x", "n", "s", "m"]
        assert got.schema.field("x").type == got.schema.field("m").type == kind
        rows = sorted(zip(*got.to_pydict().values(), strict=True))
        assert rows == [
            (-1.25, 1, -1.25, -1.25),
            (0.0, 2, 0.0, 0.0),
            (0.5, 2, 1.0, 0.5),
            (float("inf"), 1, float("inf"), float("inf")),
        ]

    def test_no_rows(self):
        table = pa.table({"x": pa.array([], pa.float64()), "i": pa.array([], "int64")})
        got = self._group(table, ["x"], [("s", "i", "sum")])
        assert got.num_rows == 0 and got.schema.field("x").type == pa.float64()

    def test_distinct_rows(self):
        from pandas.lazy.backends.arrow.groupby import distinct_rows

        table = pa.table({"x": [0.5, None, 0.5, 0.0, -0.0], "i": [1, 1, 1, 2, 2]})
        got = distinct_rows(table)
        assert got.schema == table.schema
        assert got.to_pylist() == [
            {"x": 0.5, "i": 1},
            {"x": None, "i": 1},
            {"x": 0.0, "i": 2},
        ]


@pytest.mark.parametrize("kind", [pa.string(), pa.large_string()])
@pytest.mark.parametrize("func", ["min", "count"])
def test_text_keys_come_back(kind, func):
    texts = pa.array([f"t{i % 700}" for i in range(4_000)], kind)
    table = pa.table({"k": texts, "v": pa.array(range(4_000))})[5:]
    specs = [("low", "v", "min"), ("of key", "k", func)]
    result = arrow_groupby.arrow_group_by(table, ["k"], specs)
    assert result.schema.field("k").type == kind
    assert func == "count" or result.schema.field("of key").type == kind
    result = result.to_pandas().sort_values("low", ignore_index=True)
    assert result["k"].tolist() == [f"t{i % 700}" for i in range(5, 705)]
    assert arrow_groupby.distinct_rows(table.select(["k"])).schema.field("k").type == (
        kind
    )


def test_long_texts_keep_their_offsets(monkeypatch):
    table = pa.table({"k": pa.array(["a", "b"], pa.large_string())})
    short = arrow_groupby.with_short_offsets(table, ["k"])
    assert short.schema.field("k").type == pa.string()
    monkeypatch.setattr(arrow_groupby, "_MAX_SHORT_TEXT_BYTES", 1)
    assert arrow_groupby.with_short_offsets(table, ["k"]) is table
