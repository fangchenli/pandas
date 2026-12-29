"""
Group-bys whose keys have few possible values (``physical/groupby/places.py``), and
batches of a file that are grouped by the threads that read them.
"""

import itertools

import numpy as np
import pyarrow as pa
import pyarrow.parquet
import pytest

from pandas._libs.lazy_rows import (
    aggregate_at_places,
    smallest_and_largest,
    values_of_codes,
)

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.backends.budget import MemoryBudget
from pandas.lazy.engine import (
    batches,
    group_batches,
    run,
)
from pandas.lazy.physical import (
    batching,
    fused,
)
from pandas.lazy.physical.base import SELECTION_COL
from pandas.lazy.physical.groupby import (
    coded,
    places,
    reduce,
    stream,
)
from pandas.lazy.physical.scan import parquet

INTS = ["int8", "int16", "int32", "int64", "uint8", "uint16", "uint32"]


@pytest.fixture(params=[1, 1 << 40], ids=["threads", "one"])
def shared_rows(request, monkeypatch):
    monkeypatch.setattr(places, "_SHARED_ROWS", request.param)
    monkeypatch.setattr(places, "_TURN_ROWS", 7)


@pytest.fixture
def placed(monkeypatch):
    """What each call of ``aggregates_by_place`` gave: True for groups."""
    calls = []
    whole = places.aggregates_by_place

    def recorded(*args):
        out = whole(*args)
        calls.append(out is not None)
        return out

    monkeypatch.setattr(coded, "aggregates_by_place", recorded)
    monkeypatch.setattr(stream, "aggregates_by_place", recorded)
    return calls


def _expected(frame, keys, specs, selection=None):
    """By rows, with Python's own dictionaries."""
    groups = {}
    for i in range(len(frame[keys[0]])):
        if selection is None or selection[i]:
            groups.setdefault(tuple(frame[k][i] for k in keys), []).append(i)
    out = {name: [] for name, _, _ in specs}
    for rows in groups.values():
        for name, column, func in specs:
            values = frame[column][rows]
            values = values[values == values]
            if func == "count":
                out[name].append(len(values))
            elif func == "sum":
                out[name].append(values.sum())
            elif len(values) < 1 + (func in ("std", "var")):
                out[name].append(np.nan)
            elif func in ("std", "var"):
                out[name].append(getattr(values.astype("float64"), func)(ddof=1))
            else:
                out[name].append(getattr(values, func)())
    return out, [rows[0] for rows in groups.values()]


class TestAggregatesByPlace:
    @pytest.mark.parametrize("dtype", [*INTS, "bool", "float64"])
    @pytest.mark.parametrize("selected", [False, True])
    def test_values(self, dtype, selected, shared_rows):
        rng = np.random.default_rng(1)
        n = 3_000
        values = rng.integers(0, 100, n)
        if dtype == "bool":
            values = values > 50
        elif np.dtype(dtype).kind in "if":
            values = values - 50
        values = values.astype(dtype)
        if dtype == "float64":
            values[rng.random(n) < 0.3] = np.nan
        frame = {"k": rng.integers(-3, 4, n), "v": values}
        funcs = ["count", "sum", "min", "max", "std", "var"]
        if dtype != "int64":
            funcs.append("mean")
        specs = [(func, "v", func) for func in funcs]
        selection = rng.random(n) < 0.4 if selected else None
        out, reps = places.aggregates_by_place(frame, ["k"], specs, selection)
        expected, rows = _expected(frame, ["k"], specs, selection)
        assert reps.tolist() == rows
        for name in funcs:
            tm.assert_almost_equal(out[name], np.array(expected[name]), rtol=1e-12)
        assert out["count"].dtype == np.int64
        assert out["min"].dtype == out["max"].dtype == values.dtype
        kind = {"f": "float64", "u": "uint64"}.get(values.dtype.kind, "int64")
        assert out["sum"].dtype == kind

    def test_spread(self, shared_rows):
        # values far from 0 that differ little, and groups that some threads do not see
        rng = np.random.default_rng(5)
        n = 4_000
        key = rng.integers(0, 5, n)
        key[-3:] = 6
        key[:2], key[2], key[3] = 7, 8, 9
        value = key * 1e6 + rng.integers(0, 3, n)
        value[key == 4] = 0.1  # no spread at all
        value[3] = np.inf
        value[rng.random(n) < 0.1] = np.nan
        frame = {"k": key, "v": value}
        specs = [("std", "v", "std"), ("var", "v", "var"), ("n", "v", "count")]
        out, reps = places.aggregates_by_place(frame, ["k"], specs)
        groups = pd.DataFrame(frame).groupby("k", sort=False)["v"]
        for func in ("std", "var"):
            expected = groups.agg(func).to_numpy()
            tm.assert_almost_equal(out[func], expected, rtol=1e-9)
        assert out["std"][key[reps] == 4].tolist() == [0]

    @pytest.mark.parametrize("dtype", INTS)
    def test_key_types(self, dtype, shared_rows):
        rng = np.random.default_rng(2)
        info = np.iinfo(dtype)
        near = rng.integers(0, 9, 2_000)
        for start in (info.min, info.max - 9, 0):
            if start == np.iinfo(np.int64).min:
                start += 1  # (that is NaT)
            frame = {"k": (near + start).astype(dtype), "k2": near % 3}
            specs = [("n", "k2", "count"), ("s", "k2", "sum")]
            for keys in (["k"], ["k", "k2"], ["k2", "k"]):
                out, reps = places.aggregates_by_place(frame, keys, specs)
                expected, rows = _expected(frame, keys, specs)
                assert reps.tolist() == rows
                assert out["n"].tolist() == expected["n"]
                assert out["s"].tolist() == expected["s"]

    def test_dates(self):
        days = np.arange("2020-01-01", "2020-03-01", dtype="M8[D]").astype("M8[ns]")
        key = np.random.default_rng(3).permutation(np.tile(days, 20))
        frame = {"k": key, "v": np.ones(len(key))}
        specs = [("n", "v", "count")]
        out, reps = places.aggregates_by_place(frame, ["k"], specs)
        assert out["n"].tolist() == [20] * len(days)
        tm.assert_numpy_array_equal(np.sort(key[reps]), days)
        # one that is no whole number of days later, which the sample may not have
        for i in range(0, len(key), 7):
            other = key.copy()
            other[i] += np.timedelta64(1, "ns")
            found = places.aggregates_by_place({**frame, "k": other}, ["k"], specs)
            assert found is None

    @pytest.mark.parametrize(
        "key",
        [
            np.array([1, 2] * 50, dtype="uint64"),
            np.array([1.0, 2.5] * 50),
            np.array([1.0, np.inf] * 50),
            np.array([2.0**60, 2.0**60 + 1024] * 50),
            np.array([1.0, 2.0] * 50, dtype="float32"),
            np.array(["2020", "NaT"] * 50, dtype="M8[ns]"),
            np.arange(100),
            # (farther from each other than an int64 can say)
            np.array([-(2**63) + 1, 2**63 - 1] * 50),
            np.array([], dtype="int64"),
        ],
    )
    def test_other_keys(self, key):
        frame = {"k": key, "v": np.ones(len(key))}
        assert places.aggregates_by_place(frame, ["k"], [("n", "v", "sum")]) is None

    @pytest.mark.parametrize("step", [1, 7])
    def test_float_keys(self, step, shared_rows):
        # whole numbers beside missing ones, which are in no group
        rng = np.random.default_rng(4)
        key = rng.integers(-4, 5, 3_000) * float(step)
        key[rng.random(3_000) < 0.2] = np.nan
        key[key == 0] = rng.choice([0.0, -0.0], (key == 0).sum())
        frame = {"k": key, "k2": rng.integers(0, 3, 3_000), "v": rng.random(3_000)}
        specs = [("n", "v", "count"), ("s", "v", "sum")]
        for keys in (["k"], ["k2", "k"]):
            out, reps = places.aggregates_by_place(frame, keys, specs)
            expected, rows = _expected(frame, keys, specs, key == key)
            assert reps.tolist() == rows
            assert out["n"].tolist() == expected["n"]
            tm.assert_almost_equal(out["s"], np.array(expected["s"]), rtol=1e-12)

    @pytest.mark.parametrize("other", [0.5, np.inf, 1e300])
    def test_float_key_that_is_not_whole(self, other):
        # (the sample may not have it)
        for i in range(0, 1_000, 37):
            key = np.tile(np.arange(5.0), 200)
            key[i] = other
            frame = {"k": key, "v": key}
            assert places.aggregates_by_place(frame, ["k"], [("n", "v", "sum")]) is None

    def test_missing_keys_alone(self):
        frame = {"k": np.full(100, np.nan), "v": np.ones(100)}
        out, reps = places.aggregates_by_place(frame, ["k"], [("s", "v", "sum")])
        assert len(out["s"]) == len(reps) == 0

    @pytest.mark.parametrize("rows_per_piece", [1, 1 << 14])
    @pytest.mark.parametrize("kind", ["int64", "date32[day]", "timestamp[us]", "bool"])
    def test_pieces_of_arrow_columns(
        self, kind, rows_per_piece, shared_rows, monkeypatch
    ):
        monkeypatch.setattr(places, "_ROWS_PER_PIECE", rows_per_piece)
        rng = np.random.default_rng(5)
        n = 2_000
        k = rng.integers(0, 2 if kind == "bool" else 9, n)
        no_key, no_value = rng.random((2, n)) < [[0.1], [0.3]]
        v = rng.integers(0, 50, n)
        whole = {
            "k": pa.array(k.astype("i4"), mask=no_key).cast(
                pa.int64() if kind == "timestamp[us]" else pa.int32()
            ),
            "v": pa.array(v.astype("f8"), mask=no_value),
        }
        whole["k"] = whole["k"].cast(kind)
        # (each column has its own pieces, which begin within a byte of the bits)
        frame = {
            name: pa.chunked_array(
                [column[a:b] for a, b in itertools.pairwise(cuts)], column.type
            )
            for (name, column), cuts in zip(
                whole.items(), [[0, 3, 3, 700, 1_999, n], [0, 13, 701, n]], strict=True
            )
        }
        specs = [(f, "v", f) for f in ("count", "sum", "min", "max")]
        out, reps = places.aggregates_by_place(frame, ["k"], specs)
        plain = {"k": k, "v": np.where(no_value, np.nan, v)}
        expected, rows = _expected(plain, ["k"], specs, ~no_key)
        assert reps.tolist() == rows
        for name in expected:
            assert out[name].to_pylist() == expected[name]

    def test_other_aggregates(self):
        key = np.zeros(100, dtype=np.int64)
        for dtype, func in [
            ("int64", "median"),
            ("int64", "mean"),
            ("uint64", "sum"),
            ("float32", "sum"),
        ]:
            frame = {"k": key, "v": np.ones(100, dtype=dtype)}
            assert places.aggregates_by_place(frame, ["k"], [("o", "v", func)]) is None

    def test_infinities(self, shared_rows):
        values = np.array([np.inf, -np.inf, np.inf, 1.0, np.nan, -np.inf] * 100)
        frame = {"k": np.array([0, 0, 1, 1, 2, 3] * 100), "v": values}
        specs = [(f, "v", f) for f in ("sum", "min", "max", "count")]
        out, _ = places.aggregates_by_place(frame, ["k"], specs)
        inf, nan = np.inf, np.nan
        tm.assert_numpy_array_equal(out["sum"], np.array([nan, inf, 0.0, -inf]))
        tm.assert_numpy_array_equal(out["min"], np.array([-inf, 1.0, nan, -inf]))
        tm.assert_numpy_array_equal(out["max"], np.array([inf, inf, nan, -inf]))
        assert out["count"].tolist() == [200, 200, 0, 100]

    def test_strided_and_read_only(self):
        both = np.arange(400).reshape(200, 2) % 6
        key, values = both[:, 0], both[:, 1]
        both.flags.writeable = False
        out, _ = places.aggregates_by_place(
            {"k": key, "v": values}, ["k"], [("s", "v", "sum")]
        )
        expected, _ = _expected({"k": key, "v": values}, ["k"], [("s", "v", "sum")])
        assert out["s"].tolist() == expected["s"]


class TestKernels:
    @pytest.mark.parametrize("dtype", ["int8", "uint32", "int64", "float64"])
    def test_smallest_and_largest(self, dtype):
        values = np.random.default_rng(6).permutation(1_500).astype(dtype)
        for lo, hi in [(0, 1_500), (3, 4), (511, 1_100)]:
            some = values[lo:hi]
            found = smallest_and_largest(values, None, lo, hi)
            assert found == (some.min(), some.max())
        assert smallest_and_largest(values, None, 5, 5) is None
        bits = np.packbits(values > 100, bitorder="little")
        some = values[values > 100]
        found = smallest_and_largest(values, (bits, 0), 0, 1_500)
        assert found == (some.min(), some.max())
        with pytest.raises(ValueError, match="no such rows"):
            smallest_and_largest(values, None, 0, 1_501)

    def test_smallest_and_largest_of_floats(self):
        nan = np.nan
        assert smallest_and_largest(np.array([nan, 3.0, -2.0]), None, 0, 3) == (-2, 3)
        assert smallest_and_largest(np.array([nan, nan]), None, 0, 2) is None
        for other in (0.5, np.inf, -np.inf, 2.0**53, -1e300):
            for values in ([other], [other, other], [nan, other]):
                with pytest.raises(ValueError, match="not a whole number"):
                    smallest_and_largest(np.array(values), None, 0, len(values))

    def test_no_place_for_a_row(self):
        key = np.array([0, 1, 2, 9])
        rows, first = np.zeros((2, 4), dtype=np.int64)
        args = [(key, None, 0, 3, 1, 1)], []
        assert aggregate_at_places(*args, 0, 3, None, rows, first)
        assert not aggregate_at_places(*args, 0, 4, None, rows, first)

    @pytest.mark.parametrize("n_sums", [1, 2, 3, 4, 5, 8, 9])
    @pytest.mark.parametrize("missing", [False, True])
    def test_sums_side_by_side(self, n_sums, missing):
        # the same bits as added one by one, which few rows a call are
        rng = np.random.default_rng(n_sums)
        n = 3_000
        key = rng.integers(0, 6, n)
        columns = [
            rng.normal(size=n) * 10.0 ** rng.integers(-9, 9, n) for _ in "ab" * 5
        ]
        columns = [(values, None) for values in columns[:n_sums]]
        if missing:
            columns[0][0][::5] = np.nan
            columns[-1][0][7] = np.inf
            bits = pa.array(rng.random(n + 3) < 0.7).buffers()[1]
            columns[n_sums // 2] = (
                rng.integers(0, 99, n).astype(np.int32),
                (np.frombuffer(bits, np.uint8), 3),
            )

        def added(rows_at_once):
            rows, first = np.zeros((2, 7), dtype=np.int64)
            steps = [(0, np.zeros(14), *column) for column in columns]
            steps += [(3, np.zeros(7, dtype=np.int64), *column) for column in columns]
            keys = [(key, None, 0, 6, 1, 1)]
            for lo in range(0, n, rows_at_once):
                hi = min(lo + rows_at_once, n)
                assert aggregate_at_places(keys, steps, lo, hi, None, rows, first)
            return [*(out for _, out, _, _ in steps), rows, first]

        expected = added(20)
        for rows_at_once in (n, 1_000):
            for found, wanted in zip(added(rows_at_once), expected, strict=True):
                tm.assert_numpy_array_equal(found, wanted)

    def test_wrong_input(self):
        key = np.array([0, 1, 2])
        rows, first = np.zeros((2, 4), dtype=np.int64)
        with pytest.raises(ValueError, match="no such rows"):
            aggregate_at_places([(key, None, 0, 3, 1, 1)], [], 0, 4, None, rows, first)
        with pytest.raises(ValueError, match="do not fill"):
            aggregate_at_places([(key, None, 0, 3, 1, 2)], [], 0, 3, None, rows, first)
        with pytest.raises(ValueError, match="as many places"):
            aggregate_at_places([(key, None, 0, 4, 1, 1)], [], 0, 3, None, rows, first)
        bits = np.zeros(1, dtype=np.uint8), 6
        with pytest.raises(ValueError, match="fewer bits"):
            aggregate_at_places([(key, bits, 0, 3, 1, 1)], [], 0, 3, None, rows, first)

    @pytest.mark.parametrize("dtype", ["int8", "int32", "int64"])
    def test_values_of_codes(self, dtype):
        out = np.zeros(4, dtype=np.int64)
        values = np.array([5, 6, 7])
        values_of_codes(np.array([2, 0, 0, 1], dtype=dtype), values, out)
        assert out.tolist() == [7, 5, 5, 6]
        with pytest.raises(IndexError):
            values_of_codes(np.array([2, 0, 0, 3], dtype=dtype), values, out)
        with pytest.raises(ValueError, match="a place for each"):
            values_of_codes(np.array([2], dtype=dtype), values, out)


AGGS = [
    col("x").sum().alias("s"),
    col("x").count().alias("n"),
    col("i").min().alias("lo"),
    col("i").max().alias("hi"),
    col("x").mean().alias("m"),
]


@pytest.fixture
def frame():
    rng = np.random.default_rng(4)
    n = 40_000
    small = rng.integers(-5, 20, n)
    x = rng.integers(0, 100, n) / 4
    x[rng.random(n) < 0.1] = np.nan
    return pd.DataFrame(
        {
            "small": small,
            "day": pd.Timestamp("2020") + pd.to_timedelta(small, unit="D"),
            "text": pd.Series([f"t{v % 7}" for v in small], dtype="str"),
            "wide": small * 10**12,
            "i": rng.integers(-99, 99, n).astype("int32"),
            "x": x,
        }
    )


KEYS = [["small"], ["day"], ["text"], ["wide"], ["small", "day"], ["text", "small"]]


@pytest.mark.parametrize("keys", KEYS)
def test_in_memory(frame, keys, placed, shared_rows, monkeypatch):
    query = frame.lazy().filter(col("i") < 50).group_by(*keys).agg(*AGGS)
    result = query.collect()
    assert any(placed) == ("text" not in keys)
    monkeypatch.setattr(coded, "aggregates_by_place", lambda *args: None)
    tm.assert_frame_equal(result, query.collect(), rtol=1e-12)


class TestBatches:
    @pytest.fixture(autouse=True)
    def small_batches(self, monkeypatch):
        monkeypatch.setattr(batching, "MIN_STREAM_ROWS", 1_000)
        monkeypatch.setattr(batching, "STREAM_ROWS", 2_000)
        monkeypatch.setattr(group_batches, "_FEW_GROUPS", 0.02)
        monkeypatch.setattr(group_batches, "_TEXT_GROUPS_MIN_ROWS", 0)
        monkeypatch.setattr(run, "_NUMBERED_ROWS", 1_000)

    @pytest.fixture
    def grouped(self, monkeypatch):
        """The batches that were grouped by the thread that read them."""
        calls = []
        whole = stream._batch_groups

        def recorded(*args):
            calls.append(args[-1])
            return whole(*args)

        monkeypatch.setattr(stream, "_batch_groups", recorded)
        return calls

    @pytest.mark.parametrize("keys", KEYS)
    @pytest.mark.parametrize("filtered", [False, True])
    @pytest.mark.parametrize("budget", [10**9, 1_000_000])
    def test_few_groups(self, frame, tmp_path, keys, filtered, budget, grouped):
        path = tmp_path / "t.parquet"
        frame.to_parquet(path, index=False, row_group_size=2_000)

        def query(source):
            if filtered:
                source = source.filter(col("i") * 2 < 50)
            return source.group_by(*keys).agg(*AGGS)

        memory = MemoryBudget(budget)
        result = query(scan(path)).collect(memory_budget=memory)
        expected = query(frame.lazy()).collect()
        tm.assert_frame_equal(result, expected, rtol=1e-12)
        assert memory.used == 0
        assert len(grouped) > 5

    @pytest.mark.parametrize("backend", [None, "pyarrow", "numpy_nullable"])
    @pytest.mark.parametrize("keys", [["t"], ["w"], ["whole"], ["b", "t"], ["d"]])
    @pytest.mark.parametrize("budget", [10**9, 100_000])
    def test_most_rows_kept(self, tmp_path, monkeypatch, backend, keys, budget):
        # the rows that a filter drops stay in place, also where only they have
        # missing values
        rng = np.random.default_rng(3)
        n = 20_000
        k = rng.integers(0, 100, n)
        texts = np.array(["a", "b", None, "c"], dtype=object)
        table = pa.table(
            {
                "k": k,
                "t": pa.array(texts[rng.integers(0, 4, n)]),
                "w": rng.integers(0, 5, n),
                "whole": pa.array(rng.integers(0, 9, n), mask=k > 90),
                "v": pa.array(rng.random(n), mask=(k > 95) | (k < 3)),
                "b": pa.array(k % 2 == 0, mask=k > 90),
                "d": pa.array(rng.integers(0, 9, n).astype("M8[D]"), mask=k > 90),
            }
        )
        path = tmp_path / "t.parquet"
        pa.parquet.write_table(table, path, row_group_size=2_000)
        monkeypatch.setattr(group_batches, "_FEW_GROUPS", 0.5)
        marked = []
        whole = parquet.PhysicalParquetScan._read_kept_rows

        def recorded(self, *args):
            out = whole(self, *args)
            marked.append(SELECTION_COL in out and not out[SELECTION_COL].all())
            return out

        monkeypatch.setattr(parquet.PhysicalParquetScan, "_read_kept_rows", recorded)
        source = scan(path) if backend is None else scan(path, dtype_backend=backend)
        query = (
            source.filter(col("k") <= 90)
            .with_columns((col("v") * (1 - col("k"))).alias("x"))
            .group_by(*keys)
            .agg(
                *(
                    getattr(col(name), func)().alias(f"{name}_{func}")
                    for name in ("whole", "v", "x", "k")
                    for func in ("sum", "mean", "count", "min")
                )
            )
        )
        result = query.collect(memory_budget=MemoryBudget(budget))
        assert len(marked) > 5 and all(marked)
        monkeypatch.setattr(fused, "DEFER_SELECTION_MIN_FRACTION", 2.0)
        marked.clear()
        expected = query.collect()
        assert not any(marked)
        tm.assert_frame_equal(result, expected, rtol=1e-12)

    @pytest.mark.parametrize("keys", KEYS)
    def test_no_table_beside_partial_tables(
        self, frame, tmp_path, keys, monkeypatch, grouped
    ):
        # batches on their way when the first one shows few groups come as rows
        monkeypatch.setattr(stream, "_MANY_GROUPS", 1)
        path = tmp_path / "t.parquet"
        frame.to_parquet(path, index=False, row_group_size=2_000)
        result = scan(path).group_by(*keys).agg(*AGGS).collect(memory_budget=10**9)
        expected = frame.lazy().group_by(*keys).agg(*AGGS).collect()
        tm.assert_frame_equal(result, expected, rtol=1e-12)
        assert len(grouped) > 5

    @pytest.mark.parametrize("budget", [10**9, 400_000])
    @pytest.mark.parametrize("keys", [["k"], ["k", "small"]])
    def test_more_groups_later(self, frame, tmp_path, budget, keys, grouped):
        # the first batches have few groups, the others about one for each row
        n = len(frame)
        key = frame["small"].to_numpy(copy=True)
        key[n // 2 :] = np.random.default_rng(5).integers(0, n, n - n // 2)
        frame["k"] = key
        path = tmp_path / "t.parquet"
        frame.to_parquet(path, index=False, row_group_size=2_000)
        result = scan(path).group_by(*keys).agg(*AGGS).collect(memory_budget=budget)
        expected = frame.lazy().group_by(*keys).agg(*AGGS).collect()
        tm.assert_frame_equal(result, expected, rtol=1e-12)
        assert 5 < len(grouped) < 20

    def test_which_have_few(self, tmp_path, monkeypatch):
        rng = np.random.default_rng(6)
        n = 20_000
        frame = pd.DataFrame(
            {
                "some": rng.integers(0, 100, n) * 10**9,
                "later": np.arange(n) // 20 * 10**9,
                "near": rng.permutation(n),
            }
        )
        path = tmp_path / "t.parquet"
        frame.to_parquet(path, index=False, row_group_size=1_000)
        monkeypatch.setattr(group_batches, "_GROUP_SAMPLE_ROWS", 800)
        found = []
        whole = batches.few_groups

        def recorded(*args):
            found.append(whole(*args))
            return found[-1]

        monkeypatch.setattr(batches, "few_groups", recorded)

        def few(key):
            found.clear()
            result = scan(path).group_by(key).agg(col("near").sum().alias("s"))
            expected = frame.lazy().group_by(key).agg(col("near").sum().alias("s"))
            tm.assert_frame_equal(result.collect(), expected.collect())
            return found

        assert few("some") == [False]  # (a small file)
        monkeypatch.setattr(group_batches, "_SOME_GROUPS_MIN_ROWS", 0)
        assert few("some") == [True]
        assert few("later") == [False]
        assert few("near") == [True]  # (by its range)
        monkeypatch.setattr(group_batches, "_SOME_VALUES", 1_000)
        assert few("near") == [False]


@pytest.mark.parametrize("rows_per_key, by_place", [(10, False), (100, True)])
def test_sums_of_one_key(monkeypatch, rows_per_key, by_place):
    # (few values of the key are faster by place, many by a bincount)
    monkeypatch.setattr(reduce, "_BY_PLACE_MIN_ROWS", 0)
    rng = np.random.default_rng(0)
    n = 5_000
    keys = rng.integers(0, n // rows_per_key, n)
    arrays = {"k": keys, "v": rng.random(n)}
    specs = [("s", "v", "sum"), ("n", "v", "count")]
    out = reduce._direct_address_grouped_arrays(arrays, ["k"], specs)
    assert (out is None) == by_place
    assert reduce._direct_address_grouped_arrays(arrays, ["k"], specs[1:]) is not None
