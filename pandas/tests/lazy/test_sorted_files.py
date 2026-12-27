"""
Sorts that go from Parquet files to a Parquet file in runs: text and
categorical columns carried as codes (physical/text_codes.py), and which sorts
may be split into runs at all.
"""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.engine import batch_ops
from pandas.lazy.parquet_sink import ParquetSink
from pandas.lazy.physical import text_codes
from pandas.lazy.physical.sort import stream as sort_stream

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

BUDGET = 200_000


@pytest.fixture(autouse=True)
def small_blocks(monkeypatch):
    monkeypatch.setattr(sort_stream, "_MIN_BLOCK_ROWS", 50)
    monkeypatch.setattr(sort_stream, "_TAKE_ROWS", 300)
    monkeypatch.setattr(batch_ops, "_CODES_SHARE", 0.1)


@pytest.fixture(params=["ranges", "runs"])
def merges(monkeypatch, request):
    """The number of runs of each merge, or of ranges of each sort by those."""
    seen = []
    merge, by_ranges = sort_stream._merge, sort_stream.sorted_ranges

    def counted(runs, *args):
        seen.append(len(runs))
        return merge(runs, *args)

    def counted_ranges(batches, cuts, *args):
        seen.append(cuts.n_ranges)
        return by_ranges(batches, cuts, *args)

    monkeypatch.setattr(sort_stream, "_merge", counted)
    monkeypatch.setattr(sort_stream, "sorted_ranges", counted_ranges)
    if request.param == "runs":
        monkeypatch.setattr(sort_stream, "first_cuts", lambda *args: None)
    return seen


@pytest.fixture
def coded(monkeypatch):
    """The columns that each sort was given as codes."""
    seen = []
    init = text_codes.TextCodes.__init__

    def noted(self, types):
        seen.append(sorted(types))
        init(self, types)

    monkeypatch.setattr(text_codes.TextCodes, "__init__", noted)
    return seen


def make_frame(n=12_000):
    rng = np.random.default_rng(0)
    mode = np.array(["AIR", "SHIP", "", "TRUCK é"], dtype=object)[rng.integers(0, 4, n)]
    return pd.DataFrame(
        {
            "k": rng.integers(0, 500, n),
            "mode": pd.array(mode, dtype="str"),
            "gaps": pd.array(np.where(rng.random(n) < 0.2, None, mode), dtype="str"),
            "wide": pd.array([f"text {i}" for i in range(n)], dtype="str"),
            "x": rng.normal(0, 1, n),
            "row": np.arange(n),
        }
    )


@pytest.fixture(scope="module")
def frame():
    return make_frame()


@pytest.fixture(scope="module")
def path(frame, tmp_path_factory):
    path = tmp_path_factory.mktemp("sorted") / "in.parquet"
    frame.to_parquet(path, row_group_size=1_000, index=False)
    return path


def sink(query, tmp_path):
    out = tmp_path / "out.parquet"
    query.sink_parquet(out, memory_budget=BUDGET)
    return out


class TestTextCodes:
    @pytest.mark.parametrize("dictionaries", [False, True])
    @pytest.mark.parametrize("kind", [pa.string(), pa.large_string()])
    def test_round_trip(self, kind, dictionaries):
        # plain text, codes, several chunks and no rows; missing values in the
        # codes and in the dictionary itself
        text = [
            pa.array(["b", None, "a"], kind),
            pa.chunked_array(
                [
                    pa.array(["c", "b"], kind).dictionary_encode(),
                    pa.array([None, "d"], kind).dictionary_encode(),
                ]
            ),
            pa.DictionaryArray.from_arrays(
                pa.array([0, 1, None], pa.uint8()), pa.array([None, "a"], kind)
            ),
            pa.array([], kind),
        ]
        codes = text_codes.TextCodes({"t": kind})
        encoded = [codes.encode({"t": arr, "n": 1})["t"] for arr in text]
        assert [arr.dtype for arr in encoded] == [np.dtype("int8")] * 4
        got = codes.decode({"t": np.concatenate(encoded), "n": 1}, dictionaries)
        assert got["n"] == 1
        assert pa.types.is_dictionary(got["t"].type) == dictionaries
        if dictionaries:
            got["t"] = text_codes.as_text(got["t"])
        assert got["t"].type == kind
        expected = ["b", None, "a", "c", "b", None, "d", None, "a", None]
        assert got["t"].to_pylist() == expected

    def test_codes_get_wider(self):
        codes = text_codes.TextCodes({"t": pa.string()})
        text = [pa.array([f"{i}" for i in range(n)]) for n in (100, 1_000, 40_000)]
        widths = [codes.encode({"t": arr})["t"].dtype.name for arr in text]
        assert widths == ["int8", "int16", "int32"]

    def test_categorical_keeps_order_flag(self):
        kind = pa.dictionary(pa.int8(), pa.string(), ordered=True)
        arr = pa.array(["b", "a", None]).dictionary_encode().cast(kind)
        codes = text_codes.TextCodes({"c": kind})
        got = codes.decode(codes.encode({"c": arr}))["c"]
        assert got.type.ordered
        assert got.dictionary.to_pylist() == ["b", "a"]
        assert got.to_pylist() == ["b", "a", None]


class TestCarried:
    """The queries whose sort carries ``mode`` and ``gaps`` as codes, or not."""

    @pytest.mark.parametrize(
        "query, carried",
        [
            (lambda q: q.sort("k"), ["gaps", "mode"]),
            (lambda q: q.sort("k", "row", descending=[True, False]), ["gaps", "mode"]),
            (lambda q: q.sort("mode"), ["gaps"]),
            (lambda q: q.filter(col("x") > 0).sort("k"), ["gaps", "mode"]),
            # (the scan tests the codes)
            (lambda q: q.filter(col("mode") != "AIR").sort("k"), ["gaps", "mode"]),
            (lambda q: q.select("gaps", "k", "row").sort("k"), ["gaps"]),
            (
                lambda q: q.with_columns((col("k") * 2).alias("two")).sort("two"),
                ["gaps", "mode"],
            ),
            (
                lambda q: q.with_columns(col("mode").str.lower().alias("m")).sort("k"),
                ["gaps"],
            ),
            (
                lambda q: q.sort("k").with_columns(col("mode").str.lower().alias("m")),
                ["gaps", "mode"],
            ),
            (lambda q: q.sort("k").filter(col("mode") == "SHIP"), None),
            (lambda q: q.sort("k").select("row", "mode"), None),
        ],
        ids=[
            "one key",
            "two keys",
            "text key",
            "filter",
            "text filter",
            "some columns",
            "computed key",
            "computed text",
            "text computed after",
            "filtered after",
            "some columns after",
        ],
    )
    def test_matches_collect(self, path, tmp_path, merges, coded, query, carried):
        out = sink(query(scan(path)), tmp_path)
        assert merges and merges[0] > 1
        if carried is not None:
            assert coded == [carried]
        expected = query(scan(path)).collect().reset_index(drop=True)
        tm.assert_frame_equal(pd.read_parquet(out), expected)
        # the file has plain text
        schema = pq.read_schema(out)
        assert not any(pa.types.is_dictionary(kind) for kind in schema.types)

    def test_large_dictionaries_are_not_carried(
        self, path, tmp_path, coded, monkeypatch
    ):
        monkeypatch.setattr(batch_ops, "_CODES_SHARE", 0)
        sink(scan(path).sort("k"), tmp_path)
        assert coded == []

    def test_one_file_without_dictionaries(self, frame, tmp_path, merges, coded):
        source = tmp_path / "in"
        source.mkdir()
        frame.iloc[:6_000].to_parquet(source / "0.parquet", row_group_size=1_000)
        frame.iloc[6_000:].to_parquet(
            source / "1.parquet", row_group_size=1_000, use_dictionary=["mode"]
        )
        query = scan(source / "*.parquet").sort("k")
        out = sink(query, tmp_path)
        assert merges[0] > 1
        assert coded == [["mode"]]
        expected = query.collect().reset_index(drop=True)
        tm.assert_frame_equal(pd.read_parquet(out), expected)


class TestCategoricals:
    def write(self, frame, tmp_path, values):
        """Three files, each with categories of its own."""
        source = tmp_path / "in"
        source.mkdir()
        n = len(frame) // 3
        for i in range(3):
            part = frame.iloc[i * n : (i + 1) * n]
            labels = [f"c{i}-{j % values}" for j in range(n)]
            part.assign(c=pd.Categorical(labels)).to_parquet(
                source / f"{i}.parquet", row_group_size=1_000, index=False
            )
        return scan(source / "*.parquet")

    # (100 a file fit into 8-bit codes, 300 together do not)
    @pytest.mark.parametrize("values", [3, 100])
    def test_categories_of_all_batches(self, frame, tmp_path, merges, values):
        query = self.write(frame, tmp_path, values).sort("k")
        got = pd.read_parquet(sink(query, tmp_path))
        assert merges[0] > 1
        expected = query.collect().reset_index(drop=True)
        assert len(got["c"].cat.categories) == 3 * values
        assert set(got["c"].cat.categories) == set(expected["c"].cat.categories)
        tm.assert_frame_equal(got.astype({"c": str}), expected.astype({"c": str}))

    def test_sort_by_a_categorical_is_not_split(self, frame, tmp_path, merges):
        # its order is that of the categories, known at the end
        query = self.write(frame, tmp_path, 100).sort("c", "row")
        got = pd.read_parquet(sink(query, tmp_path))
        assert merges == []
        expected = query.collect().reset_index(drop=True)
        tm.assert_series_equal(got["row"], expected["row"])


@pytest.mark.parametrize(
    "key",
    [
        lambda: col("k").cum_sum() % 97,
        lambda: col("k").shift(1),
        lambda: (col("x") - col("x").mean()) * (col("x") - col("x").mean()),
        lambda: col("k").sum().over("mode"),
    ],
    ids=["running sum", "shift", "distance from the mean", "window"],
)
def test_key_over_other_rows_is_not_split(path, tmp_path, merges, key):
    # (each run had running sums of its own)
    query = scan(path).sort(key(), "row")
    got = pd.read_parquet(sink(query, tmp_path))
    assert merges == []
    tm.assert_frame_equal(got, query.collect().reset_index(drop=True))


def test_sink_takes_dictionaries_for_text(tmp_path):
    """Tables with a text column as text, as codes and as text again, with
    dictionaries of their own, in one row group."""
    schema = pa.schema({"t": pa.large_string(), "n": pa.int64()})
    text = [["a", None, "b"], ["b", "c", None], ["c", "c", "a"], ["d", "a", "a"]]
    path = tmp_path / "out.parquet"
    with ParquetSink(path, row_group_size=1_000) as sink:
        for i, values in enumerate(text):
            arr = pa.array(values, pa.large_string())
            if i in (1, 2):
                arr = arr.dictionary_encode()
            sink.write(pa.table({"t": arr, "n": [i] * 3}), schema)
    got = pq.read_table(path)
    assert got.schema.equals(schema)
    assert got["t"].to_pylist() == [value for part in text for value in part]
    assert got["n"].to_pylist() == [0] * 3 + [1] * 3 + [2] * 3 + [3] * 3
