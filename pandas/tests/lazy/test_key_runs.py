"""
Keys that come several times in a row: hashed once for each run
(pandas/lazy/physical/groupby/keys.py), and batches of them grouped alone
(pandas/lazy/physical/groupby/stream.py).
"""

import itertools

import numpy as np
import pytest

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
from pandas.lazy.physical import batching
from pandas.lazy.physical.groupby import (
    gates,
    keys as groupby_keys,
    numbered,
    stream as groupby_stream,
    table as groupby_table,
)

pa = pytest.importorskip("pyarrow")

N = 20_000


def runs_of(values, rng, mean):
    """``N`` rows of ``values``, each about ``mean`` times in a row."""
    lengths = rng.integers(1, 2 * mean, N)
    picked = np.asarray(values, dtype=object)[rng.integers(0, len(values), N)]
    return np.repeat(picked, lengths)[:N]


@pytest.fixture(params=[1, 4], ids=["one-thread", "four-threads"])
def low(request, monkeypatch):
    monkeypatch.setattr(gates, "PARALLEL_FACTORIZE_MIN_ROWS", 16)
    monkeypatch.setattr(gates, "PARALLEL_GROUPBY_MIN_ROWS", 16)
    monkeypatch.setattr(gates, "BALANCED_BUCKETS_MIN_ROWS", 1_000)
    monkeypatch.setattr(gates, "BUCKET_ROWS", 500)
    with pd.option_context("compute.lazy.threads", request.param):
        yield


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(3)
    ids = rng.integers(-(2**62), 2**62, 2_000)
    texts = ["", "a", "b", "ab", "é", "a longer text", "a longer texT"]
    texts += [f"text {i}" for i in range(400)]
    frame = pd.DataFrame(
        {
            "id": runs_of(ids, rng, 9).astype("int64"),
            "text": pd.Series(runs_of(texts, rng, 5), dtype="str"),
            "small": rng.integers(0, 3, N),
            "v": rng.normal(size=N).round(3),
            "i": rng.integers(-99, 99, N),
        }
    )
    frame.loc[::50, "v"] = np.nan
    return frame


class TestKernels:
    @pytest.mark.parametrize("n", [1, 2, 1023, 1024, 1025, 5_000])
    @pytest.mark.parametrize("columns", [["id"], ["text"], ["id", "text", "small"]])
    def test_run_starts(self, frame, n, columns):
        from pandas._libs.lazy_groupby import key_run_starts

        frame = frame[columns].iloc[:n]
        ints = [frame[c].to_numpy() for c in columns if c != "text"]
        strings = [
            groupby_keys._hash_str_buffers(pa.array(frame[c], pa.large_string()))
            for c in columns
            if c == "text"
        ]
        changed = (frame != frame.shift()).any(axis=1).to_numpy(copy=True)
        changed[0] = True
        for lo, hi in [(0, n), (0, n // 2), (n // 3, n), (n - 1, n)]:
            if lo == hi:
                continue
            out = np.empty(hi - lo, dtype=np.int64)
            found = key_run_starts(ints, strings, lo, hi, out)
            expected = np.flatnonzero(changed[lo:hi]) + lo
            tm.assert_numpy_array_equal(out[:found], expected)

    def test_checks(self):
        from pandas._libs.lazy_groupby import (
            codes_of_runs,
            key_run_starts,
        )

        a = np.arange(5)
        with pytest.raises(ValueError, match="too short"):
            key_run_starts([a], [], 0, 6, np.empty(6, dtype=np.int64))
        with pytest.raises(ValueError, match="too short"):
            data = np.zeros(4, dtype=np.uint8)
            key_run_starts([], [(a, data)], 0, 5, np.empty(5, dtype=np.int64))
        with pytest.raises(ValueError, match="do not fit"):
            key_run_starts([a], [], 0, 5, np.empty(4, dtype=np.int64))
        with pytest.raises(ValueError, match="in order"):
            codes_of_runs(a[:2], a[[3, 1]], 0, 2, np.empty(5, dtype=np.int64))

    def test_codes_of_runs(self):
        starts = np.array([0, 1, 5, 6])
        codes = np.array([3, 1, 3, 0])
        got = groupby_keys._codes_at_runs(codes, starts, 9)
        tm.assert_numpy_array_equal(got, np.array([3, 1, 1, 1, 1, 3, 0, 0, 0]))

    def test_number_keys(self, frame):
        from pandas._libs.lazy_rows import number_keys

        columns = [frame["id"].to_numpy(), frame["small"].to_numpy()]
        codes, reps, sizes = number_keys(columns)
        expected = frame.groupby(["id", "small"], sort=False).ngroup().to_numpy()
        tm.assert_numpy_array_equal(codes, expected, check_dtype=False)
        tm.assert_numpy_array_equal(sizes, np.bincount(expected))
        first = np.unique(expected, return_index=True)[1]
        tm.assert_numpy_array_equal(reps, first)


@pytest.mark.parametrize("ordered", [True, False])
@pytest.mark.parametrize("columns", [["id", "text"], ["text"], ["id"], ["id", "small"]])
@pytest.mark.parametrize("runs", [True, False], ids=["runs", "no-runs"])
def test_codes(frame, low, columns, ordered, runs):
    if not runs:
        frame = frame.sample(frac=1, random_state=0)
    arrays = [
        pa.array(frame[c], pa.large_string()) if c == "text" else frame[c].to_numpy()
        for c in columns
    ]
    if columns == ["id"]:
        codes, n = groupby_keys._parallel_factorize(arrays[0], ordered)
    else:
        ints = [(c, a) for c, a in zip(columns, arrays, strict=True) if c != "text"]
        texts = [
            (c, groupby_keys._hash_str_buffers(a))
            for c, a in zip(columns, arrays, strict=True)
            if c == "text"
        ]
        found = groupby_keys._key_runs([a for _, a in ints], [b for _, b in texts], N)
        assert (found is not None) == (runs and columns != ["id", "small"])
        codes, n = groupby_keys._key_codes(ints, texts, N, ordered)
    expected = frame.groupby(columns, sort=False).ngroup().to_numpy()
    first = np.unique(expected, return_index=True)[1]
    assert n == len(first)
    known = groupby_keys.known_first_rows(codes)
    if ordered:
        tm.assert_numpy_array_equal(codes, expected, check_dtype=False)
        tm.assert_numpy_array_equal(known, first)
    else:
        # one code for each group, and the first row of each
        assert len(set(zip(codes.tolist(), expected.tolist(), strict=True))) == n
        tm.assert_numpy_array_equal(np.sort(known), first)
        tm.assert_numpy_array_equal(codes[known], np.arange(n))
    sizes = groupby_keys.known_group_sizes(codes)
    assert sizes is None or (sizes == np.bincount(codes)).all()


AGGS = [
    col("v").sum().alias("s"),
    col("v").mean().alias("m"),
    col("i").min().alias("lo"),
    col("v").max().alias("hi"),
    col("v").count().alias("n"),
]


@pytest.mark.parametrize(
    "columns", [["id", "text"], ["text"], ["id"], ["text", "small"]]
)
@pytest.mark.parametrize(
    "aggs",
    [
        AGGS,
        [col("v").median().alias("m"), col("i").n_unique().alias("u")],
        [col("text").first().alias("f"), col("v").std().alias("d")],
    ],
)
def test_groups_in_memory(frame, low, columns, aggs):
    query = frame.lazy().group_by(*columns).agg(*aggs)
    result = query.collect()
    expected = query.collect(use_physical_planner=False)
    tm.assert_frame_equal(result, expected, check_dtype=False)
    kept = frame.lazy().filter(col("i") > 0).group_by(*columns).agg(*aggs)
    result = kept.collect()
    expected = kept.collect(use_physical_planner=False)
    tm.assert_frame_equal(result, expected, check_dtype=False)


class TestFiles:
    @pytest.fixture(autouse=True)
    def small(self, monkeypatch):
        monkeypatch.setattr(batching, "MIN_STREAM_ROWS", 1_000)
        monkeypatch.setattr(batching, "STREAM_ROWS", 3_000)
        monkeypatch.setattr(run, "_NUMBERED_ROWS", 1_500)
        monkeypatch.setattr(group_batches, "_TEXT_GROUPS_MIN_ROWS", 0)
        monkeypatch.setattr(group_batches, "_TABLE_MIN_ROWS", 0)
        monkeypatch.setattr(groupby_stream, "_MANY_GROUPS", 100)

    @pytest.fixture
    def ways(self, monkeypatch):
        done = []

        def noted(owner, name):
            run = getattr(owner, name)

            def note(*args, **kwargs):
                done.append(name)
                return run(*args, **kwargs)

            monkeypatch.setattr(owner, name, note)

        noted(groupby_table.GroupTable, "start")
        noted(groupby_stream, "_partial_table")
        noted(numbered.NumberedKeys, "_numbered")
        return done

    @pytest.fixture
    def path(self, frame, tmp_path):
        frame.to_parquet(tmp_path / "t.parquet", index=False, row_group_size=1_500)
        return tmp_path / "t.parquet"

    @pytest.mark.parametrize("aggs", [AGGS, [*AGGS, col("i").first().alias("f")]])
    @pytest.mark.parametrize("budget", ["1GB", 400_000, 100_000])
    def test_batches_alone(self, frame, path, ways, monkeypatch, aggs, budget):
        # rows of a group lie close together: each batch is a partial table, and
        # there is no table of all groups
        monkeypatch.setattr(group_batches, "coded_by_runs", lambda *args: False)
        monkeypatch.setattr(group_batches, "_LEAST_BATCHES_PER_KEY", 0)
        monkeypatch.setattr(groupby_stream, "_LEAST_SHRUNK", 0.5)
        memory = MemoryBudget(10**9 if budget == "1GB" else budget)
        query = scan(path).group_by("id", "text").agg(*aggs)
        result = query.collect(memory_budget=memory)
        expected = frame.lazy().group_by("id", "text").agg(*aggs).collect()
        tm.assert_frame_equal(result, expected, rtol=1e-12)
        assert memory.used == 0
        assert "start" not in ways
        # (a table does not take ``first``: with memory, that is read whole)
        whole = budget == "1GB" and len(aggs) > len(AGGS)
        assert ("_partial_table" in ways) == (not whole)

    def test_other_rows_in_a_table(self, frame, tmp_path, ways):
        frame = frame.sample(frac=1, random_state=0, ignore_index=True)
        frame.to_parquet(tmp_path / "t.parquet", index=False, row_group_size=1_500)
        query = scan(tmp_path / "t.parquet").group_by("small", "text").agg(*AGGS)
        result = query.collect(memory_budget=2_000_000)
        expected = frame.lazy().group_by("small", "text").agg(*AGGS).collect()
        tm.assert_frame_equal(result, expected, rtol=1e-12)
        assert "_numbered" in ways

    @pytest.mark.parametrize("in_runs", [True, False])
    def test_read_whole(self, frame, tmp_path, ways, in_runs):
        if not in_runs:
            frame = frame.sample(frac=1, random_state=0, ignore_index=True)
        frame.to_parquet(tmp_path / "t.parquet", index=False, row_group_size=1_500)
        query = scan(tmp_path / "t.parquet").group_by("text").agg(*AGGS)
        expected = frame.lazy().group_by("text").agg(*AGGS).collect()
        tm.assert_frame_equal(query.collect(), expected, rtol=1e-12)
        assert ("_numbered" in ways) == (not in_runs)


def test_coded_by_runs(frame):
    text = pa.array(frame["text"], pa.large_string())
    ids, small = frame["id"].to_numpy(), frame["small"].to_numpy()

    def by_runs(*sample):
        return groupby_keys.coded_by_runs(list(sample), N)

    assert by_runs(text) and by_runs(ids, text) and by_runs(pa.chunked_array([text]))
    # not in runs, small, with missing values, of other types
    assert not by_runs(text.take(np.random.default_rng(0).permutation(N)))
    assert not by_runs(np.sort(small))
    assert not by_runs(pa.array(["a", None] * 50))
    assert not by_runs(ids.astype(float), text) and not by_runs(ids.view(np.uint64))


def test_texts_joined_as_large(monkeypatch):
    from pandas.lazy.backends.arrow import chunks

    parts = [["a", None, "é"], [], ["", "bcd"], [None]]
    arr = pa.chunked_array([pa.array(part, pa.string()) for part in parts])
    arr = pa.chunked_array([arr.chunk(0).slice(1), *arr.chunks[1:]])
    assert chunks.joined_as_large(arr) is None  # (too few bytes)
    monkeypatch.setattr(chunks, "_PARALLEL_MIN_BYTES", 0)
    with pd.option_context("compute.lazy.threads", 3):
        joined = chunks.joined_as_large(arr)
    joined.validate(full=True)
    assert joined.type == pa.large_string()
    assert joined.to_pylist() == list(itertools.chain([None, "é"], *parts[1:]))


@pytest.mark.parametrize("dtype", ["int64", "int8", "float32", "bool", "M8[ns]"])
def test_long_gather(monkeypatch, dtype):
    from pandas.lazy.physical import gather

    monkeypatch.setattr(gather, "_PARALLEL_INDEX_MIN_ROWS", 10)
    monkeypatch.setattr(gather, "_SPLIT_STRING_TAKE_MIN_ROWS", 10)
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"a": rng.integers(0, 90, 700).astype(dtype)})
    frame["b"] = frame["a"].to_numpy()[::-1]
    arrays = {name: frame[name].to_numpy() for name in frame}
    texts = {"t": pa.array([f"t{i}" for i in range(700)], pa.large_string())}
    rows = rng.integers(0, 700, 900)
    for backwards in (rows, rows - 700):  # (negative ones count from the end)
        out = gather.take_all_columns(arrays, backwards, late=False)
        tm.assert_frame_equal(
            pd.DataFrame(out), frame.iloc[rows].reset_index(drop=True)
        )
    out = gather.take_all_columns({**arrays, **texts}, rows, late=False)
    assert out["t"].to_pylist() == [f"t{i}" for i in rows]
    assert gather.take_all_columns({}, rows, late=False) == {}
    with pytest.raises(IndexError, match="out of bounds"):
        gather.take_all_columns(arrays, rows + 1, late=False)

    @pytest.mark.parametrize("stores, whole", [(20, True), (2_000, False)])
    def test_few_combinations_are_read_whole(
        self, tmp_path, monkeypatch, stores, whole
    ):
        n = 40_000
        rng = np.random.default_rng(0)
        frame = pd.DataFrame(
            {
                "day": rng.integers(0, 50, n),
                "store": rng.integers(0, stores, n).astype("float64"),
                "price": rng.normal(size=n),
            }
        )
        frame.loc[::7, "store"] = np.nan
        frame.to_parquet(tmp_path / "sales.parquet", index=False, row_group_size=2_000)
        answers = []
        many_rows = batches.many_rows

        def noted(*args):
            answers.append(many_rows(*args))
            return answers[-1]

        monkeypatch.setattr(batches, "many_rows", noted)

        def query(sales):
            sums = sales.group_by("day", "store").agg(col("price").sum().alias("total"))
            return sums.sort("day", "store")

        result = query(scan(tmp_path / "sales.parquet")).collect()
        tm.assert_frame_equal(result, query(frame.lazy()).collect())
        assert answers == [not whole]
