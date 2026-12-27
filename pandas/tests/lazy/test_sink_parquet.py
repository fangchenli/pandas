"""``LazyFrame.sink_parquet``: the result written batch by batch, and the
sort that merges spilled runs as a stream (pandas/lazy/physical/sort/stream.py)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.backends.budget import (
    MemoryBudget,
    parse_size,
)
from pandas.lazy.backends.spill import _spill_table
from pandas.lazy.physical.sort import stream as sort_stream

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    rng = np.random.default_rng(5)
    n = 200_000
    frame = pd.DataFrame(
        {
            "a": rng.integers(0, 500, n),
            "b": rng.standard_normal(n),
            "t": pd.array(rng.choice(["x", "yy", "zzz", None], n), dtype="str"),
            "f": np.where(rng.random(n) < 0.05, np.nan, rng.random(n)),
            "when": pd.to_datetime("2020-01-01")
            + pd.to_timedelta(rng.integers(0, 10**6, n), unit="s"),
        }
    )
    path = tmp_path_factory.mktemp("sink") / "in.parquet"
    pq.write_table(
        pa.Table.from_pandas(frame, preserve_index=False), path, row_group_size=10_000
    )
    return frame, str(path)


QUERIES = {
    "rows": lambda f: f.filter(col("a") < 200).select(
        "a", "t", (col("b") * 2).alias("b2")
    ),
    "sort": lambda f: f.sort("a", "b"),
    "sort_ties": lambda f: f.sort("a"),
    "sort_text_desc": lambda f: f.sort("t", "a", descending=[True, False]),
    "sort_nan": lambda f: f.sort("f", descending=True),
    "sort_computed": lambda f: f.sort(col("b") * col("a")),
    "sort_then_rows": lambda f: f.sort("when").with_columns((col("a") + 1).alias("a1")),
    "group_by": lambda f: f.group_by("a").agg(col("b").sum().alias("s")),
    "nothing": lambda f: f.filter(col("a") < 0),
}


@pytest.mark.parametrize("budget", ["256KB", "4MB", "1GB"])
@pytest.mark.parametrize("name", sorted(QUERIES))
def test_matches_collect(data, tmp_path, name, budget):
    frame, path = data
    query = QUERIES[name]
    out = tmp_path / "out.parquet"
    query(scan(path)).sink_parquet(out, memory_budget=budget, row_group_size=30_000)
    expected = query(frame.lazy()).collect().reset_index(drop=True)
    tm.assert_frame_equal(pd.read_parquet(out), expected, check_dtype=False)


def test_sort_spills_runs_and_removes_them(data, tmp_path):
    frame, path = data
    memory = MemoryBudget(parse_size("1MB"))
    out = tmp_path / "out.parquet"
    scan(path).sort("b").sink_parquet(out, memory_budget=memory)
    assert memory.spilled_bytes > 0
    tm.assert_frame_equal(
        pd.read_parquet(out),
        frame.sort_values("b", kind="stable").reset_index(drop=True),
        check_dtype=False,
    )
    assert not list(memory.spill_dir().glob("sort-*"))


def test_row_groups(data, tmp_path):
    _, path = data
    out = tmp_path / "out.parquet"
    scan(path).sink_parquet(out, row_group_size=50_000)
    meta = pq.ParquetFile(out).metadata
    assert meta.num_rows == 200_000
    assert all(meta.row_group(i).num_rows <= 50_000 for i in range(meta.num_row_groups))


def test_in_memory_frame(tmp_path):
    frame = pd.DataFrame({"a": [3, 1, 2], "b": ["x", "y", "z"]}, index=[7, 8, 9])
    out = tmp_path / "out.parquet"
    frame.lazy().sort("a").sink_parquet(out)
    expected = frame.sort_values("a").reset_index(drop=True)
    tm.assert_frame_equal(pd.read_parquet(out), expected, check_dtype=False)


def test_bad_row_group_size(tmp_path):
    with pytest.raises(ValueError, match="row_group_size"):
        pd.DataFrame({"a": [1]}).lazy().sink_parquet(tmp_path / "x", row_group_size=0)


class TestMerge:
    """The merge of sorted runs alone, on blocks small enough that every
    step keeps rows of several runs back."""

    @pytest.mark.parametrize("seed", range(6))
    def test_merge_is_a_stable_sort(self, seed, tmp_path, monkeypatch):
        monkeypatch.setattr(sort_stream, "_MAX_BLOCK_ROWS", 7)
        monkeypatch.setattr(sort_stream, "_MIN_BLOCK_ROWS", 5)
        rng = np.random.default_rng(seed)
        n = 3_000
        keys = rng.integers(0, 40, n)
        rows = np.arange(n)
        batches = [
            {"k": keys[i : i + 250], "row": rows[i : i + 250]} for i in range(0, n, 250)
        ]
        memory = MemoryBudget(parse_size("16KB"))
        memory.use_spill_root(tmp_path)

        def order(arrays):
            return np.argsort(np.asarray(arrays["k"]), kind="stable")

        out = list(sort_stream.sorted_stream(iter(batches), order, memory, None, ["k"]))
        assert len(out) > 1
        got = np.concatenate([o["row"] for o in out])
        tm.assert_numpy_array_equal(got, np.argsort(keys, kind="stable"))
        memory.close()

    @pytest.mark.parametrize("kind", ["sorted", "nearly sorted", "reversed", "one key"])
    def test_steps_of_ordered_input(self, kind, tmp_path, monkeypatch):
        """What each step sorts: input in order is read through once, not a
        block of every run for each step."""
        monkeypatch.setattr(sort_stream, "_MAX_BLOCK_ROWS", 50)
        monkeypatch.setattr(sort_stream, "_MIN_BLOCK_ROWS", 50)
        n = 20_000
        rows = np.arange(n)
        keys = {
            "sorted": rows,
            "nearly sorted": rows + np.random.default_rng(0).integers(0, 60, n),
            "reversed": rows[::-1].copy(),
            "one key": np.zeros(n, dtype=np.int64),
        }[kind]
        batches = [
            {"k": keys[i : i + 250], "row": rows[i : i + 250]} for i in range(0, n, 250)
        ]
        memory = MemoryBudget(parse_size("64KB"))
        memory.use_spill_root(tmp_path)
        sorted_rows = []

        def order(arrays):
            sorted_rows.append(len(arrays["k"]))
            return np.argsort(np.asarray(arrays["k"]), kind="stable")

        out = list(sort_stream.sorted_stream(iter(batches), order, memory, None, ["k"]))
        assert len(out) > 10
        got = np.concatenate([o["row"] for o in out])
        tm.assert_numpy_array_equal(got, np.argsort(keys, kind="stable"))
        # once for the runs, once for the merge, the first and last rows of
        # the blocks, and what overlaps
        assert sum(sorted_rows) < 3 * n
        memory.close()

    def test_runs_of_different_types(self):
        """A column that some runs have as integers, some as floats, and codes
        of different widths."""
        schemas = [
            _spill_table({"a": a, "c": c, "t": pa.array(["x"])}).schema
            for a, c in [
                (np.zeros(1, "i8"), np.zeros(1, "i1")),
                (np.zeros(1, "f8"), np.zeros(1, "i2")),
            ]
        ]
        common = sort_stream._common_schema(schemas)
        assert common.types == [pa.float64(), pa.int16(), pa.string()]


def test_write_error_is_raised(tmp_path):
    frame = pd.DataFrame({"a": range(10)})
    with pytest.raises(OSError, match="such"):
        frame.lazy().sink_parquet(tmp_path / "no" / "such" / "folder" / "x.parquet")
