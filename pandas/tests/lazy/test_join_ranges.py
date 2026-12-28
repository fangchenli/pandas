"""Outer joins of files whose row order is seen, by ranges of their key
(pandas/lazy/physical/join/ranges.py)."""

import bisect
import warnings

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
    MemoryBudgetWarning,
)

pa = pytest.importorskip("pyarrow")

from pandas.lazy.physical import range_parts
from pandas.lazy.physical.join import ranges as join_ranges
from pandas.lazy.physical.range_parts import (
    key_bounds,
    key_ranges,
)

KINDS = [
    "int",
    "sorted",
    "one value",
    "Int64",
    "int32[pyarrow]",
    "str",
    "text[pyarrow]",
    "date32[pyarrow]",
    "datetime64[ms]",
]


def as_kind(values, kind):
    """Keys of a kind; every ninth value of those that can be is missing."""
    missing = values % 9 == 4
    if kind == "int":
        return values
    if kind == "sorted":
        return np.sort(values)
    if kind == "one value":
        return np.where(values % 5, 77, values)
    if kind == "Int64":
        return pd.array(np.where(missing, None, values), dtype="Int64")
    if kind == "int32[pyarrow]":
        return pd.array(np.where(missing, None, values), dtype=kind)
    if kind.startswith("date"):
        days = pd.Timestamp("2020-01-01") + pd.to_timedelta(values, unit="D")
        return pd.Series(days).mask(missing).astype(kind).array
    texts = np.array([f"key {v}" if v % 13 else "" for v in values], dtype=object)
    dtype = "str" if kind == "str" else pd.ArrowDtype(pa.string())
    return pd.array(np.where(missing, None, texts), dtype=dtype)


@pytest.fixture(scope="module", params=KINDS)
def tables(request, tmp_path_factory):
    rng = np.random.default_rng(7)
    left = pd.DataFrame(
        {
            "k": as_kind(rng.integers(-500, 1_500, 9_000), request.param),
            "j": rng.integers(0, 3, 9_000),
            "v": np.arange(9_000),
            "s": pd.array(rng.choice(["a", "bb", None], 9_000), dtype="str"),
        }
    )
    right = pd.DataFrame(
        {
            "k": as_kind(rng.integers(0, 2_000, 3_000), request.param),
            "j": rng.integers(0, 3, 3_000),
            "w": rng.standard_normal(3_000),
        }
    )
    if request.param == "one value":
        right = right.drop_duplicates("k")
    folder = tmp_path_factory.mktemp("ranges")
    left.to_parquet(folder / "left.parquet", index=False, row_group_size=1_000)
    right.to_parquet(folder / "right.parquet", index=False, row_group_size=1_000)
    # (a text type of Arrow comes back from a file as pandas' own)
    left, right = (pd.read_parquet(folder / f"{t}.parquet") for t in ("left", "right"))
    return left, right, folder


@pytest.fixture
def small_ranges(monkeypatch):
    """Ranges of a few KB; the list of how many there were for each join."""
    monkeypatch.setattr(join_ranges, "_MIN_RANGE", 2_000)
    seen = []
    orig = range_parts.key_bounds

    def counted(samples, n):
        bounds = orig(samples, n)
        seen.append(len(bounds) + 1)
        return bounds

    monkeypatch.setattr(join_ranges, "key_bounds", counted)
    return seen


QUERIES = {
    "on": lambda a, b: a.join(b.select("k", "w"), on="k", how="outer"),
    "two keys": lambda a, b: a.join(b, on=["k", "j"], how="outer"),
    "two names": lambda a, b: a.join(
        b.select(col("k").alias("z"), "w"), left_on="k", right_on="z", how="outer"
    ),
    "filters": lambda a, b: (
        a.filter(col("v") > 1_000)
        .join(b.filter(col("w") > 0).select("k", "w"), on="k", how="outer")
        .filter(col("j").is_null() | (col("j") < 2))
    ),
    "held right": lambda a, b: a.join(b.distinct("k"), on="k", how="outer"),
    "no left rows": lambda a, b: a.filter(col("v") < 0).join(b, on="k", how="outer"),
    "no right rows": lambda a, b: a.join(b.filter(col("w") > 99), on="k", how="outer"),
}


@pytest.mark.parametrize("budget", ["60KB", "400KB"])
@pytest.mark.parametrize("query", list(QUERIES))
def test_to_a_file(tables, tmp_path, small_ranges, query, budget):
    left, right, folder = tables
    build = QUERIES[query]
    expected = build(left.lazy(), right.lazy()).collect()
    of_files = build(scan(folder / "left.parquet"), scan(folder / "right.parquet"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MemoryBudgetWarning)
        of_files.sink_parquet(tmp_path / "out.parquet", memory_budget=budget)
    got = pd.read_parquet(tmp_path / "out.parquet")
    tm.assert_frame_equal(got, expected.reset_index(drop=True))
    assert len(small_ranges) == 1
    if budget == "60KB" and query != "no left rows":
        assert small_ranges[0] > 5


@pytest.mark.parametrize(
    "above",
    [
        lambda q: q.with_columns(col("v").cum_sum().alias("c")),
        lambda q: q.group_by("j").agg(col("w").first().alias("f")),
        lambda q: q.group_by("j").agg(col("w").median().alias("f")).sort("j"),
        lambda q: q.distinct("j", "s"),
        lambda q: q.head(500),
        lambda q: q,
    ],
    ids=["running sum", "first", "median", "distinct", "head", "nothing"],
)
def test_below_other_operators(tables, small_ranges, above):
    left, right, folder = tables

    def query(a, b):
        return above(a.join(b.select("k", "w"), on="k", how="outer"))

    expected = query(left.lazy(), right.lazy()).collect()
    of_files = query(scan(folder / "left.parquet"), scan(folder / "right.parquet"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MemoryBudgetWarning)
        got = of_files.collect(memory_budget="60KB")
    tm.assert_frame_equal(got, expected)


def test_files_and_memory_are_given_back(tables, tmp_path, small_ranges):
    _, _, folder = tables
    query = QUERIES["on"](scan(folder / "left.parquet"), scan(folder / "right.parquet"))
    budget = MemoryBudget(60_000)
    query.sink_parquet(tmp_path / "out.parquet", memory_budget=budget)
    assert budget.spilled_bytes
    assert budget.used == 0
    assert not list(budget.spill_dir().iterdir())
    budget.close()


def test_held_in_memory_while_it_fits(tables, tmp_path, small_ranges, monkeypatch):
    _, _, folder = tables
    monkeypatch.setattr(range_parts, "_HELD_SHARE", 1)
    query = QUERIES["on"](scan(folder / "left.parquet"), scan(folder / "right.parquet"))
    budget = MemoryBudget(1_000_000)
    query.sink_parquet(tmp_path / "out.parquet", memory_budget=budget)
    assert small_ranges
    assert budget.spilled_bytes == 0
    assert budget.used == 0


class TestRanges:
    @pytest.mark.parametrize("kind", ["string", "large_string"])
    def test_texts(self, kind):
        rng = np.random.default_rng(1)
        letters = np.array(["a", "b", "é", "z", "\x00"])
        for size in (1, 3, 50, 400):
            texts = [
                "".join(rng.choice(letters, rng.integers(0, 4)))
                if rng.random() < 0.9
                else None
                for _ in range(size)
            ]
            keys = pa.array(texts, kind).slice(size // 3)
            bounds = key_bounds([(keys, 1.0)], 9)
            cuts = [text.encode() for text in pa.array(bounds).to_pylist()]
            assert cuts == sorted(set(cuts))
            expected = [
                len(cuts) if text is None else bisect.bisect_right(cuts, text.encode())
                for text in keys.to_pylist()
            ]
            assert key_ranges(keys, bounds).tolist() == expected

    def test_integers(self):
        keys = pa.array([5, None, -3, 2**62, 7, 5])
        bounds = np.array([-3, 5, 6])
        assert key_ranges(keys, bounds).tolist() == [2, 3, 1, 3, 3, 2]
        narrow = np.array([5, -4, 6], dtype=np.int16)
        assert key_ranges(narrow, bounds).tolist() == [2, 0, 3]

    def test_bounds_go_by_bytes(self):
        """Values that stand for more bytes get more of the ranges."""
        samples = [(np.arange(100), 1.0), (np.arange(1_000, 1_100), 9.0)]
        bounds = key_bounds(samples, 10)
        assert len(bounds) == 9
        assert (bounds < 1_000).sum() == 1

    def test_no_values(self):
        for keys in (np.zeros(0, dtype=np.int64), pa.nulls(4, pa.string())):
            bounds = key_bounds([(keys, 1.0)], 10)
            assert len(bounds) == 0
            assert key_ranges(keys, bounds).tolist() == [0] * len(keys)
        assert len(key_bounds([], 10)) == 0
