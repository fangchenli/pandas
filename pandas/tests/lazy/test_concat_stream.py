"""Concats of files whose batches go on to the operator above
(``PhysicalConcat.execute_batches``)."""

import warnings

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
    scan,
)
from pandas.lazy.backends.budget import (
    MemoryBudget,
    MemoryBudgetWarning,
)
from pandas.lazy.physical import (
    batching,
    reshape,
)
from pandas.lazy.physical.distinct import stream as distinct_stream
from pandas.lazy.physical.join import memory as join_memory

pytest.importorskip("pyarrow")

N = 6_000


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    rng = np.random.default_rng(5)

    def frame(n, keys):
        return pd.DataFrame(
            {
                "k": rng.integers(0, keys, n),
                "s": pd.array(rng.choice(["a", "bb", None], n), dtype="str"),
                "x": np.round(rng.normal(0, 9, n), 1),
                "row": np.arange(n),
                "t": pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(n), "h"),
            }
        )

    a, b = frame(N, 900), frame(N // 2, 1_800)
    frames = {
        "a": a,
        "b": b,
        "narrow": b.astype({"k": "int32"}),
        "float": b.assign(k=b["k"] / 2),
        "masked": b.astype({"k": "Int64"}),
        "seconds": b.assign(t=b["t"].astype("datetime64[s]")),
        "turned": b[["row", "t", "x", "s", "k"]],
        "labels": b.assign(s=b["s"].astype("category")),
        "small": pd.DataFrame({"k": np.arange(0, 1_800, 3), "z": np.arange(600)}),
    }
    folder = tmp_path_factory.mktemp("concat")
    paths = {}
    for name, table in frames.items():
        paths[name] = folder / f"{name}.parquet"
        table.to_parquet(paths[name], index=False, row_group_size=500)
    return {name: pd.read_parquet(path) for name, path in paths.items()}, paths


@pytest.fixture
def streamed(monkeypatch):
    """The rows of each batch that a concat gave."""
    monkeypatch.setattr(batching, "MIN_STREAM_ROWS", 500)
    monkeypatch.setattr(join_memory, "_MIN_BATCH_ROWS", 500)
    monkeypatch.setattr(distinct_stream, "_SAMPLE_ROWS", 100)
    seen = []
    orig = reshape.PhysicalConcat.execute_batches

    def execute_batches(self, context):
        for batch in orig(self, context):
            seen.append(len(next(iter(batch.values()))))
            yield batch

    monkeypatch.setattr(reshape.PhysicalConcat, "execute_batches", execute_batches)
    return seen


def check(tables, tmp_path, build, budget="100KB"):
    """``build`` over the files, collected and written, against the frames."""
    frames, paths = tables
    expected = build({name: f.lazy() for name, f in frames.items()}).collect()
    expected = expected.reset_index(drop=True)
    query = build({name: scan(path) for name, path in paths.items()})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MemoryBudgetWarning)
        got = query.collect(memory_budget=budget)
        tm.assert_frame_equal(got.reset_index(drop=True), expected)
        query.sink_parquet(tmp_path / "out.parquet", memory_budget=budget)
    got = pd.read_parquet(tmp_path / "out.parquet")
    tm.assert_frame_equal(got, expected)


ABOVE = {
    "sum": lambda q, t: q.group_by("k").agg(col("x").sum().alias("n")),
    "median": lambda q, t: q.group_by("k").agg(col("x").median().alias("n")),
    "first": lambda q, t: q.group_by("s").agg(
        col("row").first().alias("f"), col("row").last().alias("l")
    ),
    "totals": lambda q, t: q.agg(col("x").sum().alias("n"), col("k").max().alias("m")),
    "distinct": lambda q, t: q.distinct("k"),
    "window": lambda q, t: q.with_columns(col("x").sum().over("k").alias("w")),
    "running sum": lambda q, t: q.with_columns(col("row").cum_sum().alias("c")),
    "left join": lambda q, t: (
        q.join(t["small"], on="k", how="left")
        .group_by("s")
        .agg(col("z").sum().alias("z"))
    ),
    "join": lambda q, t: (
        q.join(t["small"], on="k").group_by("z").agg(col("x").sum().alias("n"))
    ),
    "join in order": lambda q, t: q.join(t["small"], on="k"),
    "two joins": lambda q, t: (
        t["small"]
        .join(q, on="k")
        .join(t["b"].distinct("k").select("k", col("x").alias("y")), on="k")
        .select("k", "z", "x", "y")
        .sort("k", "x", "z")
    ),
    "filter": lambda q, t: q.with_columns((col("x") * 2).alias("d")).filter(
        col("d") > 9
    ),
    "limit": lambda q, t: q.head(N + 200),
    "from the mean": lambda q, t: q.with_columns(
        (col("row") - col("row").mean()).alias("d")
    ),
    "concat": lambda q, t: (
        concat([q, t["b"].filter(col("x") > 0)])
        .group_by("k")
        .agg(col("row").count().alias("n"))
    ),
    "sort": lambda q, t: q.sort("k", "row", "x"),
}


@pytest.mark.parametrize("above", list(ABOVE))
def test_consumers(tables, tmp_path, streamed, above):
    check(tables, tmp_path, lambda t: ABOVE[above](concat([t["a"], t["b"]]), t))
    if above not in ("limit", "from the mean"):
        assert len(streamed) > 10


@pytest.mark.parametrize("other", ["narrow", "float", "masked", "seconds", "turned"])
@pytest.mark.parametrize("above", ["sum", "median", "distinct", "window", "filter"])
def test_inputs_of_other_types(tables, tmp_path, streamed, other, above):
    """Every batch comes in the types and order of the whole."""
    check(tables, tmp_path, lambda t: ABOVE[above](concat([t["a"], t[other]]), t))
    if other in ("narrow", "float", "turned"):
        assert len(streamed) > 10


def test_labels(tables, tmp_path, streamed):
    """A categorical beside text: known as text only when put together."""
    check(
        tables,
        tmp_path,
        lambda t: (
            concat([t["a"], t["labels"]]).group_by("k").agg(col("s").count().alias("n"))
        ),
    )
    assert not streamed


INPUTS = {
    "filtered": lambda t: [t["a"].filter(col("x") > 3), t["b"]],
    "no rows first": lambda t: [t["a"].filter(col("x") > 1_000), t["b"]],
    "no rows": lambda t: [t["a"].filter(col("x") > 999), t["b"].filter(col("x") > 999)],
    "join": lambda t: [
        t["a"].join(t["small"], on="k").select("k", "s", "x", "row", "t"),
        t["b"],
    ],
    "group-by": lambda t: [
        t["a"].select("k", "x"),
        t["b"].group_by("k").agg(col("x").max().alias("x")),
    ],
    "same twice": lambda t: [t["a"], t["a"]],
    "one": lambda t: [t["a"]],
    "computed": lambda t: [
        t["a"].select("k", (col("x") + 1).alias("x")),
        t["b"].select("k", (col("x") - col("x").mean()).alias("x")),
    ],
}


@pytest.mark.parametrize("above", ["sum", "median", "distinct", "window"])
@pytest.mark.parametrize("inputs", list(INPUTS))
def test_inputs(tables, tmp_path, streamed, inputs, above):
    check(tables, tmp_path, lambda t: ABOVE[above](concat(INPUTS[inputs](t)), t))


def test_a_frame_with_an_index_beside_a_file(tables, streamed):
    frames, paths = tables
    other = frames["b"].set_index(np.arange(len(frames["b"])) * 2)
    parts = concat([other.lazy(), scan(paths["a"])])
    got = parts.group_by("k").agg(col("x").sum().alias("n")).collect(memory_budget=9**5)
    both = pd.concat([frames["b"], frames["a"]], ignore_index=True).lazy()
    expected = both.group_by("k").agg(col("x").sum().alias("n")).collect()
    tm.assert_frame_equal(got, expected)
    assert len(streamed) > 10


def test_read_whole_when_it_fits(tables, streamed):
    _, paths = tables
    query = concat([scan(paths["a"]), scan(paths["b"])])
    query.group_by("k").agg(col("x").median().alias("m")).collect(memory_budget="1GB")
    assert not streamed


@pytest.mark.parametrize("func", ["sum", "median", "mean", "min"])
@pytest.mark.parametrize("budget", [30_000, 100_000, 400_000])
def test_group_by_without_groups(tmp_path, monkeypatch, func, budget):
    """A row with a missing key is in no group, and here every row is one."""
    monkeypatch.setattr(batching, "MIN_STREAM_ROWS", 500)
    n = np.arange(12_000.0)
    even = n % 2 == 0
    frame = pd.DataFrame(
        {"a": np.where(even, np.nan, n), "b": np.where(even, n, np.nan), "x": n}
    )
    frame.to_parquet(tmp_path / "t.parquet", index=False, row_group_size=500)

    def query(q):
        return q.group_by("a", "b").agg(getattr(col("x"), func)().alias("s"))

    memory_budget = MemoryBudget(budget)
    got = query(scan(tmp_path / "t.parquet")).collect(memory_budget=memory_budget)
    tm.assert_frame_equal(got, query(frame.lazy()).collect())
