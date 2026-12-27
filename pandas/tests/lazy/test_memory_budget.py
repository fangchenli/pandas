"""One memory budget per query, and the group-by that streams a file scan's
batches and spills past it (pandas/lazy/backends/budget.py,
pandas/lazy/physical/groupby/stream.py)."""

import gc
import os
import weakref

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.backends.budget import (
    HeldMemory,
    MemoryBudget,
    parse_size,
)

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


class TestSizes:
    @pytest.mark.parametrize(
        "value, expected",
        [
            (1000, 1000),
            ("2GB", 2 * 10**9),
            ("512 MiB", 512 * 2**20),
            ("1.5gb", 15 * 10**8),
            ("10kb", 10_000),
            ("7", 7),
        ],
    )
    def test_parsed(self, value, expected):
        assert parse_size(value) == expected

    @pytest.mark.parametrize("value", ["", "2 parsecs", "GB", "-1GB"])
    def test_unreadable(self, value):
        with pytest.raises(ValueError, match="cannot read"):
            parse_size(value)

    @pytest.mark.parametrize("value", [0, -5])
    def test_not_positive(self, value):
        with pytest.raises(ValueError, match="positive"):
            parse_size(value)

    @pytest.mark.parametrize("value", [True, None, [1]])
    def test_not_a_size(self, value):
        with pytest.raises(TypeError, match="memory budget"):
            parse_size(value)

    def test_option(self):
        with pd.option_context("compute.lazy.memory_budget", "3GB"):
            assert MemoryBudget.from_setting(None).limit == 3 * 10**9
        with pytest.raises(ValueError, match="cannot read"):
            pd.set_option("compute.lazy.memory_budget", "lots")

    def test_default_is_a_share_of_free_memory(self):
        budget = MemoryBudget.from_setting(None)
        if budget is not None:
            assert not budget.explicit
            assert budget.limit > 0


class TestReservations:
    def test_reserve_within_the_limit(self):
        budget = MemoryBudget(100)
        assert budget.reserve(60)
        assert not budget.reserve(50)
        assert budget.used == 60
        budget.release(60)
        assert budget.reserve(100)
        assert budget.peak == 100

    def test_spill_folder_removed_on_close(self, tmp_path):
        budget = MemoryBudget(100)
        budget.use_spill_root(tmp_path)
        folder = budget.spill_dir()
        (folder / "part").write_bytes(b"x")
        budget.close()
        assert not folder.exists()
        assert list(tmp_path.iterdir()) == []


def _frame(n=60_000, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=n)
    v[::7] = np.nan
    v[1::50] = -0.0
    t = pd.to_datetime(rng.integers(0, 40, n), unit="D", origin="2020-01-01")
    t = t.where(rng.random(n) > 0.05)
    return pd.DataFrame(
        {
            "k": rng.integers(0, 3_000, n),
            "few": rng.integers(0, 4, n),
            "s": pd.array(rng.choice(["a", "b", "cc", "ddd", None], n), dtype="str"),
            "f": np.round(rng.normal(size=n), 1),
            "b": rng.random(n) > 0.3,
            "t": t,
            "v": v,
            "i": rng.integers(-5, 5, n),
        }
    )


@pytest.fixture(scope="module")
def frame():
    return _frame()


@pytest.fixture(scope="module")
def path(frame, tmp_path_factory):
    out = tmp_path_factory.mktemp("budget") / "x.parquet"
    pq.write_table(
        pa.Table.from_pandas(frame, preserve_index=False), out, row_group_size=5_000
    )
    return str(out)


def _same(query, frame, path, budget, **kwargs):
    """``query`` over the file under ``budget`` equals it over the frame in
    memory; the budget, for its counters."""
    expected = query(frame.lazy()).collect(**kwargs)
    memory = MemoryBudget(parse_size(budget))
    got = query(scan(path)).collect(memory_budget=memory, **kwargs)
    tm.assert_frame_equal(got, expected, check_exact=False, rtol=1e-9)
    return memory


ALL_MERGE = [
    col("v").sum().alias("sum"),
    col("i").sum().alias("isum"),
    col("v").count().alias("count"),
    col("v").min().alias("min"),
    col("t").max().alias("max"),
    col("v").first().alias("first"),
    col("s").last().alias("last"),
    col("v").mean().alias("mean"),
    col("b").any().alias("any"),
    col("b").all().alias("all"),
    col("i").mean().alias("imean"),
]
KEPT_ROWS = [
    col("v").median().alias("median"),
    col("i").n_unique().alias("distinct"),
    col("v").std(ddof=0).alias("std0"),
    col("v").var().alias("var"),
]

KEYS = [["k"], ["few"], ["s"], ["f"], ["b"], ["t"], ["k", "s"], ["few", "t", "b"]]


@pytest.mark.parametrize("budget", ["1GB", "256KB"])
@pytest.mark.parametrize("keys", KEYS, ids="-".join)
@pytest.mark.parametrize("aggs", [ALL_MERGE, KEPT_ROWS], ids=["merged", "kept"])
def test_group_by_of_a_file_any_budget(frame, path, budget, keys, aggs):
    memory = _same(lambda lf: lf.group_by(*keys).agg(*aggs), frame, path, budget)
    if budget == "256KB" and ("k" in keys or aggs is KEPT_ROWS):
        # (partial tables of few groups merge into one that fits)
        assert memory.spilled_bytes > 0
    if budget == "1GB":
        assert memory.spilled_bytes == 0


@pytest.mark.parametrize("budget", ["1GB", "128KB"])
def test_filtered_sorted_and_index(frame, path, budget):
    def query(lf):
        return (
            lf.filter((col("i") > -3) & (col("v") < 1.0))
            .group_by("k", "s")
            .agg(col("v").sum().alias("vs"), col("i").max().alias("mx"))
        )

    _same(query, frame, path, budget)
    _same(query, frame, path, budget, preserve_index=True)
    _same(lambda lf: query(lf).sort("vs", "k"), frame, path, budget)


@pytest.mark.parametrize("budget", ["1GB", "128KB"])
def test_having_and_top(frame, path, budget):
    def having(lf):
        return (
            lf.group_by("k")
            .agg(col("v").sum().alias("vs"), col("i").count().alias("n"))
            .filter(col("n") > 20)
        )

    _same(having, frame, path, budget)
    _same(lambda lf: having(lf).sort("n", descending=True).head(5), frame, path, budget)


@pytest.mark.parametrize("budget", ["1GB", "64KB"])
def test_global_aggregate(frame, path, budget):
    _same(
        lambda lf: lf.filter(col("i") > 0).select(
            col("v").sum().alias("s"),
            col("i").count().alias("n"),
            col("v").mean().alias("m"),
        ),
        frame,
        path,
        budget,
    )


def test_nothing_passes(frame, path):
    _same(
        lambda lf: (
            lf.filter(col("i") > 100).group_by("k").agg(col("v").sum().alias("vs"))
        ),
        frame,
        path,
        "64KB",
    )


def test_arrow_storage(frame, tmp_path):
    out = tmp_path / "a.parquet"
    pq.write_table(
        pa.Table.from_pandas(frame, preserve_index=False), out, row_group_size=5_000
    )
    arrow = pd.read_parquet(out, dtype_backend="pyarrow")

    def query(lf):
        return lf.group_by("k").agg(
            col("v").sum().alias("vs"), col("s").max().alias("mx")
        )

    expected = query(arrow.lazy()).collect()
    memory = MemoryBudget(parse_size("128KB"))
    got = query(scan(str(out), dtype_backend="pyarrow")).collect(memory_budget=memory)
    tm.assert_frame_equal(got, expected, check_exact=False, rtol=1e-9)
    assert memory.spilled_bytes > 0


def test_spill_files_removed(frame, path, tmp_path):
    from pandas.lazy.backends.spill import SpillConfig

    root = tmp_path / "spill"
    frame_query = scan(path).group_by("k").agg(col("v").median().alias("m"))
    frame_query.collect(
        memory_budget="128KB", spill_config=SpillConfig(enabled=True, spill_dir=root)
    )
    assert not root.exists() or list(root.iterdir()) == []


def test_spill_folder_of_an_unclosed_budget(tmp_path):
    budget = MemoryBudget(1 << 20)
    budget.use_spill_root(tmp_path)
    folder = budget.spill_dir()
    (folder / "part").write_bytes(b"x")
    del budget
    gc.collect()
    assert not folder.exists()


def test_key_hashes_agree_across_pieces(frame):
    from pandas.lazy.backends.convert import column_array
    from pandas.lazy.physical.partitions import key_hashes

    arrays = {c: column_array(frame[c]) for c in ["k", "s", "f", "t", "b"]}
    keys = list(arrays)
    whole = key_hashes(arrays, keys)
    half = len(frame) // 2
    parts = [
        key_hashes({c: a[:half] for c, a in arrays.items()}, keys),
        key_hashes({c: a[half:] for c, a in arrays.items()}, keys),
    ]
    tm.assert_numpy_array_equal(np.concatenate(parts), whole)
    # -0.0 and 0.0, and every missing value, are one key
    f = np.array([0.0, -0.0, np.nan, np.nan])
    h = key_hashes({"f": f}, ["f"])
    assert h[0] == h[1]
    assert h[2] == h[3]


def test_read_ahead_raises_in_order():
    from pandas.lazy.physical.batching import read_ahead

    def batches():
        yield {"a": np.arange(3)}
        raise RuntimeError("broken read")

    got = read_ahead(batches())
    assert len(next(got)["a"]) == 3
    with pytest.raises(RuntimeError, match="broken read"):
        next(got)


def test_fusion_check_keeps_no_arrays_alive():
    # a closure that called itself kept every batch's arrays until the
    # garbage collector ran
    from pandas.lazy.backends.numexpr_fusion import can_fuse_expression

    values = np.arange(10.0)
    alive = weakref.ref(values)
    expr = ((col("a") + 1.0) * 2.0)._ir
    gc.disable()
    try:
        can_fuse_expression(expr, {"a": values})
        del values
        assert alive() is None
    finally:
        gc.enable()


@pytest.mark.skipif(not os.path.exists("/proc/self/status"), reason="Linux only")
def test_budget_option_reaches_collect(frame, path):
    with pd.option_context("compute.lazy.memory_budget", "128KB"):
        got = scan(path).group_by("k").agg(col("v").sum().alias("vs")).collect()
    expected = frame.lazy().group_by("k").agg(col("v").sum().alias("vs")).collect()
    tm.assert_frame_equal(got, expected, check_exact=False, rtol=1e-9)


class TestFoundOnClickBench:
    def test_mean_of_large_int64(self, tmp_path):
        # partial sums of int64 would wrap; the mean sums in float64
        values = np.full(40_000, 2**62, dtype=np.int64)
        path = tmp_path / "big.parquet"
        pq.write_table(pa.table({"u": values}), path, row_group_size=5_000)
        got = scan(str(path)).agg(col("u").mean().alias("m")).collect()
        assert got["m"].iloc[0] == pytest.approx(float(2**62))

    def test_date_column_against_a_timestamp(self, tmp_path):
        # read in row groups, a date32 column is compared as Arrow does
        dates = pa.array(np.arange(20_000) % 60, type=pa.int32()).cast(pa.date32())
        path = tmp_path / "dates.parquet"
        pq.write_table(
            pa.table({"d": dates, "k": np.arange(20_000) % 7}),
            path,
            row_group_size=2_000,
        )
        query = (
            scan(str(path))
            .filter(col("d") >= pd.Timestamp("1970-01-31"))
            .group_by("k")
            .agg(col("k").count().alias("n"))
            .sort("k")
        )
        got = query.collect(memory_budget="1MB")
        assert got["n"].sum() == int((np.arange(20_000) % 60 >= 30).sum())


def _keys_of_type(kind, codes):
    """Codes as keys of an Arrow type, those that 7 divides missing."""
    missing = codes % 7 == 0
    if pa.types.is_boolean(kind):
        return pa.array(codes % 2 == 0, kind, mask=missing)
    if pa.types.is_floating(kind) or pa.types.is_integer(kind):
        return pa.array(codes, mask=missing).cast(kind)
    if pa.types.is_temporal(kind):
        whole = pa.int64() if kind.bit_width == 64 else pa.int32()
        step = 86_400_000 if kind == pa.date64() else 1
        return pa.array(codes * step, mask=missing).cast(whole).view(kind)
    if pa.types.is_decimal(kind):
        return pa.array(codes, mask=missing).cast(kind)
    texts = pa.array(codes, mask=missing).cast(pa.string())
    return texts.cast(pa.binary()) if kind == pa.binary() else texts.cast(kind)


KEY_TYPES = [
    pa.date32(),
    pa.date64(),
    pa.time32("s"),
    pa.time32("ms"),
    pa.time64("us"),
    pa.timestamp("ms"),
    pa.timestamp("us", "UTC"),
    pa.duration("us"),
    pa.decimal128(21, 2),
    pa.binary(),
    pa.string(),
    pa.large_string(),
    pa.uint64(),
    pa.int16(),
    pa.float32(),
    pa.bool_(),
]


@pytest.mark.parametrize("kind", KEY_TYPES, ids=str)
def test_key_of_every_arrow_type(kind, tmp_path, monkeypatch):
    """Rows are split by the hash of a key of any type a file can hold."""
    from pandas.lazy.physical import (
        batching,
        by_parts,
        partitions,
    )
    from pandas.lazy.physical.distinct import stream as distinct_stream

    monkeypatch.setattr(batching, "MIN_STREAM_ROWS", 500)
    monkeypatch.setattr(distinct_stream, "_SAMPLE_ROWS", 100)
    monkeypatch.setattr(by_parts, "_SMALL_PART", 20_000)
    codes = np.random.default_rng(5).integers(0, 1_000, 3_000)
    keys = _keys_of_type(kind, codes)
    hashes = partitions.key_hashes({"k": keys}, ["k"])
    n_keys = 2 if kind == pa.bool_() else (np.unique(codes) % 7 != 0).sum()
    assert len(np.unique(hashes)) == n_keys + 1

    path = tmp_path / "t.parquet"
    x = np.arange(3_000) % 91
    frame = pd.DataFrame({"k": pd.arrays.ArrowExtensionArray(keys), "x": x})
    frame.to_parquet(path, row_group_size=500, index=False)
    for query in (
        lambda q: q.group_by("k").agg(
            col("x").median().alias("m"), col("x").sum().alias("s")
        ),
        lambda q: q.with_columns(col("x").sum().over("k").alias("s")),
    ):
        budget = MemoryBudget(15_000)
        got = query(scan(path)).collect(memory_budget=budget)
        # (read_parquet gives decimals as objects, which are kept whole)
        assert budget.spilled_bytes or pa.types.is_decimal(kind)
        tm.assert_frame_equal(got, query(scan(path)).collect(memory_budget="4GB"))


def test_held_memory_leaves_a_share():
    budget = MemoryBudget(100)
    one, two = HeldMemory(budget, share=0.5), HeldMemory(budget, share=0.5)
    assert one.take(30) and not two.take(30) and two.take(20)
    assert (one.nbytes, two.nbytes, budget.used) == (30, 20, 50)
    one.give(10)
    one.give()
    assert (one.nbytes, budget.used) == (0, 20)
    # (without a budget everything fits)
    free = HeldMemory(None)
    assert free.take(10**12) and free.nbytes == 10**12
