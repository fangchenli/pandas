"""
Storage decides: no column changes format inside the engine.

Each column runs on the kernels of the format it is stored in (NumPy stays
NumPy, Arrow stays Arrow). A file scan yields the dtypes eager ``read_*``
gives, so collect needs no conversion. Where a column's storage has no
kernel, eager pandas evaluates that operation (a recorded
``LazyFallbackWarning``) on the column as stored.

The conftest gate already fails any lazy test that converts data; these tests
pin the user-visible contracts and the ledger itself.
"""

import warnings

import numpy as np
import pyarrow as pa
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.core.dtypes.common import pandas_dtype
from pandas.lazy import (
    coalesce,
    col,
    lit,
    scan,
    when,
)
from pandas.lazy import (
    frame as lazy_frame,
)
from pandas.lazy.backends.convert import (
    LazyFallbackWarning,
    StrictModeError,
    conversion_ledger,
    to_arrow,
)
from pandas.lazy.backends.grouped import ints_as_64_bits


def _mixed_frame(n=12):
    return pd.DataFrame(
        {
            "a": np.arange(n) % 3,
            "f": np.arange(n, dtype="float64"),
            "s": pd.array([f"k{i % 4}" for i in range(n)], dtype="str"),
            "ar": pd.array(np.arange(n), dtype="int64[pyarrow]"),
        }
    )


def _collect_both(q):
    with conversion_ledger() as ledger:
        physical = q.collect(use_physical_planner=True)
    return (
        physical.reset_index(drop=True),
        q.collect(use_physical_planner=False).reset_index(drop=True),
        ledger,
    )


class TestLedger:
    @pytest.mark.allow_conversion
    def test_records_data_conversion(self):
        with conversion_ledger() as ledger:
            to_arrow(np.arange(3))
        assert len(ledger.data) == 1
        assert ledger.data[0].direction == "numpy->arrow"

    @pytest.mark.allow_conversion
    def test_raise_on_data(self):
        from pandas.lazy.backends.convert import DataConversionError

        with pytest.raises(DataConversionError):
            with conversion_ledger(raise_on_data=True):
                to_arrow(np.arange(3))


class TestMixedFrame:
    @pytest.mark.parametrize(
        "build",
        [
            lambda lf: lf.filter((col("f") > 3) & (col("s") == "k1")),
            lambda lf: lf.select(
                (col("f") * 2).alias("f2"),
                col("s").str.upper().alias("S"),
                (col("ar") + 1).alias("ar1"),
            ),
            lambda lf: lf.group_by("s").agg(
                col("f").sum().alias("fs"), col("ar").max().alias("am")
            ),
            lambda lf: lf.group_by("a").agg(col("f").mean().alias("fm")),
            lambda lf: lf.sort("s", "f", descending=[True, False]),
            lambda lf: lf.sort("ar", "a"),
            lambda lf: lf.distinct("s", "a"),
        ],
        ids=[
            "filter",
            "project",
            "gb-str",
            "gb-int",
            "sort-mixed",
            "sort2",
            "distinct",
        ],
    )
    def test_matches_eager_without_conversion(self, build):
        physical, eager, ledger = _collect_both(build(_mixed_frame().lazy()))
        assert ledger.data == []
        tm.assert_frame_equal(physical, eager)

    def test_arrow_arithmetic_stays_arrow(self):
        df = _mixed_frame()
        out = df.lazy((col("ar") + 1).alias("x")).collect(use_physical_planner=True)
        assert out["x"].dtype == "int64[pyarrow]"

    def test_join_mixed_storage_keys(self):
        left = _mixed_frame()
        right = pd.DataFrame(
            {"s": pd.array(["k0", "k1"], dtype="str"), "w": np.array([1.0, 2.0])}
        )
        q = left.lazy().join(right.lazy(), on="s", how="left")
        physical, eager, ledger = _collect_both(q)
        assert ledger.data == []
        tm.assert_frame_equal(physical, eager)

    def test_mixed_operands_fall_back_to_eager(self):
        df = _mixed_frame()
        q = df.lazy((col("f") + col("ar")).alias("x"))
        with tm.assert_produces_warning(
            LazyFallbackWarning, match="add", check_stacklevel=False
        ):
            physical = q.collect(use_physical_planner=True)
        tm.assert_series_equal(physical["x"], (df["f"] + df["ar"]).rename("x"))


class TestScanDtypes:
    @pytest.fixture
    def parquet_path(self, tmp_path):
        pytest.importorskip("pyarrow.parquet")
        df = _mixed_frame()
        df["t"] = pd.date_range("2024-01-01", periods=len(df), freq="D")
        df["b"] = df["a"] > 0
        path = tmp_path / "t.parquet"
        df.to_parquet(path)
        return path

    def test_parquet_matches_read_parquet(self, parquet_path):
        with conversion_ledger() as ledger:
            got = scan(parquet_path).collect(use_physical_planner=True)
        assert ledger.data == []
        tm.assert_frame_equal(got, pd.read_parquet(parquet_path))

    def test_parquet_pyarrow_backend_stays_arrow(self, parquet_path):
        with conversion_ledger() as ledger:
            got = scan(parquet_path, dtype_backend="pyarrow").collect(
                use_physical_planner=True
            )
        assert ledger.data == []
        expected = pd.read_parquet(parquet_path, dtype_backend="pyarrow")
        tm.assert_frame_equal(got, expected)

    @pytest.mark.filterwarnings(
        "ignore::pandas.lazy.backends.convert.LazyFallbackWarning"
    )
    @pytest.mark.parametrize(
        "query",
        [
            lambda lf: lf,
            lambda lf: lf.filter(col("a") != 3),
            lambda lf: lf.filter(col("s") != "x"),
            lambda lf: lf.filter(~(col("f") > 2)),
            lambda lf: lf.select((col("a") + 1).alias("x"), (col("a") / 2).alias("y")),
            lambda lf: lf.select(
                (col("a") > 2).alias("x"), col("s").str.len().alias("y")
            ),
            lambda lf: lf.select(col("a").sum().alias("x"), col("f").mean().alias("y")),
            lambda lf: lf.select(col("f").lag(1).alias("x")),
        ],
        ids=["all", "ne", "str_ne", "not_gt", "arith", "cmp", "agg", "lag"],
    )
    def test_numpy_nullable_backend(self, tmp_path, query):
        # masked columns are stored in Arrow, as read (no masked round trip),
        # with pd.NA semantics: a ``!=`` filter drops the missing rows
        df = pd.DataFrame(
            {
                "a": pd.array([1, None, 3, 4], dtype="Int64"),
                "f": [1.5, None, 3.0, 2.0],
                "s": ["x", None, "yy", "x"],
                "b": pd.array([True, None, False, True], dtype="boolean"),
            }
        )
        path = tmp_path / "t.parquet"
        df.to_parquet(path)
        eager = pd.read_parquet(path, dtype_backend="numpy_nullable")
        with conversion_ledger() as ledger:
            got = query(scan(path, dtype_backend="numpy_nullable")).collect(
                use_physical_planner=True
            )
        assert ledger.data == []
        expected = query(eager.lazy()).collect(use_physical_planner=False)
        tm.assert_frame_equal(
            got.reset_index(drop=True), expected.reset_index(drop=True)
        )

    def test_scanned_masked_column_is_not_copied(self, tmp_path):
        from pandas.lazy.physical.scans import _scanned_arrays

        df = pd.DataFrame({"a": pd.array([1, None], dtype="Int64"), "f": [1.0, 2.0]})
        path = tmp_path / "t.parquet"
        df.to_parquet(path)
        lf = scan(path, dtype_backend="numpy_nullable")
        batch = pa.parquet.read_table(path).to_batches()[0]
        arrays = _scanned_arrays(batch, "numpy_nullable", 0, schema=lf.schema)
        for name in ("a", "f"):
            assert (
                arrays[name].buffers()[1].address
                == batch.column(name).buffers()[1].address
            )

    def test_parquet_pipeline_storage(self, parquet_path):
        q = (
            scan(parquet_path)
            .filter(col("f") > 2)
            .group_by("s")
            .agg(col("f").sum().alias("fs"))
        )
        with conversion_ledger() as ledger:
            got = q.collect(use_physical_planner=True)
        assert ledger.data == []
        assert got["fs"].dtype == np.float64
        frame = pd.read_parquet(parquet_path)
        eager = (
            frame[frame["f"] > 2]
            .groupby("s", sort=False)
            .agg(fs=("f", "sum"))
            .reset_index()
        )
        tm.assert_frame_equal(got, eager)

    def test_csv_matches_read_csv(self, tmp_path):
        path = tmp_path / "t.csv"
        pd.DataFrame({"i": [1, 2, 3], "x": [0.5, None, 2.0], "s": list("abc")}).to_csv(
            path, index=False
        )
        with conversion_ledger() as ledger:
            got = scan(path).collect(use_physical_planner=True)
        assert ledger.data == []
        tm.assert_frame_equal(got, pd.read_csv(path))


class TestSpillKeepsStorage:
    @pytest.mark.parametrize("fmt", ["ipc", "parquet"])
    def test_round_trip(self, tmp_path, fmt):
        from pandas.lazy.backends import spill

        arrays = {
            "f": np.array([1.0, np.nan, 3.0]),
            "i": np.array([1, 2, 3], dtype=np.int32),
            "o": np.array(["x", None, "z"], dtype=object),
            "s": pa.chunked_array([pa.array(["a", None, "c"])]),
        }
        writer = getattr(spill, f"spill_arrays_{fmt}")
        reader = getattr(spill, f"reload_arrays_{fmt}")
        path = tmp_path / f"part.{fmt}"
        with conversion_ledger() as ledger:
            writer(arrays, path)
            back = reader(path)
        assert ledger.data == []
        assert {e.kind for e in ledger.events} == {"spill"}
        tm.assert_numpy_array_equal(back["f"], arrays["f"])
        tm.assert_numpy_array_equal(back["i"], arrays["i"])
        tm.assert_numpy_array_equal(back["o"], arrays["o"])
        assert isinstance(back["s"], pa.Array)
        assert back["s"].to_pylist() == ["a", None, "c"]


class TestCodedGroupBy:
    """NumPy/mixed sum/count/mean: keys factorized in their own storage, NumPy
    values aggregated on the codes (eager ``groupby(sort=False)`` semantics)."""

    @pytest.fixture
    def frame(self):
        rng = np.random.default_rng(3)
        n = 5_000
        f = rng.standard_normal(n)
        f[rng.random(n) < 0.05] = np.nan
        fk = rng.integers(0, 4, n).astype(float)
        fk[rng.random(n) < 0.1] = np.nan
        return pd.DataFrame(
            {
                "s": pd.array(
                    rng.choice(["x", "y", "z", None], n).astype(object), dtype="str"
                ),
                "a": rng.integers(0, 5, n),
                "fk": fk,
                "hk": rng.integers(0, 3_000, n),
                "f": f,
                "i": rng.integers(-9, 9, n),
                "b": rng.random(n) < 0.5,
            }
        )

    @pytest.mark.parametrize(
        "keys", [["s"], ["a"], ["s", "a"], ["fk"], ["s", "fk", "a"], ["hk", "s"]]
    )
    def test_matches_eager(self, frame, keys, monkeypatch):
        from pandas.lazy.physical import groupby as gb

        served = []
        original = gb._coded_grouped_arrays

        def spy(*args, **kwargs):
            out = original(*args, **kwargs)
            served.append(out is not None)
            return out

        monkeypatch.setattr(gb, "_coded_grouped_arrays", spy)
        q = (
            frame.lazy()
            .group_by(*keys)
            .agg(
                col("f").sum().alias("fs"),
                col("f").mean().alias("fm"),
                col("f").count().alias("fc"),
                col("i").sum().alias("is_"),
                col("i").mean().alias("im"),
                col("b").sum().alias("bs"),
                col("fk").n_unique().alias("fu"),
                col("a").n_unique().alias("au"),
            )
        )
        got = q.collect(use_physical_planner=True).reset_index(drop=True)
        want = (
            frame.groupby(keys, sort=False)
            .agg(
                fs=("f", "sum"),
                fm=("f", "mean"),
                fc=("f", "count"),
                is_=("i", "sum"),
                im=("i", "mean"),
                bs=("b", "sum"),
                fu=("fk", "nunique"),
                au=("a", "nunique"),
            )
            .reset_index()
        )
        assert served == [True]
        tm.assert_frame_equal(got, want)

    def test_unsupported_agg_uses_pandas_path(self, frame):
        q = frame.lazy().group_by("s").agg(col("f").max().alias("fx"))
        got = q.collect(use_physical_planner=True).reset_index(drop=True)
        want = frame.groupby("s", sort=False).agg(fx=("f", "max")).reset_index()
        tm.assert_frame_equal(got, want)


class TestAuditRegressions:
    """Regressions found by the 2026-11-28 storage-decides audit (SA-xx)."""

    def test_one_byte_key_check_is_per_value(self):
        # SA-01: ["", "ab"] has as many bytes as rows but is not all 1-byte
        df = pd.DataFrame(
            {"k": pd.array(["", "ab", "a", "b"], dtype="str"), "v": [1.0, 2, 3, 4]}
        )
        got = df.lazy().group_by("k").agg(col("v").sum().alias("v"))
        want = df.groupby("k", sort=False).agg(v=("v", "sum")).reset_index()
        tm.assert_frame_equal(got.collect(use_physical_planner=True), want)

    def test_result_columns_do_not_share_memory(self):
        # SA-02: NaN-free counts shared one buffer across output columns
        df = pd.DataFrame({"k": [1, 1, 2], "x": [1.0, 2, 3], "y": [4.0, 5, 6]})
        got = (
            df.lazy()
            .group_by("k")
            .agg(col("x").count().alias("cx"), col("y").count().alias("cy"))
            .collect(use_physical_planner=True)
        )
        got.loc[0, "cx"] = 99
        assert got["cy"].tolist() == [2, 1]

    def test_int64_min_sum_is_exact(self):
        # SA-04: np.abs(int64.min) overflowed the exactness guard
        lo = np.iinfo(np.int64).min
        df = pd.DataFrame({"k": [1, 1], "v": np.array([lo, 1], dtype=np.int64)})
        got = df.lazy().group_by("k").agg(col("v").sum().alias("s"))
        assert got.collect(use_physical_planner=True)["s"].tolist() == [lo + 1]

    def test_nunique_with_null_key(self):
        # SA-20: null Arrow keys made the hybrid path's codes float
        df = pd.DataFrame(
            {
                "k": pd.array(["a", None, "a"], dtype="str"),
                "v": pd.array([1, 2, 3], dtype="int64[pyarrow]"),
            }
        )
        got = df.lazy().group_by("k").agg(col("v").n_unique().alias("u"))
        want = df.groupby("k", sort=False).agg(u=("v", "nunique")).reset_index()
        tm.assert_frame_equal(got.collect(use_physical_planner=True), want)

    def test_pandas_groupby_is_a_recorded_fallback(self):
        # SA-32: the eager group-by path recorded no fallback
        df = _mixed_frame().assign(b=lambda d: d["f"] > 3)
        q = df.lazy().group_by("a").agg(col("b").median().alias("m"))
        with conversion_ledger() as ledger:
            q.collect(use_physical_planner=True)
        assert [op for op, _ in ledger.fallbacks] == ["groupby"]

    def test_mixed_mask_keeps_kleene_nulls(self):
        # SA-06: Arrow nulls were filled with False before ``&``
        df = pd.DataFrame(
            {"i": [5, 1], "ai": pd.array([None, None], dtype="int64[pyarrow]")}
        )
        m = (col("i") > 3) & (col("ai") > 3)
        got = df.lazy().filter(m.is_null()).collect(use_physical_planner=True)
        assert got["i"].tolist() == [5]

    @pytest.mark.parametrize(
        "expr",
        [
            lambda: col("dt") - col("adt"),
            lambda: col("adt") - col("adt"),
            lambda: col("adt") - pd.Timestamp("2020-01-01"),
            lambda: col("dt") - col("dt"),
        ],
    )
    def test_temporal_arithmetic_dtype(self, expr):
        # SA-07: temporal differences were typed int64 and cast to integers
        dt = pd.date_range("2020-01-01", periods=3)
        df = pd.DataFrame(
            {"dt": dt, "adt": pd.array(dt, dtype=pd.ArrowDtype(pa.timestamp("ns")))}
        )
        q = df.lazy().select(expr().alias("x"))
        tm.assert_frame_equal(
            q.collect(use_physical_planner=True), q.collect(use_physical_planner=False)
        )

    def test_arrow_pct_change(self):
        # SA-22: the Arrow kernel was removed and eager lacked pct_change
        s = pd.Series([1.0, 2.0, 4.0], dtype="float64[pyarrow]")
        df = pd.DataFrame({"a": s})
        got = df.lazy().select(col("a").pct_change().alias("p"))
        got = got.collect(use_physical_planner=True)["p"]
        tm.assert_series_equal(got, s.pct_change(fill_method=None).rename("p"))

    @pytest.mark.parametrize(
        "left_key",
        [
            np.arange(2000, dtype=float) % 500,
            (np.arange(2000) % 500 - 250).astype(np.int32),
            pd.array([*list(np.arange(1999) % 500), None], dtype="int64[pyarrow]"),
        ],
        ids=["float", "int32-neg", "arrow-null"],
    )
    def test_grace_join_partitions_equal_keys_together(self, left_key):
        # SA-08: partitions came from dtype-specific hashes and dropped rows
        from pandas.lazy.backends.spill import SpillConfig

        left = pd.DataFrame({"k": left_key, "v": np.arange(2000)})
        keys = np.arange(500)
        if left["k"].dtype == np.int32:
            keys = keys - 250
        right = pd.DataFrame({"k": keys, "g": np.arange(500)})
        got = (
            left.lazy()
            .join(right.lazy(), on="k")
            .collect(
                use_physical_planner=True,
                spill_config=SpillConfig(enabled=True, operator_budget_mb=0.02),
            )
        )
        assert len(got) == len(left.merge(right, on="k"))

    def test_grace_join_keeps_storage(self):
        # SA-25: partitions went through the legacy dtype conversion
        from pandas.lazy.backends.spill import SpillConfig

        n = 2000
        f = np.arange(n, dtype=float)
        f[::7] = np.nan
        left = pd.DataFrame(
            {
                "k": np.arange(n) % 500,
                "f": f,
                "ai": pd.array(np.arange(n), dtype="int64[pyarrow]"),
            }
        )
        right = pd.DataFrame({"k": np.arange(500), "g": np.arange(500) % 3})
        q = left.lazy().join(right.lazy(), on="k")
        cfg = SpillConfig(enabled=True, operator_budget_mb=0.02)
        got = q.collect(use_physical_planner=True, spill_config=cfg)
        assert got["f"].dtype == np.float64
        assert got["ai"].dtype == "int64[pyarrow]"
        agg = q.group_by("g").agg(col("f").sum().alias("s"))
        assert len(agg.collect(use_physical_planner=True, spill_config=cfg)) == 3

    def test_sort_merge_fallback_matches_every_key(self):
        # SA-09: the pathological-grace fallback merged on the first key only
        from pandas.lazy.backends.spill import SpillConfig

        cfg = SpillConfig(enabled=True, operator_budget_mb=1e-6)
        left = pd.DataFrame({"k": [1, 1, 2], "j": [10, 20, 10], "a": [0, 1, 2]})
        right = pd.DataFrame({"k": [1, 2], "j": [20, 99], "b": [5, 6]})
        q = left.lazy().join(right.lazy(), on=["k", "j"])
        with tm.assert_produces_warning(
            RuntimeWarning,
            match="pathological",
            raise_on_extra_warnings=False,
            check_stacklevel=False,
        ):
            got = q.collect(use_physical_planner=True, spill_config=cfg)
        tm.assert_frame_equal(
            got.reset_index(drop=True), left.merge(right, on=["k", "j"])
        )

    def test_mixed_key_join_keeps_index(self):
        # SA-14: keys in different formats lost preserve_index
        left = pd.DataFrame({"k": [1, 2, 3], "a": [0.5, 1.5, 2.5]}, index=[10, 20, 30])
        right = pd.DataFrame(
            {"k": pd.array([3, 1], dtype="int64[pyarrow]"), "b": [7, 8]}
        )
        got = (
            left.lazy()
            .join(right.lazy(), on="k", how="left")
            .collect(use_physical_planner=True, preserve_index=True)
        )
        assert got.index.tolist() == [10, 20, 30]

    def test_distinct_over_concatenated_categoricals(self):
        # SA-10: per-chunk dictionary indices were taken as global codes
        a = pd.DataFrame({"c": pd.Categorical(["a", "b"])})
        b = pd.DataFrame({"c": pd.Categorical(["c"])})
        got = lazy_frame.concat([a.lazy(), b.lazy()]).distinct("c")
        assert len(got.collect(use_physical_planner=True)) == 3

    def test_scan_unnamed_index(self, tmp_path):
        # SA-24: the unnamed index column was labelled NaN and crashed the scan
        pytest.importorskip("pyarrow.parquet")
        path = tmp_path / "t.parquet"
        pd.DataFrame({"a": [1, 2, 3]}, index=pd.Index(["x", "y", "z"])).to_parquet(path)
        got = scan(path).collect(use_physical_planner=True)
        assert got["a"].tolist() == [1, 2, 3]

    def test_scan_descending_top_k_puts_nan_last(self, tmp_path):
        # SA-13: scanned floats reached select_k, which put NaN first
        pytest.importorskip("pyarrow.parquet")
        path = tmp_path / "t.parquet"
        pd.DataFrame({"f": [1.0, np.nan, 3.0, 2.0, np.nan]}).to_parquet(path)
        got = scan(path).sort("f", descending=[True]).head(3)
        assert got.collect(use_physical_planner=True)["f"].tolist() == [3.0, 2.0, 1.0]

    def test_scan_head_uses_file_wide_null_dtype(self, tmp_path):
        # SA-35: head() of an int column whose nulls are in a later row group
        # read int64; read_parquet reads the whole file, so float64
        pq = pytest.importorskip("pyarrow.parquet")
        path = tmp_path / "t.parquet"
        table = pa.table({"i": pa.array([1, 2, 3, None]), "b": [True] * 3 + [None]})
        pq.write_table(table, path, row_group_size=2)
        got = scan(path).head(2).collect(use_physical_planner=True)
        tm.assert_frame_equal(got, pd.read_parquet(path).head(2))

    def test_scan_masked_column_keeps_one_storage(self, tmp_path):
        # SA-35: a masked Int64 column was NumPy in null-free row groups and
        # Arrow in the others, so every scan fell back to concatenate them
        pytest.importorskip("pyarrow.parquet")
        path = tmp_path / "t.parquet"
        df = pd.DataFrame({"m": pd.array([1, 2, 3, None], dtype="Int64")})
        df.to_parquet(path, row_group_size=2)
        with conversion_ledger() as ledger:
            got = scan(path).collect(use_physical_planner=True)
        assert ledger.fallbacks == []
        tm.assert_frame_equal(got, pd.read_parquet(path))

    def test_csv_empty_fields(self, tmp_path):
        # SA-36: an all-empty column read as object None and an empty string
        # field as ""; read_csv gives float64 NaN and NaN
        path = tmp_path / "t.csv"
        path.write_text("i,e,s\n1,,a\n2,,\n3,,c\n")
        got = scan(path).collect(use_physical_planner=True)
        tm.assert_frame_equal(got, pd.read_csv(path, engine="pyarrow"))

    def test_pyarrow_backend_dictionary_stays_arrow(self, tmp_path):
        # SA-37: dtype_backend="pyarrow" dictionary columns came back category
        pq = pytest.importorskip("pyarrow.parquet")
        path = tmp_path / "t.parquet"
        pq.write_table(
            pa.table({"d": pa.array(["x", "y", "x"]).dictionary_encode()}), path
        )
        got = scan(path, dtype_backend="pyarrow").collect(use_physical_planner=True)
        want = pd.read_parquet(path, dtype_backend="pyarrow")
        tm.assert_frame_equal(got, want)

    @pytest.mark.parametrize("how, rows", [("semi", [1, 3]), ("anti", [0, 2])])
    def test_arrow_semi_anti_with_renamed_keys(self, how, rows):
        # SA-38: left_on != right_on sent all-Arrow semi/anti joins to eager
        left = pd.DataFrame(
            {"a": pd.array([1, 2, 3, 4], dtype="int64[pyarrow]"), "v": [0, 1, 2, 3]}
        )
        right = pd.DataFrame({"b": pd.array([2, 4, None], dtype="int64[pyarrow]")})
        q = left.lazy().join(right.lazy(), left_on="a", right_on="b", how=how)
        with conversion_ledger() as ledger:
            got = q.collect(use_physical_planner=True)
        assert ledger.fallbacks == []
        assert got["v"].tolist() == rows

    def test_arrow_join_index_is_selection_data(self):
        # SA-39: the NumPy row index entered the Arrow join unrecorded
        left = pd.DataFrame(
            {"k": pd.array([1, 2], dtype="int64[pyarrow]")}, index=[10, 20]
        )
        right = pd.DataFrame(
            {"k": pd.array([2, 1], dtype="int64[pyarrow]"), "v": ["b", "a"]}
        )
        q = left.lazy().join(right.lazy(), on="k")
        with conversion_ledger() as ledger:
            got = q.collect(use_physical_planner=True, preserve_index=True)
        assert ledger.data == []
        assert {e.kind for e in ledger.events} <= {"selection", "output"}
        assert got.sort_index().index.tolist() == [10, 20]

    @pytest.fixture
    def mixed_frame(self):
        return pd.DataFrame(
            {
                "f": [1.0, 5.0, np.nan],
                "ai": pd.array([1, 2, None], dtype="int64[pyarrow]"),
                "af": pd.array([1.5, None, 3.0], dtype="float64[pyarrow]"),
                "adt": pd.array(
                    pd.to_datetime(["2020-01-01", "2021-01-01", None]),
                    dtype=pd.ArrowDtype(pa.timestamp("ns")),
                ),
                "ts": pd.to_datetime(["2020-06-01"] * 3),
            }
        )

    @pytest.mark.parametrize(
        "expr, eager",
        [
            # SA-41: an Arrow timestamp vs a NumPy datetime collected as object
            (col("adt") > col("ts"), lambda df: df["adt"] > df["ts"]),
            # SA-41: filling from an ArrowDtype column lost the Arrow type.
            # Eager's fillna(Series) of another dtype is deprecated in favour
            # of casting to the common dtype first, which this is.
            (
                col("f").fill_null(col("af")),
                lambda df: df["f"].astype(df["af"].dtype).fillna(df["af"]),
            ),
            (col("f").fill_null(0), lambda df: df["f"].fillna(0)),
        ],
    )
    def test_mixed_expression_dtypes(self, mixed_frame, expr, eager):
        q = mixed_frame.lazy().select(expr.alias("r"))
        got = q.collect(use_physical_planner=True)["r"]
        tm.assert_series_equal(got, eager(mixed_frame), check_names=False)

    def test_case_when_promotes_numeric_values(self, mixed_frame):
        # SA-41: an int then-branch with a float otherwise was typed int64 but
        # collected as double[pyarrow]
        expr = when(col("f") > 2).then(col("ai")).otherwise(0.5)
        q = mixed_frame.lazy().select(expr.alias("r"))
        assert q.schema["r"].arrow_type == pa.float64()
        got = q.collect(use_physical_planner=True)["r"]
        assert got.dtype == pd.ArrowDtype(pa.float64())
        assert got.tolist() == [0.5, 2.0, 0.5]

    def test_numpy_coalesce_has_a_kernel(self):
        # SA-40: coalesce over NumPy columns (and over scalars alone) went to
        # eager with a fallback warning
        df = pd.DataFrame({"f": [1.0, np.nan, np.nan], "g": [np.nan, 2.0, np.nan]})
        q = df.lazy().select(
            coalesce(col("f"), col("g"), lit(9)).alias("r"),
            coalesce(lit(None), lit(1)).alias("s"),
        )
        with conversion_ledger() as ledger:
            got = q.collect(use_physical_planner=True)
        assert ledger.fallbacks == []
        assert got["r"].tolist() == [1.0, 2.0, 9.0]
        assert got["s"].tolist() == [1, 1, 1]


class TestShiftAndArithmeticDtypes:
    """lag/lead and arithmetic return eager's dtypes (SA-43, SA-44)."""

    @pytest.mark.parametrize(
        "dtype",
        ["int8", "int64", "uint16", "int32[pyarrow]", "Int16", "str", "bool"],
    )
    @pytest.mark.parametrize(
        "expr",
        [
            lambda c: c.lag(2),
            lambda c: c.lead(1),
            lambda c: c.lag(1).over("g"),
        ],
        ids=["lag", "lead", "lag_over"],
    )
    def test_lag_lead_match_eager(self, dtype, expr, request):
        # the registered lag/lead kernels were called with the expression's
        # ``n=``/``default=`` and raised TypeError, also inside ``over``
        values = list("abcd") if dtype == "str" else [1, 0, 1, 1]
        df = pd.DataFrame({"g": [1, 1, 2, 2], "x": pd.array(values, dtype=dtype)})
        q = df.lazy().select(expr(col("x")).alias("r"))
        # a lag over partitions of a NumPy column runs in the engine
        # (grouped_window); the rest go to eager pandas
        in_engine = "lag_over" in request.node.name and dtype in (
            "int8",
            "int64",
            "uint16",
            "bool",
        )
        with tm.assert_produces_warning(
            None if in_engine else LazyFallbackWarning,
            match=None if in_engine else "by eager pandas",
            check_stacklevel=False,
        ):
            physical, eager, ledger = _collect_both(q)
        tm.assert_frame_equal(physical, eager)
        assert ledger.data == []

    def test_float_lag_is_masked(self):
        df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
        q = df.lazy().select(col("x").lag(1).alias("r"))
        with tm.assert_produces_warning(
            LazyFallbackWarning, match="by eager pandas", check_stacklevel=False
        ):
            physical, eager, _ = _collect_both(q)
        tm.assert_frame_equal(physical, eager)

    @pytest.mark.parametrize(
        "x, y, expr, fallback",
        [
            ("Int8", None, col("x") * 2, False),
            ("UInt32", None, col("x") % 3, False),
            ("UInt16", "Int8", col("x") - col("y"), False),
            # masked columns are stored in Arrow: with a NumPy one, eager
            ("UInt16", "int8", col("x") - col("y"), True),
            # Arrow has no bool - int kernel
            ("boolean", "Int16", col("x") - col("y"), True),
            ("int32[pyarrow]", None, col("x") // 2, False),
            ("int16[pyarrow]", None, col("x") + True, False),
            ("Int64", None, col("x") + True, False),
        ],
    )
    @pytest.mark.filterwarnings(
        "ignore::pandas.lazy.backends.convert.LazyFallbackWarning"
    )
    def test_arithmetic_dtype(self, x, y, expr, fallback):
        # a Python scalar does not widen NumPy/masked operands (NEP 50); Arrow
        # ``//`` keeps the left type; a bool scalar is boxed to the array type
        df = pd.DataFrame(
            {
                "x": pd.array([1, 0, 1, 1], dtype=x),
                "y": pd.array([2, 3, 1, 1], dtype=y or "int64"),
            }
        )
        physical, eager, ledger = _collect_both(df.lazy().select(expr.alias("r")))
        tm.assert_frame_equal(physical, eager)
        assert bool(ledger.fallbacks) == fallback

    def test_lagged_bool_arithmetic_is_typed(self):
        # a lagged NumPy bool column is a masked boolean (eager: an object
        # column of bools and NaN), so arithmetic on it has a type
        df = pd.DataFrame({"x": [True, False, True]})
        q = df.lazy().select((col("x").lag(1) * 2).alias("r"))
        expected = pd.DataFrame({"r": pd.array([None, 2, 0], dtype="Int64")})
        assert str(q.schema["r"].to_pandas_dtype()) == "Int64"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", LazyFallbackWarning)
            physical, eager, _ = _collect_both(q)
        tm.assert_frame_equal(physical, expected)
        tm.assert_frame_equal(eager, expected)


class TestStrictMode:
    """``collect(strict=True)`` raises instead of falling back (SA-45)."""

    @pytest.fixture
    def df(self):
        return pd.DataFrame({"g": [1, 1, 2], "v": [1.0, 2.0, 3.0]})

    def test_clean_plan_collects(self, df):
        got = (
            df.lazy()
            .select((col("v") * 2).alias("r"))
            .collect(use_physical_planner=True, strict=True)
        )
        assert got["r"].tolist() == [2.0, 4.0, 6.0]

    @pytest.mark.parametrize(
        "expr",
        [col("v").lag(1), col("v").cum_prod().over("g")],
        ids=["lag", "window"],
    )
    def test_fallback_raises(self, df, expr):
        q = df.lazy().select(expr.alias("r"))
        with pytest.raises(StrictModeError, match="evaluated by eager pandas"):
            q.collect(use_physical_planner=True, strict=True)

    def test_fallback_is_quiet_by_default_and_recorded(self, df):
        # compute.lazy.fallback_warnings is off outside the lazy tests: the
        # answer is the same, so collect() does not warn; a ledger sees it
        from pandas.lazy.backends.convert import conversion_ledger

        q = df.lazy().select(col("v").cum_prod().over("g").alias("r"))
        with (
            pd.option_context("compute.lazy.fallback_warnings", False),
            tm.assert_produces_warning(None),
            conversion_ledger() as ledger,
        ):
            got = q.collect(use_physical_planner=True)
        assert got["r"].tolist() == [1.0, 2.0, 3.0]
        assert [e.op for e in ledger.fallback_events] == ["window"]
        with pytest.raises(StrictModeError, match="evaluated by eager pandas"):
            q.collect(use_physical_planner=True, strict=True)

    def test_collect_runs_the_physical_engine_by_default(self, df):
        # strict raises only on the physical engine; the eager evaluator is
        # eager pandas throughout
        q = df.lazy().select(col("v").cum_prod().over("g").alias("r"))
        with pytest.raises(StrictModeError, match="evaluated by eager pandas"):
            q.collect(strict=True)
        got = q.collect(use_physical_planner=False, strict=True)
        assert got["r"].tolist() == [1.0, 2.0, 3.0]

    def test_fallback_warns_under_the_option(self, df):
        q = df.lazy().select(col("v").cum_prod().over("g").alias("r"))
        with (
            pd.option_context("compute.lazy.fallback_warnings", True),
            tm.assert_produces_warning(
                LazyFallbackWarning, match="'window'", check_stacklevel=False
            ),
        ):
            q.collect(use_physical_planner=True)

    def test_streaming_fallback_raises(self, df):
        batches = (
            df.lazy()
            .select(col("v").lag(1).alias("r"))
            .collect(use_physical_planner=True, strict=True, streaming=True)
        )
        with pytest.raises(StrictModeError, match="'lag'"):
            list(batches)


class TestScanTail:
    """``scan().tail()`` returns the last rows (it returned the first ones)."""

    @pytest.fixture(params=["parquet", "csv"])
    def path(self, request, tmp_path):
        df = pd.DataFrame({"a": range(10), "b": [f"s{i}" for i in range(10)]})
        path = tmp_path / f"t.{request.param}"
        if request.param == "parquet":
            # several row groups, so the tail spans batches
            df.to_parquet(path, row_group_size=3)
        else:
            df.to_csv(path, index=False)
        return str(path)

    @pytest.mark.parametrize("n", [0, 1, 3, 4, 20])
    def test_tail(self, path, n):
        expected = pd.read_parquet(path) if path.endswith("parquet") else None
        if expected is None:
            expected = pd.read_csv(path)
        expected = expected.tail(n).reset_index(drop=True)
        lf = scan(path).tail(n)
        tm.assert_frame_equal(lf.collect(use_physical_planner=True), expected)
        tm.assert_frame_equal(lf.collect(use_physical_planner=False), expected)

    def test_head_then_tail(self, path):
        got = scan(path).head(5).tail(2).collect(use_physical_planner=True)
        assert got["a"].tolist() == [3, 4]
        got = scan(path).tail(5).head(2).collect(use_physical_planner=True)
        assert got["a"].tolist() == [5, 6]


class TestTrueDivide:
    """Arrow int ``/`` is a float division, as in eager (it truncated), and a
    NaN result is null, as eager Arrow arithmetic makes it."""

    def test_arrow_nan_result_is_null(self):
        df = pd.DataFrame({"x": pd.array([np.inf, 1.0, None], dtype="double[pyarrow]")})
        q = df.lazy().select((col("x") - col("x")).alias("r"))
        physical, eager, _ = _collect_both(q)
        tm.assert_frame_equal(physical, eager)
        assert physical["r"].array._pa_array.null_count == 2

    @pytest.mark.parametrize("dtype", ["int8[pyarrow]", "int64[pyarrow]"])
    @pytest.mark.parametrize(
        "expr",
        [
            col("x") / 2,
            col("x") / col("y"),
            lit(7) / col("x"),
            col("x") / 0,
        ],
        ids=["scalar", "column", "scalar_left", "by_zero"],
    )
    def test_arrow_int_divide(self, dtype, expr):
        df = pd.DataFrame(
            {
                "x": pd.array([1, None, -7, 0], dtype=dtype),
                "y": pd.array([2, 2, 2, 0], dtype=dtype),
            }
        )
        physical, eager, ledger = _collect_both(df.lazy().select(expr.alias("r")))
        tm.assert_frame_equal(physical, eager)
        assert physical["r"].dtype == "double[pyarrow]"
        assert ledger.fallbacks == []


class TestSimplifyKeepsDtype:
    """An algebraic identity is applied only if it keeps the dtype."""

    @pytest.mark.parametrize(
        "dtype, expr",
        [
            ("int64", col("x") / 1),
            ("int32", col("x") * 1.0),
            ("bool", col("x") + 0),
            ("int8[pyarrow]", col("x") * 1),
            ("float64", col("x") ** 0),
            ("int32", col("x") - col("x")),
            ("Int8", col("x") ** 1),
        ],
    )
    def test_identity_dtype(self, dtype, expr):
        values = [True, False, True] if dtype == "bool" else [1, 2, 3]
        df = pd.DataFrame({"x": pd.array(values, dtype=dtype)})
        physical, eager, _ = _collect_both(df.lazy().select(expr.alias("r")))
        tm.assert_frame_equal(physical, eager)

    def test_identity_still_applied(self):
        df = pd.DataFrame({"x": [1.5, np.nan]})
        q = df.lazy().select((col("x") * 1).alias("r"))
        assert "multiply" not in q.explain()
        physical, eager, _ = _collect_both(q)
        tm.assert_frame_equal(physical, eager)


class TestConcatCommonDtype:
    """``concat`` types a column as ``pd.concat`` does (find_common_type)."""

    @pytest.mark.parametrize(
        "left, right",
        [
            ("int64", "int64[pyarrow]"),
            ("int8", "uint8[pyarrow]"),
            ("float32", "int8[pyarrow]"),
            ("int64[pyarrow]", "uint64[pyarrow]"),
            ("int8[pyarrow]", "int64[pyarrow]"),
            ("bool", "bool[pyarrow]"),
            ("Int64", "int64[pyarrow]"),
            ("int64[pyarrow]", "bool[pyarrow]"),
            ("str", "double[pyarrow]"),
            ("Int64", "str"),
        ],
    )
    @pytest.mark.filterwarnings(
        "ignore::pandas.lazy.backends.convert.LazyFallbackWarning"
    )
    def test_matches_pd_concat(self, left, right):
        def frame(dtype):
            values = [True, None] if dtype.startswith("bool") else [1, None]
            if dtype == "str":
                values = ["a", None]
            elif dtype in ("int64", "int8", "float32", "bool"):
                values = values[:1] * 2
            return pd.DataFrame({"x": pd.array(values, dtype=dtype)})

        a, b = frame(left), frame(right)
        expected = pd.concat([a, b], ignore_index=True)
        lf = lazy_frame.concat([a.lazy(), b.lazy()])
        # parts with no common Arrow type are concatenated by eager pandas
        got = lf.collect(use_physical_planner=True)
        tm.assert_frame_equal(got, expected)
        assert lf.collect(use_physical_planner=False).dtypes.equals(expected.dtypes)


class TestScanPushdownNaN:
    """A pushed-down parquet filter keeps eager's NaN semantics.

    Eager reads a missing value as NaN/NaT, where ``!=`` is True and an
    inverted comparison is True; the Arrow filter saw a null and dropped the
    row.
    """

    @pytest.fixture
    def path(self, tmp_path):
        df = pd.DataFrame(
            {
                "f": [1.0, np.nan, 3.0, 2.0],
                "i": pd.array([1, None, 3, 2], dtype="Int64"),
                "s": pd.array(["a", None, "c", "b"], dtype="str"),
                "d": pd.to_datetime(["2020-01-01", None, "2020-01-03", "2020-01-02"]),
            }
        )
        path = tmp_path / "t.parquet"
        df.to_parquet(path, row_group_size=2)
        return str(path)

    @pytest.mark.parametrize(
        "predicate",
        [
            lambda c: c("f") != 1.0,
            lambda c: ~(c("f") > 2.0),
            lambda c: ~((c("f") > 2.0) | (c("f") < 1.5)),
            lambda c: ~~(c("f") > 2.0),
            lambda c: c("i") != 1,
            lambda c: ~(c("i") > 2),
            lambda c: c("s") != "a",
            lambda c: ~c("s").str.startswith("a"),
            lambda c: ~c("s").isin(["a"]),
            lambda c: c("d") != pd.Timestamp("2020-01-01"),
            lambda c: ~(c("d") > pd.Timestamp("2020-01-02")),
        ],
    )
    def test_matches_eager(self, path, predicate):
        eager = pd.read_parquet(path)
        mask = predicate(lambda name: eager[name])
        expected = eager[mask.fillna(False).astype(bool)].reset_index(drop=True)
        got = scan(path).filter(predicate(col)).collect(use_physical_planner=True)
        tm.assert_frame_equal(got, expected)

    def test_is_null_counts_float_nan(self, tmp_path):
        # a float NaN stored as a value (not a null) is missing in eager
        path = tmp_path / "nan.parquet"
        pa.parquet.write_table(
            pa.table({"f": pa.array([1.0, np.nan, None, 3.0], from_pandas=False)}),
            path,
        )
        got = scan(str(path)).filter(col("f").is_null())
        assert len(got.collect(use_physical_planner=True)) == 2
        got = scan(str(path)).filter(~col("f").is_not_null())
        assert len(got.collect(use_physical_planner=True)) == 2


class TestStableTopK:
    """Single-key top-k breaks ties as a stable sort followed by head."""

    @pytest.mark.parametrize("dtype", ["int64", "float64", "int64[pyarrow]"])
    @pytest.mark.parametrize("descending", [False, True])
    @pytest.mark.parametrize("k", [1, 2, 3, 4])
    def test_ties(self, dtype, descending, k):
        df = pd.DataFrame(
            {"k": pd.array([1, 2, 1, 2, 1, 3], dtype=dtype), "i": range(6)}
        )
        expected = (
            df.sort_values("k", ascending=not descending, kind="stable")
            .head(k)
            .reset_index(drop=True)
        )
        got = df.lazy().sort("k", descending=descending).head(k)
        tm.assert_frame_equal(got.collect(use_physical_planner=True), expected)


class TestRank:
    """``rank``/``dense_rank`` are eager ``Series.rank(method="min"/"dense")``:
    missing values stay missing, and the dtype follows the column's storage."""

    @pytest.mark.parametrize(
        "values, dtype",
        [
            ([3.0, None, 1.0, 3.0, 2.0], "float64"),
            ([3, 1, 1, 3, 2], "int64"),
            (["c", None, "a", "c", "b"], "str"),
            (["c", None, "a", "c", "b"], "object"),
            ([3, None, 1, 3, 2], "double[pyarrow]"),
            ([3, None, 1, 3, 2], "int64[pyarrow]"),
            ([3, None, 1, 3, 2], "Int64"),
            ([True, None, False, True, False], "boolean"),
        ],
    )
    @pytest.mark.parametrize("method", ["min", "dense"])
    def test_matches_eager(self, values, dtype, method):
        df = pd.DataFrame({"v": pd.Series(values, dtype=dtype)})
        expr = col("v").rank() if method == "min" else col("v").dense_rank()
        expected = pd.DataFrame({"x": df["v"].rank(method=method)})
        got = df.lazy().select(expr.alias("x"))
        tm.assert_frame_equal(got.collect(use_physical_planner=True), expected)

    @pytest.mark.filterwarnings(
        "ignore::pandas.lazy.backends.convert.LazyFallbackWarning"
    )
    def test_window_rank_arrow(self):
        df = pd.DataFrame(
            {
                "v": pd.array([3, None, 1, 3, 2], dtype="int64[pyarrow]"),
                "g": [1, 1, 2, 1, 2],
            }
        )
        expected = pd.DataFrame({"x": df.groupby("g")["v"].rank(method="min")})
        got = df.lazy().select(col("v").rank().over("g").alias("x"))
        tm.assert_frame_equal(got.collect(use_physical_planner=True), expected)


class TestKleeneLogic:
    """``&``/``|`` on Arrow booleans are Kleene, as eager's (``pc.and_`` gave
    null for ``null & False``)."""

    def test_and_or(self):
        df = pd.DataFrame(
            {
                "a": pd.array([None, True, None, False], dtype="bool[pyarrow]"),
                "b": pd.array([False, False, True, None], dtype="bool[pyarrow]"),
            }
        )
        expected = pd.DataFrame({"x": df["a"] & df["b"], "y": df["a"] | df["b"]})
        got = df.lazy().select(
            (col("a") & col("b")).alias("x"), (col("a") | col("b")).alias("y")
        )
        tm.assert_frame_equal(got.collect(use_physical_planner=True), expected)
        # ~(null & False) is True: the row is kept
        kept = df.lazy().filter(~(col("a") & col("b")))
        assert len(kept.collect(use_physical_planner=True)) == 3


class TestStringComparisons:
    """A ``str`` or categorical comparison is a NumPy bool in eager (a missing
    value compares False, ``!=`` True); an ArrowDtype string keeps nulls."""

    OPS = {
        "eq": lambda c: c == "b",
        "ne": lambda c: c != "b",
        "lt": lambda c: c < "b",
        "contains": lambda c: c.str.contains("a"),
        "startswith": lambda c: c.str.startswith("a"),
        "len": lambda c: c.str.len(),
        "find": lambda c: c.str.find("b"),
        "count": lambda c: c.str.count("b"),
        "not_eq": lambda c: ~(c == "b"),
    }

    @pytest.mark.parametrize("op", list(OPS))
    @pytest.mark.parametrize("nulls", [True, False])
    @pytest.mark.parametrize(
        "dtype",
        ["str", pd.ArrowDtype(pa.string()), pd.CategoricalDtype(["b", "ab", "c"])],
    )
    @pytest.mark.filterwarnings(
        "ignore::pandas.lazy.backends.convert.LazyFallbackWarning"
    )
    def test_matches_eager(self, op, nulls, dtype):
        values = ["ab", None, "b", "c"] if nulls else ["ab", "c", "b", "c"]
        df = pd.DataFrame({"s": pd.Series(values, dtype=dtype)})
        func = self.OPS[op]
        try:
            expected = func(df["s"])
        except TypeError:
            # an unordered categorical has no order: eager raises
            with pytest.raises(TypeError, match="Unordered Categoricals"):
                df.lazy().select(func(col("s")).alias("x")).collect(
                    use_physical_planner=True
                )
            return
        got = df.lazy().select(func(col("s")).alias("x"))
        tm.assert_series_equal(
            got.collect(use_physical_planner=True)["x"], expected, check_names=False
        )
        if expected.dtype in (bool, "bool[pyarrow]"):
            kept = df.lazy().filter(func(col("s")))
            tm.assert_frame_equal(
                kept.collect(use_physical_planner=True),
                df[expected.fillna(False).astype(bool)].reset_index(drop=True),
            )

    @pytest.mark.filterwarnings(
        "ignore::pandas.lazy.backends.convert.LazyFallbackWarning"
    )
    def test_object_strings(self):
        df = pd.DataFrame({"s": pd.Series(["ab", None, "b"], dtype=object)})
        # the output stays object with None (the frame constructor would
        # infer str)
        out = df.lazy().filter(col("s") != "b").collect(use_physical_planner=True)
        tm.assert_frame_equal(out, df[df["s"] != "b"].reset_index(drop=True))
        got = df.lazy().select(
            (col("s") < "b").alias("lt"), col("s").str.len().alias("n")
        )
        with conversion_ledger() as ledger:
            result = got.collect(use_physical_planner=True)
        # np.strings has no object loops: eager runs the string method
        assert [op for op, _ in ledger.fallbacks] == ["str_len"]
        expected = pd.DataFrame({"lt": df["s"] < "b", "n": df["s"].str.len()})
        tm.assert_frame_equal(result, expected)


class TestOrderedCategorical:
    """``ordered=True`` survives the source, and an ordered categorical
    compares and reduces in category order (through eager)."""

    @pytest.fixture
    def df(self):
        cat = pd.Categorical(
            ["b", "a", "c", "b", None], categories=["c", "b", "a"], ordered=True
        )
        return pd.DataFrame({"c": cat, "v": [1, 2, 3, 4, 5]})

    def test_passthrough_and_sort(self, df):
        tm.assert_frame_equal(df.lazy().collect(use_physical_planner=True), df)
        got = df.lazy().sort("c", descending=True).collect(use_physical_planner=True)
        expected = df.sort_values("c", ascending=False, kind="stable")
        tm.assert_frame_equal(got, expected.reset_index(drop=True))

    @pytest.mark.filterwarnings(
        "ignore::pandas.lazy.backends.convert.LazyFallbackWarning"
    )
    def test_order_comparison(self, df):
        got = df.lazy().filter(col("c") < "b").collect(use_physical_planner=True)
        tm.assert_frame_equal(got, df[df["c"] < "b"].reset_index(drop=True))

    @pytest.mark.filterwarnings(
        "ignore::pandas.lazy.backends.convert.LazyFallbackWarning"
    )
    def test_min_max(self, df):
        got = (
            df.lazy()
            .group_by(lit(1).alias("g"))
            .agg(col("c").min().alias("lo"), col("c").max().alias("hi"))
            .collect(use_physical_planner=True)
        )
        assert got["lo"].tolist() == [df["c"].min()]
        assert got["hi"].tolist() == [df["c"].max()]


class TestFusedScalarAggRows:
    """A projection of aggregates gives the same rows whether or not the fused
    kernel serves it (it gave 1 row from the kernel, the broadcast from the
    fallback): eager broadcasts to the filtered rows."""

    @pytest.mark.parametrize(
        "q",
        [[1.0, 2.0, 3.0, 4.0], [1.0, np.nan, 3.0, 4.0]],
        ids=["kernel", "fallback"],
    )
    def test_rows_match_eager(self, q):
        df = pd.DataFrame({"q": q, "d": [1, 2, 3, 50]})
        lf = (
            df.lazy()
            .filter((col("d") >= 0) & (col("d") <= 10))
            .select(col("q").sum().alias("sq"))
        )
        tm.assert_frame_equal(
            lf.collect(use_physical_planner=True),
            lf.collect(use_physical_planner=False),
        )

    def test_frame_sum_is_one_row(self):
        df = pd.DataFrame({"q": [1.0, 2.0, 3.0, 4.0], "d": [1, 2, 3, 50]})
        got = df.lazy().filter(col("d") <= 10).select(col("q")).sum()
        assert got.collect(use_physical_planner=True)["q"].tolist() == [6.0]


# Columns whose missing-value semantics the storage alone does not tell:
# ``str``, ``string[pyarrow]`` and ``ArrowDtype(large_string)`` all store
# large_string; masked columns are stored in Arrow like ArrowDtype ones.
_STRING_DTYPES = [
    "str",
    "string[pyarrow]",
    "string[python]",
    pd.ArrowDtype(pa.large_string()),
    pd.ArrowDtype(pa.string()),
]
_MASKED_DTYPES = ["Int8", "Int64", "UInt16", "Float32", "Float64", "boolean"]


class TestNASemantics:
    """Each column keeps its eager dtype's missing-value semantics:
    ``LazyDtype.na_semantics`` ("nan", "na", "arrow") carries what the Arrow
    storage does not, so a ``!=`` filter on ``string[pyarrow]`` or ``Int8``
    drops the missing rows as eager does, and results get eager's dtypes."""

    @pytest.mark.parametrize("dtype", _STRING_DTYPES + _MASKED_DTYPES)
    def test_lazy_dtype_round_trip(self, dtype):
        from pandas.lazy.types import LazyDtype

        pd_dtype = pandas_dtype(dtype)
        assert LazyDtype.from_pandas_dtype(pd_dtype).to_pandas_dtype() == pd_dtype

    @pytest.mark.parametrize("dtype", _STRING_DTYPES)
    @pytest.mark.parametrize(
        "expr",
        [
            lambda c: c == "a",
            lambda c: c != "a",
            lambda c: c < "b",
            lambda c: c.str.contains("a"),
            lambda c: c.str.startswith("b"),
            lambda c: c.str.len(),
            lambda c: c.str.find("b"),
            lambda c: c.str.upper(),
            lambda c: c.rank(),
        ],
        ids=[
            "eq",
            "ne",
            "lt",
            "contains",
            "startswith",
            "len",
            "find",
            "upper",
            "rank",
        ],
    )
    @pytest.mark.filterwarnings(
        "ignore::pandas.lazy.backends.convert.LazyFallbackWarning"
    )
    def test_string_results(self, dtype, expr):
        df = pd.DataFrame({"s": pd.array(["a", None, "bb", "a"], dtype=dtype)})
        q = df.lazy().select(expr(col("s")).alias("r"))
        physical, eager, _ = _collect_both(q)
        tm.assert_frame_equal(physical, eager)

    @pytest.mark.parametrize("dtype", _STRING_DTYPES + _MASKED_DTYPES)
    @pytest.mark.parametrize(
        "pred",
        [
            lambda c, v: c != v,
            lambda c, v: ~(c == v),
            lambda c, v: ~((c == v) & (col("i") > 1)),
        ],
        ids=["ne", "not_eq", "not_and"],
    )
    @pytest.mark.filterwarnings(
        "ignore::pandas.lazy.backends.convert.LazyFallbackWarning"
    )
    def test_filter_drops_missing_as_eager(self, dtype, pred):
        string = dtype in _STRING_DTYPES
        if string:
            values, value = ["a", None, "bb", "a"], "a"
        elif dtype == "boolean":
            values, value = [True, None, False, True], True
        else:
            values, value = [1, None, 3, 1], 1
        df = pd.DataFrame({"v": pd.array(values, dtype=dtype), "i": [1, 2, 3, 4]})
        q = df.lazy().filter(pred(col("v"), value))
        physical, eager, _ = _collect_both(q)
        tm.assert_frame_equal(physical, eager)
        # the missing row (i=2) never satisfies a negated comparison in
        # eager unless the column has NumPy semantics (``str``)
        assert (2 in physical["i"].tolist()) == (dtype == "str")

    @pytest.mark.parametrize("dtype", ["Int8", "UInt16", "Float32", "Float64"])
    @pytest.mark.parametrize(
        "expr",
        [
            lambda c: c + 1,
            lambda c: c / 2,
            lambda c: c * c,
            lambda c: c**0,
            lambda c: c.lag(1),
        ],
        ids=["add", "div", "mul", "pow0", "lag"],
    )
    @pytest.mark.filterwarnings(
        "ignore::pandas.lazy.backends.convert.LazyFallbackWarning"
    )
    def test_masked_arithmetic(self, dtype, expr):
        df = pd.DataFrame({"v": pd.array([1, None, 3], dtype=dtype)})
        q = df.lazy().select(expr(col("v")).alias("r"))
        physical, eager, _ = _collect_both(q)
        tm.assert_frame_equal(physical, eager)

    @pytest.mark.parametrize(
        "dtype",
        [*_MASKED_DTYPES, "int64[pyarrow]", pd.ArrowDtype(pa.large_string()), "str"],
    )
    @pytest.mark.parametrize("agg", ["count", "sum", "mean", "min", "max", "std"])
    @pytest.mark.parametrize("grouped", [False, True], ids=["select", "group_by"])
    @pytest.mark.filterwarnings(
        "ignore::pandas.lazy.backends.convert.LazyFallbackWarning"
    )
    def test_aggregate_dtypes(self, dtype, agg, grouped):
        # a whole-column aggregate is a NumPy scalar broadcast as NumPy; a
        # grouped one keeps the column's semantics (Int64, Float32, ...)
        string = dtype in ("str", pd.ArrowDtype(pa.large_string()))
        if string and agg != "count":
            pytest.skip("numeric aggregate")
        if string:
            values = ["a", None, "b"]
        elif dtype == "boolean":
            values = [True, None, False]
        else:
            values = [1, None, 3]
        df = pd.DataFrame({"v": pd.array(values, dtype=dtype), "g": [1, 1, 2]})
        expr = getattr(col("v"), agg)().alias("x")
        if grouped:
            q = df.lazy().group_by("g").agg(expr)
            expected = df.groupby("g", sort=False).agg(x=("v", agg)).reset_index()
            if agg == "sum" and ints_as_64_bits(df["v"]).dtype != df["v"].dtype:
                # a grouped integer sum is 64 bits wide (EAGER_DIFFERENCES.md)
                expected["x"] = expected["x"].astype(ints_as_64_bits(df["v"]).dtype)
            tm.assert_frame_equal(q.collect(use_physical_planner=True), expected)
        else:
            physical, eager, _ = _collect_both(df.lazy().select(expr))
            tm.assert_frame_equal(physical, eager)

    @pytest.mark.parametrize(
        "values, dtype",
        [
            ([1, None, 3], "int64[pyarrow]"),
            (["a", None, "b"], "str"),
            (["a", None, "b"], object),
            (["a", pd.NA, "b"], object),
            ([pd.Timestamp("2020-01-01"), None, pd.Timestamp("2020-01-02")], None),
            ([pd.Timedelta(1), None, pd.Timedelta(2)], None),
        ],
        ids=["arrow", "str", "object", "object_na", "datetime", "timedelta"],
    )
    def test_select_count_skips_missing(self, values, dtype):
        # the fused kernel counted every filter-passing row for a column it
        # could not check for missing values; the NumPy kernel counted NaT
        # and pd.NA
        df = pd.DataFrame({"v": pd.array(values, dtype=dtype)})
        got = df.lazy().select(col("v").count().alias("n"))
        assert got.collect(use_physical_planner=True)["n"].tolist() == [2, 2, 2]

    def test_join_keeps_declared_string_types(self):
        for dtype in ["string[pyarrow]", pd.ArrowDtype(pa.string())]:
            left = pd.DataFrame(
                {"k": pd.array(["a", None, "b"], dtype=dtype), "i": [1, 2, 3]}
            )
            right = pd.DataFrame({"k": pd.array(["a"], dtype=dtype), "r": [10]})
            got = left.lazy().join(right.lazy(), on="k")
            tm.assert_frame_equal(
                got.collect(use_physical_planner=True), left.merge(right, on="k")
            )


class TestFallbackKinds:
    """The ledger separates required coercions (mixed NumPy/Arrow inputs)
    from coverage gaps (no kernel for the inputs' one storage)."""

    def test_mixed_inputs_are_a_coercion(self):
        from pandas.lazy.backends.convert import conversion_ledger

        df = pd.DataFrame(
            {
                "x": np.arange(5, dtype="int64"),
                "a": pd.array([1, 2, None, 4, 5], dtype="int64[pyarrow]"),
            }
        )
        with conversion_ledger() as ledger:
            df.lazy().with_columns((col("x") + col("a")).alias("y")).collect(
                use_physical_planner=True
            )
        assert [(e.op, e.kind) for e in ledger.coercions] == [("add", "coercion")]
        assert ledger.coverage_gaps == []
        assert ledger.fallbacks == [("add", "mixed NumPy/Arrow inputs")]

    def test_homogeneous_inputs_without_kernel_are_coverage(self):
        from pandas.lazy.backends.convert import (
            conversion_ledger,
            record_fallback,
        )

        with conversion_ledger() as ledger:
            with tm.assert_produces_warning(
                pd.errors.PerformanceWarning,
                match="no numpy kernel",
                check_stacklevel=False,
            ):
                record_fallback("op", "no numpy kernel")
        assert [e.kind for e in ledger.coverage_gaps] == ["coverage"]
        assert ledger.coercions == []
