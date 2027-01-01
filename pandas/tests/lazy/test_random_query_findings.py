"""Findings of a random-query run over NumPy, masked and Arrow columns:
both evaluators, with and without the optimizer, answer the same."""

import contextlib
import pickle

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
    lit,
    scan,
    when,
)
from pandas.tests.lazy.test_differential import CONFIGS

pa = pytest.importorskip("pyarrow")

MODES = [
    {"use_physical_planner": False},
    {"use_physical_planner": False, "optimize": False},
    {"use_physical_planner": True},
    {"use_physical_planner": True, "optimize": False},
]


def _all_modes(query):
    results = [query.collect(**mode) for mode in MODES]
    for result in results[1:]:
        tm.assert_frame_equal(result, results[0])
    return results[0]


class TestArrowFloorDivideModulo:
    @pytest.mark.parametrize("dtype", ["int64[pyarrow]", "int32[pyarrow]"])
    def test_by_a_column(self, dtype):
        df = pd.DataFrame(
            {
                "y": pd.Series([7, -7, 0, 5, 9], dtype=dtype),
                "d": pd.Series([3, -2, 0, 4, -5], dtype=dtype),
            }
        )
        out = _all_modes(
            df.lazy().select(
                (col("y") // col("d")).alias("q"), (col("y") % col("d")).alias("m")
            )
        )
        assert out["q"].tolist()[:2] == [2, 3]
        assert out["m"].tolist()[:2] == [1, -1]
        assert out["q"].isna().tolist() == [False, False, True, False, False]
        assert out["m"].isna().tolist() == [False, False, True, False, False]

    def test_exact_past_float_precision(self):
        big = 2**60 + 1
        df = pd.DataFrame({"y": pd.Series([big, -big], dtype="int64[pyarrow]")})
        out = _all_modes(
            df.lazy().select((col("y") // 3).alias("q"), (col("y") % 3).alias("m"))
        )
        assert out["q"].tolist() == [big // 3, -big // 3]
        assert out["m"].tolist() == [big % 3, -big % 3]

    @pytest.mark.parametrize("divisor", [2.5, -2, 0])
    def test_float(self, divisor):
        df = pd.DataFrame(
            {"y": pd.Series([7.0, -7.0, 0.0, None], dtype="double[pyarrow]")}
        )
        out = _all_modes(
            df.lazy().select(
                (col("y") // divisor).alias("q"), (col("y") % divisor).alias("m")
            )
        )
        assert out["q"].dtype == "double[pyarrow]"

    def test_in_a_filter(self):
        df = pd.DataFrame({"y": pd.Series(range(10), dtype="int64[pyarrow]")})
        out = _all_modes(df.lazy().filter(col("y") % 3 == 0))
        assert out["y"].tolist() == [0, 3, 6, 9]


class TestSignedZero:
    """-0.0 and 0.0 are one value on every storage."""

    @pytest.mark.parametrize("dtype", ["float64", "Float64", "double[pyarrow]"])
    def test_sort_by_two_keys(self, dtype):
        df = pd.DataFrame(
            {
                "j": [3, 3, 3, 3, 3],
                "x": pd.array([2.0, -0.0, 0.0, np.nan, 1.0], dtype=dtype),
            }
        )
        _all_modes(df.lazy().sort("j", "x", descending=True))
        _all_modes(df.lazy().sort("j", "x").head(3))

    @pytest.mark.parametrize(
        "dtype", ["float64", "Float64", "double[pyarrow]", "float[pyarrow]"]
    )
    def test_n_unique(self, dtype):
        df = pd.DataFrame(
            {"s": ["a"] * 4, "x": pd.array([0.0, -0.0, 1.0, None], dtype=dtype)}
        )
        grouped = _all_modes(
            df.lazy().group_by("s").agg(col("x").n_unique().alias("n"))
        )
        assert grouped["n"].tolist() == [2]
        beside_min = _all_modes(
            df.lazy()
            .group_by("s")
            .agg(col("x").n_unique().alias("n"), col("x").min().alias("m"))
        )
        assert beside_min["n"].tolist() == [2]
        whole = _all_modes(df.lazy().select(col("x").n_unique().alias("n")))
        assert set(whole["n"].tolist()) == {2}

    @pytest.mark.parametrize("dtype", ["float64", "Float64", "double[pyarrow]"])
    def test_distinct_rows(self, dtype):
        df = pd.DataFrame(
            {
                "j": pd.array([1, 1, 1, 1], dtype="int64[pyarrow]"),
                "x": pd.array([0.0, -0.0, None, 1.0], dtype=dtype),
            }
        )
        assert len(_all_modes(df.lazy().distinct())) == 3
        assert len(_all_modes(df.lazy().select("x").distinct())) == 3


def test_grouped_rank_of_arrow_timestamp_stays_arrow():
    t = pd.Series(pd.to_datetime([1, None, 1, 5])).astype("timestamp[ns][pyarrow]")
    df = pd.DataFrame({"k": [1, 1, 2, 2], "t": t})
    out = _all_modes(df.lazy().select(col("t").rank().over("k").alias("r")))
    assert out["r"].dtype == "double[pyarrow]"


class TestWhenThenTypes:
    """Found by running the suite with the physical engine as the default."""

    @pytest.mark.parametrize(
        "then, otherwise, dtype",
        [(1, 0, "int64"), (True, False, "bool"), (1.5, 0, "float64")],
    )
    def test_every_row_has_a_value(self, then, otherwise, dtype):
        df = pd.DataFrame({"x": [-1, 0, 3]})
        query = df.lazy().select(
            when(col("x") > 0).then(then).otherwise(otherwise).alias("s")
        )
        assert not query.schema["s"].nullable
        assert _all_modes(query)["s"].dtype == dtype

    def test_missing_branch_is_planned_nullable(self):
        df = pd.DataFrame({"x": [-1, 0, 3]})
        query = df.lazy().select(when(col("x") > 0).then(1).otherwise(None).alias("s"))
        assert query.schema["s"].nullable

    @pytest.mark.parametrize("otherwise", [0, 2.5])
    def test_none_taken_by_a_numpy_column(self, otherwise):
        # the physical engine raised in np.full_like
        df = pd.DataFrame({"x": [-1, 0, 3]})
        out = _all_modes(
            df.lazy().select(
                when(col("x") > 0).then(None).otherwise(otherwise).alias("s")
            )
        )
        assert out["s"].isna().tolist() == [False, False, True]


class TestCaptureRequests:
    """Speed asks from eager capture, checked for the same answers."""

    @pytest.mark.parametrize("wide", [False, True])
    def test_distinct_on_several_keys(self, wide):
        rng = np.random.default_rng(0)
        n = 3000
        i = rng.integers(0, 300, n)
        if wide:
            # codes of the folded key overflow and are coded again
            i = i * (2**40) + rng.integers(0, 2, n)
        df = pd.DataFrame(
            {
                "i": i,
                "g": i % 7,
                "s": pd.Series(rng.choice(["a", "b", None], n), dtype="str"),
                "f": rng.choice([0.0, -0.0, np.nan, 1.5], n),
                "c": pd.Categorical(rng.choice(["x", "y"], n)),
            }
        )
        for query in (
            df.lazy().distinct("i", "g"),
            df.lazy().select("i", "s").distinct(),
            df.lazy().select("s", "f", "c").distinct(),
            df.lazy().distinct(),
        ):
            _all_modes(query)

    @pytest.mark.parametrize("keys", [["c"], ["c", "k"], ["d", "c"], ["k", "d"]])
    def test_group_by_categorical_key(self, keys):
        rng = np.random.default_rng(1)
        n = 2000
        df = pd.DataFrame(
            {
                "c": pd.Categorical(
                    rng.choice(["z", "a", None, "m"], n),
                    categories=["z", "a", "m", "q"],
                ),
                "d": pd.Categorical(rng.choice(["u", "v"], n)),
                "k": rng.integers(0, 3, n),
                "f": rng.standard_normal(n),
                "i": rng.integers(0, 9, n),
            }
        )
        out = _all_modes(
            df.lazy()
            .group_by(*keys)
            .agg(
                col("f").sum().alias("t"),
                col("i").min().alias("m"),
                col("f").first().alias("fi"),
            )
        )
        if "c" in keys:
            assert out["c"].dtype == df["c"].dtype


def test_concat_of_parts_with_no_chunks_keeps_their_type():
    # found by the distributed random test: a partition with no rows
    from pandas.lazy.backends.convert import concat_parts

    part = pa.chunked_array([], type=pa.large_string())
    assert concat_parts([part, part]).type == pa.large_string()
    one = pa.chunked_array([pa.array([1], pa.int64())])
    assert concat_parts([pa.chunked_array([], type=pa.int64()), one]).type == (
        pa.int64()
    )


@pytest.mark.parametrize(
    "build",
    [
        lambda lf: lf.select(col("x").cast("int64").alias("y")),
        lambda lf: lf.select((col("x").cast("int64") + 1).alias("y")),
        lambda lf: lf.filter(col("x").cast("int64") < 0),
    ],
)
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_cast_of_a_missing_float_to_int_raises(build, bad):
    # the physical engine made NaN -9223372036854775808 (and kept the row
    # for ``< 0``); eager and the default evaluator raise
    df = pd.DataFrame({"x": [1.0, bad, 3.0]})
    for mode in MODES:
        with pytest.raises((ValueError, OverflowError)):
            build(df.lazy()).collect(**mode)


@pytest.mark.parametrize("keys", [["k"], ["s"], ["k", "s"]])
@pytest.mark.parametrize("function", ["sum", "min", "first", "count"])
def test_group_by_over_no_rows_is_not_a_fallback(keys, function):
    # an empty input (a filter, or a distributed partition, leaving
    # nothing) went to eager pandas as a recorded fallback, so strict mode
    # raised depending on the data
    df = pd.DataFrame(
        {"k": np.arange(10), "s": list("abcdefghij"), "v": np.arange(10.0)}
    )
    q = (
        df.lazy()
        .filter(col("v") >= 10)
        .group_by(*keys)
        .agg(getattr(col("v"), function)().alias("x"))
    )
    got = q.collect(use_physical_planner=True, strict=True)
    tm.assert_frame_equal(got, q.collect(use_physical_planner=False))


@pytest.mark.parametrize(
    "values",
    [
        np.array([1.5, 2.5, np.nan, 4.0]),
        np.array([1.5, 2.5, 3.5, 4.0], dtype=np.float32),
        pd.to_datetime(["2020", "2021", "2022", None]).to_numpy(),
        pd.to_timedelta([1, 2, None, 4], unit="s").to_numpy(),
    ],
)
def test_otherwise_none_keeps_a_float_or_datetime_type(values):
    # otherwise(None) beside a NumPy float / datetime column made an object
    # column of Python values in both evaluators (the plan says the
    # column's type); it is NaN / NaT now (the eager capture's when / then)
    df = pd.DataFrame({"a": [1.0, -1.0, 2.0, 3.0], "v": values})
    q = df.lazy().select(
        when(col("a") > 0).then(col("v")).otherwise(lit(None)).alias("w")
    )
    expected = df["v"].where(df["a"] > 0).rename("w").to_frame()
    for physical in (False, True):
        tm.assert_frame_equal(q.collect(use_physical_planner=physical), expected)


@pytest.mark.parametrize("interpolation", ["linear", "lower", "nearest"])
@pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")
@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
def test_several_quantiles_of_a_column_at_once(interpolation):
    # a describe: the quantiles of one column computed in one call (one
    # partition), the same values as one at a time
    rng = np.random.default_rng(5)
    df = pd.DataFrame(
        {"f": rng.normal(size=501), "i": rng.integers(-9, 9, 501).astype(np.int16)}
    )
    df.loc[::7, "f"] = np.nan
    qs = [0.1, 0.25, 0.5, 0.9]
    q = df.lazy().agg(
        *(
            col(c).quantile(x, interpolation=interpolation).alias(f"{c}{x}")
            for c in "fi"
            for x in qs
        ),
        col("f").mean().alias("m"),
    )
    tm.assert_frame_equal(
        q.collect(use_physical_planner=True), q.collect(use_physical_planner=False)
    )
    empty = df.iloc[:0].lazy().agg(*(col("f").quantile(x).alias(f"f{x}") for x in qs))
    tm.assert_frame_equal(
        empty.collect(use_physical_planner=True),
        empty.collect(use_physical_planner=False),
    )


def test_concat_result_does_not_share_its_inputs():
    # the concatenated NumPy columns are fresh and are not copied again
    a = pd.DataFrame({"x": np.arange(5.0)})
    b = pd.DataFrame({"x": np.arange(3.0)})
    for parts in ([a, b], [a, a.iloc[:0]], [a.iloc[:0], b]):
        result = concat([p.lazy() for p in parts]).collect(use_physical_planner=True)
        result.loc[0, "x"] = 99.0
        assert a["x"].iloc[0] == 0.0
        assert b["x"].iloc[0] == 0.0


def test_window_keys_follow_a_rename_moved_past_a_sort():
    # a projection renaming a column, moved past a sort, renamed a window's
    # argument but not its partition keys (KeyError: 'c'); found by the
    # eager capture
    d = pd.DataFrame({"c": list("abab") * 5, "p": range(20), "v": np.arange(20.0)})
    renamed = (
        d.lazy()
        .select(col("c").alias("c0"), col("p"), col("v"))
        .sort("v")
        .select(col("c0").alias("c"), col("p"), col("v"))
    )
    q = renamed.filter(col("p").row_number().over(["c"]) <= 3)
    expected = d.sort_values("v")
    expected = expected[expected.groupby("c").cumcount() < 3].reset_index(drop=True)
    for physical in (False, True):
        tm.assert_frame_equal(q.collect(use_physical_planner=physical), expected)
    q = renamed.filter(when(col("c") == "a").then(col("p")).otherwise(col("v")) > 3)
    tm.assert_frame_equal(
        q.collect(use_physical_planner=True), q.collect(use_physical_planner=False)
    )


@pytest.mark.filterwarnings("ignore::pandas.lazy.backends.convert.LazyFallbackWarning")
def test_whole_column_aggregates_side_by_side():
    # past _GLOBAL_AGGREGATES_PARALLEL_ROWS the columns' aggregates run on
    # the pool: the same answer as the default evaluator, a fallback
    # (median of text raises the same) included
    rng = np.random.default_rng(2)
    n = 120_000
    df = pd.DataFrame(
        {
            "s": pd.array(rng.choice(["a", "bb", None, "ccc"], n), dtype="str"),
            "i": rng.integers(0, 1000, n),
            "f": np.where(rng.random(n) < 0.1, np.nan, rng.normal(size=n)),
        }
    )
    q = df.lazy().agg(
        col("s").n_unique().alias("ns"),
        col("i").n_unique().alias("ni"),
        col("f").mean().alias("mf"),
        col("f").quantile(0.25).alias("q1"),
        col("f").quantile(0.75).alias("q3"),
        col("i").quantile(0.5).alias("qi"),
        col("i").quantile(0.9).alias("qi9"),
        col("i").std().alias("si"),
        col("s").count().alias("cs"),
    )
    tm.assert_frame_equal(
        q.collect(use_physical_planner=True), q.collect(use_physical_planner=False)
    )


@pytest.mark.parametrize(
    "dtype", ["str", "string[pyarrow]", pd.ArrowDtype(pa.large_string())]
)
@pytest.mark.parametrize("kind", ["few", "unique", "missing"])
def test_n_unique_of_a_large_text_column(monkeypatch, dtype, kind):
    # from _TEXT_DISTINCT_MIN_ROWS rows a text n_unique counts the group-by's
    # key codes (Arrow's count_distinct was slow on nearly unique text)
    from pandas.lazy.physical.groupby import aggregate as G

    monkeypatch.setattr(G, "_TEXT_DISTINCT_MIN_ROWS", 10)
    n = 500
    values = {
        "few": [None if i % 9 == 0 else "ab"[i % 2] * (i % 3) for i in range(n)],
        "unique": [f"v{i}" for i in range(n)],
        "missing": [None] * n,
    }[kind]
    df = pd.DataFrame({"s": pd.array(values, dtype=dtype)})
    q = df.lazy().agg(col("s").n_unique().alias("n"))
    got = q.collect(use_physical_planner=True)
    tm.assert_frame_equal(got, q.collect(use_physical_planner=False))
    assert got["n"].iloc[0] == df["s"].nunique()


@pytest.mark.parametrize("dtype", ["str", pd.ArrowDtype(pa.large_string())])
@pytest.mark.parametrize("values", [["a", "b", None], ["aa", None, None], ["a", "b"]])
@pytest.mark.parametrize("rows", [100_000, 150_000, 300_000])
def test_n_unique_of_text_does_not_count_the_missing_value(dtype, values, rows):
    # the codes of texts hashed on several threads leave a place for the missing
    # value, so their space is not the number of values (3 for a, b and None)
    repeated = (values * (rows // len(values) + 1))[:rows]
    df = pd.DataFrame({"s": pd.array(repeated, dtype=dtype)})
    got = df.lazy().agg(col("s").n_unique().alias("n")).collect()
    assert got["n"].tolist() == [df["s"].nunique()]


def test_text_values_of_when_keep_their_width():
    # NumPy took the text literal as weak: "positive" into the <U4 of "zero"
    # came back "posi" from the physical engine
    df = pd.DataFrame({"a": [1, -1, 2, -2, 0]})
    expr = (
        when(col("a") > 0)
        .then("positive")
        .when(col("a") < 0)
        .then(lit("negative"))
        .otherwise("zero")
    )
    q = df.lazy().select(expr.alias("r"))
    got = q.collect(use_physical_planner=True)
    tm.assert_frame_equal(got, q.collect(use_physical_planner=False))
    assert got["r"].tolist() == ["positive", "negative", "positive", "negative", "zero"]


@pytest.mark.parametrize(
    "values",
    [
        pd.Series(pd.to_timedelta([1, 2, 30], unit="h")),
        pd.Series(pd.to_timedelta([1, None, 30], unit="h")),
        pd.Series(pd.to_timedelta([1, 2], unit="D")).astype("duration[us][pyarrow]"),
        pd.Series(pd.to_timedelta([1, None], unit="D")).astype("duration[us][pyarrow]"),
    ],
    ids=["numpy", "numpy_nat", "arrow", "arrow_null"],
)
def test_floor_division_of_durations_is_a_number(values):
    # planned as a duration before: how many times one fits in the other is
    # int64 (float64 with a NaT, double for Arrow), as eager gives it
    df = pd.DataFrame({"d": values})
    for expr in (col("d") // lit(pd.Timedelta(hours=2)), col("d") // col("d")):
        q = df.lazy().select(expr.alias("r"))
        assert q.schema["r"].category == "numeric"
        got = q.collect(use_physical_planner=True)
        tm.assert_frame_equal(got, q.collect(use_physical_planner=False))
        if values.dtype == "timedelta64[us]" and not values.isna().any():
            assert got["r"].dtype == q.schema["r"].numpy_dtype


@pytest.mark.parametrize("dtype", ["M8[s]", "m8[ms]"])
@pytest.mark.parametrize("make", [lambda c: c.quantile(0.5), lambda c: c.min()])
def test_whole_column_nat_keeps_its_unit(dtype, make):
    # the default evaluator broadcast an all-NaT result in nanoseconds
    df = pd.DataFrame({"t": np.array(["NaT", "NaT"], dtype=dtype)})
    q = df.lazy().select(make(col("t")).alias("r"))
    for physical in (False, True):
        with tm.assert_produces_warning(None, raise_on_extra_warnings=False):
            got = q.collect(use_physical_planner=physical)
        assert got["r"].dtype == np.dtype(dtype)


@pytest.mark.parametrize("dtype", ["str", "string", "string[pyarrow]", object])
@pytest.mark.parametrize("func", ["min", "max", "first", "last"])
def test_whole_column_text_aggregate_beside_rows(dtype, func):
    values = ["b", None, "a", "c"] if dtype is not object else ["b", "d", "a", "c"]
    df = pd.DataFrame({"s": pd.array(values, dtype=dtype), "f": [1.0, 2, 3, 4]})
    q = df.lazy().select(getattr(col("s"), func)().alias("r"), col("f"))
    tm.assert_frame_equal(
        q.collect(use_physical_planner=True), q.collect(use_physical_planner=False)
    )


@pytest.mark.parametrize(
    "values",
    [
        pd.to_datetime(["2020-01-01 00:00:00", "2020-01-01 00:00:03"]).as_unit("s"),
        pd.to_datetime(np.random.default_rng(0).integers(0, 10**18, 1001)).as_unit(
            "ns"
        ),
        pd.to_timedelta([None, 5, -7, 10**12], unit="us"),
        pd.to_datetime([None, None]).as_unit("s"),
        pd.to_datetime(["2020-01-01"]).as_unit("ms")[:0],
    ],
    ids=["seconds", "nanoseconds", "timedelta", "all_nat", "empty"],
)
@pytest.mark.parametrize("q", [0.1, 0.5, 0.8, 2 / 3])
@pytest.mark.parametrize("interpolation", ["linear", "lower", "nearest", "midpoint"])
def test_whole_frame_temporal_quantile_is_eagers(values, q, interpolation):
    # the physical agg took NumPy's quantile of datetimes, which rounds
    # (00:00:02 for 00:00:01) and fails on no rows; eager is exact on ticks
    df = pd.DataFrame({"d": values})
    expected = df["d"].quantile(q, interpolation=interpolation)
    expr = col("d").quantile(q, interpolation=interpolation).alias("q")
    for query in (df.lazy().agg(expr), df.lazy().select(expr)):
        for physical in (False, True):
            got = query.collect(use_physical_planner=physical)["q"]
            assert got.dtype == df["d"].dtype
            if len(got):
                value = got.iloc[0]
                assert (pd.isna(value) and pd.isna(expected)) or value == expected


@pytest.mark.parametrize("threads", [1, 4])
def test_chunked_predicate_matches_whole_columns(monkeypatch, threads):
    # tests of plain NumPy columns against literals, slice by slice on the
    # pool; NaT, NaN, ints out of a column's range and Arrow columns beside
    from pandas.lazy.backends import array_eval

    monkeypatch.setattr(array_eval, "_CHUNKED_PREDICATE_MIN_ROWS", 1)
    monkeypatch.setattr(array_eval, "_PREDICATE_CHUNK_ROWS", 5)
    rng = np.random.default_rng(7)
    n = 203
    t = pd.to_datetime(rng.integers(0, 4, n), unit="D").to_numpy().copy()
    t[::9] = np.array("NaT", dtype=t.dtype)
    f = rng.choice([0.5, 1.0, np.nan, -2.0], n)
    df = pd.DataFrame(
        {
            "i": rng.integers(-3, 4, n).astype(np.int16),
            "f": f,
            "t": t,
            "b": rng.random(n) < 0.5,
            "s": pd.array(rng.choice(["x", "", None], n), dtype="str"),
        }
    )
    day = pd.Timestamp("1970-01-02")
    predicates = [
        (col("i") == 1) & (col("f") > 0),
        (col("t") <= day) & (col("i") != 0),
        (lit(day) >= col("t")) | (col("f") == 0.5),
        ~((col("t") > day) & (col("i") < 2)),
        (col("t") != day) & (col("i") == 70000) & (col("b") == True),  # noqa: E712
        (col("i") >= -1) & (col("f") <= 1.0) & (col("s") != ""),
        (col("i") == 2) | (col("t") < day) | (col("f") != col("f")),
    ]
    with pd.option_context("compute.lazy.threads", threads):
        for predicate in predicates:
            q = df.lazy().filter(predicate)
            tm.assert_frame_equal(
                q.collect(),
                q.collect(use_physical_planner=False),
                check_index_type=False,
            )
            s = df.lazy().select(predicate.alias("m"))
            tm.assert_frame_equal(s.collect(), s.collect(use_physical_planner=False))


@pytest.mark.parametrize("threads", [1, 4])
def test_sliced_whole_column_reductions(monkeypatch, threads):
    # one long column's sum / mean / min / max by row slices: the same as
    # the one-pass kernels (integer sums wrap alike, floats within rounding)
    from pandas.lazy.backends.numpy import reductions

    monkeypatch.setattr(reductions, "_SLICED_REDUCE_MIN_ROWS", 1)
    rng = np.random.default_rng(3)
    n = 101
    f = rng.random(n)
    f[::4] = np.nan
    t = pd.to_datetime(rng.integers(0, 9, n), unit="D").to_numpy().copy()
    t[::5] = np.array("NaT", dtype=t.dtype)
    columns = {
        "big": rng.integers(2**61, 2**62, n),  # the int64 sum wraps
        "i16": rng.integers(-9, 9, n).astype(np.int16),
        "u": rng.integers(0, 2**63, n, dtype=np.uint64),
        "b": rng.random(n) < 0.5,
        "f": f,
        "nan": np.full(n, np.nan),
        "f32": rng.random(n).astype(np.float32),
        "t": t,
    }
    df = pd.DataFrame(columns)
    with pd.option_context("compute.lazy.threads", threads):
        for name in columns:
            for how in ("sum", "mean", "min", "max"):
                if name == "t" and how in ("sum", "mean"):
                    continue
                q = df.lazy().agg(getattr(col(name), how)().alias("v"))
                tm.assert_frame_equal(
                    q.collect(), q.collect(use_physical_planner=False), rtol=1e-12
                )


def test_filtered_count_counts_the_mask():
    # COUNT(*) WHERE: the filter's mask is counted, the rows not gathered;
    # a column that may be missing is still counted on its kept rows
    rng = np.random.default_rng(4)
    n = 5000
    f = rng.random(n)
    f[::3] = np.nan
    df = pd.DataFrame({"k": rng.integers(0, 5, n), "f": f, "b": rng.random(n) < 0.2})
    queries = [
        df.lazy().filter(col("k") != 0).agg(col("k").count().alias("n")),
        df.lazy().filter(col("k") == 9).agg(col("k").count().alias("n")),
        df.lazy()
        .filter((col("k") > 1) & col("b"))
        .agg(col("k").count().alias("n"), col("b").count().alias("m")),
        df.lazy().filter(col("k") > 1).agg(col("f").count().alias("n")),
        df.lazy()
        .filter(col("k") > 1)
        .agg(col("k").count().alias("n"), col("f").count().alias("m")),
    ]
    for q in queries:
        tm.assert_frame_equal(q.collect(), q.collect(use_physical_planner=False))
    got = queries[0].collect()["n"].iloc[0]
    assert got == (df["k"] != 0).sum()


def test_frame_changed_between_queries_is_read_again():
    # the source keeps its frame's types between queries: a column that
    # changed type since is seen, also by the source's narrowed copies
    df = pd.DataFrame({"v": np.array([1, 2, 3]), "w": np.array([4, 5, 6])})
    base = df.lazy()
    first = base.select((col("v") - col("v")).alias("d"))
    assert first.collect()["d"].tolist() == [0, 0, 0]
    df.loc[0, "v"] = np.nan  # v becomes float64 with a NaN
    again = base.select((col("v") - col("v")).alias("d"), col("w"))
    got = again.collect()
    assert got["d"].isna().tolist() == [True, False, False]
    tm.assert_frame_equal(got, again.collect(use_physical_planner=False))


@pytest.mark.parametrize("keys", [["k"], ["s"], ["k", "s"], ["sorted"]])
def test_grouped_temporal_extremes_run_in_the_engine(keys):
    # min / max of datetimes and durations by group: NaT skipped, a group of
    # only NaT gives NaT, the unit kept; no hand-off to eager (strict)
    rng = np.random.default_rng(5)
    n = 400
    t = pd.to_datetime(rng.integers(0, 10**6, n), unit="s").to_numpy().copy()
    t = t.astype("M8[ms]")
    t[::6] = np.array("NaT", dtype=t.dtype)
    k = rng.integers(0, 12, n)
    t[k == 3] = np.array("NaT", dtype=t.dtype)  # a group of only NaT
    df = pd.DataFrame(
        {
            "k": k,
            "s": pd.array(rng.choice(["x", "y", "z"], n), dtype="str"),
            "sorted": np.sort(rng.integers(0, 7, n)),
            "t": t,
            "d": t - np.datetime64("1970-01-01", "ms"),
            "f": rng.random(n),
        }
    )
    q = (
        df.lazy()
        .group_by(*keys)
        .agg(
            col("t").min().alias("t_min"),
            col("t").max().alias("t_max"),
            col("d").min().alias("d_min"),
            col("d").max().alias("d_max"),
            col("f").sum().alias("f"),
        )
    )
    got = q.collect(strict=True)
    tm.assert_frame_equal(got, q.collect(use_physical_planner=False))
    assert got["t_min"].dtype == "M8[ms]"
    assert got["d_max"].dtype == "m8[ms]"


@pytest.mark.parametrize("threads", [1, 4])
def test_sliced_text_key_codes(monkeypatch, threads):
    # a text key of few values coded by row slices: the slices' dictionaries
    # merged give first-appearance codes over all rows, nulls -1
    from pandas.lazy.physical.groupby import keys as gb_keys

    monkeypatch.setattr(gb_keys, "_SLICED_ENCODE_MIN_ROWS", 1)
    rng = np.random.default_rng(6)
    n = 1001
    words = np.array(["x", "yy", "", "zzz", "w"], dtype=object)[rng.integers(0, 5, n)]
    words[::13] = None
    s = pd.Series(words, dtype="str")
    chunked = pa.chunked_array([pa.array(words[:400]), pa.array(words[400:])])
    df = pd.DataFrame({"k": s, "v": rng.random(n)})
    with pd.option_context("compute.lazy.threads", threads):
        for arr in (s.array._pa_array, chunked):
            got = gb_keys._first_appearance_key_codes(arr, True)
            codes, uniques = pd.factorize(pd.Series(arr.to_pylist()), sort=False)
            tm.assert_numpy_array_equal(got[0], codes.astype(np.int64))
            assert got[1] == len(uniques)
        q = (
            df.lazy()
            .group_by("k")
            .agg(col("v").sum().alias("s"), col("v").count().alias("n"))
        )
        tm.assert_frame_equal(q.collect(), q.collect(use_physical_planner=False))


def test_text_n_unique_skips_the_null():
    df = pd.DataFrame(
        {
            "s": pd.array(["a", None, "b", "a", None], dtype="str"),
            "t": pd.array([None] * 5, dtype="str"),
            "c": pd.Series(["a", "b", None, "a", "b"], dtype="category"),
        }
    )
    q = df.lazy().agg(
        col("s").n_unique().alias("s"),
        col("t").n_unique().alias("t"),
        col("c").n_unique().alias("c"),
    )
    got = q.collect()
    assert got.iloc[0].tolist() == [2, 0, 2]
    tm.assert_frame_equal(got, q.collect(use_physical_planner=False))


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("top", [False, True])
def test_blanked_text_key_grouped_in_place(monkeypatch, threads, top):
    # ClickBench q40's shape: filter, then group by when(cond).then(text)
    # .otherwise("") beside a renamed text column. The blank must group
    # with a real empty string, a missing condition is false, and the key
    # is only built for the groups returned
    from pandas.lazy.physical.groupby import (
        aggregate as gb,
        gates as gb_gates,
        keys as gb_keys,
    )

    monkeypatch.setattr(gb_gates, "PARALLEL_FACTORIZE_MIN_ROWS", 1)
    monkeypatch.setattr(gb_keys, "_HASHED_STRING_KEY_MIN_BYTES", 0)
    rng = np.random.default_rng(8)
    n = 3000
    refs = np.array(["", "http://a/x", "http://b/y", "http://c/zz"], dtype=object)
    a = pd.array(rng.integers(0, 3, n), dtype="int64[pyarrow]")
    a[::17] = None
    df = pd.DataFrame(
        {
            "keep": rng.random(n) < 0.6,
            "s": rng.integers(0, 3, n),
            "a": a,
            "ref": pd.array(refs[rng.integers(0, 4, n)], dtype="str"),
            "url": pd.array(refs[rng.integers(1, 4, n)], dtype="str"),
            "v": rng.random(n),
        }
    )
    src = when((col("s") == 0) & (col("a") == 0)).then(col("ref")).otherwise("")
    q = (
        df.lazy()
        .filter(col("keep"))
        .with_columns(src.alias("src"), col("url").alias("dst"))
        .group_by("s", "src", "dst")
        .agg(col("v").count().alias("c"), col("v").sum().alias("t"))
    )
    if top:
        q = q.sort("t", descending=True).head(5)
    taken = []
    group_blanked = gb.PhysicalHashAggregate._group_blanked

    def spy(self, *args):
        grouped = group_blanked(self, *args)
        taken.append(grouped is not None)
        return grouped

    monkeypatch.setattr(gb.PhysicalHashAggregate, "_group_blanked", spy)
    with pd.option_context("compute.lazy.threads", threads):
        got = q.collect()
    expected = q.collect(use_physical_planner=False)
    tm.assert_frame_equal(got.reset_index(drop=True), expected.reset_index(drop=True))
    # the key went unbuilt into the group-by (with threads to hash on)
    assert taken == [threads > 1]


def test_blanked_text_key_built_when_not_grouped_in_place(monkeypatch):
    # an aggregate the coded group-by does not take: the blanked key is
    # built for every row and grouped as before
    from pandas.lazy.physical.groupby import (
        gates as gb_gates,
        keys as gb_keys,
    )

    monkeypatch.setattr(gb_gates, "PARALLEL_FACTORIZE_MIN_ROWS", 1)
    monkeypatch.setattr(gb_keys, "_HASHED_STRING_KEY_MIN_BYTES", 0)
    rng = np.random.default_rng(9)
    n = 2000
    words = np.array(["", "p", "qq"], dtype=object)
    df = pd.DataFrame(
        {
            "k": rng.integers(0, 4, n),
            "t": pd.array(words[rng.integers(0, 3, n)], dtype="str"),
            "v": rng.random(n),
        }
    )
    src = when(col("k") > 1).then(col("t")).otherwise("")
    for agg in (col("v").median().alias("m"), col("v").std().alias("m")):
        q = (
            df.lazy()
            .filter(col("v") < 0.5)
            .with_columns(src.alias("src"))
            .group_by("k", "src")
            .agg(agg)
        )
        with pd.option_context("compute.lazy.threads", 4):
            got = q.collect()
        tm.assert_frame_equal(got, q.collect(use_physical_planner=False))


@pytest.mark.parametrize("threads", [1, 4])
def test_isin_and_empty_text_tests_slice_by_slice(monkeypatch, threads):
    # isin of a few ints / bools as equalities ORed, and text == "" / != ""
    # on the offsets: the same rows as the whole-column kernels; values out
    # of the column's range, many values, missing text and Arrow-typed text
    # take the general path
    from pandas.lazy.backends import array_eval

    monkeypatch.setattr(array_eval, "_CHUNKED_PREDICATE_MIN_ROWS", 1)
    monkeypatch.setattr(array_eval, "_PREDICATE_CHUNK_ROWS", 7)
    rng = np.random.default_rng(8)
    n = 211
    words = rng.choice(["", "a", "bb"], n)
    df = pd.DataFrame(
        {
            "i": rng.integers(-3, 4, n).astype(np.int16),
            "u": rng.integers(0, 5, n).astype(np.uint8),
            "b": rng.random(n) < 0.5,
            "t": pd.array(words, dtype="str"),
            "m": pd.array(np.where(rng.random(n) < 0.2, None, words), dtype="str"),
            "p": pd.array(words, dtype="string[pyarrow]"),
        }
    )
    predicates = [
        col("i").isin([1, -2]) & (col("u") > 0),
        col("i").isin([1, 70000, -3]) | (col("u") == 4),
        col("u").isin([0, 4]) & col("b"),
        col("b").isin([True]) & (col("i") > 0),
        col("i").isin(list(range(-2, 9))) & (col("u") > 1),
        (col("t") != "") & (col("i") > 0),
        (col("t") == "") | (col("u") == 1),
        (lit("") != col("t")) & col("b"),
        (col("m") != "") & (col("i") > 0),
        (col("m") == "") & (col("i") > 0),
        (col("p") != "") & (col("i") > 0),
        col("t") != "",
        col("t") == "",
        col("m") != "",
        # few rows kept by the sliced tests: the rest reads only those
        (col("i") == 1) & (col("u") == 2) & col("p").str.contains("b"),
    ]
    with pd.option_context("compute.lazy.threads", threads):
        for predicate in predicates:
            q = df.lazy().filter(predicate)
            tm.assert_frame_equal(
                q.collect(),
                q.collect(use_physical_planner=False),
                check_index_type=False,
            )
            s = df.lazy().select(predicate.alias("m"))
            tm.assert_frame_equal(s.collect(), s.collect(use_physical_planner=False))
    for name in ("t", "m"):
        got = df.lazy().select((col(name) != "").alias("x")).collect()["x"]
        assert got.dtype == np.bool_
        assert got.tolist() == (df[name] != "").tolist()


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_floor_on_ticks_and_stepped_time_keys(monkeypatch, threads, unit):
    # dt.floor to a fixed step on the ticks (NaT kept), and a key of times
    # on a common step coded as (ticks - least) // step
    from pandas.lazy.backends.numpy import datetime as ndatetime
    from pandas.lazy.physical.groupby import keys as gb_keys

    monkeypatch.setattr(ndatetime, "_PARALLEL_FLOOR_MIN_ROWS", 1)
    rng = np.random.default_rng(9)
    n = 307
    t = pd.to_datetime(rng.integers(-(10**6), 10**6, n), unit="s").to_numpy()
    t = t.astype(f"M8[{unit}]")
    with_nat = t.copy()
    with_nat[::11] = np.array("NaT", dtype=t.dtype)
    df = pd.DataFrame({"t": t, "n": with_nat, "v": rng.random(n)})
    with pd.option_context("compute.lazy.threads", threads):
        for freq in ("min", "15s", "h", "D"):
            for name in ("t", "n"):
                got = df.lazy().select(col(name).dt.floor(freq).alias("f")).collect()
                tm.assert_series_equal(
                    got["f"], df[name].dt.floor(freq), check_names=False
                )
            q = (
                df.lazy()
                .with_columns(col("t").dt.floor(freq).alias("m"))
                .group_by("m")
                .agg(col("v").sum().alias("s"), col("v").count().alias("c"))
            )
            tm.assert_frame_equal(q.collect(), q.collect(use_physical_planner=False))
    minutes = df["t"].dt.floor("min").to_numpy()
    for ordered in (True, False):
        got = gb_keys._stepped_tick_codes(minutes, ordered)
        assert got is not None
        codes, space = got
        if ordered:
            expected, uniques = pd.factorize(minutes, sort=False)
            tm.assert_numpy_array_equal(codes, expected.astype(np.int64))
            assert space == len(uniques)
        else:
            step = np.timedelta64(1, "m").astype(f"m8[{unit}]").view(np.int64)
            ticks = minutes.view(np.int64)
            tm.assert_numpy_array_equal(codes, (ticks - ticks.min()) // step)
    off_step = minutes.copy()
    off_step[-1] += np.timedelta64(1, unit)  # one value off the step
    assert gb_keys._stepped_tick_codes(off_step, True) is None
    assert gb_keys._stepped_tick_codes(df["n"].to_numpy(), True) is None  # NaT


def test_filtered_group_by_gathers_only_what_it_reads(monkeypatch):
    # a sparse filter before a group-by gathers the columns the aggregate
    # reads; COUNT of a column that cannot miss a value counts another
    # column the aggregate reads (or the rows), never one that may miss
    from pandas.lazy.physical import fused

    taken = []
    apply_mask = fused.PhysicalFusedPipeline._apply_mask

    def spy(self, arrays, mask):
        taken.append(sorted(arrays))
        return apply_mask(self, arrays, mask)

    monkeypatch.setattr(fused.PhysicalFusedPipeline, "_apply_mask", spy)
    rng = np.random.default_rng(10)
    n = 4000
    f = rng.random(n)
    f[::5] = np.nan
    df = pd.DataFrame(
        {
            "k": rng.integers(0, 50, n),
            "w": rng.integers(0, 10**9, n),
            "x": rng.integers(0, 3, n).astype(np.int16),
            "f": f,
            "s": pd.array(rng.choice(["", "a"], n, p=[0.95, 0.05]), dtype="str"),
        },
        index=pd.RangeIndex(5, 5 + 2 * n, 2),
    )
    queries = [
        df.lazy()
        .filter(col("s") != "")
        .group_by("k")
        .agg(col("w").count().alias("c"), col("x").sum().alias("r")),
        df.lazy()
        .filter(col("s") != "")
        .group_by("k")
        .agg(col("f").count().alias("c"), col("x").sum().alias("r")),
        df.lazy().filter(col("s") != "").group_by("k").agg(col("w").count().alias("c")),
        df.lazy()
        .filter(col("x") == 1)
        .group_by("k")
        .agg(col("w").count().alias("c"), col("f").mean().alias("m")),
    ]
    for q in queries:
        taken.clear()
        got = q.collect()
        tm.assert_frame_equal(got, q.collect(use_physical_planner=False))
        for names in taken:
            assert "s" not in names
            assert not any(name.startswith("__") for name in names), names
    taken.clear()
    queries[0].collect()
    assert taken and "w" not in taken[0]
    taken.clear()
    queries[1].collect()
    assert taken and "f" in taken[0]
    taken.clear()
    queries[2].collect()  # nothing else aggregated: the key is counted
    assert taken and "w" not in taken[0]


@pytest.mark.parametrize("key", ["minute", "number", "float"])
def test_count_of_a_never_missing_column_counts_the_group_key(key):
    # a group's rows all hold its key, so the key's count is its size;
    # rows whose key is missing are dropped either way
    rng = np.random.default_rng(13)
    n = 3000
    stamps = pd.Timestamp("2013-07-14") + pd.to_timedelta(
        rng.integers(0, 10**4, n), unit="s"
    )
    keys = {
        "minute": np.asarray(stamps.floor("min")),
        "number": rng.integers(0, 40, n),
        "float": np.where(rng.random(n) < 0.1, np.nan, rng.integers(0, 40, n) / 2),
    }[key]
    if key == "minute":
        keys = keys.copy()
        keys[::17] = np.datetime64("NaT", "ns")
    df = pd.DataFrame({"k": keys, "w": rng.integers(0, 10**9, n)})
    query = df.lazy().group_by("k").agg(col("w").count().alias("c"))
    plan = repr(query._get_optimized_plan())
    assert "'w'" not in plan.split("Aggregate", 1)[1]
    expected = df.groupby("k", sort=False).agg(c=("w", "count")).reset_index()
    for physical in (True, False):
        got = query.collect(use_physical_planner=physical)
        tm.assert_frame_equal(got, expected, check_dtype=False)


@pytest.mark.parametrize("dtype", ["int8", "int32", "uint16"])
def test_narrow_ints_beside_a_whole_column_count_take_the_planned_type(dtype):
    # beside a count / n_unique / sum (planned int64) a narrow column is
    # widened first: it wrapped around, or the eager evaluator raised
    info = np.iinfo(dtype)
    df = pd.DataFrame({"j": np.array([info.max, 5], dtype=dtype)})
    j = col("j")
    for expr in (j + j.count(), j + j.n_unique(), j + j.sum(), j - j.max()):
        q = df.lazy().select(expr.alias("v"))
        planned = q.schema["v"].to_pandas_dtype()
        for physical in (True, False):
            got = q.collect(use_physical_planner=physical)["v"]
            assert got.dtype == planned
        expected = q.collect(use_physical_planner=False)
        tm.assert_frame_equal(q.collect(), expected)
    got = df.lazy().select((j + j.n_unique()).alias("v")).collect()["v"]
    assert got.tolist() == [int(info.max) + 2, 7]


@pytest.mark.parametrize("names", [[1, "b"], [0, 1], ["b", 0]])
def test_index_levels_named_like_positions(names):
    # a level named 1 is not the level at position 1 (get_level_values
    # takes a name first): the levels come back by position
    df = (
        pd.DataFrame({"k": [1, 2, 1], "g": list("xyy"), "w": [1, 2, 3]})
        .set_index(["k", "g"])
        .rename_axis(names)
    )
    q = df.lazy().filter(col("w") > 1)
    expected = df[df["w"] > 1].reset_index(drop=True)
    for physical in (True, False):
        got = q.collect(preserve_index=True, use_physical_planner=physical)
        assert got.index.tolist() == [(2, "y"), (1, "y")]
        assert list(got.index.names) == names
    tm.assert_frame_equal(q.collect(), expected)


@pytest.mark.parametrize(
    "make",
    [
        lambda: lit("q1"),
        lambda: lit("q1").cast(str),
        lambda: lit("q1").cast(pd.StringDtype()),
        lambda: lit("q1").cast(pd.StringDtype(na_value=np.nan)),
    ],
)
def test_text_literal_column_is_arrow_from_the_start(make):
    # a text literal was made a NumPy column and parsed into Arrow string by
    # string (64 ms a million rows); it is now repeated in Arrow
    from pandas.lazy.backends.convert import broadcast_scalar
    from pandas.lazy.types import Schema

    df = pd.DataFrame({"q": np.arange(5)})
    query = df.lazy().select(col("q"), make().alias("x"))
    tm.assert_frame_equal(query.collect(), query.collect(use_physical_planner=False))
    planned = Schema.from_exprs((lit("q1").alias("x"),), Schema.from_dataframe(df))
    assert isinstance(
        broadcast_scalar("q1", 3, planned["x"]), (pa.Array, pa.ChunkedArray)
    )


def test_text_values_judged_from_rows_spread_over_the_column(monkeypatch):
    # the first rows alone (all blank here) made a column of many values
    # look like one of few
    from pandas.lazy.physical.groupby import keys as gb_keys

    monkeypatch.setattr(gb_keys, "_SLICED_ENCODE_MIN_ROWS", 0)
    n = 40_000
    many = np.array([""] * n, dtype=object)
    many[n // 2 :] = [f"phrase {i}" for i in range(n - n // 2)]
    few = np.array(["a", "b", None, ""], dtype=object)[np.arange(n) % 4]
    for values, is_few in [(many, False), (few, True)]:
        arr = pa.array(values, pa.large_string())
        assert gb_keys.few_text_values(arr) is is_few
        df = pd.DataFrame({"s": pd.array(values, dtype="str")})
        query = df.lazy().select(col("s").n_unique().alias("u"))
        result = query.collect()
        assert result["u"].iloc[0] == df["s"].nunique()
        tm.assert_frame_equal(result, query.collect(use_physical_planner=False))


@pytest.mark.parametrize("function", ["std", "var"])
@pytest.mark.parametrize("column", ["v", "i", "b", "u8"])
@pytest.mark.parametrize("filtered", [False, True])
def test_grouped_spread_on_group_codes(function, column, filtered):
    # grouped std / var went to eager pandas (4x a grouped mean); they run
    # in the engine now, with eager's values (but for the last digit where the
    # compiler fuses a product and a sum, as on ARM)
    rng = np.random.default_rng(3)
    n = 20_000
    k = rng.integers(0, 1500, n).astype(float)
    k[rng.random(n) < 0.01] = np.nan
    v = rng.normal(size=n) * 1e6
    v[rng.random(n) < 0.05] = np.nan
    df = pd.DataFrame(
        {
            "k": k,
            "v": v,
            "i": rng.integers(-5, 5, n),
            "b": rng.random(n) < 0.3,
            "u8": rng.integers(0, 200, n).astype("uint8"),
        }
    )
    query = df.lazy()
    if filtered:
        query = query.filter(col("i") > 0)
    query = query.group_by("k").agg(getattr(col(column), function)().alias("x"))
    result = query.collect(strict=True)
    source = df[df["i"] > 0] if filtered else df
    expected = getattr(source.groupby("k", sort=False)[column], function)()
    tm.assert_series_equal(
        result.set_index("k")["x"], expected, check_names=False, rtol=1e-13
    )
    tm.assert_frame_equal(result, query.collect(use_physical_planner=False))


@pytest.mark.parametrize("dtype", ["boolean", "bool[pyarrow]", "float64"])
@pytest.mark.parametrize("function", ["any", "all"])
def test_any_all_of_only_missing_values_is_eagers(dtype, function):
    # (found by the capture thread) the physical engine gave NA for masked
    # and Arrow booleans with no value left (Arrow's min_count of 1), and
    # any() of only NaN floats was True (np.any counts NaN true)
    k = np.tile([1, 2, 3], 4)
    if dtype == "float64":
        x = pd.array(np.where(k == 2, np.nan, (k == 1).astype(float)))
    else:
        x = pd.array([None if v == 2 else bool(v == 1) for v in k], dtype=dtype)
    df = pd.DataFrame({"k": k, "x": x, "s": pd.array(["a", "b", "c"] * 4, "str")})
    whole = getattr(col("x"), function)().alias("r")
    # only missing values left, and no row left
    for keep, rows in ((col("k") == 2, df["k"] == 2), (col("k") > 5, df["k"] > 5)):
        expected = getattr(df[rows]["x"], function)()
        query = df.lazy().filter(keep).agg(whole)
        for mode in MODES:
            got = query.collect(**mode)["r"].iloc[0]
            assert got is not pd.NA and bool(got) == bool(expected), mode
    for key in ("k", "s"):
        expected = getattr(df.groupby(key)["x"], function)()
        for mode in MODES:
            got = (
                df.lazy()
                .group_by(key)
                .agg(whole)
                .collect(**mode)
                .set_index(key)["r"]
                .sort_index()
            )
            assert got.tolist() == expected.sort_index().tolist(), mode


@pytest.mark.parametrize("otherwise", ["text", "z"])
def test_filter_through_a_case_when_of_a_computed_column(otherwise):
    # the filter moves below the projections; a column read in a
    # case_when's branches (keyword operands) is rewritten too (capture's
    # notebooks: KeyError 'text')
    df = pd.DataFrame(
        {
            "z": ["11432-1", None, "02134", "99999-12", None, "7", "00000"],
            "n": range(7),
        }
    )
    value = when(col("text") == lit("00000")).then(lit(None)).otherwise(col(otherwise))
    query = (
        df.lazy()
        .with_columns(col("z").str.slice(0, 5).alias("text"))
        .select(value.alias("v"), col("n"))
        .filter(col("v").str.startswith("0"))
    )
    text = df["z"].str.slice(0, 5)
    v = df[otherwise if otherwise == "z" else "z"].copy()
    if otherwise == "text":
        v = text.copy()
    v[text == "00000"] = None
    expected = pd.DataFrame({"v": v, "n": df["n"]})
    expected = expected[expected["v"].str.startswith("0").fillna(False).astype(bool)]
    for physical in (True, False):
        got = query.collect(use_physical_planner=physical)
        tm.assert_frame_equal(
            got.reset_index(drop=True),
            expected.reset_index(drop=True),
            check_dtype=False,
        )


@pytest.mark.parametrize("texts", [[None] * 3, ["a", None, "b"], ["a", "b", "c"]])
def test_count_beside_numbers_of_texts(tmp_path, texts):
    # the count of ``i`` was taken from ``n``, which is planned as an integer
    path = str(tmp_path / "texts.parquet")
    frame = pd.DataFrame({"g": [1, 1, 2], "i": [1, 2, 3], "s": texts})
    frame.astype({"s": "str"}).to_parquet(path)
    for number in (col("s").str.len(), col("s").str.find("b")):
        query = (
            scan(path)
            .with_columns(number.alias("n"))
            .group_by("g")
            .agg(col("i").count().alias("rows"), col("n").count().alias("texts"))
        )
        for physical in (True, False):
            result = query.collect(use_physical_planner=physical).sort_values("g")
            assert result["rows"].tolist() == [2, 1]
            assert result["texts"].tolist() == [
                sum(t is not None for t in texts[:2]),
                int(texts[2] is not None),
            ]


@pytest.mark.parametrize("backend", ["numpy_nullable", "pyarrow"])
def test_missing_comparison_with_a_cast_column(backend):
    # the cast column is NumPy by its plan and in Arrow in the engine: the missing
    # rows of the other one passed the filter
    frame = pd.DataFrame({"i": [1, None, 0]}).convert_dtypes(dtype_backend=backend)
    other = col("i").fill_null(0).cast("int64")
    query = frame.lazy().filter(col("i") != other)
    assert len(query.collect()) == 0
    result = frame.lazy().select((col("i") != other).alias("x")).collect()
    assert result["x"].isna().tolist() == [False, True, False]


@pytest.mark.parametrize("right", ["string", "string[python]", "arrow"])
@pytest.mark.parametrize("function", ["__eq__", "__ne__"])
def test_text_types_compared(right, function):
    # the type that keeps missing values apart decides, as in eager
    if right == "arrow":
        right = pd.ArrowDtype(pa.string())
    frame = pd.DataFrame(
        {
            "x": pd.Series(["a", None, "b"], dtype="str"),
            "y": pd.Series(["a", "b", None], dtype=right),
        }
    )
    for x, y in ("xy", "yx"):
        expected = getattr(frame[x], function)(frame[y])
        result = frame.lazy().select(getattr(col(x), function)(col(y)).alias("z"))
        tm.assert_series_equal(result.collect()["z"], expected, check_names=False)


def test_parquet_filter_with_a_constant_on_the_left(tmp_path):
    path = str(tmp_path / "numbers.parquet")
    pd.DataFrame({"j": [1, 2, 3], "g": [-1.0, 2.0, 3.0]}).to_parquet(path)
    result = scan(path).filter(col("j") - col("j") > col("g")).collect()
    assert result["j"].tolist() == [1]


# -- the engine alone (eager pandas answers some of these differently) --------


def _engine(query):
    """The engine's answer: the same without the optimizer, and with all size gates
    low (a small table then takes the paths of large ones)."""
    raw = query.collect(use_physical_planner=True, optimize=False)
    result = query.collect(use_physical_planner=True)
    tm.assert_frame_equal(result, raw)
    with pytest.MonkeyPatch.context() as patch, contextlib.ExitStack() as stack:
        CONFIGS["all_low"](patch, stack)
        low = query.collect(use_physical_planner=True)
    tm.assert_frame_equal(result, low)
    return result


@pytest.mark.parametrize("dtype", ["double[pyarrow]", "float[pyarrow]", "Float64"])
@pytest.mark.parametrize("values", [[0, 2], [0.0], list(range(40))])
def test_isin_zero_finds_negative_zero(dtype, values, tmp_path):
    df = pd.DataFrame({"x": pd.array([-0.0, 0.0, 3000.5], dtype=dtype)})
    kept = df.lazy().filter(col("x").isin(values))
    assert len(_engine(kept)) == 2
    df.to_parquet(tmp_path / "x.parquet")
    from_file = scan(str(tmp_path / "x.parquet"))
    assert len(from_file.filter(col("x").isin(values)).collect()) == 2
    assert len(from_file.filter(~col("x").isin(values)).collect()) == 1


@pytest.mark.parametrize("how, n", [("semi", 2), ("anti", 1)])
def test_semi_join_matches_negative_zero(how, n):
    left = pd.DataFrame({"k": pd.array([0.0, -0.0, 1.0], "double[pyarrow]")})
    for dtype in ("int64[pyarrow]", "double[pyarrow]", "float[pyarrow]"):
        right = pd.DataFrame({"q": pd.array([0, 2], dtype)})
        query = left.lazy().join(right.lazy(), left_on="k", right_on="q", how=how)
        assert [len(query.collect(**mode)) for mode in MODES] == [n] * 4


@pytest.mark.parametrize("how", ["inner", "left", "right", "outer"])
@pytest.mark.parametrize("swap", [False, True])
def test_arrow_integer_and_float_keys_keep_their_types(how, swap):
    ints = pd.DataFrame({"k": pd.array([0, 1, None], "int64[pyarrow]")})
    floats = pd.DataFrame({"q": pd.array([0.0, 7.5, None], "double[pyarrow]")})
    (left, a), (right, b) = [(ints, "k"), (floats, "q")][:: -1 if swap else 1]
    joined = _engine(left.lazy().join(right.lazy(), left_on=a, right_on=b, how=how))
    assert joined.dtypes.astype(str).to_dict() == {
        "k": "int64[pyarrow]",
        "q": "double[pyarrow]",
    }
    left, right = left.set_axis(["k"], axis=1), right.set_axis(["k"], axis=1)
    joined = _engine(left.lazy().join(right.lazy(), on="k", how=how))
    integers = {"inner": not swap, "left": not swap, "right": swap}.get(how, False)
    expected = "int64[pyarrow]" if integers else "double[pyarrow]"
    assert str(joined["k"].dtype) == expected


def test_filter_on_a_window_over_missing_keys():
    df = pd.DataFrame({"k": [1.0, np.nan, 1.0], "v": [1, 2, 3]})
    counted = df.lazy().with_columns(col("v").count().over("k").alias("n"))
    assert len(_all_modes(counted.filter(col("n") <= col("n")))) == 2


@pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "uint8", "int64"])
def test_range_of_narrow_join_keys(dtype):
    from pandas.lazy.engine.morsel.jointree import _mostly_outside

    keys = np.arange(100, dtype=dtype)
    assert _mostly_outside(keys, np.array([3, 1, 5], dtype=dtype))
    assert not _mostly_outside(keys, np.array([3, 1, 90], dtype=dtype))


def test_unique_int8_key_wider_than_its_type():
    from pandas.lazy.physical.groupby.reduce import _source_key_unique

    keys = np.array([-100, 100, 0, 5, *range(-90, -20)], dtype="int8")
    assert _source_key_unique(pd.DataFrame({"k": keys}), "k")
    keys[1] = -100
    assert not _source_key_unique(pd.DataFrame({"k": keys}), "k")


def test_anti_join_below_a_concat_drops_columns_nobody_reads():
    left = pd.DataFrame({"k": [1, 2, 3, 3], "u": list("dbca"), "g": [1, 1, 2, 2]})
    right = pd.DataFrame({"q": [2, 3], "id": [7, 8]})
    joined = left.lazy().join(right.lazy(), left_on="k", right_on="q", how="left")
    parts = concat([joined.filter(col("id").is_null()), joined.filter(col("g") <= 1)])
    query = parts.sort("u").filter((col("k") >= 0) & (col("k") <= 2))
    result = _all_modes(query.group_by("g").agg(col("k").count().alias("n")))
    assert result.to_dict("list") == {"g": [1], "n": [3]}


def test_counts_of_a_left_join_without_a_match_stay_arrow():
    left = pd.DataFrame({"k": pd.array([None] * 30, "double[pyarrow]")})
    right = pd.DataFrame(
        {
            "s": pd.array(["a", "b", "a"], "string[pyarrow]"),
            "v": pd.array([1.0, 2.0, 3.0], "double[pyarrow]"),
        }
    )
    renamed = right.lazy().select(col("s").alias("t"), col("v").alias("x"))
    counts = renamed.group_by("t").agg(col("x").count().alias("n"))
    for how in ("left", "outer"):
        query = left.lazy().join(counts, left_on="k", right_on="n", how=how)
        assert str(_engine(query)["n"].dtype) == "int64[pyarrow]"


@pytest.mark.parametrize("dtype", ["float[pyarrow]", "Float32"])
def test_when_of_float32_and_a_whole_number_as_planned(dtype):
    df = pd.DataFrame({"x": pd.array([1.5, 2.5], dtype), "i": [1, 2]})
    chosen = when(col("i") <= col("i")).then(col("x")).otherwise(lit(0))
    query = df.lazy().with_columns(chosen.alias("z"))
    planned = query._plan.resolve_schema()["z"].to_pandas_dtype()
    assert query.collect(use_physical_planner=True)["z"].dtype == planned


@pytest.mark.parametrize("n", [1, 2000])
@pytest.mark.parametrize("dtype", ["str", "category"])
def test_numbers_of_texts_beside_nan(n, dtype):
    text = pd.Series(["a", "bb", None, "a"] * n, dtype="str").astype(dtype)
    df = pd.DataFrame({"s": text, "f": [np.nan, 1, 2.0, np.nan] * n})
    counts = df.lazy().with_columns(col("s").count().over("s").alias("n"))
    counted = df.lazy().group_by("f").agg(col("s").count().alias("n"))
    counted = counted.with_columns(
        when(col("f") > 1).then(col("f")).otherwise(lit(np.nan)).alias("g")
    )
    # NaN is unequal to every number, and neither below nor above one
    assert len(_all_modes(counted.filter(col("n") != col("g")))) == 2
    assert len(_all_modes(counted.filter(~(col("n") <= col("g"))))) == 1
    if dtype == "str":
        length = col("s").str.len()
        for test in (length != col("f"), ~(length <= col("f")), ~(col("f") > length)):
            assert len(_all_modes(df.lazy().filter(test))) == 4 * n
    assert len(_engine(counts)) == 4 * n


def test_mean_of_large_arrow_integers():
    df = pd.DataFrame({"g": [1] * 4, "v": pd.array([2**62] * 4, "int64[pyarrow]")})
    result = _all_modes(df.lazy().group_by("g").agg(col("v").mean().alias("m")))
    assert result["m"].tolist() == [2.0**62]


@pytest.mark.parametrize("dtype", ["str", "string[pyarrow]"])
def test_one_byte_key_renamed_below_a_group_by(dtype):
    df = pd.DataFrame({"s": pd.array(["a", "b", "a"] * 50, dtype), "v": range(150)})
    renamed = df.lazy().select(col("s").alias("key"), col("v").alias("x"))
    result = _all_modes(renamed.group_by("key").agg(col("x").count().alias("n")))
    assert result.set_index("key")["n"].to_dict() == {"a": 100, "b": 50}


def test_chain_of_joins_on_float32_keys():
    keys = np.array([0, 1, 2, np.nan] * 20, dtype="float32")
    left = pd.DataFrame({"a": keys, "v": range(80)})
    right = pd.DataFrame({"b": keys[1:3], "w": [1, 2]})
    last = pd.DataFrame({"c": keys[:3], "z": [5, 6, 7]})
    query = left.lazy().join(right.lazy(), left_on="a", right_on="b")
    result = _engine(query.join(last.lazy(), left_on="a", right_on="c"))
    assert len(result) == 40
    assert result.groupby("a")["z"].unique().map(list).to_dict() == {1.0: [6], 2.0: [7]}


def test_boolean_of_a_left_join_that_becomes_inner():
    left = pd.DataFrame({"k": [1, 2, 3]})
    right = pd.DataFrame({"q": [1, 2], "b": [True, False]})
    joined = left.lazy().join(right.lazy(), left_on="k", right_on="q", how="left")
    result = _engine(joined.filter(col("q") > 0))
    assert str(result["b"].dtype) == "boolean"


def test_text_tests_of_an_object_column_combine():
    df = pd.DataFrame({"s": pd.Series(["a", "bb", None], dtype=object), "i": [1, 2, 3]})
    starts, positive = col("s").str.startswith("a"), col("i") > 0
    for test, rows in (
        (~starts, [2, 3]),
        (starts & positive, [1]),
        (~starts & positive, [2, 3]),
        (starts | (col("i") > 2), [1, 3]),
    ):
        assert _engine(df.lazy().filter(test))["i"].tolist() == rows


@pytest.mark.parametrize("n", [0, 4])
def test_categories_without_values(n):
    empty = pd.Categorical([None] * n)
    df = pd.DataFrame({"s": empty, "i": range(n)})
    frame = df.lazy()
    for query in (
        frame.sort("s", "i"),
        concat([frame, frame]),
        concat([frame, frame]).sort("s", "i"),
        concat([frame, frame]).group_by("s").agg(col("i").sum().alias("n")),
        frame.distinct("s"),
        frame.group_by("i").agg(col("s").count().alias("n")),
    ):
        _engine(query)


@pytest.mark.parametrize("categories", [[], ["b"]])
def test_concat_of_other_categories_of_objects(categories):
    index = pd.Index(categories, dtype=object)
    first = pd.DataFrame({"s": pd.Categorical([None], categories=index)})
    second = pd.DataFrame({"s": pd.Categorical(["a"], pd.Index(["a"], dtype=object))})
    result = _engine(concat([first.lazy(), second.lazy()]))
    tm.assert_frame_equal(result, pd.concat([first, second], ignore_index=True))


def test_difference_of_a_column_with_itself_keeps_the_type():
    df = pd.DataFrame({"k": [1, 2], "j": pd.Series([3, 4], dtype="int16")})
    summed = df.lazy().with_columns((col("j") + (col("k") - col("k"))).alias("z"))
    raised = df.lazy().with_columns((col("j") + col("k") ** 0).alias("z"))
    assert _all_modes(summed)["z"].dtype == "int64"
    assert _all_modes(raised)["z"].dtype == "int64"


def test_filter_on_a_column_left_out_raises():
    frame = pd.DataFrame({"a": [1, 2], "b": [3, 4]}).lazy().select("a")
    with pytest.raises(KeyError, match="b"):
        frame.filter(col("b") > 3)


def test_error_of_a_query_can_be_pickled():
    df = pd.DataFrame({"a": [1, 2], "s": ["x", "y"]})
    with pytest.raises(TypeError) as raised:
        df.lazy().with_columns((col("a") + col("s")).alias("z")).collect()
    loaded = pickle.loads(pickle.dumps(raised.value))
    assert type(loaded) is TypeError
    assert str(loaded) == str(raised.value)


def test_first_category_of_a_group():
    df = pd.DataFrame({"g": [1, 1, 2], "s": pd.Categorical(["b", "a", "a"])})
    query = df.lazy().group_by("g").agg(col("s").first().alias("f"))
    assert _all_modes(query)["f"].astype(str).tolist() == ["b", "a"]


@pytest.mark.parametrize(
    "dtype", ["Int64", "Float64", "int64[pyarrow]", "double[pyarrow]"]
)
@pytest.mark.parametrize("mode", MODES)
def test_median_of_no_values_is_missing(dtype, mode):
    # the Arrow kernel gave NaN, which is a value in these columns
    frame = pd.DataFrame({"v": pd.array([None, None, None], dtype=dtype)})
    measure = col("v").median().alias("m")
    for query in (frame.lazy().agg(measure), frame.lazy().select(measure)):
        got = query.collect(**mode)
        assert got["m"].iloc[0] is pd.NA
        assert not got["m"].notna().any()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("keys", [["k"], ["k", "j"]])
def test_float32_key_keeps_its_type(keys, mode):
    # the evaluator of expressions made an Arrow float32 key a float64 one
    frame = pd.DataFrame(
        {
            "k": pd.array([0.5, -0.0, 0.5, 0.0, None], dtype="float[pyarrow]"),
            "j": [1, 1, 1, 1, 1],
            "v": [1, 2, 3, 4, 5],
        }
    )
    got = frame.lazy().group_by(*keys).agg(col("v").sum().alias("v")).collect(**mode)
    assert got["k"].dtype == frame["k"].dtype
    assert sorted(got["v"]) == [4, 6]  # (the two zeros are one group)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("how", ["semi", "anti"])
@pytest.mark.parametrize("floats, alike", [("float64", 286), ("float32", 37)])
def test_whole_numbers_past_2_53_against_floats(floats, alike, how, mode):
    # the reference evaluator compared the keys exactly, the join kernels (and an
    # inner join in both) as floats: 2**62 - 7 and 2**62 are the same float
    whole = 2**62 - np.arange(0, 2000, 7, dtype=np.int64)
    left = pd.DataFrame({"i": whole, "a": np.arange(len(whole))})
    right = pd.DataFrame({"i": whole[::5].astype(floats), "b": 1.0})
    assert (
        np.isin(whole.astype(np.float64), right["i"].astype(np.float64)).sum() == alike
    )
    got = left.lazy().join(right.lazy(), on="i", how=how).collect(**mode)
    assert len(got) == (alike if how == "semi" else len(left) - alike)
    assert got["i"].dtype == np.int64
    matched = left.lazy().join(right.lazy(), on="i").collect(**mode)
    assert matched["a"].nunique() == alike
