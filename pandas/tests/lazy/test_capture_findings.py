"""
Wrong answers found by running pandas' own tests through eager capture
(2026-12-21), each checked in every evaluator mode.

* descending sort on several keys with the integer minimum (negation
  overflowed);
* ``diff`` of integers above 2**53 (subtracted as floats);
* ``isin`` of an integer column against floats (compared as floats);
* ``fill_null`` of a datetime / timedelta column with a value of a finer
  unit (the value was cast to the column's unit);
* a join with the same name in ``left_on`` and ``right_on`` (planned two
  suffixed columns, produced one);
* a NumPy column of the other byte order (pandas' take refuses it).
"""

import warnings

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.backends.numpy.core import (
    numpy_fill_null,
    numpy_isin,
)
from pandas.lazy.backends.numpy.neighbors import numpy_diff

MODES = [
    {"use_physical_planner": False},
    {"use_physical_planner": False, "optimize": False},
    {"use_physical_planner": True},
    {"use_physical_planner": True, "optimize": False},
]


@pytest.fixture(params=MODES, ids=["default", "plain", "physical", "physical-plain"])
def mode(request):
    return request.param


def _same(result, expected):
    tm.assert_frame_equal(
        result.reset_index(drop=True), expected.reset_index(drop=True)
    )


# -- sort ---------------------------------------------------------------------


@pytest.mark.parametrize("n", [3, 300_000])
@pytest.mark.parametrize("dtype", ["int64", "int32", "uint64", "float64"])
@pytest.mark.parametrize("head", [None, 10])
def test_descending_sort_with_extremes(dtype, n, head, mode):
    rng = np.random.default_rng(1)
    a = rng.integers(0, 50, n).astype(dtype)
    if dtype != "float64":
        info = np.iinfo(dtype)
        a[:3] = [info.min, info.max, info.min]
    df = pd.DataFrame({"i": a, "j": rng.integers(0, 5, n)})
    expected = df.sort_values(["i", "j"], ascending=[False, True], kind="stable")
    q = df.lazy().sort("i", "j", descending=[True, False])
    if head is not None:
        q = q.head(head)
        expected = expected.head(head)
    _same(q.collect(**mode), expected)


def test_reported_sort(mode):
    df = pd.DataFrame({"i": [np.iinfo("i8").min, 2, 5], "j": [1, 2, 3]})
    result = df.lazy().sort("i", "j", descending=[True, False]).collect(**mode)
    assert result["i"].tolist() == [5, 2, np.iinfo("i8").min]


# -- diff ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "values, dtype, expected",
    [
        ([2**53, 2**53 + 1, 2**53 + 3], "int64", [np.nan, 1.0, 2.0]),
        ([2**63 - 1, -(2**63), 5], "int64", [np.nan, -(2.0**64), 2.0**63 + 5]),
        ([5, 2, 2**64 - 1, 0], "uint64", [np.nan, -3.0, 2.0**64 - 1, -(2.0**64)]),
        ([5, 2, 200], "uint8", [np.nan, -3.0, 198.0]),
        ([5, 2, 100], "int8", [np.nan, -3.0, 98.0]),
        ([1.5, 2.0, np.nan], "float64", [np.nan, 0.5, np.nan]),
    ],
)
def test_diff_kernel_is_exact(values, dtype, expected):
    out = numpy_diff(np.array(values, dtype=dtype))
    tm.assert_numpy_array_equal(out, np.array(expected))


def test_diff_kernel_negative_periods():
    out = numpy_diff(np.array([2**53 + 1, 2**53, 7]), -1)
    tm.assert_numpy_array_equal(out, np.array([1.0, 2.0**53 - 7, np.nan]))


def test_diff_of_large_ints(mode):
    df = pd.DataFrame({"a": [2**53, 2**53 + 1, 2**53 + 3]})
    result = df.lazy().select(col("a").diff().alias("d")).collect(**mode)
    assert result["d"].tolist()[1:] == [1.0, 2.0]


# -- isin ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "values",
    [
        [float(2**53)],
        [3.5, np.nan, 3.0],
        [True],
        [2**70, -1],
        ["x", 3],
        [None, 3],
        [pd.NA, -1],
        [pd.NaT, 3],
        [],
        [np.float32(3.0), np.int8(-1)],
    ],
)
@pytest.mark.parametrize("dtype", ["int64", "uint64", "int16"])
def test_isin_kernel_matches_eager(values, dtype):
    base = [2**53, 2**53 + 1, 3, 1] if dtype != "int16" else [7, 8, 3, 1]
    arr = np.array(base, dtype=dtype)
    expected = pd.Series(arr).isin(values).to_numpy()
    tm.assert_numpy_array_equal(numpy_isin(arr, values=values), expected)


def test_isin_with_a_float(mode):
    df = pd.DataFrame({"a": [2**53, 2**53 + 1]})
    result = df.lazy().select(col("a").isin([float(2**53)]).alias("m"))
    assert result.collect(**mode)["m"].tolist() == [True, False]


# -- fill_null with a finer unit --------------------------------------------


DT = pd.Series(pd.to_datetime(["2021-01-01", None]).astype("datetime64[s]"))
TD = pd.Series(pd.to_timedelta(["1s", None]).astype("timedelta64[ms]"))


@pytest.mark.parametrize(
    "series, value",
    [
        (DT, pd.Timestamp("2021-01-01 00:00:00.5")),
        (DT, pd.Timestamp("2021-01-01")),
        (DT, np.datetime64("2021-01-01T00:00:00.000000001")),
        (DT, np.datetime64("2021-01-02", "D")),
        (DT, pd.NaT),
        (TD, pd.Timedelta("1.5s")),
        (TD, pd.Timedelta("1us")),
        (TD, np.timedelta64(3, "s")),
    ],
)
def test_fill_null_keeps_a_finer_value(series, value, mode):
    df = pd.DataFrame({"a": series})
    with warnings.catch_warnings():
        # eager deprecates filling with a value its unit cannot hold
        warnings.simplefilter("ignore", pd.errors.Pandas4Warning)
        expected = series.fillna(value).rename("a")
        result = df.lazy().select(col("a").fill_null(value).alias("a"))
        result = result.collect(**mode)
    tm.assert_series_equal(result["a"], expected)


def test_fill_null_kernel_with_an_array_is_unchanged():
    arr = np.array(["2021-01-01", "NaT"], dtype="datetime64[s]")
    fill = np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[s]")
    out = numpy_fill_null(arr, fill)
    assert out.dtype == arr.dtype
    assert out[1] == fill[1]


# -- join with the same key name on both sides --------------------------------


LEFT = pd.DataFrame({"i": [1, 2, 3], "j": [1, 2, 3], "a": [5, 6, 7]})
RIGHT = pd.DataFrame({"i": [1, 2, 4], "k": [1, 2, 4], "j": [7, 8, 9], "a": [1, 2, 3]})
KEY_PAIRS = [
    (["i"], ["i"]),
    (["i", "j"], ["i", "j"]),
    (["i", "j"], ["i", "k"]),
    (["i", "a"], ["a", "i"]),
    (["j"], ["k"]),
]


@pytest.mark.parametrize("how", ["inner", "left", "right", "outer"])
@pytest.mark.parametrize("pairs", KEY_PAIRS, ids=str)
def test_join_names_as_merge(pairs, how, mode):
    left_on, right_on = pairs
    expected = LEFT.merge(RIGHT, left_on=left_on, right_on=right_on, how=how)
    q = LEFT.lazy().join(RIGHT.lazy(), left_on=left_on, right_on=right_on, how=how)
    assert list(q.schema.names) == expected.columns.tolist()
    _same(q.collect(**mode), expected)
    # every planned column can be selected
    for name in q.schema.names:
        got = q.select(col(name)).collect(**mode)
        _same(got, expected[[name]])


# -- byte order ---------------------------------------------------------------


@pytest.fixture
def swapped():
    # eager deprecates storing such a column; a frame may still hold one
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.Pandas4Warning)
        return _swapped_frame()


def _swapped_frame():
    return pd.DataFrame(
        {
            "a": np.array([3, 1, 2, 1], dtype=">i8"),
            "b": np.array([1.0, 2.0, 3.0, 4.0], dtype=">f8"),
            "c": [1, 2, 3, 4],
        }
    )


def test_other_byte_order(swapped, mode):
    native = swapped.astype({"a": "int64", "b": "float64"})
    for build in (
        lambda d: d.lazy().filter(col("a") > 1),
        lambda d: d.lazy().sort("a"),
        lambda d: d.lazy().group_by("a").agg(col("b").sum().alias("s")).sort("a"),
        lambda d: d.lazy().select((col("a") + col("b")).alias("x")),
    ):
        _same(build(swapped).collect(**mode), build(native).collect(**mode))


def test_other_byte_order_does_not_change_the_frame(swapped):
    swapped.lazy().filter(col("a") > 1).collect(use_physical_planner=False)
    assert swapped["a"].dtype == np.dtype(">i8")


# -- reported by the distributed work (2026-12-21) ----------------------------


@pytest.mark.parametrize("dtype", ["boolean", "bool[pyarrow]", "bool"])
@pytest.mark.parametrize("function", ["cum_sum", "cum_min", "cum_max", "cum_prod"])
def test_cumulative_over_the_whole_frame(dtype, function, mode):
    values = [True, None, False] if dtype != "bool" else [True, False, True]
    df = pd.DataFrame({"b": pd.array(values, dtype=dtype)})
    plain = df.lazy().select(getattr(col("b"), function)().alias("o"))
    over = df.lazy().select(getattr(col("b"), function)().over().alias("o"))
    tm.assert_frame_equal(
        over.collect(**mode), plain.collect(optimize=False, use_physical_planner=False)
    )


@pytest.mark.parametrize("storage", ["float64", "Float64", "double[pyarrow]"])
@pytest.mark.parametrize(
    "function", ["sum", "mean", "var", "std", "min", "max", "median"]
)
def test_rolling_reads_infinity_as_missing(storage, function, mode):
    values = pd.Series([np.inf, 1.0, -np.inf, 3.0, 4.0, np.nan, 5.0, 1e300, 2.0])
    df = pd.DataFrame({"f": values.astype(storage)})
    rolled = getattr(col("f"), f"rolling_{function}")(3, min_periods=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = df.lazy().select(rolled.alias("o")).collect(**mode)["o"]
    expected = getattr(values.rolling(3, min_periods=1), function)()
    tm.assert_numpy_array_equal(
        result.astype("float64").to_numpy(), expected.to_numpy()
    )


# -- numexpr computes as NumPy does -------------------------------------------


def _numexpr_trees():
    import random

    from pandas.lazy.ir import (
        Call,
        FieldRef,
        Literal,
    )

    ops = [
        *("add", "subtract", "multiply", "divide", "equal", "not_equal"),
        *("less", "less_equal", "greater", "greater_equal", "and_", "or_"),
    ]
    names = ["i", "j", "f", "g", "b", "c", "f32", "u", "i32"]
    literals = [0, 1, -1, 2, 0.1, 0.5, -2.5, True, False, 2**40]
    rng = random.Random(0)

    def tree(depth):
        if depth == 0 or rng.random() < 0.3:
            if rng.random() < 0.75:
                return FieldRef(rng.choice(names))
            return Literal(rng.choice(literals))
        if rng.random() < 0.1:
            return Call(rng.choice(["negate", "abs", "invert"]), (tree(depth - 1),), {})
        return Call(rng.choice(ops), (tree(depth - 1), tree(depth - 1)), {})

    return [tree(3) for _ in range(20_000)]


def _numpy_value(node, arrays):
    import operator

    from pandas.lazy.ir import (
        FieldRef,
        Literal,
    )

    if isinstance(node, FieldRef):
        return arrays[node.name]
    if isinstance(node, Literal):
        return node.value
    args = [_numpy_value(a, arrays) for a in node.args]
    unary = {"negate": operator.neg, "abs": abs, "invert": operator.invert}
    if node.function in unary:
        return unary[node.function](args[0])
    binary = {
        "add": operator.add,
        "subtract": operator.sub,
        "multiply": operator.mul,
        "divide": operator.truediv,
        "equal": operator.eq,
        "not_equal": operator.ne,
        "less": operator.lt,
        "less_equal": operator.le,
        "greater": operator.gt,
        "greater_equal": operator.ge,
        "and_": operator.and_,
        "or_": operator.or_,
    }
    return binary[node.function](*args)


def test_numexpr_fusion_matches_numpy(monkeypatch):
    pytest.importorskip("numexpr")
    from pandas.lazy.backends import numexpr_fusion as nf

    monkeypatch.setattr(nf, "get_numexpr_min_elements", lambda: 0)
    rng = np.random.default_rng(0)
    n = 64
    arrays = {
        "i": rng.integers(-50, 50, n),
        "j": rng.integers(-3, 3, n),
        "f": rng.normal(size=n) * 10,
        "g": np.where(rng.random(n) < 0.1, np.nan, rng.random(n)),
        "b": rng.random(n) < 0.5,
        "c": rng.random(n) < 0.3,
        "f32": rng.random(n).astype("float32"),
        "u": rng.integers(0, 9, n).astype("uint64"),
        "i32": rng.integers(-5, 5, n).astype("int32"),
    }
    fused = 0
    with np.errstate(all="ignore"):
        for node in _numexpr_trees():
            if not nf.can_fuse_expression(node, arrays):
                continue
            fused += 1
            want = np.asarray(_numpy_value(node, arrays))
            got = nf.fuse_expression(node, arrays)
            assert want.dtype == got.dtype, node
            tm.assert_numpy_array_equal(got, want)
    assert fused > 50


def test_float32_compared_in_float32(mode, monkeypatch):
    from pandas.lazy.backends import numexpr_fusion as nf

    monkeypatch.setattr(nf, "get_numexpr_min_elements", lambda: 0)
    df = pd.DataFrame(
        {"f32": np.full(6, 0.1, dtype="float32"), "v": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}
    )
    mask = df["f32"] <= 0.1
    q = df.lazy().filter((col("f32") <= 0.1) & (col("v") > 0))
    assert len(q.collect(**mode)) == int(mask.sum()) == 6


# -- a whole-column aggregate keeps a float32 column's type --------------------


@pytest.mark.parametrize("func", ["min", "max", "median", "first"])
def test_float32_whole_column(func, mode):
    df = pd.DataFrame({"f": np.array([1.5, 2.25, 3.0], dtype="float32")})
    q = df.lazy().select(getattr(col("f"), func)().alias("o"))
    result = q.collect(**mode)
    assert result["o"].dtype == q.schema["o"].to_pandas_dtype()
    q = df.lazy().agg(getattr(col("f"), func)().alias("o"))
    assert q.collect(**mode)["o"].dtype == q.schema["o"].to_pandas_dtype()


def test_planned_numpy_scalar():
    from pandas.lazy.backends.convert import planned_numpy_scalar
    from pandas.lazy.types import LazyDtype

    f4 = LazyDtype.from_pandas_dtype(np.dtype("float32"))
    i1 = LazyDtype.from_pandas_dtype(np.dtype("int8"))
    assert type(planned_numpy_scalar(1.5, f4)) is np.float32
    assert planned_numpy_scalar(0.1, f4) == np.float32(0.1)
    assert type(planned_numpy_scalar(2.5, i1)) is float
    assert type(planned_numpy_scalar(3, i1)) is np.int8
    assert planned_numpy_scalar(300, i1) == 300
    assert planned_numpy_scalar("x", f4) == "x"
    assert planned_numpy_scalar(1.5, None) == 1.5


# -- Parquet text stored as Arrow string_view ---------------------------------


def test_string_view_parquet(tmp_path, mode):
    import pyarrow as pa
    import pyarrow.parquet as pq

    import pandas.lazy as lz

    path = tmp_path / "views.parquet"
    table = pa.table(
        {
            "s": pa.array(["a", "b", None, "a"], type=pa.string_view()),
            "v": [1, 2, 3, 4],
        }
    )
    try:
        pq.write_table(table, path)
    except pa.ArrowNotImplementedError:
        pytest.skip("this version of Arrow does not write them")
    eager = pd.read_parquet(path)
    for build, expected in (
        (lambda f: f.filter(col("v") > 1), eager[eager["v"] > 1]),
        (lambda f: f.filter(col("s") == "a"), eager[eager["s"] == "a"]),
        (lambda f: f.filter(col("s").str.contains("a")), eager[eager["s"] == "a"]),
        (lambda f: f.filter(col("v") > 1).head(1), eager[eager["v"] > 1].head(1)),
        (
            lambda f: f.filter(col("v") > 0).sort("v", descending=True).head(2),
            eager.sort_values("v", ascending=False).head(2),
        ),
    ):
        _same(build(lz.scan(str(path))).collect(**mode), expected)


# -- concat whose first input is an empty join ---------------------------------


@pytest.mark.parametrize("empty_first", [True, False])
def test_literal_over_concat_with_an_empty_join(empty_first, mode):
    from pandas.lazy import (
        concat,
        lit,
    )

    left = pd.DataFrame({"k": [1, 2, 3]})
    right = pd.DataFrame({"q": [1, 2, 2, 5], "e": [1, 2, 3, 4]})

    def joined(some, i):
        rows = some.lazy().join(right[: len(some)].lazy(), left_on="k", right_on="q")
        return rows.select("k", "e", lit(i).alias("i"))

    parts = [joined(left[:0], 0), joined(left, 1)]
    if not empty_first:
        parts.reverse()
    query = concat(parts).select("k", "i", lit(7).alias("p"))
    expected = pd.DataFrame({"k": [1, 2, 2], "i": [1, 1, 1], "p": [7, 7, 7]})
    _same(query.collect(**mode), expected)


# Rolling statistics over windows with no value, with and without
# Bottleneck: no "All-NaN slice" warning (nanargmin raised), and argmin /
# argmax count from the window's start and take the first of equal values
# in every evaluator (Bottleneck's move_argmin counts from the end and
# takes the last).
ROLLING_GAPS = pd.DataFrame(
    {"a": [3.0, 1, 2, np.nan, np.nan, np.nan, 5, 4, 4, 1, 1, np.inf, 2]}
)


@pytest.mark.parametrize("bottleneck", [True, False])
@pytest.mark.parametrize(
    "func",
    [
        "rolling_min",
        "rolling_max",
        "rolling_median",
        "rolling_argmin",
        "rolling_argmax",
    ],
)
@pytest.mark.parametrize("min_periods", [None, 0, 1, 2])
def test_rolling_over_windows_without_values(
    monkeypatch, mode, bottleneck, func, min_periods
):
    from pandas.lazy.backends.numpy import window

    if bottleneck and window.bn is None:
        pytest.skip("Bottleneck is not installed")
    monkeypatch.setattr(window, "use_bottleneck", lambda: bottleneck)
    query = ROLLING_GAPS.lazy().select(
        getattr(col("a"), func)(3, min_periods=min_periods).alias("r")
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = query.collect(**mode)["r"]
    expected = query.collect(optimize=False, use_physical_planner=False)["r"]
    tm.assert_series_equal(result, expected)
    if func.endswith(("argmin", "argmax")):
        # [5, 4, 4], [4, 4, 1] and [4, 1, 1]: the first of equal values,
        # counted from the window's start
        assert result.iloc[8] == (1 if func.endswith("argmin") else 0)
        assert result.iloc[9] == (2 if func.endswith("argmin") else 0)
        assert result.iloc[10] == (1 if func.endswith("argmin") else 0)


# A whole-frame quantile kept the median in the physical engine (its q and
# interpolation were not handed to the kernel).
@pytest.mark.parametrize("dtype", ["float64", "Int64", "Float64", "double[pyarrow]"])
@pytest.mark.parametrize("q", [0.0, 0.1, 0.5, 0.9, 1.0])
@pytest.mark.parametrize("interpolation", ["linear", "lower", "higher", "nearest"])
def test_whole_frame_quantile(mode, dtype, q, interpolation):
    df = pd.DataFrame({"v": [0.0, -0.0, 1.0, 5.0, 7.0, 2.0]}).astype(dtype)
    out = (
        df.lazy()
        .agg(col("v").quantile(q, interpolation=interpolation).alias("x"))
        .collect(**mode)
    )
    expected = df["v"].astype("float64").quantile(q, interpolation=interpolation)
    assert float(out["x"].iloc[0]) == expected


# -0.0 and 0.0 are one value to group_by, over() and distinct() on every
# float storage (Arrow hashes by bits; eager groups double[pyarrow] so).
@pytest.mark.parametrize("dtype", ["float64", "Float64", "double[pyarrow]"])
@pytest.mark.parametrize(
    "values",
    [[0.0, -0.0, 1.0, 5.0, None], [-0.0, 0.0, 2.0, -0.0]],
    ids=["zero_first", "negative_zero_first"],
)
def test_signed_zero_is_one_key(mode, dtype, values):
    df = pd.DataFrame({"v": values, "w": range(len(values))}).astype({"v": dtype})
    zeros = [i for i, v in enumerate(values) if v == 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grouped = (
            df.lazy()
            .group_by("v")
            .agg(col("w").sum().alias("s"))
            .sort("v")
            .collect(**mode)
        )
        over = df.lazy().select(col("w").sum().over(["v"]).alias("x")).collect(**mode)
        distinct = df.lazy().select("v").distinct().collect(**mode)
    assert grouped["s"].iloc[0] == sum(zeros)
    assert len(grouped) == len({v for v in values if v is not None})
    assert [over["x"].iloc[i] for i in zeros] == [sum(zeros)] * len(zeros)
    assert len(distinct) == len({0.0 if v == 0 else v for v in values})


# A value computed from no rows changed the type of a column with no rows:
# `j - j.min()` of an int64 column filtered to nothing was float64, and
# `j - j.last()` object. With no rows the plan's type is exact.
@pytest.mark.parametrize("func", ["min", "max", "last", "first", "sum", "mean"])
@pytest.mark.parametrize("dtype", ["int64", "Int64", "int64[pyarrow]", "float64"])
def test_value_of_no_rows_keeps_planned_type(mode, func, dtype):
    df = pd.DataFrame({"k": [1, 2, 2], "j": [1, 2, 3]}).astype({"j": dtype})
    query = (
        df.lazy()
        .filter(col("j") > 9)
        .with_columns((col("j") - getattr(col("j"), func)()).alias("n"))
    )
    result = query.collect(**mode)
    assert len(result) == 0
    assert result["n"].dtype == query.schema["n"].to_pandas_dtype()
    assert result["j"].dtype == df["j"].dtype


@pytest.mark.parametrize("dtype", ["int8", "int16", "uint8", "uint16"])
def test_numexpr_is_not_given_small_integers(dtype):
    # (it computes them in 32 bits, where NumPy's wrap around)
    from pandas.lazy.backends.numexpr_fusion import can_fuse_expression
    from pandas.lazy.ir import (
        Call,
        FieldRef,
    )

    arrays = {"a": np.full(200_000, 100, dtype), "b": np.full(200_000, 2, dtype)}
    product = Call("multiply", (FieldRef("a"), FieldRef("b")))
    assert not can_fuse_expression(product, arrays)
