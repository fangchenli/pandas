"""
The two evaluators, the plan and eager pandas agree.

``collect()`` runs the default evaluator (pandas operations);
``collect(use_physical_planner=True)`` runs the physical engine (kernels
over NumPy and Arrow arrays). Every case here runs through both, and through
the physical engine without the optimizer, and is compared with eager pandas
where pandas has the same operation (with the default evaluator otherwise).
The planned dtype of the output is compared with the result's.
"""

import warnings

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    lit,
)
from pandas.lazy.backends.grouped import ints_as_64_bits

pa = pytest.importorskip("pyarrow")

pytestmark = pytest.mark.filterwarnings("ignore")

MODES = {
    "default": {"use_physical_planner": False},
    "physical": {"use_physical_planner": True},
    "unoptimized": {"use_physical_planner": True, "optimize": False},
}
STORAGES = ("numpy", "arrow", "masked")


def _base(n=40):
    r = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "i": r.integers(1, 9, n),
            "f": np.where(r.random(n) < 0.2, np.nan, r.random(n)),
            "s": pd.array(r.choice(["ab", "b c", "Xy1", None], n), dtype="str"),
            "so": pd.Series(r.choice(["ab", "b c", "Xy1", None], n), dtype=object),
            "b": r.random(n) < 0.5,
            "g": r.integers(0, 4, n),
            "d": pd.Series(pd.to_datetime(r.integers(0, 9600, n), unit="h")).where(
                r.random(n) > 0.1
            ),
            "td": pd.Series(pd.to_timedelta(r.integers(0, 400, n), unit="h")).where(
                r.random(n) > 0.1
            ),
            "i8": r.integers(1, 5, n).astype("int8"),
            "f4": r.random(n).astype("float32"),
        }
    )


def _frame(storage):
    base = _base()
    if storage == "numpy":
        return base
    base = base.drop(columns="so")
    if storage == "arrow":
        return base.convert_dtypes(dtype_backend="pyarrow")
    return base.convert_dtypes()


def _outcome(func):
    """The frame ``func`` returns, or the exception it raises."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return func()
        except Exception as err:
            return err


def _storage(dtype):
    if isinstance(dtype, pd.ArrowDtype):
        return "arrow"
    if isinstance(dtype, pd.StringDtype):
        return f"string-{dtype.storage}-{dtype.na_value}"
    if isinstance(dtype, pd.api.extensions.ExtensionDtype):
        return "masked"
    return "numpy"


def _as_lazy_types(name, source, expected):
    """The eager reference in the types lazy gives where it does not copy
    eager (lazy_dev/docs/EAGER_DIFFERENCES.md): a shifted or differenced
    NumPy bool column is a masked ``boolean`` (eager: object), and the
    difference of a NumPy int8 / int16 column is float64 (eager: float32)."""
    if isinstance(expected, Exception):
        return expected
    column = expected.columns[0]
    result = expected[column].dtype
    stored = _storage(source)
    if name.startswith("isin") and (
        stored in ("arrow", "masked") or stored.endswith("<NA>")
    ):
        # a mask in the column's storage (eager: NumPy for Arrow columns)
        mask = "bool[pyarrow]" if stored == "arrow" else "boolean"
        return expected.astype({column: mask})
    if name.startswith("rolling_") and result == np.float64:
        # float64 in the column's storage (eager: always NumPy)
        target = {"arrow": "double[pyarrow]", "masked": "Float64"}.get(stored)
        if target:
            return expected.astype({column: target})
    moved = name.startswith(("shift", "diff", "lag", "lead"))
    if moved and source == np.dtype(bool) and result == object:
        return expected.astype({column: "boolean"})
    if (
        name == "diff"
        and source in (np.dtype("int8"), np.dtype("int16"))
        and result == np.dtype("float32")
    ):
        return expected.astype({column: "float64"})
    return expected


def _bool_arrow_reference(name, series, eager):
    """The reference for a cumulative function of a ``bool[pyarrow]``
    column, which eager refuses: the masked ``boolean`` column's result in
    Arrow storage (a sum or product counts 0 / 1, an extreme stays bool).
    None for any other call."""
    if not name.startswith("cum_") or str(series.dtype) != "bool[pyarrow]":
        return None
    result = eager(series.astype("boolean"))
    target = "bool[pyarrow]" if name in ("cum_min", "cum_max") else "int64[pyarrow]"
    return result.astype(target).rename("o").to_frame()


def _clip_reference(name, series, eager):
    """The reference for a masked or Arrow integer column clipped to
    fractional bounds, which eager refuses: the clipped float column in the
    same storage. None for any other call."""
    stored = _storage(series.dtype)
    if name not in ("clip_fraction", "clip-float") or stored == "numpy":
        return None
    if getattr(series.dtype, "kind", "") not in "iu":
        return None
    floats = "double[pyarrow]" if stored == "arrow" else "Float64"
    return eager(series.astype(floats)).rename("o").to_frame()


def _assert_same(got, expected, label):
    if isinstance(expected, Exception):
        assert isinstance(got, Exception), f"{label}: returned, reference raises"
        return
    assert not isinstance(got, Exception), f"{label}: raised {got!r}"
    tm.assert_frame_equal(got.reset_index(drop=True), expected.reset_index(drop=True))


def room_for_missing(frame, columns):
    """An eager join's result with ``columns`` (those of the side that can
    come up empty) typed as lazy types them: a NumPy integer column is
    float64 and a NumPy bool one masked ``boolean`` whether or not a row
    went unmatched. Eager decides from the data
    (lazy_dev/docs/EAGER_DIFFERENCES.md)."""
    casts = {}
    for name in columns:
        dtype = frame[name].dtype
        if not isinstance(dtype, np.dtype):
            continue
        if dtype.kind in "iu":
            casts[name] = "float64"
        elif dtype.kind == "b" or (
            dtype.kind == "O" and frame[name].dropna().map(type).eq(bool).all()
        ):
            casts[name] = "boolean"
    return frame.astype(casts)


def check(lazy_frame, expected=None, plan=True):
    """Every mode gives ``expected`` (the default evaluator's result when
    None), and the plan names the result's dtypes."""
    results = {
        mode: _outcome(lambda kw=kw: lazy_frame.collect(**kw))
        for mode, kw in MODES.items()
    }
    if expected is None:
        expected = results["default"]
    for mode, got in results.items():
        _assert_same(got, expected, mode)
    if plan and not isinstance(expected, Exception):
        planned = {
            name: str(dtype.to_pandas_dtype())
            for name, dtype in lazy_frame.schema.fields.items()
        }
        assert planned == {name: str(dt) for name, dt in expected.dtypes.items()}


AGGREGATES = [
    *("sum", "mean", "min", "max", "count", "first", "last"),
    *("std", "var", "median", "n_unique", "any", "all", "product"),
]
COLUMNS = ["i", "f", "s", "b", "d", "td", "i8", "f4"]


def _text_truth(func, series):
    """Whether the call is any / all of a text column, after checking that
    it is refused when the query is built, grouped or not. (Eager answers
    for ``str``, for a masked string only when grouped, and raises for an
    Arrow one.)"""
    dtype = series.dtype
    text = isinstance(dtype, pd.StringDtype) or (
        isinstance(dtype, pd.ArrowDtype) and pd.api.types.is_string_dtype(dtype)
    )
    if func not in ("any", "all") or not text:
        return False
    frame = series.rename("s").to_frame().assign(g=1).lazy()
    expr = getattr(col("s"), func)().alias("o")
    with pytest.raises(TypeError, match="no truth value"):
        frame.select(expr)
    with pytest.raises(TypeError, match="no truth value"):
        frame.group_by("g").agg(expr)
    return True


class TestAggregates:
    """The plan, the default evaluator and the physical engine agree on
    every aggregate of every column type, grouped and over a whole column."""

    @pytest.mark.parametrize("storage", STORAGES)
    @pytest.mark.parametrize("func", AGGREGATES)
    @pytest.mark.parametrize("column", COLUMNS)
    def test_whole_column(self, storage, func, column):
        df = _frame(storage)
        if _text_truth(func, df[column]):
            return
        check(df.lazy().select(getattr(col(column), func)().alias("o")))

    @pytest.mark.parametrize("storage", STORAGES)
    @pytest.mark.parametrize("func", AGGREGATES)
    @pytest.mark.parametrize("column", COLUMNS)
    def test_grouped(self, storage, func, column):
        df = _frame(storage)
        if _text_truth(func, df[column]):
            return
        name = {"n_unique": "nunique", "product": "prod"}.get(func, func)
        expected = _outcome(
            lambda: (
                getattr(df.groupby("g", sort=False)[column], name)()
                .rename("o")
                .reset_index()
            )
        )
        if (
            func in ("any", "all")
            and not isinstance(expected, Exception)
            and isinstance(df[column].dtype, pd.ArrowDtype)
        ):
            # eager's any / all of an Arrow duration is a NumPy bool
            expected = expected.astype({"o": "bool[pyarrow]"})
        if func in ("sum", "product") and not isinstance(expected, Exception):
            # a grouped integer total is 64 bits wide (EAGER_DIFFERENCES.md)
            wide = ints_as_64_bits(df[column]).dtype
            if wide != df[column].dtype:
                expected = expected.astype({"o": wide})
        check(
            df.lazy().group_by("g").agg(getattr(col(column), func)().alias("o")),
            expected,
        )

    @pytest.mark.parametrize("storage", STORAGES)
    @pytest.mark.parametrize("func", AGGREGATES)
    @pytest.mark.parametrize("column", COLUMNS)
    def test_whole_column_has_the_grouped_storage(self, storage, func, column):
        # eager reduces to a scalar, so its column is a NumPy one whatever
        # the storage; here a whole-column aggregate is stored as a grouped
        # one (the width may differ: a whole int8 sum is 64 bits wide)
        df = _frame(storage)
        expr = getattr(col(column), func)().alias("o")
        whole = _outcome(
            lambda: df.lazy().select(expr).collect(use_physical_planner=False)
        )
        grouped = _outcome(
            lambda: (
                df.lazy().group_by("g").agg(expr).collect(use_physical_planner=False)
            )
        )
        if isinstance(whole, Exception) or isinstance(grouped, Exception):
            return
        assert _storage(whole["o"].dtype) == _storage(grouped["o"].dtype)

    @pytest.mark.parametrize("storage", STORAGES)
    @pytest.mark.parametrize("func", ["std", "var"])
    @pytest.mark.parametrize("ddof", [0, 2])
    @pytest.mark.parametrize("column", ["i", "f", "i8"])
    def test_grouped_ddof(self, storage, func, ddof, column):
        df = _frame(storage)
        expected = (
            getattr(df.groupby("g", sort=False)[column], func)(ddof=ddof)
            .rename("o")
            .reset_index()
        )
        check(
            df.lazy()
            .group_by("g")
            .agg(getattr(col(column), func)(ddof=ddof).alias("o")),
            expected,
        )

    @pytest.mark.parametrize("storage", ["arrow", "masked"])
    def test_grouped_std_is_not_null(self, storage):
        # acero ignored the options object and returned a null per group
        df = _frame(storage)
        out = (
            df.lazy()
            .group_by("g")
            .agg(col("f").std().alias("sd"), col("i").var().alias("vr"))
            .collect(use_physical_planner=True)
        )
        assert out["sd"].notna().all()
        assert out["vr"].notna().all()

    @pytest.mark.parametrize("storage", STORAGES)
    @pytest.mark.parametrize("column", ["i", "f", "i8", "f4", "d", "td"])
    def test_quantile(self, storage, column):
        df = _frame(storage)
        # the list form keeps the column's storage, as the lazy result does
        value = df[column].quantile([0.3])
        expected = value.take([0] * len(df)).reset_index(drop=True)
        check(
            df.lazy().select(col(column).quantile(0.3).alias("o")),
            expected.rename("o").to_frame(),
        )

    @pytest.mark.parametrize("mode", list(MODES))
    @pytest.mark.parametrize("func", ["std", "var", "median"])
    def test_arrow_bool_statistics_are_the_masked_ones(self, func, mode):
        # eager raises for bool[pyarrow] and computes for boolean
        values = pd.Series([True, False, None, True, True], dtype="boolean")
        df = pd.DataFrame({"b": values.astype("bool[pyarrow]")})
        out = df.lazy().select(getattr(col("b"), func)().alias("o"))
        result = out.collect(**MODES[mode])["o"]
        assert result.dtype == "double[pyarrow]"
        assert result.tolist() == [getattr(values, func)()] * 5

    @pytest.mark.parametrize("mode", list(MODES))
    def test_n_unique_does_not_count_missing(self, mode):
        df = pd.DataFrame(
            {
                "f": [1.0, np.nan, 1.0, 2.0, np.nan],
                "d": pd.to_datetime(["2020", None, "2020", "2021", None]),
                "o": pd.Series(["a", None, "a", "b", None], dtype=object),
            }
        )
        out = (
            df.lazy()
            .select(*(col(c).n_unique().alias(c) for c in df.columns))
            .collect(**MODES[mode])
        )
        assert out.iloc[0].tolist() == [2, 2, 2]

    @pytest.mark.parametrize("mode", list(MODES))
    def test_min_of_no_rows(self, mode):
        df = pd.DataFrame({"a": [1.5, 2.5], "b": [1, 2]})
        out = (
            df.lazy()
            .filter(col("b") > 5)
            .select(col("a").min().alias("lo"), col("a").max().alias("hi"))
            .collect(**MODES[mode])
        )
        assert len(out) == 0


def _lazy_str(method, *args):
    return lambda c: getattr(col(c).str, method)(*args)


def _eager_str(method, *args):
    return lambda s: getattr(s.str, method)(*args)


NUMBERS = ["i", "f", "b", "i8", "f4"]
TEXT = ["s", "so"]
TIMES = ["d", "td"]
EVERY = ["i", "f", "s", "so", "b", "d", "td", "i8", "f4"]

# name: (lazy expression of a column, eager function of a Series or None,
# the columns it runs on)
ELEMENTWISE = {
    "shift": (lambda c: col(c).shift(1), lambda s: s.shift(1), EVERY),
    "shift_back": (lambda c: col(c).shift(-2), lambda s: s.shift(-2), EVERY),
    "ffill": (lambda c: col(c).ffill(), lambda s: s.ffill(), EVERY),
    "bfill": (lambda c: col(c).bfill(), lambda s: s.bfill(), EVERY),
    "diff": (lambda c: col(c).diff(), lambda s: s.diff(), NUMBERS + TIMES),
    "pct_change": (lambda c: col(c).pct_change(), None, ["i", "f", "i8", "f4"]),
    "floor": (lambda c: col(c).dt.floor("D"), lambda s: s.dt.floor("D"), TIMES),
    "ceil": (lambda c: col(c).dt.ceil("h"), lambda s: s.dt.ceil("h"), TIMES),
    "round": (lambda c: col(c).dt.round("D"), lambda s: s.dt.round("D"), TIMES),
    "normalize": (
        lambda c: col(c).dt.normalize(),
        lambda s: s.dt.normalize(),
        ["d"],
    ),
    "strftime": (
        lambda c: col(c).dt.strftime("%Y-%m-%d"),
        lambda s: s.dt.strftime("%Y-%m-%d"),
        ["d"],
    ),
    "cum_sum": (lambda c: col(c).cum_sum(), lambda s: s.cumsum(), [*NUMBERS, "td"]),
    "cum_min": (lambda c: col(c).cum_min(), lambda s: s.cummin(), NUMBERS + TIMES),
    "cum_max": (lambda c: col(c).cum_max(), lambda s: s.cummax(), NUMBERS + TIMES),
    "cum_prod": (
        lambda c: col(c).cum_prod(),
        lambda s: s.cumprod(),
        ["f", "b", "f4"],
    ),
    "cum_mean": (lambda c: col(c).cum_mean(), None, NUMBERS),
    "isalnum": (_lazy_str("isalnum"), _eager_str("isalnum"), TEXT),
    "isupper": (_lazy_str("isupper"), _eager_str("isupper"), TEXT),
    "match": (_lazy_str("match", "a"), _eager_str("match", "a"), TEXT),
    "between_text": (
        lambda c: col(c).between("a", "c"),
        lambda s: s.between("a", "c"),
        TEXT,
    ),
    "between": (
        lambda c: col(c).between(2, 5),
        lambda s: s.between(2, 5),
        ["i", "f", "i8"],
    ),
    "lag": (lambda c: col(c).lag(1), None, EVERY),
    "lead": (lambda c: col(c).lead(2), None, EVERY),
    "lag_over": (lambda c: col(c).lag(1).over("g"), None, NUMBERS),
    "split": (_lazy_str("split", " "), _eager_str("split", " "), TEXT),
    "rsplit": (_lazy_str("rsplit", " "), _eager_str("rsplit", " "), TEXT),
    "get": (_lazy_str("get", 1), _eager_str("get", 1), TEXT),
    "ljust": (_lazy_str("ljust", 5, "*"), _eager_str("ljust", 5, "*"), TEXT),
    "rjust": (_lazy_str("rjust", 5, "*"), _eager_str("rjust", 5, "*"), TEXT),
    "center": (_lazy_str("center", 6, "*"), _eager_str("center", 6, "*"), TEXT),
    "zfill": (_lazy_str("zfill", 5), _eager_str("zfill", 5), TEXT),
    "repeat": (_lazy_str("repeat", 2), _eager_str("repeat", 2), TEXT),
    "normalize_text": (
        _lazy_str("normalize", "NFC"),
        _eager_str("normalize", "NFC"),
        TEXT,
    ),
    "pad": (
        _lazy_str("pad", 6, "left", "*"),
        _eager_str("pad", 6, "left", "*"),
        TEXT,
    ),
    "clip": (
        lambda c: col(c).clip(2, 5),
        lambda s: s.clip(2, 5),
        ["i", "f", "i8", "f4"],
    ),
    "clip_fraction": (
        lambda c: col(c).clip(0.2, 0.7),
        lambda s: s.clip(0.2, 0.7),
        ["i", "f", "f4"],
    ),
    "isin": (
        lambda c: col(c).isin([1, 2, 3]),
        lambda s: s.isin([1, 2, 3]),
        ["i", "f", "i8"],
    ),
    "isin_text": (lambda c: col(c).isin(["ab"]), lambda s: s.isin(["ab"]), TEXT),
    "fill_null": (
        lambda c: col(c).fill_null(1),
        lambda s: s.fillna(1),
        ["i", "f", "i8", "f4"],
    ),
    "fill_null_text": (
        lambda c: col(c).fill_null("z"),
        lambda s: s.fillna("z"),
        TEXT,
    ),
    "rank": (
        lambda c: col(c).rank(),
        lambda s: s.rank(method="min"),
        NUMBERS + TIMES,
    ),
}


def _elementwise_cases():
    for name, (_, _, columns) in ELEMENTWISE.items():
        for storage in STORAGES:
            for column in columns:
                if column == "so" and storage != "numpy":
                    continue
                yield pytest.param(
                    name, storage, column, id=f"{name}-{storage}-{column}"
                )


class TestElementwise:
    @pytest.mark.parametrize("name,storage,column", list(_elementwise_cases()))
    def test_matches_eager(self, name, storage, column):
        lazy_expr, eager, _ = ELEMENTWISE[name]
        df = _frame(storage)
        expected = None
        if eager is not None:
            expected = _bool_arrow_reference(name, df[column], eager)
            if expected is None:
                expected = _clip_reference(name, df[column], eager)
            if expected is None:
                expected = _outcome(lambda: eager(df[column]).rename("o").to_frame())
            expected = _as_lazy_types(name, df[column].dtype, expected)
        check(df.lazy().select(lazy_expr(column).alias("o")), expected)

    @pytest.mark.parametrize("storage", STORAGES)
    def test_cum_mean_skips_missing_rows(self, storage):
        df = pd.DataFrame(
            {"a": [np.nan, 1.5, 2.5, np.nan, 2.0, 4.0], "g": [1, 1, 1, 1, 2, 2]}
        )
        if storage == "arrow":
            df = df.convert_dtypes(dtype_backend="pyarrow")
        elif storage == "masked":
            df = df.convert_dtypes()
        lf = df.lazy().select(
            col("a").cum_mean().alias("whole"),
            col("a").cum_mean().over("g").alias("grouped"),
        )
        for kw in MODES.values():
            out = lf.collect(**kw).astype("float64")
            # the mean of the values seen so far; a missing row stays missing
            expected = pd.DataFrame(
                {
                    "whole": [np.nan, 1.5, 2.0, np.nan, 2.0, 2.5],
                    "grouped": [np.nan, 1.5, 2.0, np.nan, 2.0, 3.0],
                }
            )
            tm.assert_frame_equal(out, expected)


def _division_frame(storage, n=500):
    r = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "x": r.integers(-9, 9, n),
            "z": r.integers(0, 3, n),
            "u": r.integers(0, 3, n).astype("uint8"),
            "f": r.integers(0, 3, n).astype(float),
            "nz": r.integers(1, 4, n),
        }
    )
    if storage == "arrow":
        return df.convert_dtypes(dtype_backend="pyarrow")
    if storage == "masked":
        return df.convert_dtypes()
    return df


DIVISIONS = {
    "floordiv": (col("x") // col("z"), lambda d: d.x // d.z),
    "mod": (col("x") % col("z"), lambda d: d.x % d.z),
    "floordiv_zero": (col("x") // 0, lambda d: d.x // 0),
    "mod_zero": (col("x") % 0, lambda d: d.x % 0),
    "scalar_floordiv": (lit(5) // col("z"), lambda d: 5 // d.z),
    "floordiv_unsigned": (col("x") // col("u"), lambda d: d.x // d.u),
    "mod_unsigned": (col("u") % col("u"), lambda d: d.u % d.u),
    "floordiv_float": (col("x") // col("f"), lambda d: d.x // d.f),
    "mod_float": (col("x") % col("f"), lambda d: d.x % d.f),
    "floordiv_nonzero": (col("x") // col("nz"), lambda d: d.x // d.nz),
    "truediv": (col("x") / col("z"), lambda d: d.x / d.z),
}


class TestDivisionByZero:
    """An integer divided by zero is inf or NaN in a float column (eager),
    not 0."""

    @pytest.mark.parametrize("storage", STORAGES)
    @pytest.mark.parametrize("name", list(DIVISIONS))
    def test_matches_eager(self, storage, name):
        expr, eager = DIVISIONS[name]
        df = _division_frame(storage)
        expected = _outcome(lambda: eager(df).rename("o").to_frame())
        if storage == "arrow" and name in _ARROW_FLOOR:
            # eager raises (no ``%`` for Arrow, ``//`` by zero): lazy gives
            # the floor quotient or remainder, missing for a zero divisor
            expected = _outcome(lambda: _arrow_floor_reference(df, name))
        check(df.lazy().select(expr.alias("o")), expected, plan=False)


_ARROW_FLOOR = {
    "floordiv": ("x", "z", "//"),
    "mod": ("x", "z", "%"),
    "floordiv_zero": ("x", 0, "//"),
    "mod_zero": ("x", 0, "%"),
    "scalar_floordiv": (5, "z", "//"),
    "floordiv_float": ("x", "f", "//"),
    "mod_float": ("x", "f", "%"),
}


def _arrow_floor_reference(df, name):
    """The lazy answer for Arrow ``//`` and ``%``: NumPy's floor quotient or
    remainder, missing where the divisor is zero, in the Arrow type."""
    left, right, op = _ARROW_FLOOR[name]

    def values(side):
        if isinstance(side, str):
            return df[side].to_numpy()
        return np.full(len(df), side)

    a, b = values(left), values(right)
    zero = b == 0
    safe = np.where(zero, 1, b)
    out = a // safe if op == "//" else a % safe
    floating = out.dtype.kind == "f"
    arrow = "double[pyarrow]" if floating else "int64[pyarrow]"
    result = pd.Series(out, dtype=arrow).mask(zero)
    return result.rename("o").to_frame()


def _text_frame(kind, n=400):
    r = np.random.default_rng(0)
    values = r.choice(["x", "y", "zz", None], n)
    other = r.choice(["x", "y", None], n)
    dtype = "str" if kind == "str" else object
    if kind == "mixed":
        values = np.where(r.random(n) < 0.5, 1, values)
    return pd.DataFrame(
        {
            "o": pd.Series(values, dtype=dtype),
            "p": pd.Series(other, dtype=dtype),
            "x": r.integers(0, 5, n),
        }
    )


OBJECT_CASES = {
    "eq_self": (
        lambda f: f.filter(col("o") == col("o")),
        lambda d: d[d.o == d.o],
    ),
    "ne_self": (
        lambda f: f.filter(col("o") != col("o")),
        lambda d: d[d.o != d.o],
    ),
    "eq_column": (
        lambda f: f.filter(col("o") == col("p")),
        lambda d: d[d.o == d.p],
    ),
    "ne_column": (
        lambda f: f.filter(col("o") != col("p")),
        lambda d: d[d.o != d.p],
    ),
    "eq_literal": (lambda f: f.filter(col("o") == "x"), lambda d: d[d.o == "x"]),
    "ne_literal": (lambda f: f.filter(col("o") != "x"), lambda d: d[d.o != "x"]),
    "is_null": (lambda f: f.filter(col("o").is_null()), lambda d: d[d.o.isna()]),
    "comparison_columns": (
        lambda f: f.select(
            (col("o") == col("p")).alias("e"), (col("o") != "x").alias("n")
        ),
        lambda d: pd.DataFrame({"e": d.o == d.p, "n": d.o != "x"}),
    ),
    "isin": (
        lambda f: f.filter(col("o").isin(["x", "zz"])),
        lambda d: d[d.o.isin(["x", "zz"])],
    ),
    "upper": (
        lambda f: f.select(
            col("p").str.upper().alias("u"), col("p").str.len().alias("l")
        ),
        lambda d: pd.DataFrame({"u": d.p.str.upper(), "l": d.p.str.len()}),
    ),
    "fill_null": (
        lambda f: f.select(col("o").fill_null("q").alias("u")),
        lambda d: pd.DataFrame({"u": d.o.fillna("q")}),
    ),
    "distinct": (
        lambda f: f.select("o", "p").distinct(),
        lambda d: d[["o", "p"]].drop_duplicates(),
    ),
    "first_per_group": (
        lambda f: f.group_by("x").agg(
            col("p").first().alias("fp"), col("p").n_unique().alias("u")
        ),
        lambda d: (
            d.groupby("x", sort=False).agg(fp=("p", "first"), u=("p", "nunique"))
        ).reset_index(),
    ),
}


class TestObjectColumns:
    """An object column keeps its dtype, and its missing values are equal
    to nothing."""

    @pytest.mark.parametrize("kind", ["object", "str", "mixed"])
    @pytest.mark.parametrize("name", list(OBJECT_CASES))
    def test_matches_eager(self, kind, name):
        build, eager = OBJECT_CASES[name]
        df = _text_frame(kind)
        expected = _outcome(lambda: eager(df))
        check(build(df.lazy()), expected, plan=False)


def _extension_frame(n=300):
    r = np.random.default_rng(0)
    days = pd.to_datetime(r.integers(0, 50, n), unit="D")
    return pd.DataFrame(
        {
            "tz": days.tz_localize("UTC"),
            "tzn": pd.Series(days.tz_localize("UTC")).where(r.random(n) > 0.2),
            "per": pd.period_range("2020-01", periods=12, freq="M")[
                r.integers(0, 12, n)
            ],
            "x": r.integers(0, 5, n),
            "g": r.integers(0, 4, n),
        }
    )


_INSTANT = pd.Timestamp("1970-01-20", tz="UTC")

EXTENSION_CASES = {
    "select": (lambda f, c: f.select(c, "x"), lambda d, c: d[[c, "x"]]),
    "filter": (
        lambda f, c: f.filter(col("x") > 1).select(c, "x"),
        lambda d, c: d[d.x > 1][[c, "x"]],
    ),
    "sort": (
        lambda f, c: f.select(c, "x").sort(c, "x"),
        lambda d, c: d[[c, "x"]].sort_values([c, "x"], kind="stable"),
    ),
    "group_by_it": (
        lambda f, c: f.group_by(c).agg(col("x").sum().alias("s")),
        lambda d, c: d.groupby(c, sort=False).agg(s=("x", "sum")).reset_index(),
    ),
    "aggregates": (
        lambda f, c: f.group_by("g").agg(
            col(c).min().alias("lo"),
            col(c).max().alias("hi"),
            col(c).count().alias("n"),
            col(c).n_unique().alias("u"),
        ),
        lambda d, c: (
            d.groupby("g", sort=False)
            .agg(lo=(c, "min"), hi=(c, "max"), n=(c, "count"), u=(c, "nunique"))
            .reset_index()
        ),
    ),
    "distinct": (
        lambda f, c: f.select(c).distinct(),
        lambda d, c: d[[c]].drop_duplicates(),
    ),
    "is_null": (
        lambda f, c: f.filter(col(c).is_null()).select(c, "x"),
        lambda d, c: d[d[c].isna()][[c, "x"]],
    ),
    "eq_self": (
        lambda f, c: f.filter(col(c) == col(c)).select(c, "x"),
        lambda d, c: d[d[c] == d[c]][[c, "x"]],
    ),
    "shift": (
        lambda f, c: f.select(col(c).shift(1).alias("s")),
        lambda d, c: pd.DataFrame({"s": d[c].shift(1)}),
    ),
    "ffill": (
        lambda f, c: f.select(col(c).ffill().alias("s")),
        lambda d, c: pd.DataFrame({"s": d[c].ffill()}),
    ),
}
ZONED_CASES = {
    "compare": (
        lambda f, c: f.filter(col(c) > _INSTANT).select(c, "x"),
        lambda d, c: d[d[c] > _INSTANT][[c, "x"]],
    ),
    "year": (
        lambda f, c: f.select(col(c).dt.year.alias("y"), col(c).dt.hour.alias("h")),
        lambda d, c: pd.DataFrame({"y": d[c].dt.year, "h": d[c].dt.hour}),
    ),
    "plus": (
        lambda f, c: f.select(
            (col(c) + pd.Timedelta("1h")).alias("p"), (col(c) - col(c)).alias("z")
        ),
        lambda d, c: pd.DataFrame({"p": d[c] + pd.Timedelta("1h"), "z": d[c] - d[c]}),
    ),
    "grouped_mean": (
        lambda f, c: f.group_by("g").agg(col(c).mean().alias("m")),
        lambda d, c: d.groupby("g", sort=False).agg(m=(c, "mean")).reset_index(),
    ),
}


class TestExtensionColumns:
    """Timezone-aware datetime and Period columns keep their dtype."""

    @pytest.mark.parametrize("column", ["tz", "tzn", "per"])
    @pytest.mark.parametrize("name", list(EXTENSION_CASES))
    def test_matches_eager(self, column, name):
        build, eager = EXTENSION_CASES[name]
        df = _extension_frame()
        check(
            build(df.lazy(), column),
            _outcome(lambda: eager(df, column)),
            plan=False,
        )

    @pytest.mark.parametrize("column", ["tz", "tzn"])
    @pytest.mark.parametrize("name", list(ZONED_CASES))
    def test_zoned_matches_eager(self, column, name):
        build, eager = ZONED_CASES[name]
        df = _extension_frame()
        check(
            build(df.lazy(), column),
            _outcome(lambda: eager(df, column)),
            plan=False,
        )


class TestUnsignedKeys:
    @pytest.mark.parametrize("how", ["semi", "anti", "inner", "left"])
    def test_keys_above_int64(self, how):
        big = np.uint64(2**63)
        left = pd.DataFrame(
            {"k": np.array([1, 2, big, big + 5], dtype="uint64"), "v": [1, 2, 3, 4]}
        )
        right = pd.DataFrame({"k": np.array([2, big + 5, 9], dtype="uint64")})
        if how == "semi":
            expected = left[left.k.isin(right.k)]
        elif how == "anti":
            expected = left[~left.k.isin(right.k)]
        else:
            expected = left.merge(right, on="k", how=how)
        check(left.lazy().join(right.lazy(), on="k", how=how), expected, plan=False)


_STAMP = pd.Timestamp("1970-03-01")
_SPAN = pd.Timedelta("3h")
OPERANDS = {
    "int": 1,
    "float": 0.5,
    "str": "z",
    "bool": True,
    "stamp": _STAMP,
    "span": _SPAN,
}
INVALID_COLUMNS = ["i", "f", "s", "b", "d", "td", "n"]


def _invalid_frame(storage):
    df = _base().drop(columns=["so", "i8", "f4"])
    # an integer column with missing rows (float64 in NumPy)
    df["n"] = df["i"].where(df["f"].notna())
    if storage == "arrow":
        return df.convert_dtypes(dtype_backend="pyarrow")
    if storage == "masked":
        return df.convert_dtypes()
    return df


def _operand_calls():
    """Every column type against every kind of operand, most of them
    calls eager pandas refuses."""
    calls = {}
    for kind, value in OPERANDS.items():
        calls[f"fill_null-{kind}"] = (
            lambda c, v=value: col(c).fill_null(v),
            lambda s, v=value: s.fillna(v),
        )
        calls[f"eq-{kind}"] = (
            lambda c, v=value: col(c) == v,
            lambda s, v=value: s == v,
        )
        calls[f"lt-{kind}"] = (lambda c, v=value: col(c) < v, lambda s, v=value: s < v)
        calls[f"add-{kind}"] = (lambda c, v=value: col(c) + v, lambda s, v=value: s + v)
        calls[f"mul-{kind}"] = (lambda c, v=value: col(c) * v, lambda s, v=value: s * v)
        calls[f"between-{kind}"] = (
            lambda c, v=value: col(c).between(v, v),
            lambda s, v=value: s.between(v, v),
        )
        calls[f"clip-{kind}"] = (
            lambda c, v=value: col(c).clip(v, v),
            lambda s, v=value: s.clip(v, v),
        )
        calls[f"isin-{kind}"] = (
            lambda c, v=value: col(c).isin([v]),
            lambda s, v=value: s.isin([v]),
        )
    calls["fill_null-list"] = (
        lambda c: col(c).fill_null(["ab"]),
        lambda s: s.fillna(["ab"]),
    )
    calls["isin-mixed"] = (
        lambda c: col(c).isin([1, "ab", None]),
        lambda s: s.isin([1, "ab", None]),
    )
    calls["isin-empty"] = (lambda c: col(c).isin([]), lambda s: s.isin([]))
    calls["dt_year"] = (lambda c: col(c).dt.year, lambda s: s.dt.year)
    calls["dt_floor"] = (lambda c: col(c).dt.floor("D"), lambda s: s.dt.floor("D"))
    calls["dt_strftime"] = (
        lambda c: col(c).dt.strftime("%Y"),
        lambda s: s.dt.strftime("%Y"),
    )
    calls["str_upper"] = (_lazy_str("upper"), _eager_str("upper"))
    calls["str_len"] = (_lazy_str("len"), _eager_str("len"))
    calls["str_contains"] = (_lazy_str("contains", "a"), _eager_str("contains", "a"))
    calls["str_zfill-float"] = (_lazy_str("zfill", 2.5), _eager_str("zfill", 2.5))
    calls["str_pad-side"] = (_lazy_str("pad", 5, "x"), _eager_str("pad", 5, "x"))
    calls["str_center-fill"] = (
        _lazy_str("center", 5, "ab"),
        _eager_str("center", 5, "ab"),
    )
    for window, periods in ((0, None), (3, 5), (-1, None), (3, 0)):
        for func in ("sum", "mean", "max", "std"):
            calls[f"rolling_{func}-{window}-{periods}"] = (
                lambda c, w=window, p=periods, f=func: getattr(col(c), f"rolling_{f}")(
                    w, min_periods=p
                ),
                lambda s, w=window, p=periods, f=func: getattr(
                    s.rolling(w, min_periods=p), f
                )(),
            )
    calls["shift-0"] = (lambda c: col(c).shift(0), lambda s: s.shift(0))
    calls["shift-far"] = (lambda c: col(c).shift(1000), lambda s: s.shift(1000))
    calls["negate"] = (lambda c: -col(c), lambda s: -s)
    calls["invert"] = (lambda c: ~col(c), lambda s: ~s)
    calls["rank"] = (lambda c: col(c).rank(), lambda s: s.rank(method="min"))
    calls["cum_sum"] = (lambda c: col(c).cum_sum(), lambda s: s.cumsum())
    calls["pct_change"] = (lambda c: col(c).pct_change(), lambda s: s.pct_change())
    return calls


OPERAND_CALLS = _operand_calls()
# eager raises an overflow that Arrow's checked multiply reports; the
# kernel multiplies unchecked
_UNCHECKED = {("mul-span", "arrow", "n")}
_TESTS = ("eq", "lt", "between", "isin", "str_contains", "invert")


def _column_kind(dtype):
    """The OPERANDS kind a column's values are."""
    types = pd.api.types
    if types.is_bool_dtype(dtype):
        return "bool"
    if types.is_integer_dtype(dtype):
        return "int"
    if types.is_float_dtype(dtype):
        return "float"
    if types.is_datetime64_any_dtype(dtype):
        return "stamp"
    if types.is_timedelta64_dtype(dtype) or getattr(dtype, "kind", "") == "m":
        return "span"
    return "str"


def _fill_reference(name, series, eager):
    """What ``fill_null`` with a scalar gives: the filled column when the
    value is of the column's kind (a float column also takes an integer, an
    integer column a float without a fraction), ``TypeError`` otherwise.
    Eager decides by storage and by whether a row is missing
    (lazy_dev/docs/EAGER_DIFFERENCES.md)."""
    kind = name.split("-")[1]
    column = _column_kind(series.dtype)
    value = OPERANDS[kind]
    fits = (
        column == kind
        or (column == "float" and kind == "int")
        or (column == "int" and kind == "float" and float(value).is_integer())
    )
    if not fits:
        return TypeError(f"{column} column, {kind} value")
    return _outcome(lambda: eager(series).rename("o").to_frame())


def _same_refusal(got, expected):
    """Both raise, with one error class a kind of the other."""
    return isinstance(got, Exception) and (
        isinstance(got, type(expected)) or isinstance(expected, type(got))
    )


# a wrong argument that is refused before the column is looked at
_REFUSED_WHEN_WRITTEN = {"str_zfill-float", "str_pad-side", "str_center-fill"}


class TestOperandKinds:
    """A call on operands its kernel is not written for (a timedelta
    compared with a number, a string function on integers, a rolling
    window of no rows) does what eager pandas does: the same values, or an
    error of the same class. A fill value of another kind is refused on
    every storage (``_fill_reference``)."""

    @pytest.mark.parametrize("storage", STORAGES)
    @pytest.mark.parametrize("name", list(OPERAND_CALLS))
    def test_select(self, storage, name):
        lazy_expr, eager = OPERAND_CALLS[name]
        df = _invalid_frame(storage)
        for column in INVALID_COLUMNS:
            if (name, storage, column) in _UNCHECKED:
                continue
            if name in _REFUSED_WHEN_WRITTEN:
                with pytest.raises((TypeError, ValueError)):
                    lazy_expr(column)
                continue
            if name.startswith("fill_null-") and name != "fill_null-list":
                expected = _fill_reference(name, df[column], eager)
            elif _bool_arrow_reference(name, df[column], eager) is not None:
                expected = _bool_arrow_reference(name, df[column], eager)
            elif _clip_reference(name, df[column], eager) is not None:
                expected = _clip_reference(name, df[column], eager)
            else:
                expected = _outcome(
                    lambda c=column: eager(df[c]).rename("o").to_frame()
                )
            expected = _as_lazy_types(name, df[column].dtype, expected)
            for mode, kw in MODES.items():
                # (a wrong argument is refused when the expression is written)
                got = _outcome(
                    lambda kw=kw, c=column: (
                        df.lazy().select(lazy_expr(c).alias("o")).collect(**kw)
                    )
                )
                if isinstance(expected, Exception):
                    assert _same_refusal(got, expected), (column, mode, got)
                else:
                    assert not isinstance(got, Exception), (column, mode, got)
                    tm.assert_frame_equal(got, expected.reset_index(drop=True))

    @pytest.mark.parametrize("storage", STORAGES)
    @pytest.mark.parametrize(
        "name", [n for n in OPERAND_CALLS if n.split("-")[0] in _TESTS]
    )
    def test_filter(self, storage, name):
        lazy_expr, eager = OPERAND_CALLS[name]
        df = _invalid_frame(storage)

        def kept(column):
            mask = eager(df[column]) & (df["g"] > 0)
            return df[mask.fillna(False).astype(bool)][["g"]]

        for column in INVALID_COLUMNS:
            expected = _outcome(lambda c=column: kept(c))
            for mode, kw in MODES.items():
                got = _outcome(
                    lambda kw=kw, c=column: (
                        df.lazy()
                        .filter(lazy_expr(c) & (col("g") > 0))
                        .select("g")
                        .collect(**kw)
                    )
                )
                if isinstance(expected, Exception):
                    assert _same_refusal(got, expected), (column, mode, got)
                else:
                    assert not isinstance(got, Exception), (column, mode, got)
                    tm.assert_frame_equal(got, expected.reset_index(drop=True))

    @pytest.mark.parametrize("mode", list(MODES))
    def test_identity_is_not_simplified_for_other_types(self, mode):
        # the optimizer rewrote ``x * 1`` to ``x`` whatever x holds
        df = _invalid_frame("numpy")
        with pytest.raises(TypeError):
            df.lazy().select((col("d") * 1).alias("o")).collect(**MODES[mode])
        with pytest.raises(TypeError):
            df.lazy().select((col("td") * True).alias("o")).collect(**MODES[mode])

    def test_interval_shift_keeps_its_dtype(self):
        df = pd.DataFrame({"iv": pd.arrays.IntervalArray.from_breaks(np.arange(5))})
        check(
            df.lazy().select(col("iv").shift(1).alias("o")),
            df["iv"].shift(1).rename("o").to_frame(),
            plan=False,
        )

    def test_window_count_of_arrow_string(self):
        df = _frame("arrow")
        check(
            df.lazy().select(col("s").count().over("g").alias("o")),
            df.groupby("g")["s"].transform("count").rename("o").to_frame(),
        )
