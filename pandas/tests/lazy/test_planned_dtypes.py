"""
The dtype a plan announces for an expression is the dtype the result has.

A call without a rule in ``type_inference._CALL_DTYPE_RULES`` is typed as
its first argument. That was wrong for functions that return something
else (``between`` and the ``str.is*`` predicates returned booleans typed
as their input, so a filter on one alone was refused as "not a boolean
expression"). The last test keeps the list of rule-less calls explicit.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
import pandas.lazy.expr as expr_module
from pandas.lazy.type_inference import _CALL_DTYPE_RULES

pa = pytest.importorskip("pyarrow")


def _frame(storage: str) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 60
    df = pd.DataFrame(
        {
            "i": rng.integers(1, 9, n),
            "f": rng.random(n) + 0.5,
            "s": pd.array(rng.choice(["ab", "7", "A1", " "], n), dtype="string"),
            "d": pd.to_datetime(rng.integers(0, 400, n), unit="D"),
            "td": pd.to_timedelta(rng.integers(0, 400, n), unit="h"),
            "b": rng.random(n) < 0.5,
            "g": rng.integers(0, 3, n),
        }
    )
    if storage == "arrow":
        df = df.convert_dtypes(dtype_backend="pyarrow")
    return df


LO, HI = pd.Timestamp("1970-03-01"), pd.Timestamp("1970-09-01")

# name -> (lazy expression, the same in eager pandas)
ROW_WISE = {
    "between_int": (lambda: col("i").between(3, 6), lambda t: t["i"].between(3, 6)),
    "between_float": (
        lambda: col("f").between(0.7, 1.2),
        lambda t: t["f"].between(0.7, 1.2),
    ),
    "between_datetime": (
        lambda: col("d").between(LO, HI),
        lambda t: t["d"].between(LO, HI),
    ),
    "between_string": (
        lambda: col("s").between("7", "ab"),
        lambda t: t["s"].between("7", "ab"),
    ),
    "str_match": (lambda: col("s").str.match("A"), lambda t: t["s"].str.match("A")),
    **{
        f"str_{name}": (
            lambda name=name: getattr(col("s").str, name)(),
            lambda t, name=name: getattr(t["s"].str, name)(),
        )
        for name in (
            "isalnum",
            "isalpha",
            "isdecimal",
            "isdigit",
            "islower",
            "isnumeric",
            "isspace",
            "istitle",
            "isupper",
        )
    },
    "days_in_month": (
        lambda: col("d").dt.days_in_month,
        lambda t: t["d"].dt.days_in_month,
    ),
    "diff_datetime": (lambda: col("d").diff(), lambda t: t["d"].diff()),
    "diff_timedelta": (lambda: col("td").diff(), lambda t: t["td"].diff()),
    "diff_int": (lambda: col("i").diff(), lambda t: t["i"].diff()),
    "pct_change_int": (lambda: col("i").pct_change(), lambda t: t["i"].pct_change()),
    "cum_sum_bool": (lambda: col("b").cum_sum(), lambda t: t["b"].cumsum()),
    "cum_prod_bool": (lambda: col("b").cum_prod(), lambda t: t["b"].cumprod()),
    "cum_sum_int": (lambda: col("i").cum_sum(), lambda t: t["i"].cumsum()),
    "cum_mean_int": (
        lambda: col("i").cum_mean(),
        lambda t: (
            t["i"]
            .expanding()
            .mean()
            .astype("double[pyarrow]" if "pyarrow" in str(t["i"].dtype) else "float64")
        ),
    ),
    "rolling_argmax": (
        lambda: col("i").rolling_argmax(3),
        lambda t: t["i"].astype("int64").rolling(3).apply(np.argmax, raw=True),
    ),
}

# eager pandas has no cumulative sum or product of bool[pyarrow]
NUMPY_ONLY = {"cum_sum_bool", "cum_prod_bool"}

PREDICATES = [name for name in ROW_WISE if name.startswith(("between", "str_"))]


@pytest.fixture(params=["numpy", "arrow"])
def storage(request):
    return request.param


@pytest.mark.parametrize("name", sorted(ROW_WISE))
def test_row_wise_dtype_is_the_planned_one(name, storage):
    if storage == "arrow" and name in NUMPY_ONLY:
        pytest.skip("not defined in eager pandas")
    lazy_expr, eager = ROW_WISE[name]
    df = _frame(storage)
    query = df.lazy().select(lazy_expr().alias("out"))
    planned = query.schema["out"].to_pandas_dtype()
    result = query.collect()["out"]
    assert result.dtype == planned
    expected = eager(df).rename("out")
    if name.startswith("rolling_"):
        # eager's rolling result is NumPy float64 whatever the storage
        expected = expected.astype(planned)
    tm.assert_series_equal(result, expected, check_index=False)


@pytest.mark.parametrize("name", PREDICATES)
def test_predicate_filters_alone(name, storage):
    # these were typed as their input and refused by ``filter``
    lazy_expr, eager = ROW_WISE[name]
    df = _frame(storage)
    result = df.lazy().filter(lazy_expr()).select("i", "s").collect()
    keep = eager(df).fillna(False).to_numpy(dtype=bool)
    tm.assert_frame_equal(
        result.reset_index(drop=True), df.loc[keep, ["i", "s"]].reset_index(drop=True)
    )


def test_temporal_mean_and_std_are_temporal(storage):
    df = _frame(storage)
    query = (
        df.lazy()
        .group_by("g")
        .agg(
            col("d").mean().alias("d_mean"),
            col("d").std().alias("d_std"),
            col("td").mean().alias("td_mean"),
            col("td").std().alias("td_std"),
            col("f").mean().alias("f_mean"),
        )
    )
    result = query.collect()
    expected = (
        df.groupby("g", sort=False)
        .agg(
            d_mean=("d", "mean"),
            d_std=("d", "std"),
            td_mean=("td", "mean"),
            td_std=("td", "std"),
            f_mean=("f", "mean"),
        )
        .reset_index()
    )
    tm.assert_frame_equal(result, expected)
    for name in result.columns:
        assert query.schema[name].to_pandas_dtype() == result[name].dtype, name


# Calls typed as their first argument (or by the aggregate rule) on
# purpose. A new function belongs either in ``_CALL_DTYPE_RULES`` or here.
FIRST_ARGUMENT_TYPED = {
    # aggregates: ``_dtype_aggregate``
    *("all", "any", "count", "first", "last", "max", "mean", "median", "min"),
    *("n_unique", "product", "quantile", "std", "sum", "var"),
    # same type as the input
    *("bfill", "ffill"),
    *("dt_ceil", "dt_floor", "dt_round", "dt_normalize"),
    *("str_capitalize", "str_center", "str_get", "str_ljust", "str_normalize"),
    *("str_pad", "str_repeat", "str_reverse", "str_rjust", "str_swapcase"),
    *("str_title", "str_zfill"),
}


@pytest.mark.parametrize(
    "values",
    [
        pa.array([1, None, 2]).cast(pa.time64("us")),
        pa.array([1, None, 2], pa.int32()).cast(pa.time32("s")),
        pa.array([b"a", None, b"b"]),
        pa.array([[1], None, [2]]),
        pa.array(["a", None, "b"]),
    ],
    ids=lambda values: str(values.type),
)
def test_count_of_an_arrow_column_is_arrow(values):
    column = pd.array(values, dtype=pd.ArrowDtype(values.type))
    df = pd.DataFrame({"k": [1, 1, 2], "v": column})
    count = col("v").count().alias("n")
    result = df.lazy().group_by("k").agg(count).collect()
    expected = df.groupby("k", as_index=False).agg(n=("v", "count"))
    tm.assert_frame_equal(result, expected)
    whole = df.lazy().agg(count).collect()
    tm.assert_frame_equal(whole, pd.DataFrame({"n": [2]}, dtype="int64[pyarrow]"))


def test_every_call_has_a_dtype_rule_or_is_listed():
    with open(expr_module.__file__, encoding="utf-8") as handle:
        source = handle.read()
    built = set(re.findall(r'_make_call\(\s*"([a-z_0-9]+)"', source))
    built |= set(re.findall(r'\bCall\(\s*"([a-z_0-9]+)"', source))
    unruled = {name for name in built if name not in _CALL_DTYPE_RULES}
    assert unruled - FIRST_ARGUMENT_TYPED == set()
