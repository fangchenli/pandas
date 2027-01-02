"""DECIMAL and DATE columns of files, which eager pandas reads as ``Decimal`` and
``datetime.date`` objects: what a plan knows of them (``LazyDtype.objects``), and
their filters."""

import datetime
from decimal import Decimal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import pandas as pd
from pandas.lazy import (
    coalesce,
    col,
    concat,
    scan,
    when,
)
from pandas.lazy.physical.scan.arrow_filter import ArrowFilter

DAY = datetime.date(1996, 1, 1)
KINDS = {Decimal: "decimal", datetime.date: "date"}
MODES = [{}, {"use_physical_planner": False}, {"memory_budget": 100_000}]


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    """A file of 60 rows in four row groups, whose last group of rows ("e") has no
    decimal and no date, and a small one to join."""
    folder = tmp_path_factory.mktemp("decimals")
    rng = np.random.default_rng(0)
    n = 60
    cents = rng.integers(-5000, 90000, n)
    days = rng.integers(0, 900, n)
    keys = ["abc"[i % 3] if i < n - 4 else "e" for i in range(n)]
    price = [
        None if i % 7 == 0 or keys[i] == "e" else Decimal(int(cents[i])).scaleb(-2)
        for i in range(n)
    ]
    rate = [None if i % 5 == 0 else Decimal(i % 11).scaleb(-2) for i in range(n)]
    day = [
        None
        if i % 6 == 0 or keys[i] == "e"
        else datetime.date(1995, 1, 1) + datetime.timedelta(days=int(days[i]))
        for i in range(n)
    ]
    table = pa.table(
        {
            "k": keys,
            "i": pa.array(range(n), pa.int64()),
            "f": np.arange(n) / 2,
            "p": pa.array(price, pa.decimal128(15, 2)),
            "q": pa.array(rate, pa.decimal128(15, 2)),
            "d": pa.array(day, pa.date32()),
            "o": pa.array([[1]] * n),
            "t": pa.array(pd.date_range("2020", periods=n).values),
        }
    )
    pq.write_table(table, folder / "rows.parquet", row_group_size=16)
    other = pa.table(
        {
            "k": ["a", "b", "z"],
            "p2": pa.array(
                [Decimal("1.5"), None, Decimal("7.25")], pa.decimal128(10, 3)
            ),
            "d2": pa.array([DAY, None, datetime.date(2001, 2, 3)], pa.date32()),
        }
    )
    pq.write_table(other, folder / "other.parquet")
    return str(folder / "rows.parquet"), str(folder / "other.parquet")


p, q, d, i, f = col("p"), col("q"), col("d"), col("i"), col("f")

# An expression, and what the plan says of its objects
EXPRESSIONS = {
    "p": (p, "decimal"),
    "d": (d, "date"),
    "lists": (col("o"), None),
    "p + q": (p + q, "decimal"),
    "p - q": (p - q, "decimal"),
    "p * q": (p * q, "decimal"),
    "p / q": (p / (q + 1), "decimal"),
    "p // q": (p // (q + 1), "decimal"),
    "p % q": (p % (q + 1), "decimal"),
    "p ** 2": (p**2, "decimal"),
    "p + 1": (p + 1, "decimal"),
    "1 - q": (1 - q, "decimal"),
    "p * i": (p * i, "decimal"),
    "i * p": (i * p, "decimal"),
    "p / i": (p / (i + 1), "decimal"),
    "tpch": (p * (1 - q) * (1 + q), "decimal"),
    "p + Decimal": (p + Decimal("0.5"), "decimal"),
    "-p": (-p, "decimal"),
    "abs": (p.abs(), "decimal"),
    "shift": (p.shift(1), "decimal"),
    "shift d": (d.shift(-2), "date"),
    "shift filled": (p.shift(1, fill_value=Decimal(0)), "decimal"),
    "shift filled with 0": (p.shift(1, fill_value=0), None),
    "fill_null": (p.fill_null(q), "decimal"),
    "fill_null Decimal": (p.fill_null(Decimal(0)), "decimal"),
    "fill_null 0": (p.fill_null(0), None),
    "fill_null date": (d.fill_null(DAY), "date"),
    "fill_null time": (d.fill_null(pd.Timestamp("2000")), None),
    "coalesce": (coalesce(p, q), "decimal"),
    "coalesce p, i": (coalesce(p, i), None),
    "coalesce p, d": (coalesce(p, d), None),
    "cum_sum": (p.cum_sum(), "decimal"),
    "cum_prod": (q.cum_prod(), "decimal"),
    "cum_min": (p.cum_min(), "decimal"),
    "cum_max d": (d.cum_max(), "date"),
    "when": (when(p > q).then(p).otherwise(q), "decimal"),
    "when d": (when(i > 3).then(d).otherwise(d.shift(1)), "date"),
    "when p, 0": (when(p > q).then(p).otherwise(0), None),
    "when p, None": (when(p > q).then(p).otherwise(None), "decimal"),
    "when p, NaN": (when(p > q).then(p).otherwise(float("nan")), "decimal"),
    "when None, d": (when(i > 3).then(None).otherwise(d), "date"),
    "coalesce p, None": (coalesce(p, None), "decimal"),
    "fill_null None": (p.fill_null(None), "decimal"),
    "shift filled with NA": (d.shift(1, fill_value=pd.NA), "date"),
    "when None, None": (when(i > 3).then(None).otherwise(None), None),
    "when p, d": (when(i > 3).then(p).otherwise(d), None),
    "sum over": (p.sum().over("k"), "decimal"),
    "min over": (d.min().over("k"), "date"),
    "first over": (p.first().over("k"), "decimal"),
    "cum_sum over": (p.cum_sum().over("k"), "decimal"),
    "shift over": (d.shift(1).over("k"), "date"),
    "mean over": (p.mean().over("k"), None),
    "dt.date": (col("t").dt.date, "date"),
    "dt.year": (d.dt.year, None),
    "p > q": (p > q, None),
    "to float": (p.cast("float64"), None),
    "to text": (p.cast(str), None),
    "to time": (d.cast("datetime64[s]"), None),
}
AGGREGATES = {
    "sum": (p.sum(), "decimal"),
    "sum of a product": ((p * (1 - q)).sum(), "decimal"),
    "sum / sum": (p.sum() / (q.sum() + 1), "decimal"),
    "min": (p.min(), "decimal"),
    "max d": (d.max(), "date"),
    "first": (p.first(), "decimal"),
    "last d": (d.last(), "date"),
    "mean": (p.mean(), None),
    "median": (p.median(), None),
    "count": (p.count(), None),
    "n_unique": (d.n_unique(), None),
}


def _kinds(values):
    """What the values that are not missing are."""
    return {
        KINDS.get(type(value), type(value).__name__)
        for value in values
        if not (value is None or value is pd.NaT or value is pd.NA or value != value)
    }


def _check(lazy, expected):
    """The plan says ``expected`` of the objects of each column, and the values are
    such objects (among decimals, a sum over no values is the whole number 0, as in
    eager pandas, and so is what is computed from it)."""
    schema = lazy.schema
    assert {name: schema[name].objects for name in expected} == expected
    for mode in MODES:
        got = lazy.collect(**mode)
        for name, kind in expected.items():
            found = _kinds(got[name].tolist())
            if kind is None:
                continue
            numbers = [value for value in got[name] if type(value) in (int, float)]
            assert found <= {kind, "int", "float"}
            assert all(value == 0 or value != value for value in numbers)


@pytest.mark.parametrize("name", EXPRESSIONS)
def test_objects_of_an_expression(paths, name):
    expr, kind = EXPRESSIONS[name]
    _check(scan(paths[0]).select(expr.alias("x")), {"x": kind})
    _check(scan(paths[0]).with_columns(expr.alias("x")), {"x": kind, "p": "decimal"})


@pytest.mark.parametrize("name", AGGREGATES)
def test_objects_of_an_aggregate(paths, name):
    expr, kind = AGGREGATES[name]
    _check(scan(paths[0]).group_by("k").agg(expr.alias("x")), {"x": kind})
    _check(scan(paths[0]).agg(expr.alias("x")), {"x": kind})
    none = scan(paths[0]).filter(i < 0)
    _check(none.agg(expr.alias("x")), {"x": kind})


def test_a_sum_over_no_values_is_eagers(paths):
    # the whole number 0 among decimals
    got = scan(paths[0]).group_by("k").agg(p.sum().alias("x")).sort("k").collect()
    expected = pd.read_parquet(paths[0]).groupby("k")["p"].sum()
    assert got["x"].tolist() == expected.tolist()
    assert type(got["x"].iloc[-1]) is int


BOTH = {"p": "decimal", "q": "decimal", "d": "date", "o": None}
JOINED = {**BOTH, "p2": "decimal", "d2": "date"}
STEPS = {
    "filter": (lambda a, b: a.filter(i > 5), BOTH),
    "sort": (lambda a, b: a.sort("p"), BOTH),
    "top": (lambda a, b: a.sort("d", descending=True).head(7), BOTH),
    "head": (lambda a, b: a.head(3), BOTH),
    "distinct": (
        lambda a, b: a.select("p", "d").distinct(),
        {"p": "decimal", "d": "date"},
    ),
    "rename": (lambda a, b: a.rename({"p": "x"}), {"x": "decimal", "d": "date"}),
    "inner join": (lambda a, b: a.join(b, on="k"), JOINED),
    "left join": (lambda a, b: a.join(b, on="k", how="left"), JOINED),
    "outer join": (lambda a, b: a.join(b, on="k", how="outer"), JOINED),
    "join on dates": (lambda a, b: a.join(b, left_on="d", right_on="d2"), JOINED),
    "semi join": (lambda a, b: a.join(b, on="k", how="semi"), BOTH),
    "groups of a date": (
        lambda a, b: a.group_by("d").agg(p.min().alias("x")),
        {"d": "date", "x": "decimal"},
    ),
    "groups of a decimal": (
        lambda a, b: a.group_by("q").agg(d.min().alias("x")),
        {"q": "decimal", "x": "date"},
    ),
    "concat": (lambda a, b: concat([a, a]), BOTH),
    "concat of decimals": (
        lambda a, b: concat([a.select(p.alias("x")), b.select(col("p2").alias("x"))]),
        {"x": "decimal"},
    ),
    "concat with dates": (
        lambda a, b: concat([a.select(p.alias("x")), a.select(d.alias("x"))]),
        {"x": None},
    ),
    "concat with numbers": (
        lambda a, b: concat([a.select(p.alias("x")), a.select(i.alias("x"))]),
        {"x": None},
    ),
    "concat with lists": (
        lambda a, b: concat([a.select(p.alias("x")), a.select(col("o").alias("x"))]),
        {"x": None},
    ),
    "concat of lists with decimals": (
        lambda a, b: concat([a.select(col("o").alias("x")), a.select(p.alias("x"))]),
        {"x": None},
    ),
}


@pytest.mark.parametrize("name", STEPS)
def test_objects_after_a_step(paths, name):
    step, expected = STEPS[name]
    _check(step(scan(paths[0]), scan(paths[1])), expected)


def test_a_step_that_changes_only_what_the_objects_are(paths):
    # (two types are equal whatever they say of their objects)
    lazy = scan(paths[0]).select("p", "d")
    swapped = lazy.select(d.alias("p"), p.alias("d"))
    assert swapped.schema["p"].objects == "date"
    filled = lazy.with_columns(p.fill_null(0).alias("p"))
    assert filled.schema["p"].objects is None
    assert filled.schema["d"].objects == "date"


@pytest.mark.parametrize("backend", ["pyarrow", "numpy_nullable"])
def test_other_backends(paths, backend):
    schema = scan(paths[0], dtype_backend=backend).schema
    expected = None if backend == "pyarrow" else "decimal"
    assert schema["p"].objects == expected
    assert schema["i"].objects is None


def test_dates_of_a_csv_file(tmp_path):
    path = tmp_path / "dates.csv"
    pd.DataFrame({"d": [DAY, None], "x": [1, 2]}).to_csv(path, index=False)
    lazy = scan(str(path))
    if lazy.schema["d"].category == "object":
        _check(lazy, {"d": "date"})


# A test of the rows: as a lazy predicate, and on a DataFrame
FILTERS = {
    "p > 2": (p > 2, lambda df: df.p > 2),
    "p != 2": (p != 2, lambda df: df.p != 2),
    "q == 0": (q == 0, lambda df: df.q == 0),
    "q == True": (q == True, lambda df: df.q == True),  # noqa: E712
    "p < 2**70": (p < 2**70, lambda df: df.p < 2**70),
    "p > numpy": (p > np.int64(2), lambda df: df.p > np.int64(2)),
    "p > 2.5": (p > 2.5, lambda df: df.p > 2.5),
    "q < 0.1": (q < 0.1, lambda df: df.q < 0.1),
    "q == 0.1": (q == 0.1, lambda df: df.q == 0.1),
    "q != 0.1": (q != 0.1, lambda df: df.q != 0.1),
    "q <= 0.07": (q <= 0.07, lambda df: df.q <= 0.07),
    "p > nan": (p > float("nan"), lambda df: df.p > float("nan")),
    "p > Decimal": (p > Decimal("2.5"), lambda df: df.p > Decimal("2.5")),
    "q == Decimal": (q == Decimal("0.1"), lambda df: df.q == Decimal("0.1")),
    "q == 0.0500": (q == Decimal("0.0500"), lambda df: df.q == Decimal("0.0500")),
    "p > 2.501": (p > Decimal("2.501"), lambda df: df.p > Decimal("2.501")),
    "p > -infinity": (p > Decimal("-Infinity"), lambda df: df.p > Decimal("-Infinity")),
    "p > 41 digits": (
        p > Decimal("1." + "1" * 40),
        lambda df: df.p > Decimal("1." + "1" * 40),
    ),
    "p > text": (p > "a", lambda df: df.p > "a"),
    "p > None": (p > None, lambda df: df.p > None),
    "p == q": (p == q, lambda df: df.p == df.q),
    "p > q": (p > q, lambda df: df.p > df.q),
    "p > i": (p > i, lambda df: df.p > df.i),
    "p > f": (p > f, lambda df: df.p > df.f),
    "q == i": (q == i, lambda df: df.q == df.i),
    "p * q > 3": (p * q > 3, lambda df: df.p * df.q > 3),
    "not p > 2": (~(p > 2), lambda df: ~(df.p > 2)),
    "not q == Decimal": (
        ~(q == Decimal("0.05")),
        lambda df: ~(df.q == Decimal("0.05")),
    ),
    "between": (p.between(1, Decimal(300)), lambda df: df.p.between(1, Decimal(300))),
    "isin numbers": (q.isin([0, 1]), lambda df: df.q.isin([0, 1])),
    "isin floats": (q.isin([0.1, 0.05]), lambda df: df.q.isin([0.1, 0.05])),
    "isin decimals": (
        q.isin([Decimal("0.1"), Decimal("0.050")]),
        lambda df: df.q.isin([Decimal("0.1"), Decimal("0.050")]),
    ),
    "p is null": (p.is_null(), lambda df: df.p.isna()),
    "d >= date": (d >= DAY, lambda df: df.d >= DAY),
    "d < date": (d < DAY, lambda df: df.d < DAY),
    "d != date": (d != DAY, lambda df: df.d != DAY),
    "d == date": (d == DAY, lambda df: df.d == DAY),
    "d >= Timestamp": (d >= pd.Timestamp(DAY), lambda df: df.d >= pd.Timestamp(DAY)),
    "d >= datetime": (
        d >= datetime.datetime(1996, 1, 1),
        lambda df: df.d >= datetime.datetime(1996, 1, 1),
    ),
    "d == text": (d == "1996-01-01", lambda df: df.d == "1996-01-01"),
    "d >= None": (d >= None, lambda df: df.d >= None),
    "d isin dates": (
        d.isin([DAY, datetime.date(1995, 3, 9)]),
        lambda df: df.d.isin([DAY, datetime.date(1995, 3, 9)]),
    ),
    "d isin times": (
        d.isin([pd.Timestamp("1995-03-09")]),
        lambda df: df.d.isin([pd.Timestamp("1995-03-09")]),
    ),
    "p and d": ((p > 2) & (d > DAY), lambda df: (df.p > 2) & (df.d > DAY)),
    "p or d": ((p > 700) | (d > DAY), lambda df: (df.p > 700) | (df.d > DAY)),
}
# The filter of a scan compares the dates of a file with a time (eager pandas raises)
_AS_TIMES = {"d >= Timestamp", "d >= datetime", "d isin times"}


def _outcome(run):
    try:
        return run()
    except Exception as err:
        return type(err)


@pytest.mark.parametrize("backend", [None, "pyarrow", "numpy_nullable"])
@pytest.mark.parametrize("name", FILTERS)
def test_filters_as_eager(paths, name, backend):
    if name in _AS_TIMES or (backend == "pyarrow" and name == "p < 2**70"):
        pytest.skip("answered here")
    predicate, test = FILTERS[name]
    kwargs = {} if backend is None else {"dtype_backend": backend}
    eager = pd.read_parquet(paths[0], **kwargs)
    expected = _outcome(lambda: eager[test(eager)]["i"].tolist())
    lazy = scan(paths[0], **kwargs).filter(predicate)
    queries = [
        lazy.select("i"),
        lazy.select("i", "p").group_by("i").agg(p.count().alias("n")).sort("i"),
        lazy.select("i", "f").sort("f", descending=True).head(100).sort("i"),
    ]
    for mode in MODES:
        for query in queries:
            got = _outcome(lambda: query.collect(**mode)["i"].tolist())
            if isinstance(expected, type):
                assert isinstance(got, type) and issubclass(got, expected), got
            else:
                assert got == expected, (mode, got)


def _arrow_filter(path, predicate, backend=None):
    """The filter that Arrow's reader gets for ``predicate``."""
    kwargs = {} if backend is None else {"dtype_backend": backend}
    schema = scan(path, **kwargs).schema
    return ArrowFilter(schema, backend, lambda: pq.read_schema(path)).of(predicate)


@pytest.mark.parametrize(
    "predicate, made",
    [
        (p > 2, True),
        (q == True, True),  # noqa: E712
        (q == 0, True),
        (p >= Decimal("2.5"), True),
        (p >= Decimal("2.500"), True),
        (p >= Decimal("2E+3"), True),
        (q.isin([0, Decimal("0.05")]), True),
        (p > q, True),
        (d >= DAY, True),
        (d.isin([DAY]), True),
        # Arrow rounds the decimals
        (q < 0.1, False),
        (q.isin([0.1]), False),
        (p > f, False),
        # digits that the column does not hold
        (p > Decimal("2.501"), False),
        (p > 2**70, False),
        (q.isin([0, Decimal("0.001")]), False),
        # a Decimal compares with neither
        (p > np.int64(2), False),
        (p > Decimal("NaN"), False),
        # (dates are compared with times)
        (d >= pd.Timestamp(DAY), True),
        (d.isin([pd.Timestamp(DAY)]), True),
    ],
)
def test_row_groups_are_tested_where_arrow_answers_as_the_objects(
    paths, predicate, made
):
    assert (_arrow_filter(paths[0], predicate) is not None) == made


def test_arrow_decimals_take_what_arrow_compares(paths):
    for predicate in (p > 2, p > np.int64(2), q < 0.1, q.isin([0.1]), p > i, p > f):
        assert _arrow_filter(paths[0], predicate, "pyarrow") is not None
    # (more places than the column has: Arrow before 22 leaves out rows that pass)
    for predicate in (p > Decimal("2.501"), q.isin([Decimal("0.051")])):
        assert _arrow_filter(paths[0], predicate, "pyarrow") is None


def test_decimals_of_two_types_that_arrow_cannot_compare(tmp_path):
    wide = [Decimal(10**37 + 1), Decimal(5), None]
    fine = [Decimal("0.5"), Decimal("5.0000000001"), Decimal(5)]
    table = pa.table(
        {
            "i": [0, 1, 2],
            "w": pa.array(wide, pa.decimal128(38, 0)),
            "s": pa.array(fine, pa.decimal128(38, 10)),
            "t": pa.array(wide[::-1], pa.decimal128(38, 0)),
        }
    )
    path = str(tmp_path / "wide.parquet")
    pq.write_table(table, path)
    w, s, t = col("w"), col("s"), col("t")
    eager = pd.read_parquet(path)
    cases = [
        (w > s, lambda df: df.w > df.s, False),
        (w != t, lambda df: df.w != df.t, True),
        (w > Decimal("0.5"), lambda df: df.w > Decimal("0.5"), False),
        (s < 10**27, lambda df: df.s < 10**27, True),
        (s < 10**28, lambda df: df.s < 10**28, False),
    ]
    for predicate, test, made in cases:
        assert (_arrow_filter(path, predicate) is not None) == made
        expected = eager[test(eager)]["i"].tolist()
        for mode in MODES:
            query = scan(path).filter(predicate).select("i")
            assert query.collect(**mode)["i"].tolist() == expected
            first = query.head(2).collect(**mode)["i"].tolist()
            assert first == expected[:2]


@pytest.mark.parametrize("backend", [None, "pyarrow"])
def test_decimals_of_two_types_with_other_places(tmp_path, backend):
    # (the dataset filter of Arrow before 22 compares them as whole numbers)
    table = pa.table(
        {
            "i": [0, 1, 2, 3, 4],
            "a": pa.array(
                [Decimal(v) for v in ("21.47", "206.29", "2.50", "555.11", "3.00")],
                pa.decimal128(15, 2),
            ),
            "b": pa.array(
                [Decimal(v) for v in ("2.5", "300.123456", "2.5", "555.11", "2.9")],
                pa.decimal128(38, 6),
            ),
            "c": pa.array(
                [Decimal(v) for v in (21, 207, 2, 555, 3)], pa.decimal128(9, 0)
            ),
            "e": pa.array(
                [Decimal(v) for v in (21, 207, 2, 555, 4)], pa.decimal128(5, 0)
            ),
        }
    )
    path = str(tmp_path / "places.parquet")
    pq.write_table(table, path)
    a, b, c, e = col("a"), col("b"), col("c"), col("e")
    kwargs = {} if backend is None else {"dtype_backend": backend}
    eager = pd.read_parquet(path, **kwargs)
    cases = [
        (a > b, lambda df: df.a > df.b, False),
        (a > c, lambda df: df.a > df.c, False),
        (a == b, lambda df: df.a == df.b, False),
        (c != e, lambda df: df.c != df.e, True),
    ]
    for predicate, test, made in cases:
        assert (_arrow_filter(path, predicate, backend) is not None) == made
        expected = eager[test(eager)]["i"].tolist()
        for mode in MODES:
            query = scan(path, **kwargs).filter(predicate).select("i")
            assert query.collect(**mode)["i"].tolist() == expected
            assert query.head(2).collect(**mode)["i"].tolist() == expected[:2]


def test_row_groups_are_left_out(paths):
    # by the statistics of the decimals and of the dates
    lazy = scan(paths[0])
    for predicate in (q > 100, d > datetime.date(2100, 1, 1)):
        plan = lazy.filter(predicate).explain()
        assert lazy.filter(predicate).collect().empty, plan
