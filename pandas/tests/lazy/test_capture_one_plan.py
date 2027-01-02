"""``capture(function, tables)``: what goes in, what may happen, what comes out.

``test_capture_to_query_duckdb.py`` compares random code with eager pandas.
"""

import contextlib
import functools

import numpy as np
import pytest

from pandas.errors import InvalidIndexError

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    LazyDataFrame,
    col,
    scan,
)
from pandas.lazy.capture import (
    CaptureError,
    Session,
    capture,
)
from pandas.tests.lazy import capture_helpers
from pandas.tests.lazy.capture_helpers import stacked

pytest.importorskip("pyarrow")

LEAST = 3
CITIES = pd.DataFrame({"city": ["Rome", "Oslo"], "country": ["Italy", "Norway"]})


@pytest.fixture
def orders():
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "city": ["Rome", "Oslo", "Rome", "Bern"],
            "price": [3.0, 5.0, 4.0, 1.0],
            "day": ["2024-01-01", "2024-01-01", "2024-01-04", "2024-01-05"],
        }
    )


@pytest.fixture
def path(orders, tmp_path):
    orders.to_parquet(tmp_path / "orders.parquet")
    return str(tmp_path / "orders.parquet")


def revenue(orders, least=0):
    return orders[orders["price"] > least].groupby("city")["price"].sum()


def check(code, *args, **kwargs):
    """The query gives the rows of eager pandas, with labels as columns."""
    query = capture(code, *args, **kwargs)
    eager = [a.collect() if isinstance(a, LazyDataFrame) else a for a in args]
    expected = code(*eager, **kwargs)
    tm.assert_frame_equal(query.collect(), expected)
    return query


# --- what goes in ---


def test_tables_and_fixed_values(orders, path):
    for table in (orders, orders.lazy(), scan(path)):
        query = capture(revenue, table, least=1)
        expected = revenue(orders, least=1).reset_index()
        tm.assert_frame_equal(query.collect(), expected)
        tm.assert_frame_equal(
            query.filter(col("price") > 5).collect(),
            expected[expected["price"] > 5].reset_index(drop=True),
        )


def test_nothing_runs(orders, monkeypatch):
    def run(*args, **kwargs):
        raise AssertionError("a query ran")

    monkeypatch.setattr(LazyDataFrame, "collect", run)

    def code(orders):
        large = orders[orders["price"] > orders["price"].mean()]
        return large.merge(revenue(orders).reset_index(), on="city")

    capture(code, orders)


def test_containers_of_tables(orders):
    def joined(tables):
        return tables["orders"].merge(tables["cities"], on="city")

    check(joined, {"orders": orders, "cities": CITIES})
    check(lambda tables: pd.concat(tables, ignore_index=True), [orders, orders])
    check(lambda *tables: pd.concat(tables, ignore_index=True), orders, orders[:0])
    check(lambda **tables: tables["a"][["id"]], a=orders)


def test_names_in_sql(orders, path):
    pytest.importorskip("sqlglot", minversion="30.41.0")
    text = capture(lambda *tables: pd.concat(tables), orders, orders).to_query()
    assert "FROM tables_1" in text and "FROM tables_2" in text
    assert "FROM orders" in capture(revenue, scan(path)).to_query(dialect="postgres")
    # names of a query around another one
    inner = capture(revenue, orders)
    outer = capture(lambda sums: sums[sums["price"] > 1], inner)
    assert "FROM orders" in outer.to_query()


def test_the_callers_tables_stay_as_they_are(orders):
    before = orders.copy()

    def code(orders):
        orders["price"] = orders["price"] * 2
        orders["new"] = 1
        return orders

    assert capture(code, orders).collect()["new"].tolist() == [1] * 4
    tm.assert_frame_equal(orders, before)


def test_constants_from_outside(orders):
    check(lambda orders: orders[orders["price"] > LEAST].reset_index(drop=True), orders)


def _with_country(orders):
    return orders.merge(CITIES, on="city")


def test_a_table_from_outside(orders):
    cities, lazy = CITIES.copy(), CITIES.lazy()
    for code, name in [
        (_with_country, "CITIES"),
        (lambda orders: orders.merge(cities, on="city"), "cities"),
        (lambda orders: orders.merge(lazy, on="city"), "lazy"),
        (lambda orders: _with_country(orders), "CITIES"),
        (lambda orders: capture_helpers.with_country(orders), "TABLE"),
    ]:
        with pytest.raises(CaptureError, match="pass it as an argument") as err:
            capture(code, orders)
        assert f"the table {name!r} is from outside the function" in str(err.value)
        assert ".py:" in str(err.value) and "merge(" in str(err.value)


def test_labels_are_refused(orders):
    with pytest.raises(ValueError, match=r"make them one with reset_index\(\)"):
        capture(revenue, orders.set_index("id"))


def test_helpers_of_other_modules(orders):
    def code(orders):
        orders = capture_helpers.parsed(orders)
        return stacked(orders, orders)

    check(code, orders)
    # which still do what they did
    assert type(stacked(orders, orders)) is pd.DataFrame


def test_kinds_of_functions(orders):
    class Job:
        least = 2

        def run(self, orders):
            return pd.concat([orders[orders["price"] > self.least]] * 2)

    out = capture(Job().run, orders).collect()
    assert len(out) == 6
    partial = functools.partial(revenue, least=4)
    assert capture(partial, orders).collect()["city"].tolist() == ["Oslo"]


def test_files_that_the_code_reads(orders, path):
    def code(path):
        return revenue(pd.read_parquet(path))

    query = capture(code, path)
    assert "ParquetSource" in query.explain()
    tm.assert_frame_equal(query.collect(), revenue(orders).reset_index())


# --- what may happen inside ---


def test_small_tables_of_the_code(orders):
    def code(orders):
        names = pd.DataFrame({"city": ["Rome", "Oslo"], "short": ["R", "O"]})
        return orders.merge(names, on="city")

    check(code, orders)


def _if_on_a_total(orders):
    if orders["price"].max() > 4:
        return orders
    return orders[["id"]]


@pytest.mark.parametrize(
    "code, message, line",
    [
        (_if_on_a_total, "``bool`` needs a value", 'if orders["price"].max() > 4'),
        (lambda orders: print(orders["price"].sum()), "needs a value", "print("),
        (lambda orders: float(orders["price"].sum()), "needs a value", "float("),
        (lambda orders: orders["id"].to_numpy(), "has no plan", "to_numpy"),
        (lambda orders: orders.to_parquet("x"), "has no plan", "to_parquet"),
    ],
)
def test_steps_without_a_plan(orders, code, message, line):
    with pytest.raises(CaptureError, match=message) as err:
        capture(code, orders)
    assert "test_capture_one_plan.py:" in str(err.value) and line in str(err.value)


def _tried(orders):
    try:
        return orders["city"].astype(float)
    except ValueError:
        return orders["price"]


def _tried_in_a_helper(orders):
    try:
        return capture_helpers.parsed(orders)
    except:  # noqa: E722
        return orders


def _tried_in_a_loop(orders):
    for name in ("city", "day"):
        with contextlib.suppress(KeyError):
            try:
                orders[name] = pd.to_datetime(orders[name])
            except (ValueError, TypeError):
                continue
    return orders


@pytest.mark.parametrize("code", [_tried, _tried_in_a_helper, _tried_in_a_loop])
def test_errors_that_come_too_late(orders, code):
    with pytest.raises(CaptureError, match="in a ``try``: an error would come when"):
        capture(code, orders)


def test_try_around_other_steps(orders):
    def code(orders):
        try:
            kept = orders[["price"]]
        except KeyError:
            return orders
        try:
            orders["day"] = pd.to_datetime(orders["day"])
        finally:
            kept = orders
        with contextlib.ExitStack():
            return kept.assign(id=kept["id"].astype(float))

    check(code, orders)


def test_an_error_when_it_runs_names_the_line(orders):
    def code(orders):
        orders["city"] = orders["city"].astype(float)
        return orders

    query = capture(code, orders)
    for physical in (True, False):
        with pytest.raises(ValueError, match="convert") as err:
            query.collect(use_physical_planner=physical)
        (note,) = err.value.__notes__
        assert 'orders["city"] = orders["city"].astype(float)' in note


def test_where_eager_raises(orders):
    """The query does too, when it runs."""

    def looked_up(orders):
        return orders["city"].map(orders.set_index("city")["price"])

    with pytest.raises(InvalidIndexError):
        looked_up(orders)
    with pytest.raises(InvalidIndexError, match="uniquely valued"):
        capture(looked_up, orders).collect()

    def binned(orders):
        return pd.qcut(orders["id"] // 3, 4, labels=False)

    for run in (binned, lambda orders: capture(binned, orders).collect()):
        with pytest.raises(ValueError, match="Bin edges must be unique"):
            run(orders)


def test_values_that_become_columns(orders):
    def code(orders):
        return orders.pivot_table(index="day", columns="city", values="price")

    with pytest.raises(CaptureError, match="column_values="):
        capture(code, orders)
    query = capture(code, orders, column_values={"city": ["Oslo", "Rome", "Bern"]})
    expected = code(orders).reset_index().rename_axis(None, axis=1)
    tm.assert_frame_equal(query.collect(), expected)


# --- what comes out ---


def test_totals(orders):
    total = capture(lambda orders: orders["price"].sum(), orders)
    tm.assert_frame_equal(total.collect(), pd.DataFrame({"value": [13.0]}))

    def report(orders):
        return {"rows": len(orders), "mean": orders["price"].mean(), "year": 2024}

    expected = pd.DataFrame({"rows": [4], "mean": [3.25], "year": [2024]})
    tm.assert_frame_equal(capture(report, orders).collect(), expected)
    # a DataFrame that the code makes of them
    made = capture(lambda orders: pd.DataFrame({"n": [len(orders)]}), orders)
    tm.assert_frame_equal(made.collect(), pd.DataFrame({"n": [4]}))


@pytest.mark.parametrize(
    "code, label, value",
    [
        (lambda t: t["price"].describe(), "index", "price"),
        (lambda t: t[["id", "price"]].sum(), "index", "value"),
        (lambda t: t["price"].quantile([0.25, 0.75]), "index", "price"),
        (lambda t: t["price"].agg(["min", "max"]), "index", "price"),
        (lambda t: t[["id", "price"]].mean().sort_values(), "index", "value"),
        (lambda t: t.groupby("city")["id"].max(), "city", "id"),
        (lambda t: t["city"].value_counts(), "city", "count"),
    ],
)
def test_a_series_has_a_row_for_each_label(orders, code, label, value):
    expected = code(orders).rename(value).reset_index()
    expected.columns = [label, value]
    result = capture(code, orders).collect()
    tm.assert_frame_equal(result, expected, check_dtype=False)


def test_row_numbers_are_left_out(orders):
    query = capture(lambda orders: orders["price"] * 2 + orders["id"], orders)
    tm.assert_frame_equal(
        query.collect(), pd.DataFrame({"value": [7.0, 12.0, 11.0, 6.0]})
    )


def test_several_results(orders):
    def code(orders):
        return orders[["id"]], orders["price"].sum()

    table, total = capture(code, orders)
    assert table.columns == ["id"] and total.columns == ["value"]
    named = capture(lambda orders: dict(zip("ab", code(orders), strict=True)), orders)
    assert named["a"].columns == ["id"] and named["b"].columns == ["value"]
    assert type(capture(lambda orders: [orders], orders)) is list


@pytest.mark.parametrize(
    "code, kind",
    [
        (lambda orders: None, "NoneType"),
        (lambda orders: 5, "int"),
        (lambda orders: list(orders.columns), "str"),
        (lambda orders: orders.groupby("city"), "CaptureGroupBy"),
        (lambda orders: [], "list"),
    ],
)
def test_other_results(orders, code, kind):
    with pytest.raises(CaptureError, match=f"returns something of type {kind}: "):
        capture(code, orders)


# --- steps that the engine has through ``lowering`` ---


def _gaps(events):
    return events.groupby("k").resample("D", on="t")["v"].sum()


def _months(events):
    return events.resample("MS", on="t")["v"].mean()


def _rolled(events):
    events = events.sort_values("t").set_index("t")
    return events.groupby("k")["v"].rolling("3D", min_periods=2).mean()


def _split(events):
    out = events[["v"]].copy()
    out[["a", "b"]] = events["s"].str.split("-", n=1, expand=True)
    out["third"] = events["s"].str.split("-").str[2]
    out["digits"] = events["s"].str.extract(r"(\d+)", expand=False)
    return out


def _by_category(events):
    events["s"] = events["s"].astype("category")
    return events.sort_values(["s", "t"]).groupby("s", observed=True)["v"].sum()


def _correlated(events):
    events["w"] = events["v"] ** 2
    return events[["v", "w", "k"]].corr()


def _largest(events):
    """(with totals of the table whose values are looked up)"""
    largest = events[events["v"] > events["v"].mean()].groupby("k")["v"].max()
    first = events[events["t"] == events["t"].min()].set_index("k")["v"]
    return events.assign(x=events["k"].map(largest), y=events["k"].map(first))


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize(
    "code",
    [_gaps, _months, _rolled, _split, _by_category, _correlated, _largest],
)
def test_steps_that_are_lowered(code, missing):
    rng = np.random.default_rng(1)
    days = pd.to_timedelta(rng.permutation(np.arange(60) * 2 - 1), "D")
    events = pd.DataFrame(
        {
            "k": [0, 1, 2, *rng.integers(0, 3, 57)],
            "t": (pd.Timestamp("2024-01-30") + days).as_unit("us"),
            "v": rng.normal(size=60),
            "s": rng.choice(["a-b-c", "x", "x-12", "-", "b-7-"], 60),
        }
    )
    if missing:
        events.loc[::7, "v"] = np.nan
        events.loc[::9, "s"] = np.nan
    expected = code(events.copy())
    if isinstance(expected, pd.Series):
        expected = expected.to_frame(expected.name)
    if expected.index.names != [None] or expected.index.dtype == "str":
        expected = expected.reset_index()
    if code is _split:
        expected["third"] = expected["third"].astype("str")
    if code is _by_category:
        expected["s"] = expected["s"].astype("str")
    query = capture(code, events)
    tm.assert_frame_equal(query.collect(), expected)
    tm.assert_frame_equal(query.collect(use_physical_planner=False), expected)
    assert query.explain()
    assert query.explain(physical=True)


# --- steps of notebooks ---


@pytest.mark.parametrize(
    "code",
    [
        lambda t: t.groupby("city")["price"].agg(total="sum", n="count"),
        lambda t: t.groupby("city", as_index=False)["price"].agg(total="sum"),
        lambda t: t.groupby("city").agg(
            total=pd.NamedAgg("price", "sum"), last=("id", "max")
        ),
    ],
)
def test_named_aggregates(orders, code):
    expected = code(orders)
    if expected.index.names == ["city"]:
        expected = expected.reset_index()
    tm.assert_frame_equal(capture(code, orders).collect(), expected)
    tm.assert_equal(Session().run(code, orders), code(orders))


@pytest.mark.parametrize("name", ["whole", "price", "text", "yes"])
@pytest.mark.parametrize(
    "dtype", [float, "int64", np.int64, "uint8", "float32", "Int64", pd.Int64Dtype()]
)
def test_astype(name, dtype):
    df = pd.DataFrame(
        {"whole": [1, 2], "price": [1.0, 2.0], "text": ["1", "2"], "yes": [True, False]}
    )
    if name == "text" and dtype in ("Int64", pd.Int64Dtype()):
        pytest.skip("no plan")
    check(lambda df: df.assign(out=df[name].astype(dtype)), df)


def test_choices_with_missing_ones(orders):
    def code(orders):
        orders["a"] = np.where(orders["price"] > 3, orders["id"], np.nan)
        orders["b"] = orders["id"].where(orders["price"] > 3)
        orders["c"] = pd.isna(orders["a"]) | pd.notna(orders["city"])
        return orders

    assert check(code, orders).collect()["a"].dtype == np.float64


def test_names_imported_from_pandas(orders):
    from numpy import where

    from pandas import (
        DataFrame,
        to_datetime,
    )

    def code(orders):
        assert isinstance(orders, DataFrame)
        orders["day"] = to_datetime(orders["day"])
        orders["large"] = where(orders["price"] > 3, "yes", "no")
        return orders.merge(DataFrame({"id": [1, 2], "x": [5, 6]}), on="id")

    check(code, orders)
