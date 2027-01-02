"""``check(function, tables)``: every line without a plan, or a right query."""

from decimal import Decimal

import numpy as np
import pytest

import pandas as pd
from pandas import (
    DataFrame,
    Series,
)
from pandas.lazy import scan
from pandas.lazy.capture import (
    capture,
    check,
)
from pandas.lazy.capture.compared import differences


@pytest.fixture
def orders():
    return DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "city": ["Oslo", "Rome", "Oslo", "Bern", "Rome", "Oslo"],
            "price": [2.0, 5.0, np.nan, 1.0, 9.0, 4.0],
        }
    )


def problems(func, *args, **kwargs):
    """``{line: reason}``, the line counted from the ``def``."""
    report = check(func, *args, **kwargs)
    first = func.__code__.co_firstlineno
    assert {problem.file for problem in report.problems} <= {__file__}
    return {problem.line - first: problem.reason for problem in report.problems}


def _ready(orders, least=0):
    big = orders[orders["price"] > least]
    return big.groupby("city")["price"].sum()


def test_ready(orders, tmp_path):
    report = check(_ready, orders, least=1)
    assert report.ok
    assert not report.problems and not report.differences and not report.unseen
    assert set(report.seconds) == {"pandas", "one query"}
    text = str(report)
    assert text.startswith("_ready: ready, the query gives what pandas gives")
    assert "columns: city (str), price (float64)" in text
    want = capture(_ready, orders, least=1).collect()
    pd.testing.assert_frame_equal(report.query.collect(), want)

    path = str(tmp_path / "orders.parquet")
    orders.to_parquet(path, index=False)
    assert check(_ready, scan(path), least=1).ok
    assert check(_ready, orders=orders).ok


def _many(orders, path):
    df = orders.copy()
    print(f"{len(df)} rows")
    df["text"] = df["price"].map(lambda p: f"{p:.1f}")
    if df["price"].max() > 3:
        df = df.assign(big=df["price"] > 3)
    df["next"] = df["price"].ewm(span=2).mean()
    df["both"] = df["next"] + df["price"]
    df.to_csv(path)
    return df[["id", "big", "next", "both"]]


def test_every_line(orders, tmp_path, capsys):
    path = tmp_path / "out.csv"
    before = orders.copy()
    report = check(_many, orders, path)
    first = _many.__code__.co_firstlineno
    assert [p.line - first for p in report.problems] == [2, 3, 4, 6, 8]
    assert not report.ok
    assert capsys.readouterr().out == "6 rows\n"  # (once)
    assert path.exists()
    pd.testing.assert_frame_equal(orders, before)
    fixes = [problem.fix for problem in report.problems]
    assert fixes[0] == "leave it out"
    assert "argument" in fixes[2]
    assert "sink_parquet" in fixes[4]
    text = str(report)
    assert text.startswith("_many: 5 lines to change")
    assert 'if df["price"].max() > 3:' in text
    # capture stops at the first
    with pytest.raises(Exception, match="format"):
        capture(_many, orders, path)


def test_a_value_that_nothing_uses(orders):
    def code(orders):
        orders.describe(include="all")
        orders.sample(2)
        return orders

    report = check(code, orders)
    assert [p.fix for p in report.problems] == [
        "leave it out: nothing uses its value"
    ] * 2


def test_loops(orders):
    def code(orders):
        parts = []
        for city in ["Oslo", "Rome", "Bern"]:
            if city == "Rome":
                continue
            part = orders[orders["city"] == city]
            parts.append(part)
        for i in range(10):
            if i == 2:
                break
        else:
            raise AssertionError
        n = 0
        while n < 3:
            n += 1
        return pd.concat(parts).assign(n=n, i=i)

    assert check(code, orders).ok


def test_loops_over_rows(orders):
    def code(orders):
        seen = []
        for city, part in orders.groupby("city"):
            seen.append(part["price"].ewm(span=2).mean().sum())
        total = 0
        for row in orders.itertuples():
            total += row.id
        orders["total"] = total
        return orders

    found = problems(code, orders)
    assert {2, 5} <= set(found) <= {2, 3, 5}


def test_return_in_a_loop(orders):
    def code(orders):
        for city in ["Lima", "Rome"]:
            if city == "Rome":
                return orders[orders["city"] == city]

    assert check(code, orders).ok


def test_the_rest_of_the_line_goes_on(orders):
    """What eager pandas made has the rows that the plan has, and labels."""

    def code(orders):
        sums = orders.groupby("city")["price"].sum().ewm(span=2).mean()
        high = sums[sums > 1]
        top = orders["price"].ewm(span=2).mean().max()
        by = orders.pivot_table(index="city", columns="id", values="price")
        by = by.reset_index()
        return high.reset_index().assign(top=top)

    assert list(problems(code, orders)) == [1, 3, 4]


def test_tables_from_outside(orders):
    cities = DataFrame({"city": ["Oslo"], "country": ["Norway"]})

    def code(orders):
        out = orders.merge(cities, on="city")
        out["price"] = out["price"].ewm(span=2).mean()
        return out

    found = problems(code, orders)
    assert list(found) == [1, 2]
    assert "'cities' is from outside" in found[1]


def test_columns_that_the_values_name(orders):
    def code(orders):
        return orders.pivot_table(index="id", columns="city", values="price")

    assert "column_values" in problems(code, orders)[1]
    values = {"city": ["Bern", "Oslo", "Rome"]}
    assert check(code, orders, column_values=values).ok


def _adds(df):
    return df.assign(price=df["price"].ewm(span=2).mean())


def test_in_a_helper(orders):
    report = check(lambda orders: _adds(orders), orders)
    (problem,) = report.problems
    assert problem.line == _adds.__code__.co_firstlineno + 1

    def code(orders):
        df = _adds(orders)
        return df[df["price"] > df["price"].max()]

    (problem, *_) = check(code, orders).problems
    assert problem.line == _adds.__code__.co_firstlineno + 1


def test_functions_without_statements(orders):
    assert check(lambda orders: orders.head(2), orders).ok
    report = check(lambda orders: orders.skew(numeric_only=True).to_frame(), orders)
    assert len(report.problems) == 1
    assert "There may be more" in str(report)


def test_pandas_as_an_argument(orders):
    def code(pandas, orders, *, other):
        return pandas.concat([orders, other.DataFrame({"id": [7]})])

    assert check(code, pd, orders, other=pd).ok


def test_rows_in_another_order(orders, monkeypatch):
    from pandas.lazy.capture import checking

    turned = lambda query: query.collect()[::-1]
    monkeypatch.setattr(checking, "_collected", turned)
    report = check(_ready, orders)
    assert report.ok
    assert "another order" in str(report)


def test_what_eager_pandas_raises(orders):
    def code(orders):
        return orders["missing"]

    with pytest.raises(KeyError, match="missing"):
        check(code, orders)
    with pytest.raises(TypeError, match="argument"):
        check(code, orders, orders)


def test_in_a_try(orders):
    """The ``try`` of the caller has nothing to do with the function."""

    def code(orders):
        orders["id"] = orders["id"].astype("int32")
        return orders

    try:
        report = check(code, orders)
    except ValueError:
        report = None
    assert report.ok


def test_several_results(orders):
    def code(orders):
        by = orders.groupby("city")["price"]
        return {"sums": by.sum(), "means": by.mean(), "rows": orders}

    report = check(code, orders)
    assert report.ok
    assert "sums: " in str(report) and "rows: " in str(report)
    assert check(lambda orders: orders["price"].sum(), orders).ok
    assert check(lambda o: {"n": o["id"].max(), "s": o["price"].sum()}, orders).ok

    def nothing(orders):
        orders["x"] = 1

    (reason,) = problems(nothing, orders).values()
    assert "has to return" in reason


def test_import_in_the_function(orders):
    def code(orders):
        import numpy as np

        import pandas as pd
        from pandas import concat

        out = concat([orders, pd.DataFrame({"id": [7]})])
        return out.assign(big=np.where(out["price"] > 2, "yes", "no"))

    assert check(code, orders).ok


def test_rank_by_order_and_match(orders):
    def code(orders):
        orders["r"] = (orders["id"] % 3).rank(method="first", ascending=False)
        orders["g"] = orders.groupby("city")["price"].rank(method="first")
        orders["m"] = orders["city"].str.match("O|B.r")
        return orders

    assert check(code, orders).ok


@pytest.mark.parametrize("ascending", [True, False])
@pytest.mark.parametrize("pct", [True, False])
@pytest.mark.parametrize("by", [None, "k"])
def test_rank_first(ascending, pct, by):
    rng = np.random.default_rng(1)
    keys = np.where(rng.random(200) < 0.1, np.nan, rng.integers(0, 4, 200))
    values = np.where(rng.random(200) < 0.1, np.nan, rng.integers(0, 6, 200))
    df = DataFrame({"k": keys, "v": values})

    def code(df):
        given = df["v"] if by is None else df.groupby(by)["v"]
        df["r"] = given.rank(method="first", ascending=ascending, pct=pct)
        return df

    pd.testing.assert_frame_equal(capture(code, df).collect(), code(df.copy()))


@pytest.mark.parametrize("pattern", ["a", "a|b", "^b", "abc$", ".*c", "[ab]b", "\n"])
def test_match(pattern):
    df = DataFrame({"t": ["abc", "xabc", "", None, "b", "ab\nc", "\nabc", "Abc"]})

    def code(df):
        return df.assign(m=df["t"].str.match(pattern))

    pd.testing.assert_frame_equal(capture(code, df).collect(), code(df))


def test_differences():
    want = DataFrame({"a": [1, 2, 3], "b": ["x", None, "z"]})
    assert differences(want, want.copy()) == []
    assert differences(want, want.rename(columns={"b": "c"})) == [
        "columns ['a', 'c'], and in pandas ['a', 'b']"
    ]
    assert differences(want, want.head(2)) == ["2 rows, and in pandas 3"]
    (text,) = differences(want, want.assign(b=["x", "y", "z"]))
    assert text.startswith("b: 1 of 3 values, such as 'y' in row 1")
    assert len(differences(want, want[::-1])) == 2
    assert differences(want, want[::-1], in_order=False) == []
    # a value that the sample lacks
    assert differences(want, want.assign(c=0, d=None)) == []
    assert differences(want, want.assign(c=0, d=1)) != []
    assert differences([want, want], [want, want.head(1)]) == [
        "result 2: 1 rows, and in pandas 3"
    ]


@pytest.mark.parametrize(
    "want, have",
    [
        ([0.1 + 0.2, 1e300, np.inf], [0.3, 1e300, np.inf]),
        ([1, 2], [1.0, 2.0]),
        ([Decimal("1.50"), None], [1.5, np.nan]),
        (pd.Categorical(["a", None]), ["a", None]),
        ([True, False], pd.array([True, False], dtype="boolean")),
        (pd.to_datetime(["2020-01-01", None]), [pd.Timestamp("2020-01-01"), pd.NaT]),
        ([], []),
    ],
)
def test_alike(want, have):
    have = DataFrame({"value": have})
    assert differences(Series(want), have) == []
    if len(have):
        assert differences(Series(want)[::-1], have) != []


def test_labels_and_totals():
    want = Series([1.0, 2.0], index=pd.Index(["x", "y"], name="k"), name="v")
    have = DataFrame({"k": ["x", "y"], "v": [1.0, 2.0]})
    assert differences(want, have) == []
    assert differences(want.rename_axis("other"), have) != []
    assert differences(3.0, DataFrame({"value": [3.0]})) == []
    totals = DataFrame({"n": [1], "m": [2.0]})
    assert differences({"n": 1, "m": 2.0}, totals) == []
    assert differences({"n": 1, "m": 3.0}, totals) != []
