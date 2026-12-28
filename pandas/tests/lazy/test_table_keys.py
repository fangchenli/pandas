"""
Group keys that come from one joined table are numbered on that table
(``physical/join/table_keys.py``).
"""

import datetime

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col

pytest.importorskip("pyarrow")

from pandas.lazy.physical.join import table_keys


@pytest.fixture
def numbered(monkeypatch):
    """The keys that were numbered, of small tables too."""
    monkeypatch.setattr(table_keys, "_MIN_ROWS", 10)
    found = []
    joined = table_keys.keys_of_joined_rows

    def noted(*args):
        columns, keys = joined(*args)
        if keys is not None:
            found.append(keys.names)
        return columns, keys

    monkeypatch.setattr(table_keys, "keys_of_joined_rows", noted)
    return found


def _tables(backend=None, n=20_000):
    rng = np.random.default_rng(0)
    sales = pd.DataFrame(
        {
            "customer": rng.integers(0, 300, n),
            "day": rng.integers(0, 50, n),
            "price": rng.integers(0, 100, n) / 4,
            "shop": rng.integers(0, 3, n),
        }
    )
    customers = pd.DataFrame(
        {
            "ck": np.arange(300),
            "name": [f"n{i % 40}" for i in range(300)],
            "city": [None if i % 11 == 0 else f"c{i % 9}" for i in range(300)],
            "age": np.where(np.arange(300) % 13 == 0, np.nan, np.arange(300) % 5),
            "id": [f"id{i}" for i in range(300)],
        }
    )
    days = pd.DataFrame(
        {"dk": np.arange(50), "date": pd.date_range("2020-01-20", periods=50)}
    )
    tables = [sales, customers, days]
    if backend is not None:
        tables = [t.convert_dtypes(dtype_backend=backend) for t in tables]
    return [t.lazy() for t in tables]


def _joined(tables):
    sales, customers, days = tables
    return sales.join(customers, left_on="customer", right_on="ck").join(
        days, left_on="day", right_on="dk"
    )


def _check(query):
    result = query.collect()
    fresh = type(query)(query._plan, query._schema)
    expected = fresh.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(result, expected, check_dtype=False)
    return result


KEYS = {
    "texts": ["name", "city"],
    "unique": ["id", "name", "city"],
    "missing as a group": [
        col("city").fill_null("").alias("filled"),
        col("city").is_null().alias("none"),
        "name",
    ],
    "numbers": ["age", (col("age") * 2).alias("twice")],
    "two tables": [
        "name",
        col("name").str.upper().alias("upper"),
        col("date").dt.year.alias("year"),
        col("date").dt.month.alias("month"),
    ],
    "with others": ["shop", "name", "city", (col("shop") + col("age")).alias("both")],
}


@pytest.mark.parametrize("morsels", [True, False])
@pytest.mark.parametrize("backend", [None, "pyarrow", "numpy_nullable"])
@pytest.mark.parametrize("keys", KEYS)
def test_same_groups(numbered, keys, backend, morsels):
    exprs = [col(k) if isinstance(k, str) else k for k in KEYS[keys]]
    names = [k if isinstance(k, str) else k._ir.name for k in KEYS[keys]]
    query = (
        _joined(_tables(backend))
        .select(*exprs, (col("price") * 2).alias("double"), "price")
        .group_by(*names)
        .agg(
            col("double").sum().alias("total"),
            col("price").count().alias("n"),
            col("price").first().alias("first"),
        )
    )
    with pd.option_context("compute.lazy.morsel_pipelines", morsels):
        result = _check(query)
    assert len(result)
    if keys == "numbers" and backend is not None:
        # (an Arrow float may hold both NaN and missing values)
        return
    assert len(numbered) == (2 if keys == "two tables" else 1)


def test_filter_and_top_rows_of_the_groups(numbered):
    totals = (
        _joined(_tables())
        .select(
            "name", col("city").fill_null("?").alias("city"), col("price").alias("p")
        )
        .group_by("name", "city")
        .agg(col("p").sum().alias("total"), col("p").count().alias("n"))
    )
    _check(totals.filter(col("total") > 600))
    _check(totals.sort("city", "name").head(5))
    _check(totals.sort("total", "name", "city", descending=True).head(5))
    _check(totals.select("total", "n"))
    assert len(numbered) == 4


def test_groups_joined_again(numbered):
    tables = _tables()

    def totals(name):
        return (
            _joined(tables)
            .select("id", col("city").is_null().alias("none"), "price", "shop")
            .group_by("id", "none", "shop")
            .agg(
                col("price").sum().alias(name), col("price").count().alias(f"n_{name}")
            )
        )

    query = totals("a").join(totals("b"), on=["id", "none", "shop"]).sort("id", "shop")
    for concurrent in (True, False):
        with pd.option_context("compute.lazy.concurrent_pipelines", concurrent):
            fresh = type(query)(query._plan, query._schema)
            _check(fresh)
    assert numbered


def test_few_joined_rows_are_not_numbered(numbered):
    sales, customers, days = _tables()
    query = (
        _joined([sales.filter(col("price") == 1), customers, days])
        .select("name", col("city").fill_null("").alias("city"), "price")
        .group_by("name", "city")
        .agg(col("price").sum().alias("total"), col("price").count().alias("n"))
    )
    _check(query)
    assert not numbered


def test_numbered_rows():
    def numbers(columns, n):
        """The first row with the same values, for each row."""
        found = table_keys.numbered_rows(columns, n)
        if found is None:
            return None
        of_row, firsts = found
        assert set(of_row) - {-1} == set(range(len(firsts)))
        return np.where(of_row < 0, -1, firsts[of_row])

    texts = pd.array(["a", "b", None, "a", "b"], dtype="str")._pa_array
    others = np.array([1.0, 2.0, 1.0, 1.0, np.nan])
    assert numbers([texts, others], 5).tolist() == [0, 1, -1, 0, -1]
    assert numbers([np.array([3, 3, 1])], 3).tolist() == [0, 0, 2]
    assert numbers([np.array(["x", 1], dtype=object)], 2) is None
    day = datetime.date(2020, 1, 1)
    dates = np.array([day, None, day, day.replace(year=2021)], dtype=object)
    assert numbers([dates], 4).tolist() == [0, -1, 0, 3]
    times = np.array([datetime.datetime(2020, 1, 1)], dtype=object)
    assert numbers([times], 1) is None


@pytest.fixture
def with_dates():
    """The tables with a column of Python dates, one of them missing."""
    sales, customers, _ = _tables()
    dates = [datetime.date(2020, 1, 20 + i % 5) for i in range(50)]
    dates[7] = None
    days = pd.DataFrame({"dk": np.arange(50), "date": pd.Series(dates, dtype=object)})
    return [sales, customers, days.lazy()]


@pytest.mark.parametrize("keys", [["date"], ["shop", "date"], ["name", "date", "id"]])
def test_python_dates(numbered, with_dates, keys):
    query = (
        _joined(with_dates)
        .select(*keys, (col("price") * 2).alias("double"))
        .group_by(*keys)
        .agg(col("double").sum().alias("total"), col("double").count().alias("n"))
    )
    result = _check(query)
    assert result["date"].map(type).eq(datetime.date).all()
    assert ("date",) in numbered


@pytest.mark.parametrize("backend", [None, "pyarrow", "numpy_nullable"])
def test_keys_of_the_kept_groups_only(numbered, backend, monkeypatch):
    # a condition on the aggregates runs before the keys are taken
    taken = []
    at = table_keys.TableKeys.at
    monkeypatch.setattr(
        table_keys.TableKeys,
        "at",
        lambda self, rows: taken.append(len(rows)) or at(self, rows),
    )
    groups = (
        _joined(_tables(backend))
        .select("id", col("city").is_null().alias("none"), "shop", "price")
        .group_by("id", "none", "shop")
    )
    # (a key that is counted may be numbered all the same)
    for counted in ("price", "none", "id"):
        totals = groups.agg(col(counted).count().alias("n"))
        kept = _check(totals.filter(col("n") > 30))
        assert taken.pop() == len(kept) > 0
        assert taken == []
        assert numbered.pop() == ("id", "none")
        # with other conditions, and read twice
        _check(totals.filter((col("n") > 30) & (col("shop") == 1)))
        several = totals.filter(col("n") > 25)
        _check(
            several.join(several.select("id").distinct(), on="id").sort("id", "shop")
        )
        _check(totals.filter(col("n") > 30).select("id"))
        _check(totals.filter(col("n") > 10**6))
        taken.clear()
        numbered.clear()


FILLED = [
    "id",
    col("city").fill_null("").alias("filled"),
    col("city").is_null().alias("none"),
    (col("age").fill_null(0)).alias("age"),
    "shop",
]


@pytest.fixture
def compared(monkeypatch):
    """The columns that were looked at for equal rows."""
    found = []
    different = table_keys._has_different_rows
    monkeypatch.setattr(table_keys, "_DIFFERENT", {})
    monkeypatch.setattr(
        table_keys,
        "_has_different_rows",
        lambda arr: found.append(different(arr)) or found[-1],
    )
    return found


def _filled_totals(tables):
    return (
        _joined(tables)
        .select(*FILLED, "price")
        .group_by("id", "filled", "none", "age", "shop")
        .agg(col("price").sum().alias("total"), col("price").first().alias("first"))
    )


@pytest.mark.parametrize("backend", [None, "pyarrow", "numpy_nullable"])
def test_row_of_a_table_with_a_unique_key(numbered, compared, backend, monkeypatch):
    # no key is compared or computed for all rows of the table
    combined = []
    monkeypatch.setattr(table_keys, "numbered_rows", lambda *a: combined.append(a))
    totals = _filled_totals(_tables(backend))
    assert len(_check(totals)) == 900
    _check(totals.filter(col("filled") == "c3"))
    _check(totals.filter(col("total") > 300).select("filled", "total"))
    _check(totals.join(totals.select("id").distinct(), on="id"))
    assert numbered and compared[0]
    assert not combined
    assert len(compared) < len(numbered)


@pytest.mark.parametrize("backend", [None, "pyarrow"])
def test_nearly_unique_key(numbered, compared, backend, monkeypatch):
    monkeypatch.setattr(table_keys, "_SAMPLE", 7)
    sales, customers, days = _tables(backend)
    frame = customers.collect()
    for change in ("equal", "missing"):
        frame.loc[5, "id"] = "id6" if change == "equal" else None
        frame.loc[5, ["city", "age"]] = frame.loc[6, ["city", "age"]].to_numpy()
        result = _check(_filled_totals([sales, frame.lazy(), days]))
        assert len(result) == 897
    assert not any(compared)
    assert len(numbered) == 2


def test_key_computed_when_read(numbered, compared, monkeypatch):
    computed = []
    at_rows = table_keys._computed_at_rows

    def noted(levels, name, *args):
        compute = at_rows(levels, name, *args)
        return lambda rows: computed.append((name, len(rows))) or compute(rows)

    monkeypatch.setattr(table_keys, "_computed_at_rows", noted)
    totals = _filled_totals(_tables())
    _check(totals.filter(col("shop") == 1).select("id", "none", "total", "first"))
    assert computed == [("none", 300)]


def test_different_rows_of_a_column(compared):
    texts = pd.array([f"t{i}" for i in range(2_500)], dtype="str")._pa_array
    pieces = pytest.importorskip("pyarrow").chunked_array(
        [*texts.slice(0, 1200).chunks, *texts.slice(1200).chunks]
    )
    for arr in (texts, texts, pieces, pieces, texts.slice(3)):
        assert table_keys._all_different(arr)
    assert compared == [True] * 3
    assert not table_keys._all_different(
        pytest.importorskip("pyarrow").chunked_array([*texts.chunks, *texts.chunks])
    )
    # (a NumPy column may change)
    numbers = np.arange(5_000)
    assert table_keys._all_different(numbers)
    numbers[17] = 18
    assert not table_keys._all_different(numbers)


def test_counted_key_that_follows_from_another():
    # The join handed the column over as a key alone, and it was not found
    rows = pd.DataFrame({"k": [1, 2, 2, 3]})
    one, two = (
        pd.DataFrame({"i": [1, 2, 3], name: ["a", "b", "b"]}) for name in ("one", "two")
    )
    query = (
        rows.lazy()
        .join(one.lazy(), left_on="k", right_on="i")
        .join(two.lazy(), left_on="k", right_on="i", suffix=("", "_2"))
        .group_by("k", "one", "two")
        .agg(col("one").count().alias("n"))
    )
    assert query.collect()["n"].tolist() == [1, 2, 1]
