"""Join keys read in the memory of their column, and joins of two tables alone."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
)
from pandas.lazy.engine.morsel import (
    jointree,
    table_pipeline,
)

pa = pytest.importorskip("pyarrow")

# (needs pyarrow)
from pandas._libs.lazy_fused_agg import float_total
from pandas._libs.lazy_morsel import (
    StoredKeys,
    StoredWords,
)

from pandas.lazy.backends.join_keys import (
    has_match,
    stored_keys,
    stored_words,
)
from pandas.lazy.engine.morsel.key_lookup import Lookup

MISSING, NOWHERE = 900, 901


def _expected(values):
    """The key of each value; None is a missing one."""
    out = []
    for value in values:
        if value is None or value != value:
            out.append(MISSING)
        elif value != int(value) or abs(value) >= 2**53 or value == MISSING:
            out.append(NOWHERE)
        else:
            out.append(int(value))
    return out


def _loaded(keys, sel=None, lo=0, n=None):
    n = len(keys) - lo if n is None else n
    out = np.empty(n, dtype=np.int64)
    keys.load(sel, lo, n, out)
    return out.tolist()


@pytest.mark.parametrize("n", [0, 1, 63, 64, 65, 200])
@pytest.mark.parametrize(
    "special",
    [[], [np.nan], [-0.0], [0.5], [2.0**31, -(2.0**31) - 1], [2.0**53, 1e300]],
)
def test_floats(n, special):
    values = np.arange(n) - 20.0
    for i, value in enumerate(special):
        values[i * 7 : i * 7 + 1] = value
    keys = stored_keys(values, MISSING, NOWHERE)
    assert len(keys) == n
    assert _loaded(keys) == _expected(values.tolist())
    if n > 5:
        rows = np.array([5, 0, 3, n - 1], dtype=np.intp)
        assert _loaded(keys, rows, 0, 4) == _expected(values[rows].tolist())
        assert _loaded(keys, None, 2, 3) == _expected(values[2:5].tolist())


@pytest.mark.parametrize("typ", ["float64", "int64", "int32"])
def test_pieces_of_an_arrow_column(typ):
    values = [None if i % 5 == 0 else i - 30 for i in range(170)]
    whole = pa.array(values, type=pa.type_for_alias(typ))
    pieces = [whole.slice(0, 3), whole.slice(3, 0), whole.slice(3, 90), whole.slice(93)]
    keys = stored_keys(pa.chunked_array(pieces), MISSING, NOWHERE)
    assert _loaded(keys) == _expected(values)
    rows = np.random.default_rng(0).permutation(170).astype(np.intp)
    assert _loaded(keys, rows, 0, 170) == _expected([values[i] for i in rows])


def test_rows_outside():
    keys = StoredKeys([(np.arange(5.0), None, 0)], MISSING, NOWHERE)
    out = np.empty(5, dtype=np.int64)
    marks = np.zeros(5, dtype=np.uint8)
    for sel, lo in ((None, 1), (np.array([0, 1, 2, 3, 5]), 0)):
        with pytest.raises(IndexError, match="no such row"):
            keys.load(sel, lo, 5, out)
    with pytest.raises(IndexError, match="no such rows"):
        keys.mark(0, 6, 0, marks)
    with pytest.raises(IndexError, match="no such rows"):
        keys.marked(0, 5, 0, marks, marks[:4])
    with pytest.raises(ValueError, match="fewer"):
        keys.load(None, 0, 5, out[:3])
    with pytest.raises(ValueError, match="fewer bits"):
        StoredKeys([(np.arange(9.0), np.zeros(1, np.uint8), 0)], MISSING, NOWHERE)


def _keys(rng, n):
    """A key column of some type, and its values."""
    ints = rng.integers(-3, int(rng.integers(1, 40)), n)
    ints = ints + int(rng.choice([0, 0, 2**40, 2**53 - 30, 2**62]))
    missing = rng.random(n) < rng.choice([0, 0.2, 1], p=[0.4, 0.5, 0.1])
    kind = rng.choice(["numpy", "float", "int32", "arrow", "arrow float"])
    if kind == "numpy":
        return ints, ints.tolist()
    if kind == "int32":
        ints = (ints % 50).astype(np.int32)
        return ints, ints.tolist()
    if kind == "arrow":
        column = pa.array(ints, mask=missing)
        return column, column.to_pylist()
    floats = ints + rng.choice([0.0, 0.5], n, p=[0.98, 0.02])
    if kind == "float":
        floats[missing] = np.nan
        return floats, [None if x != x else x for x in floats.tolist()]
    column = pa.array(floats, mask=missing)
    if n > 2:
        column = pa.chunked_array([column.slice(0, 2), column.slice(2)])
    return column, column.to_pylist()


@pytest.mark.parametrize("seed", range(60))
@pytest.mark.parametrize("sliced", [True, False])
def test_has_match(seed, sliced, monkeypatch):
    if sliced:
        monkeypatch.setattr("pandas.lazy.backends.numpy.join._SLICED_MIN_ROWS", 0)
    rng = np.random.default_rng(seed)
    left, asked = _keys(rng, int(rng.integers(0, 90)))
    right, there = _keys(rng, int(rng.integers(0, 90)))
    found = has_match(left, right)
    if found is not None:
        assert found.tolist() == [value in set(there) for value in asked]


@pytest.mark.parametrize("seed", range(60))
def test_several_keys_as_one_number(seed):
    rng = np.random.default_rng(seed)
    n, m = rng.integers(1, 1500, 2)
    left, right = ([_keys(rng, rows) for _ in range(3)] for rows in (n, m))
    if seed % 2:  # (tables that have keys in common)
        right = [
            (arr[:m], values[:m]) if len(arr) >= m else (arr, values)
            for arr, values in left
        ]
    found = stored_words([arr for arr, _ in right], [arr for arr, _ in left], {})
    if found is None:
        return
    held, probed = (_loaded(words) for words in found)
    asked = list(zip(*(values for _, values in left), strict=True))
    there = list(zip(*(values for _, values in right), strict=True))
    shorter, longer = (probed, asked), (held, there)
    if len(there) <= len(asked):
        shorter, longer = longer, shorter
    # rows of the shorter table all have a number, equal ones for equal keys only
    number = dict(zip(shorter[1], shorter[0], strict=True))
    assert min(shorter[0]) >= 0
    assert len(set(number.values())) == len(number)
    assert [number[keys] for keys in shorter[1]] == shorter[0]
    for keys, word in zip(longer[1], longer[0], strict=True):
        assert word == number.get(keys, word)
        assert (word in number.values()) == (keys in number)


def test_numbers_that_do_not_fit():
    wide = np.array([0, 2**40])
    assert stored_words([wide, wide], [wide, wide], {}) is None
    half = np.array([0.5, 1.0])
    assert stored_words([half, half], [half, half], {}) is None
    words = StoredWords([], 0, 0)
    words.add(stored_keys(np.arange(4.0), 9, 10), 0, 4)
    with pytest.raises(ValueError, match="different lengths"):
        words.add(stored_keys(np.arange(3.0), 9, 10), 0, 3)
    with pytest.raises(ValueError, match="no values"):
        words.add(stored_keys(np.arange(4.0), 9, 10), 0, 0)
    for _ in range(7):
        words.add(stored_keys(np.arange(4.0), 9, 10), 0, 4)
    with pytest.raises(ValueError, match="too many"):
        words.add(stored_keys(np.arange(4.0), 9, 10), 0, 4)
    with pytest.raises(IndexError, match="no such row"):
        _loaded(words, None, 1, 4)


@pytest.mark.parametrize("factor", [1, 2**45 + 1])
def test_lookup_of_keys_that_repeat(factor):
    rng = np.random.default_rng(0)
    keys = rng.integers(0, 40, 500) * factor
    asked = rng.integers(0, 90, 300) * factor
    for held in (keys, keys[:0]):
        found = Lookup.any_of(held).matches(asked)[0]
        assert found.tolist() == np.flatnonzero(np.isin(asked, held)).tolist()


@pytest.mark.parametrize("offset", [0, 3, 8, 13])
def test_float_total(offset):
    rng = np.random.default_rng(offset)
    for n in (0, 1, 7, 8, 9, 100):
        values = rng.integers(-9, 9, n + offset).astype(float)
        values[rng.random(n + offset) < 0.2] = np.nan
        for share in (0, 0.2, 1):
            valid = rng.random(n + offset) >= share
            there = valid[offset:] & ~np.isnan(values[offset:])
            bits = np.packbits(valid, bitorder="little")
            total, count = float_total(values[offset:], bits, offset)
            assert (total, count) == (values[offset:][there].sum(), there.sum())
        total, count = float_total(values, None, 0)
        assert (total, count) == (np.nansum(values), np.sum(~np.isnan(values)))
    both = np.array([np.inf, 1.0, -np.inf])
    assert np.isnan(float_total(both, None, 0)[0])
    with pytest.raises(ValueError, match="fewer bits"):
        float_total(np.ones(9), np.zeros(1, np.uint8), 0)


# --------------------------------------------------------------------------
# Joins
# --------------------------------------------------------------------------


@pytest.fixture
def low_gates(monkeypatch):
    monkeypatch.setattr(jointree, "_MIN_ROWS", 0)
    monkeypatch.setattr(jointree, "_LONE_MAX_BUILD", 1e9)
    monkeypatch.setattr(table_pipeline, "get_morsel_size", lambda: 7)


@pytest.fixture
def ran(monkeypatch):
    """Whether each chain of joins ran in morsels."""
    from pandas.lazy import engine_entry

    seen = []
    run = engine_entry.run_chain

    def noted(*args, **kwargs):
        found = run(*args, **kwargs)
        seen.append(found is not None)
        return found

    monkeypatch.setattr(engine_entry, "run_chain", noted)
    return seen


STORAGES = ["numpy", "Int64", "pyarrow"]


def _tables(storage, n=300, seed=0, held="int64"):
    rng = np.random.default_rng(seed)
    sales = pd.DataFrame(
        {
            "day": rng.integers(0, 30, n) + 0.0,
            "item": rng.integers(0, 12, n),
            "price": rng.integers(0, 50, n) / 4,
            "shop": rng.choice(["a", "b", "c"], n),
        }
    )
    sales.loc[rng.random(n) < 0.1, "day"] = np.nan
    sales.loc[rng.random(n) < 0.1, "price"] = np.nan
    days = pd.DataFrame({"date": rng.permutation(40)[:25], "year": 2000})
    days["year"] += days["date"] % 3
    days["date"] = days["date"].astype(held)
    if storage != "numpy":
        backend = "pyarrow" if storage == "pyarrow" else "numpy_nullable"
        sales = sales.convert_dtypes(dtype_backend=backend)
        days = days.convert_dtypes(dtype_backend=backend)
    return sales, days


def _check(query, **kwargs):
    fresh = type(query)(query._plan, query._schema)
    expected = fresh.collect(optimize=False, use_physical_planner=False)
    result = query.collect()
    tm.assert_frame_equal(result, expected, **kwargs)
    return result


@pytest.mark.parametrize("held", ["int64", "float64"])
@pytest.mark.parametrize("storage", STORAGES)
def test_one_join_in_the_order_of_the_rows(storage, held, low_gates, ran):
    sales, days = _tables(storage, held=held)
    joined = sales.lazy().join(days.lazy(), left_on="day", right_on="date")
    _check(joined)
    assert ran == [storage != "numpy"]  # (NumPy columns are gathered whole)
    del ran[:]
    _check(joined.filter(col("year") > 2000).select("shop", "price"))
    _check(joined.select("shop", (col("price") * 2).alias("twice")))
    assert all(ran)


@pytest.mark.parametrize("storage", STORAGES)
def test_missing_keys_match(storage, low_gates, ran):
    sales, days = _tables(storage)
    days = days.assign(date=days["date"].mask(days["date"] == days["date"].max()))
    joined = sales.lazy().join(days.lazy(), left_on="day", right_on="date")
    assert _check(joined.select("shop", "year"))["shop"].count() > 200
    assert ran == [True]


@pytest.mark.parametrize("compiled", [True, False])
@pytest.mark.parametrize("missing", [0, 0.1])
@pytest.mark.parametrize("types", [("int64", "int64"), ("int32", "int64")])
def test_arrow_integers_of_several_tables(types, missing, compiled, ran, monkeypatch):
    # one key and a pair of keys, looked up from a column in pieces
    monkeypatch.setattr(jointree, "_MIN_ROWS", 0)
    monkeypatch.setattr(table_pipeline, "get_morsel_size", lambda: 11)
    monkeypatch.setattr(table_pipeline, "_COMPILED_MORSELS", compiled)
    rng = np.random.default_rng(3)

    def keys(values, share):
        mask = rng.random(len(values)) < share
        chunks = np.array_split(np.arange(len(values)), 4)
        return pd.Series(
            pd.arrays.ArrowExtensionArray(
                pa.chunked_array(
                    [
                        pa.array(values[rows], pa.int64(), mask=mask[rows])
                        for rows in chunks
                    ]
                )
            )
        )

    n = 400
    sales = pd.DataFrame(
        {
            "item": keys(rng.integers(0, 12, n), missing).astype(
                f"{types[0]}[pyarrow]"
            ),
            "ticket": keys(rng.integers(0, 30, n), missing),
            "price": pd.array(rng.integers(0, 90, n), dtype="int64[pyarrow]"),
        }
    )
    back = pd.DataFrame(
        {
            "r_item": keys(rng.integers(2, 14, 60), missing / 5).astype(
                f"{types[1]}[pyarrow]"
            ),
            "r_ticket": keys(rng.integers(5, 40, 60), missing / 5),
            "n": pd.array(range(60), dtype="int64[pyarrow]"),
        }
    )
    items = pd.DataFrame(
        {"i_item": keys(rng.permutation(20)[:15], missing / 5), "size": range(15)}
    )
    joined = (
        sales.lazy()
        .join(back.lazy(), left_on=["item", "ticket"], right_on=["r_item", "r_ticket"])
        .join(items.lazy(), left_on="item", right_on="i_item")
    )
    _check(joined.select("price", "n", "size"))
    _check(
        joined.group_by("size")
        .agg(col("price").sum().alias("price"), col("n").count().alias("rows"))
        .sort("size")
    )
    assert ran
    assert all(ran)


@pytest.mark.parametrize("storage", STORAGES)
@pytest.mark.parametrize("special", [None, 0.5, 1e300])
@pytest.mark.parametrize("seed", range(6))
def test_several_number_keys(storage, special, seed, low_gates, ran, monkeypatch):
    # sales, those returned, and those bought again by the customer of a return
    monkeypatch.setattr(jointree, "_KEYS_ABOVE_MIN_ROWS", 1)
    monkeypatch.setattr(jointree, "_KEYS_ABOVE_TIMES", 0.2)
    rng = np.random.default_rng(seed)

    def table(prefix, n):
        keys = {k: rng.integers(-2, 9, n) + 0.0 for k in ("item", "ticket", "who")}
        for name in ("ticket", "who"):
            keys[name][rng.random(n) < 0.1] = np.nan
        if special is not None:
            keys["who"][rng.random(n) < 0.05] = special
        out = pd.DataFrame(keys).astype({"item": "int64"})
        out["n"] = rng.integers(0, 50, n)
        if storage != "numpy":
            backend = "pyarrow" if storage == "pyarrow" else "numpy_nullable"
            out = out.convert_dtypes(dtype_backend=backend)
        return out.add_prefix(prefix)

    rows = rng.permutation([400, 90, 60])
    sales, back, again = (
        table(prefix, n) for prefix, n in zip("sba", rows, strict=True)
    )
    keys = ["item", "ticket", "who"]
    joined = (
        sales.lazy()
        .join(
            back.lazy().filter(col("bn") < 35),
            left_on=[f"s{k}" for k in keys],
            right_on=[f"b{k}" for k in keys],
        )
        .join(again.lazy(), left_on=["bwho", "bitem"], right_on=["awho", "aitem"])
        .filter(col("sticket").is_not_null())
    )
    _check(joined.select("sn", "bn", "an"))
    _check(
        joined.group_by("sitem").agg(col("an").sum().alias("n")).sort("sitem"),
    )
    assert ran if special is not None else all(ran)


def test_keys_that_are_no_whole_numbers(low_gates):
    sales, days = _tables("numpy", held="float64")
    for table, name in ((sales, "day"), (days, "date")):
        table.loc[3:9, name] += 0.5
        joined = sales.lazy().join(days.lazy(), left_on="day", right_on="date")
        _check(joined.select("shop", "year"))


def test_large_keys(low_gates):
    # (a float cannot tell these integers apart)
    wide = pd.DataFrame({"a": [2**53 + 1, 2**53, 5, 2**62], "x": range(4)})
    near = pd.DataFrame({"b": [2.0**53, 5.0, np.nan, 2.0**62], "y": range(4)})
    _check(wide.lazy().join(near.lazy(), left_on="a", right_on="b").select("x", "y"))
    _check(near.lazy().join(wide.lazy(), left_on="b", right_on="a").select("x", "y"))


@pytest.mark.parametrize("storage", STORAGES)
@pytest.mark.parametrize("above", ["sum", "group", "sort", "distinct", "join"])
def test_what_reads_the_join(storage, above, low_gates, ran):
    sales, days = _tables(storage)
    joined = sales.lazy().join(days.lazy(), left_on="day", right_on="date")
    if above == "sum":
        joined = joined.agg(col("price").sum().alias("total"))
    elif above == "group":
        joined = joined.group_by("year").agg(col("price").sum().alias("total"))
    elif above == "sort":
        joined = joined.sort("price", "shop", "day")
    elif above == "distinct":
        joined = joined.select("shop", "year").distinct()
    else:
        items = pd.DataFrame({"item": np.arange(3, 9), "size": 1.5})
        joined = joined.join(items.lazy(), on="item")
    _check(joined)
    assert ran


def test_result_of_joins_is_no_view(low_gates):
    # every row stays: a column may be handed on, but not the caller's
    sales, days = _tables("numpy")
    sales["day"] = sales["item"]
    days = pd.DataFrame({"date": np.arange(12), "year": np.arange(12)})
    items = pd.DataFrame({"i": np.arange(12), "size": 1.5})
    before = sales.copy()
    query = sales.lazy().join(days.lazy(), left_on="day", right_on="date")
    query = query.join(items.lazy(), left_on="item", right_on="i")
    result = _check(query)
    for name in ("price", "item"):
        assert not np.shares_memory(result[name].to_numpy(), sales[name].to_numpy())
        result[name].array[:] = 0
    tm.assert_frame_equal(sales, before)


# --------------------------------------------------------------------------
# Aggregates without keys above a join
# --------------------------------------------------------------------------

_ALL = {
    "total": col("price").sum(),
    "rows": col("price").count(),
    "mean": col("price").mean(),
    "low": col("price").min(),
    "high": col("shop").max(),
    "items": col("item").sum(),
    "of_items": col("item").mean(),
}


@pytest.mark.parametrize("storage", STORAGES)
@pytest.mark.parametrize("names", [["total", "rows", "mean"], list(_ALL), ["high"]])
@pytest.mark.parametrize("rows", ["all", "none", "missing"])
def test_totals_above_a_join(storage, names, rows, low_gates):
    sales, days = _tables(storage)
    if rows == "none":
        days = days.iloc[:0]
    elif rows == "missing":
        sales["price"] = sales["price"].mask(sales["price"].notna())
    joined = sales.lazy().join(days.lazy(), left_on="day", right_on="date")
    more = joined.join(joined.select("item").distinct(), on="item")
    for query in (joined, more):
        # (eager pandas has floats for the largest of no text)
        _check(
            query.agg(*(_ALL[name].alias(name) for name in names)),
            check_dtype=rows != "none",
        )


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
@pytest.mark.parametrize("storage", ["numpy", "pyarrow"])
def test_a_total_that_is_no_number(storage, low_gates):
    sales, days = _tables(storage)
    sales.loc[[4, 90], "price"] = [np.inf, -np.inf]
    joined = sales.lazy().join(days.lazy(), left_on="day", right_on="date")
    sums = [col("price").sum().alias("s"), col("price").mean().alias("m")]
    _check(joined.agg(*sums))
    _check(concat([joined, joined.filter(col("year") > 2000)]).agg(*sums))


@pytest.mark.parametrize("function", ["n_unique", "std", "median", "first"])
def test_other_aggregates_above_a_join(function, low_gates):
    sales, days = _tables("numpy")
    joined = sales.lazy().join(days.lazy(), left_on="day", right_on="date")
    price = col("price")
    _check(joined.agg(getattr(price, function)().alias("x"), price.sum().alias("s")))


@pytest.mark.parametrize("dtype", ["int64", "int32", "float64"])
@pytest.mark.parametrize("sizes", [[500], [3, 64, 200, 129]], ids=str)
@pytest.mark.parametrize("part", [0, 0.05, 0.9, 1])
def test_missing_ones_by_64_rows(dtype, sizes, part):
    rng = np.random.default_rng(5)
    values, pieces = [], []
    for skipped, size in enumerate(sizes, start=3):
        numbers = rng.integers(890, 910, size + skipped).astype(dtype)
        array = pa.array(numbers, mask=rng.random(len(numbers)) < part)
        pieces.append(array.slice(skipped))
        values += pieces[-1].to_pylist()
    keys = stored_keys(pa.chunked_array(pieces), MISSING, NOWHERE)
    expected = _expected(values)
    assert _loaded(keys) == expected
    for lo, n in [(1, 63), (5, 64), (7, 130), (66, 5), (2, len(values) - 2)]:
        assert _loaded(keys, lo=lo, n=n) == expected[lo : lo + n]
    rows = np.flatnonzero(rng.random(len(values)) < 0.5)
    assert _loaded(keys, sel=rows, n=len(rows)) == [expected[row] for row in rows]


@pytest.mark.parametrize("held", [[], [None], [0], [97, None]])
@pytest.mark.parametrize("chunk", [101, 4096, 10_000])
@pytest.mark.parametrize("compiled", [False, True])
def test_keys_in_a_range_where_they_lie(held, chunk, compiled, low_gates, monkeypatch):
    monkeypatch.setattr(table_pipeline, "_COMPILED_MORSELS", compiled)
    rng = np.random.default_rng(7)
    n = 10_000
    numbers = pa.array(rng.integers(0, 100, n), mask=rng.random(n) < 0.07)
    pieces = [numbers.slice(i, chunk) for i in range(0, n, chunk)]
    big = pa.table({"k": pa.chunked_array(pieces), "v": np.arange(n)})
    small = pa.table({"k": pa.array([40, 41, 43, 47, *held], pa.int64())})
    big, small = (t.to_pandas(types_mapper=pd.ArrowDtype) for t in (big, small))
    small["w"] = pd.array(range(len(small)), dtype="int64[pyarrow]")
    query = (
        big.lazy()
        .join(small.lazy(), on="k")
        .group_by("w")
        .agg(col("v").sum().alias("v"), col("v").count().alias("n"))
    )
    expected = big.merge(small, on="k").groupby("w")["v"].agg(["sum", "count"])
    result = query.collect().sort_values("w")
    assert result["v"].tolist() == expected["sum"].tolist()
    assert result["n"].tolist() == expected["count"].tolist()
