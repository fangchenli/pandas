"""Decimal columns of Parquet files held as Arrow decimals inside a plan
(optimize/held_in_arrow) and given as ``decimal.Decimal`` objects, as eager pandas
reads them."""

from decimal import Decimal
import operator
import random

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    coalesce,
    col,
    concat,
    scan,
    when,
)
from pandas.lazy.backends.arrow.decimals import decimals_as_floats
from pandas.lazy.optimize.held_in_arrow import (
    _beside_float,
    held_in_arrow,
)

MODES = {
    "engine": {},
    "reference": {"use_physical_planner": False},
    "budget": {"memory_budget": 100_000},
}
D = Decimal


def _decimals(rng, n, kind, digits, missing):
    values = [
        None
        if rng.random() < missing
        else D(rng.randint(-(10**digits) + 1, 10**digits - 1)).scaleb(-kind.scale)
        for _ in range(n)
    ]
    return pa.array(values, kind)


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    """A file of decimals in four row groups, and a second one to join."""
    folder = tmp_path_factory.mktemp("decimals")
    rng = random.Random(3)
    n = 80
    table = pa.table(
        {
            "i": pa.array(range(n), pa.int64()),
            "k": [rng.choice("abcd") for _ in range(n)],
            "p": _decimals(rng, n, pa.decimal128(15, 2), 4, 0.15),
            "q": _decimals(rng, n, pa.decimal128(15, 2), 1, 0.0),
            "c": _decimals(rng, n, pa.decimal128(9, 0), 2, 0.2),
            "w": _decimals(rng, n, pa.decimal128(38, 6), 20, 0.1),
        }
    )
    pq.write_table(table, folder / "rows.parquet", row_group_size=20)
    other = pa.table(
        {
            "k": ["a", "b", "z"],
            "p2": pa.array([D("1.50"), None, D("2.25")], pa.decimal128(15, 2)),
        }
    )
    pq.write_table(other, folder / "other.parquet")
    return str(folder / "rows.parquet"), str(folder / "other.parquet")


def _held(lazy):
    """The decimal columns that the scans of a query leave in Arrow."""
    plan, _ = held_in_arrow(lazy._get_optimized_plan())
    held = set()

    def visit(node):
        if not node.children():
            held.update(
                name
                for name, dtype in node.resolve_schema().fields.items()
                if dtype.arrow_type is not None
                and pa.types.is_decimal(dtype.arrow_type)
            )
        for child in node.children():
            visit(child)

    visit(plan)
    return sorted(held)


def _same(result, expected):
    """Equal, with the digits of every ``Decimal``. (A missing value of a column held
    in Arrow is None, where objects may have NaN.)"""
    objects = expected.columns[expected.dtypes == object]
    assert list(result.columns[result.dtypes == object]) == list(objects)
    for name in objects:
        shown = [
            ["None" if pd.isna(v) else repr(v) for v in frame[name]]
            for frame in (result, expected)
        ]
        assert shown[0] == shown[1], name
    tm.assert_frame_equal(result.drop(columns=objects), expected.drop(columns=objects))


p, q, c, w, i = col("p"), col("q"), col("c"), col("w"), col("i")

# name: the query of the two scans, and the decimal columns held in Arrow
QUERIES = {
    "all": (lambda s, o: s, ["c", "p", "q", "w"]),
    "whole number": (lambda s, o: s.filter(p > 2).select("i", "p"), ["p"]),
    "decimal": (lambda s, o: s.filter(p >= D("2.5")).select("i", "p"), ["p"]),
    "not equal": (lambda s, o: s.filter(p != D("2.50")).select("i"), ["p"]),
    "two columns": (lambda s, o: s.filter(p > q).select("i"), ["p", "q"]),
    "negation": (lambda s, o: s.filter(~(p > 2)).select("i"), ["p"]),
    "isin": (lambda s, o: s.filter(q.isin([D("0.05"), 0, 3])).select("i"), ["q"]),
    "between": (lambda s, o: s.filter(p.between(1, D(3000))).select("i"), ["p"]),
    "missing": (lambda s, o: s.filter(p.is_null()).select("i", "p"), ["p"]),
    "wide": (lambda s, o: s.filter(w > D("0.000001")).select("i", "w"), ["w"]),
    "tests": (
        lambda s, o: s.select(
            (p > q).alias("x"), (p != 2).alias("y"), (q == D("0.05")).alias("z")
        ),
        ["p", "q"],
    ),
    "float64": (lambda s, o: s.select(p.cast("float64").alias("x")), ["p"]),
    "float32": (lambda s, o: s.select(w.cast("float32").alias("x")), ["w"]),
    "floats compared": (lambda s, o: s.filter(p.cast(float) > 0.5).select("p"), ["p"]),
    "groups": (
        lambda s, o: (
            s.group_by("k")
            .agg(
                p.min().alias("x"),
                p.max().alias("y"),
                p.count().alias("n"),
                p.first().alias("a"),
                p.last().alias("b"),
                p.n_unique().alias("u"),
            )
            .sort("k")
        ),
        ["p"],
    ),
    "total": (
        lambda s, o: s.agg(
            p.min().alias("x"), w.max().alias("y"), c.count().alias("n")
        ),
        ["c", "p", "w"],
    ),
    "sort": (lambda s, o: s.sort("p", "i").select("i", "p"), ["p"]),
    "sort down": (lambda s, o: s.sort("w", "i", descending=True).select("w"), ["w"]),
    "top": (lambda s, o: s.sort("q", "i").head(5).select("i", "q"), ["q"]),
    "distinct": (lambda s, o: s.select("q").distinct().sort("q"), ["q"]),
    "key of groups": (
        lambda s, o: s.group_by("q").agg(i.sum().alias("s")).sort("q"),
        ["q"],
    ),
    "key of a join": (
        lambda s, o: (
            s.select("i", "q")
            .join(s.select(q, i.alias("j")).filter(col("j") < 5), on="q")
            .sort("i", "j")
        ),
        ["q"],
    ),
    "left join": (
        lambda s, o: s.join(o, on="k", how="left").select("i", "p", "p2").sort("i"),
        ["p", "p2"],
    ),
    "shift": (lambda s, o: s.select(p.shift(1).alias("x")), ["p"]),
    "shift filled": (
        lambda s, o: s.select(p.shift(2, fill_value=D("0.25")).alias("x")),
        ["p"],
    ),
    "fill": (lambda s, o: s.select(p.fill_null(q).alias("x")), ["p", "q"]),
    "fill constant": (lambda s, o: s.select(p.fill_null(D("0.00")).alias("x")), ["p"]),
    "when": (
        lambda s, o: s.select(when(p > q).then(p).otherwise(q).alias("x")),
        ["p", "q"],
    ),
    "when, else none": (
        lambda s, o: s.select(when(c > 0).then(p).otherwise(None).alias("x")),
        ["c", "p"],
    ),
    "over": (
        lambda s, o: s.select(
            p.min().over("k").alias("x"), p.count().over("k").alias("n")
        ),
        ["p"],
    ),
    "rank": (lambda s, o: s.select(p.rank().alias("x")), ["p"]),
    "coalesce": (lambda s, o: s.select(coalesce(p, q).alias("x")), ["p", "q"]),
    "concat": (
        lambda s, o: concat([s.select("p"), s.select(q.alias("p"))]),
        ["p", "q"],
    ),
    "head": (lambda s, o: s.head(7), ["c", "p", "q", "w"]),
    "n_unique": (lambda s, o: s.agg(q.n_unique().alias("u")), ["q"]),
    # Python objects, where Arrow answers otherwise or not at all
    "float equal": (lambda s, o: s.filter(p == 0.5).select("i", "p", "q"), ["q"]),
    "float that is not a number": (
        lambda s, o: s.select((p < float("inf")).alias("x"), "q"),
        ["q"],
    ),
    "float of more digits": (lambda s, o: s.select((p < 1e15).alias("x"), "q"), ["q"]),
    "among floats": (lambda s, o: s.filter(q.isin([0.25, 0.5])).select("i", "q"), []),
    "numpy integer": (lambda s, o: s.filter(q == np.int64(3)).select("i"), []),
    "more places": (lambda s, o: s.filter(p > D("2.505")).select("i"), []),
    "more digits": (lambda s, o: s.filter(c < D(10) ** 12).select("i"), []),
    "fill, other digits": (lambda s, o: s.select(p.fill_null(D(0)).alias("x")), []),
    "fill, negative zero": (
        lambda s, o: s.select(p.fill_null(D("-0.00")).alias("x")),
        [],
    ),
    "isin, a float": (lambda s, o: s.filter(q.isin([0.05, 3])).select("i"), []),
    "two types": (lambda s, o: s.filter(p > c).select("i", "q"), ["q"]),
    "two types as one": (
        lambda s, o: s.select(coalesce(p, c).alias("x"), "q"),
        ["q"],
    ),
    "text": (lambda s, o: s.select(p.cast(str).alias("x")), []),
    "running": (lambda s, o: s.select(p.cum_max().alias("x"), "q"), ["q"]),
    "division": (lambda s, o: s.select((p / (q + 1)).alias("x"), "c"), ["c"]),
    "times a float": (lambda s, o: s.filter(i > 100).select((p * 0.5).alias("x")), []),
    "times a column of whole numbers": (
        lambda s, o: s.select((p * i).alias("x"), "c"),
        ["c"],
    ),
    # a float is compared exactly: 0.05 as a float is a little more than 0.05
    "float": (lambda s, o: s.filter(p > 0.5).select("i", "p", "q"), ["p", "q"]),
    "floats": (
        lambda s, o: s.select(
            (q >= 0.05).alias("a"),
            (q > 0.05).alias("b"),
            (q <= 0.07).alias("c"),
            (q < 0.07).alias("d"),
            (0.25 > q).alias("e"),
            (-0.001 <= q).alias("f"),
            (p >= -0.0).alias("g"),
            (p * (1 - q) < 2.5).alias("h"),
        ),
        ["p", "q"],
    ),
    "between floats": (
        lambda s, o: s.filter(q.between(0.05, 0.07)).select("i", "q"),
        ["q"],
    ),
    "between floats, open": (
        lambda s, o: s.select(
            q.between(0.25, 0.5, inclusive="neither").alias("a"),
            q.between(0.25, 0.5, inclusive="left").alias("b"),
            q.between(0.03, 0.5, inclusive="right").alias("c"),
            q.between(0.0, 1, inclusive="left").alias("d"),
        ),
        ["q"],
    ),
    # (a NumPy bool, which compares with the objects of the column not held)
    "known, beside objects": (
        lambda s, o: (
            s.with_columns(q.is_null().alias("b"), (p / 1).alias("v"))
            .filter(col("b") <= col("v"))
            .select("i", "b", q.is_not_null().alias("n"))
        ),
        ["q"],
    ),
    # sums, differences and products
    "sum": (lambda s, o: s.group_by("k").agg(p.sum().alias("x")).sort("k"), ["p"]),
    "sums": (
        lambda s, o: s.agg(p.sum().alias("x"), q.sum().alias("y"), c.sum().alias("z")),
        ["c", "p", "q"],
    ),
    "sum of no values": (
        lambda s, o: (
            s.with_columns(when(q < 0).then(p).otherwise(None).alias("n"))
            .group_by("k")
            .agg(col("n").sum().alias("x"), col("n").count().alias("y"))
            .sort("k")
        ),
        ["p", "q"],
    ),
    "sum of no rows": (
        lambda s, o: s.filter(i < 0).group_by("k").agg(p.sum().alias("x")),
        ["p"],
    ),
    "sum over": (lambda s, o: s.select(p.sum().over("k").alias("x"), "i"), ["p"]),
    "arithmetic": (
        lambda s, o: s.select(
            (p * (1 - q)).alias("x"), (c + 1).alias("y"), (p - q).alias("z"), "w"
        ),
        ["c", "p", "q", "w"],
    ),
    "with decimals": (
        lambda s, o: s.select((p * D("1.5") + D("0.001") - c).alias("x")),
        ["c", "p"],
    ),
    "negative": (
        lambda s, o: s.select((-p).alias("x"), c.abs().alias("y")),
        ["c", "p"],
    ),
    "sum of products": (
        lambda s, o: (
            s.with_columns((p * (1 - q)).alias("v"))
            .with_columns((col("v") * (1 + q)).alias("u"))
            .group_by("k")
            .agg(
                col("v").sum().alias("x"),
                col("u").sum().alias("y"),
                col("u").max().alias("z"),
            )
            .sort("k")
        ),
        ["p", "q"],
    ),
    "product compared": (
        lambda s, o: s.filter(p * (1 + q) > D("1.0000")).select(
            "i", (p * (1 + q)).alias("x")
        ),
        ["p", "q"],
    ),
    "product as floats": (
        lambda s, o: s.select((p * (1 - q)).cast("float64").alias("x")),
        ["p", "q"],
    ),
    "product as a key": (
        lambda s, o: s.select((c * (1 + q)).alias("v"), "i").sort("v", "i").head(9),
        ["c", "q"],
    ),
    "filled product": (
        lambda s, o: s.select((p * (1 + q)).fill_null(D("0.0000")).alias("x")),
        ["p", "q"],
    ),
    # a product may be a zero below zero, which Arrow does not have
    "signs": (lambda s, o: s.select((p * q).alias("x"), "w"), ["w"]),
    "signs of both": (lambda s, o: s.select((p * c).alias("y"), "q"), ["q"]),
    # more than the 28 digits of Python's context, or than Arrow adds up
    "many digits": (lambda s, o: s.select((w * w).alias("x"), "q"), ["q"]),
    "sum of many digits": (
        lambda s, o: s.agg(w.sum().alias("x"), q.max().alias("y")),
        ["q"],
    ),
    "constant without ones": (lambda s, o: s.select((p * D("1E+2")).alias("x")), []),
    "constant zero below zero": (
        lambda s, o: s.select((p + D("-0.00")).alias("x")),
        [],
    ),
}

# name: the query, the decimal columns held, and the columns of means
MEANS = {
    "of groups": (
        lambda s, o: (
            s.group_by("k").agg(p.mean().alias("m"), q.min().alias("y")).sort("k")
        ),
        ["p", "q"],
    ),
    "of all": (
        lambda s, o: s.agg(p.mean().alias("m"), c.mean().alias("n")),
        ["c", "p"],
    ),
    "of no values": (
        lambda s, o: (
            s.with_columns(p.shift(1000).alias("n"))
            .group_by("k")
            .agg(col("n").mean().alias("m"))
            .sort("k")
        ),
        ["p"],
    ),
    "of a product": (
        lambda s, o: s.group_by("k").agg((p * (1 - q)).mean().alias("m")).sort("k"),
        ["p", "q"],
    ),
    "over": (lambda s, o: s.select(p.mean().over("k").alias("m"), "i"), ["p"]),
}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", QUERIES)
def test_same_as_objects(paths, name, mode):
    query, held = QUERIES[name]
    lazy = query(*map(scan, paths))
    assert _held(lazy) == held
    _same(lazy.collect(**MODES[mode]), lazy.collect(optimize=False))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", MEANS)
def test_means(paths, name, mode):
    # the float nearest to the sum, divided by the number of values: what eager
    # gives for a column, and to the last places for groups, where it adds floats
    query, held = MEANS[name]
    lazy = query(*map(scan, paths))
    assert _held(lazy) == held
    result = lazy.collect(**MODES[mode])
    expected = lazy.collect(optimize=False)
    means = [name for name in result.columns if name in ("m", "n")]
    assert (result[means].dtypes == "float64").all()
    expected = expected.astype(dict.fromkeys(means, "float64"))
    tm.assert_frame_equal(result, expected, rtol=1e-13, atol=1e-13)


def test_mean_is_of_the_exact_sum(tmp_path):
    values = [D("0.1"), D("0.2"), D("0.3"), None] * 25
    table = pa.table({"k": [1] * 100, "p": pa.array(values, pa.decimal128(9, 1))})
    pq.write_table(table, tmp_path / "a.parquet")
    lazy = scan(str(tmp_path / "a.parquet"))
    grouped = lazy.group_by("k").agg(p.mean().alias("m")).collect()
    assert grouped["m"].tolist() == [float(D("15.0")) / 75]
    assert lazy.agg(p.mean().alias("m")).collect()["m"].tolist() == [0.2]


def test_sum_of_no_values_is_the_whole_number(paths):
    lazy = scan(paths[0]).with_columns(p.shift(1000).alias("n"))
    result = lazy.group_by("k").agg(col("n").sum().alias("x")).collect()
    assert [type(v) for v in result["x"]] == [int] * 4
    assert result["x"].tolist() == [0] * 4
    # (of a whole frame too; the objects are then of the type of their values, int64)
    total = scan(paths[0]).filter(i < 0).agg(p.sum().alias("x"))
    tm.assert_frame_equal(total.collect(), pd.DataFrame({"x": [0]}, dtype=object))
    # (a sum that is zero has the places of its values)
    zero = scan(paths[0]).select((p - p).alias("v")).agg(col("v").sum().alias("x"))
    assert repr(zero.collect()["x"][0]) == "Decimal('0.00')"


@pytest.mark.parametrize(
    "low, high, held",
    [
        # (28 digits in the product: the most that Python keeps)
        (D("-999999999999.99"), D("99999999999999"), True),
        (D("-9999999999999.99"), D("99999999999999"), False),
    ],
)
def test_products_of_as_many_digits_as_python_keeps(tmp_path, low, high, held):
    table = pa.table(
        {
            "a": pa.array([low, D("1.25"), None], pa.decimal128(20, 2)),
            "b": pa.array([high, D(3), D(7)], pa.decimal128(20, 0)),
        }
    )
    pq.write_table(table, tmp_path / "a.parquet")
    a, b = col("a"), col("b")
    lazy = scan(str(tmp_path / "a.parquet")).select(
        (a * b).alias("x"), (b - a).alias("y")
    )
    assert _held(lazy) == (["a", "b"] if held else [])
    _same(lazy.collect(), lazy.collect(optimize=False))
    assert lazy.collect()["x"][0] == low * high


def test_columns_are_in_the_digits_they_hold(tmp_path):
    # (Arrow's type of a product has the digits of both types: 15 + 15 + 15 are more
    # than its 38)
    table = pa.table(
        {
            name: pa.array([D("104949.50"), D("0.05"), None, D("1.00")], kind)
            for name, kind in zip("abc", [pa.decimal128(15, 2)] * 3, strict=True)
        }
    )
    pq.write_table(table, tmp_path / "a.parquet")
    a, b, c = col("a"), col("b"), col("c")
    lazy = scan(str(tmp_path / "a.parquet")).select((a * (1 - b) * (1 + c)).alias("x"))
    assert _held(lazy) == ["a", "b", "c"]
    _same(lazy.collect(), lazy.collect(optimize=False))
    # (a file without statistics: the digits of the type, which are too many)
    pq.write_table(table, tmp_path / "b.parquet", write_statistics=False)
    blind = scan(str(tmp_path / "b.parquet")).select((a * (1 - b) * (1 + c)).alias("x"))
    assert _held(blind) == []
    assert _held(scan(str(tmp_path / "b.parquet")).select((a + b).alias("x"))) == [
        "a",
        "b",
    ]
    _same(blind.collect(), lazy.collect())


def test_a_value_filled_in_counts_for_the_digits(tmp_path):
    table = pa.table(
        {"a": pa.array([D("1.50"), None, D("2.25")], pa.decimal128(12, 2))}
    )
    pq.write_table(table, tmp_path / "a.parquet")
    a = col("a")
    filled = a.fill_null(D("987654321.25"))
    lazy = scan(str(tmp_path / "a.parquet")).select((filled * filled).alias("x"))
    assert _held(lazy) == ["a"]
    assert lazy.collect()["x"].tolist() == [
        D("2.2500"),
        D("987654321.25") ** 2,
        D("5.0625"),
    ]


@pytest.mark.parametrize("how", ["greater", "greater_equal", "less", "less_equal"])
def test_decimal_beside_a_float(how):
    compare = getattr(operator, {"greater": "gt", "less": "lt"}.get(how, how[0] + "e"))
    floats = [0.05, 0.07, 0.5, -0.001, 0.1 + 0.2, 2.675, -1.005, 1e-300, 3.0, -0.0]
    for number in floats:
        for scale in (0, 2, 5):
            bound = _beside_float(number, scale, how)
            assert bound is not None
            assert bound.as_tuple().exponent == -scale
            near = int(D(number).scaleb(scale))
            for whole in range(near - 2, near + 3):
                value = D(whole).scaleb(-scale)
                assert compare(value, number) == compare(value, bound)
    assert _beside_float(float("nan"), 2, how) is None
    assert _beside_float(float("-inf"), 2, how) is None


def test_constant_of_more_digits_than_the_context(paths):
    # (30 digits: rounded to 28 it would be a value of the column)
    constant = D("2.50000000000000000000000000001")
    lazy = scan(paths[0]).filter(p <= constant).select("i", "q")
    assert _held(lazy) == ["q"]
    _same(lazy.collect(), lazy.collect(optimize=False))


def test_same_as_eager(paths):
    frame = pd.read_parquet(paths[0])
    result = scan(paths[0]).filter(p > 2).sort("q", "i").collect()
    expected = frame[frame["p"] > 2].sort_values(["q", "i"], ignore_index=True)
    _same(result, expected)
    # (read: None; a value of a group without one: NaN in eager, None here)
    assert result["c"].isna().any()
    assert all(v is None for v in result["c"][result["c"].isna()])


def test_streamed_and_with_an_index(paths):
    lazy = scan(paths[0]).filter(q >= 0)
    batches = list(lazy.collect(streaming=True))
    _same(pd.concat(batches, ignore_index=True), lazy.collect(optimize=False))
    assert _held(scan(paths[0]).set_index("q")) == []


def test_not_of_unlike_files(tmp_path):
    for n, kind in enumerate([pa.decimal128(15, 2), pa.decimal128(12, 2)]):
        table = pa.table({"p": pa.array([D("1.50"), None], kind)})
        pq.write_table(table, tmp_path / f"{n}.parquet")
    both = scan(str(tmp_path / "*.parquet"))
    assert _held(both) == []
    assert _held(scan(str(tmp_path / "0.parquet"))) == ["p"]
    _same(both.filter(p > 1).collect(), pd.DataFrame({"p": [D("1.50")] * 2}))
    # (two scans of unlike types are objects where their values meet)
    scans = [scan(str(tmp_path / f"{n}.parquet")) for n in (0, 1)]
    assert _held(concat(scans)) == []
    assert _held(concat(scans).filter(p > 1)) == []


def test_sink_keeps_the_type_of_the_file(paths, tmp_path):
    target = tmp_path / "out.parquet"
    lazy = scan(paths[0]).filter(p > 2)
    lazy.sink_parquet(target, row_group_size=16)
    schema = pq.read_schema(target)
    assert [schema.field(name).type for name in "pqcw"] == [
        pa.decimal128(15, 2),
        pa.decimal128(15, 2),
        pa.decimal128(9, 0),
        pa.decimal128(38, 6),
    ]
    _same(pd.read_parquet(target), lazy.collect(optimize=False))
    # (no rows: the columns still are decimals)
    scan(paths[0]).filter(i < 0).sink_parquet(target)
    assert pq.read_schema(target).field("p").type == pa.decimal128(15, 2)
    assert pd.read_parquet(target).dtypes["p"] == object


@pytest.mark.parametrize("places", [2, 4])
def test_sink_of_objects_with_more_digits_in_later_rows(tmp_path, places):
    # (Decimal objects have a type by their values: those of the first rows)
    n = 3000
    values = [
        D(v % 90).scaleb(-2) if v < 2000 else D(v * 1000).scaleb(-places)
        for v in range(n)
    ]
    table = pa.table({"i": list(range(n)), "p": pa.array(values, pa.decimal128(20, 4))})
    pq.write_table(table, tmp_path / "in.parquet")
    # (a division is of objects)
    lazy = scan(str(tmp_path / "in.parquet")).with_columns((p / 1 * 2).alias("s"))
    target = tmp_path / "out.parquet"
    lazy.sink_parquet(target, row_group_size=500)
    assert pq.read_schema(target).field("s").type == pa.decimal128(38, 4)
    result = pd.read_parquet(target)
    assert result["s"].tolist() == [2 * v for v in values]


def test_a_test_of_dates_times_decimals(tmp_path):
    # (the test is a NumPy bool where it is made, not Arrow's)
    import datetime

    day = datetime.date(2020, 1, 17)
    table = pa.table(
        {
            "d": pa.array([datetime.date(2020, 1, 20), None, day], pa.date32()),
            "w": pa.array([D("0.5"), D("1.25"), None], pa.decimal128(38, 6)),
        }
    )
    pq.write_table(table, tmp_path / "a.parquet")
    lazy = scan(str(tmp_path / "a.parquet")).with_columns((col("d") > day).alias("b"))
    lazy = lazy.select((col("b") * (1 - w) / 1).alias("x"))
    for mode in MODES.values():
        _same(lazy.collect(**mode), lazy.collect(optimize=False))


ARROW_DECIMALS = {
    "p + q": p + q,
    "p - q": p - q,
    "p * q": p * q,
    "p + 1": p + 1,
    "1 - q": 1 - q,
    "p * 2": p * 2,
    "p + Decimal": p + D("1.5"),
    "p * Decimal": p * D(2),
    "p + i": p + i,
    "in fewer digits": p.cast(pd.ArrowDtype(pa.decimal128(8, 2))) * (D(1) - q),
    "-p": -p,
}


@pytest.mark.parametrize("name", ARROW_DECIMALS)
def test_planned_types_of_arrow_decimals(paths, name):
    lazy = scan(paths[0], dtype_backend="pyarrow")
    rows = lazy.select(ARROW_DECIMALS[name].alias("x"))
    groups = lazy.group_by("k").agg(ARROW_DECIMALS[name].sum().alias("x"))
    for query in (rows, groups):
        planned = query.schema["x"].to_pandas_dtype()
        assert pa.types.is_decimal(planned.pyarrow_dtype)
        for mode in MODES.values():
            assert query.collect(**mode)["x"].dtype == planned


# ----------------------------------------------------------------------
# Decimals as floats


def _as_python(decimals):
    return [np.nan if v is None else float(v) for v in decimals.to_pylist()]


@pytest.mark.parametrize(
    "kind",
    [
        pa.decimal128(5, 2),
        pa.decimal128(15, 2),
        pa.decimal128(18, 0),
        pa.decimal128(18, 18),
        pa.decimal128(20, 3),
        pa.decimal128(38, 0),
        pa.decimal128(38, 10),
        pa.decimal128(38, 30),
        pa.decimal256(50, 7),
    ],
)
@pytest.mark.parametrize("seed", range(4))
def test_decimals_as_floats(kind, seed):
    rng = random.Random(seed)
    # (few digits, where a division is exact, and all that the type has)
    digits = rng.choice([3, min(kind.precision, 15), kind.precision])
    decimals = _decimals(rng, 300, kind, digits, rng.choice([0.0, 0.2]))
    result = decimals_as_floats(decimals)
    assert result.dtype == np.float64
    # (to the last bit)
    assert result.tobytes() == np.array(_as_python(decimals)).tobytes()
    part = decimals.slice(7, 90)
    chunks = pa.chunked_array([part, decimals.slice(100, 0), decimals.slice(200)])
    for some in (part, chunks):
        expected = np.array(_as_python(some))
        assert decimals_as_floats(some).tobytes() == expected.tobytes()


def test_no_decimals_as_floats():
    kind = pa.decimal128(15, 2)
    assert decimals_as_floats(pa.array([], kind)).tolist() == []
    assert decimals_as_floats(pa.chunked_array([], kind)).tolist() == []
    assert np.isnan(decimals_as_floats(pa.nulls(3, kind))).all()


def test_decimals_as_floats_where_arrow_rounds_twice():
    # (Arrow multiplies by a power of ten that is no exact float)
    decimals = pa.array(
        [D("838.31"), D("0.07"), D("-1234567.89")], pa.decimal128(15, 2)
    )
    assert decimals_as_floats(decimals).tolist() == [838.31, 0.07, -1234567.89]


@pytest.mark.parametrize("target", ["float64", "float32", "double[pyarrow]", "Float64"])
@pytest.mark.parametrize("backend", [None, "pyarrow"])
def test_cast_as_eager(paths, target, backend):
    options = {} if backend is None else {"dtype_backend": backend}
    frame = pd.read_parquet(paths[0], **options)
    if backend is None and target != "float64":
        # (eager has no cast of Decimal objects with a missing one to these)
        frame["p"] = frame["p"].astype("float64")
    expected = frame[["p"]].astype({"p": target}).rename(columns={"p": "x"})
    lazy = scan(paths[0], **options).select(p.cast(target).alias("x"))
    for mode in MODES.values():
        tm.assert_frame_equal(lazy.collect(**mode), expected)
