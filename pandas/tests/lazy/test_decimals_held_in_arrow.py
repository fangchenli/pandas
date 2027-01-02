"""Decimal columns of Parquet files held as Arrow decimals inside a plan
(optimize/held_in_arrow) and given as ``decimal.Decimal`` objects, as eager pandas
reads them."""

from decimal import Decimal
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
from pandas.lazy.optimize.held_in_arrow import held_in_arrow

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
    "float": (lambda s, o: s.filter(p > 0.5).select("i", "p", "q"), ["q"]),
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
    "sum": (lambda s, o: s.group_by("k").agg(p.sum().alias("x")).sort("k"), []),
    "mean": (lambda s, o: s.agg(p.mean().alias("x"), q.min().alias("y")), ["q"]),
    "arithmetic": (
        lambda s, o: s.select((p * (1 - q)).alias("x"), (c + 1).alias("y"), "w"),
        ["w"],
    ),
    "negative": (lambda s, o: s.select((-p).alias("x"), c.abs().alias("y")), []),
}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", QUERIES)
def test_same_as_objects(paths, name, mode):
    query, held = QUERIES[name]
    lazy = query(*map(scan, paths))
    assert _held(lazy) == held
    _same(lazy.collect(**MODES[mode]), lazy.collect(optimize=False))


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
    lazy = scan(str(tmp_path / "in.parquet")).with_columns((p + p).alias("s"))
    target = tmp_path / "out.parquet"
    lazy.sink_parquet(target, row_group_size=500)
    assert pq.read_schema(target).field("s").type == pa.decimal128(38, 4)
    result = pd.read_parquet(target)
    assert result["s"].tolist() == [2 * v for v in values]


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
