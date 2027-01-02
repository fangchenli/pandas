"""Distributed plans run in one process give the single-node result."""

import itertools
import warnings

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
    cost,
    lit,
    scan,
    when,
)

pa = pytest.importorskip("pyarrow")

from pandas.lazy.distributed import plan_distributed
from pandas.lazy.distributed.exchange import (
    before_hash,
    by_hash,
    by_position,
    by_range,
    range_ends,
    sample,
)
from pandas.lazy.distributed.frames import together
from pandas.lazy.distributed.positions import carries_positions
from pandas.lazy.distributed.simulate import simulate
from pandas.lazy.distributed.split import split_node
from pandas.lazy.distributed.tasks import Tasks
from pandas.lazy.frame import LazyDataFrame
from pandas.lazy.plan import (
    DataFrameSource,
    ParquetSource,
)

# ---------------------------------------------------------------------------
# Aggregates in two halves
# ---------------------------------------------------------------------------

N = 60
NUMBERS = [
    "float64",
    "float32",
    "Float64",
    "Float32",
    "Int64",
    "double[pyarrow]",
    "float[pyarrow]",
    "int64[pyarrow]",
    "int64",
    "int32",
    "bool",
    "boolean",
]
OTHERS = ["str", "category", "datetime64[ns]", "timedelta64[us]"]
SPREADS = [f"{function}{ddof}" for function in ("std", "var") for ddof in (0, 1, 2)]
SELECTING = ["count", "min", "max", "first", "last"]
# where the partitions end: even, with empty and one-row ones, and one
CUTS = [[0, 20, 40, N], [0, 0, 7, 8, 8, N], [0, N]]


def values(dtype):
    """Numbers around 1000 as ``dtype``; group 4 has only missing ones where
    the type has them."""
    rng = np.random.default_rng(1)
    raw = pd.Series(rng.normal(1000, 3, N))
    keys = rng.integers(0, 5, N)
    raw[[3, 5, 8, 9]] = np.nan
    raw[keys == 4] = np.nan
    keys[7] = 9  # a group of one row
    if dtype in ("int64", "int32"):
        raw = raw.fillna(1000).round().astype(dtype)
    elif dtype == "bool":
        raw = raw > 1000
    elif dtype == "boolean":
        raw = (raw > 1000).astype("boolean").mask(raw.isna())
    elif dtype in ("str", "category"):
        raw = raw.round().astype("str").astype(dtype)
    elif dtype.startswith("datetime"):
        raw = pd.to_datetime(raw.round(), unit="s").astype(dtype)
    elif dtype.startswith("timedelta"):
        raw = pd.to_timedelta(raw.round(), unit="s").astype(dtype)
    else:
        raw = (raw.round() if "nt" in dtype else raw).astype(dtype)
    return pd.DataFrame({"k": keys, "v": raw})


def aggregate(function):
    if function[-1].isdigit():
        return getattr(col("v"), function[:-1])(ddof=int(function[-1]))
    return getattr(col("v"), function)()


def aggregate_node(df, functions, keyed):
    exprs = [aggregate(f).alias(f"o{i}") for i, f in enumerate(functions)]
    frame = df.lazy()
    return (frame.group_by("k").agg(*exprs) if keyed else frame.agg(*exprs))._plan


def run(plan):
    frame = LazyDataFrame(plan, plan.resolve_schema())
    return frame.collect(use_physical_planner=True, optimize=False)


def in_halves(node, df, cuts):
    halves = split_node(node)
    states = [
        run(halves.partial(DataFrameSource(df[a:b].reset_index(drop=True)), ()))
        for a, b in itertools.pairwise(cuts)
    ]
    return run(halves.merge(DataFrameSource(together(states)), ()))


@pytest.mark.parametrize("cuts", CUTS)
@pytest.mark.parametrize("keyed", [True, False])
@pytest.mark.parametrize(
    "dtype, functions",
    [(d, ["sum", "mean"]) for d in NUMBERS]
    + [(d, SPREADS) for d in NUMBERS if "bool" not in d]
    + [(d, ["any", "all"]) for d in NUMBERS]
    + [(d, SELECTING) for d in NUMBERS + OTHERS],
)
@pytest.mark.filterwarnings("ignore:Degrees of freedom:RuntimeWarning")
def test_halves_give_the_whole_aggregate(dtype, functions, keyed, cuts):
    df = values(dtype)
    if dtype == "category" and functions == SELECTING:
        functions = ["count", "first", "last"]
    node = aggregate_node(df, functions, keyed)
    rtol = 1e-5 if dtype in ("float32", "Float32", "float[pyarrow]") else 1e-9
    tm.assert_frame_equal(in_halves(node, df, cuts), run(node), rtol=rtol)


@pytest.mark.parametrize("keyed", [True, False])
@pytest.mark.parametrize("function", ["sum", "mean", "std1", "product", "max"])
def test_a_nan_of_one_partition_is_kept(function, keyed):
    # inf - inf in the first partition, numbers after it
    df = pd.DataFrame({"k": 1, "v": [np.inf, -np.inf, 0.0, 1.0, 2.0]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        node = aggregate_node(df, [function], keyed)
        tm.assert_frame_equal(in_halves(node, df, [0, 3, 5]), run(node))


def test_mean_of_large_integers_does_not_wrap_around():
    df = pd.DataFrame({"k": 1, "v": np.full(8, 2**62)})
    node = aggregate_node(df, ["mean"], True)
    assert in_halves(node, df, [0, 4, 8])["o0"].tolist() == [2.0**62]


@pytest.mark.parametrize("dtype", ["int8", "Int16", "uint8", "int32[pyarrow]"])
@pytest.mark.parametrize("function", ["sum", "product"])
def test_groups_of_narrow_integers_are_64_bits_wide(dtype, function):
    # the values of one group fit the column's type, those of the other do not
    df = pd.DataFrame({"k": [0, 1] * 4, "v": pd.array([1, 100] * 4, dtype=dtype)})
    node = aggregate_node(df, [function], True)
    result = in_halves(node, df, [0, 3, 8])
    tm.assert_frame_equal(result, run(node))
    assert result["o0"].tolist() == ([4, 400] if function == "sum" else [1, 100**4])


@pytest.mark.parametrize(
    "dtype, function",
    [
        ("float64", "median"),
        ("float64", "n_unique"),
        ("str", "sum"),
        ("datetime64[ns]", "mean"),
        ("timedelta64[us]", "sum"),
    ],
)
def test_aggregates_that_are_not_split(dtype, function):
    assert split_node(aggregate_node(values(dtype), [function], True)) is None


# ---------------------------------------------------------------------------
# Whole queries
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    path = tmp_path_factory.mktemp("tables")
    rng = np.random.default_rng(3)
    n = 500
    fact = pd.DataFrame(
        {
            "id": np.arange(n),
            "k": rng.integers(0, 40, n),
            "g": rng.choice(["a", "b", "c", None], n),
            "x": rng.normal(size=n).round(3),
            "i32": rng.integers(0, 100, n).astype("int32"),
        }
    )
    fact.loc[::7, "x"] = np.nan
    dim = pd.DataFrame({"k": np.arange(5, 45), "name": np.arange(40) % 6})
    fact.to_parquet(path / "fact.parquet", row_group_size=37)
    dim.to_parquet(path / "dim.parquet", row_group_size=9)
    return path


@pytest.fixture
def fact(tables):
    return scan(str(tables / "fact.parquet"))


@pytest.fixture
def dim(tables):
    return scan(str(tables / "dim.parquet"))


@pytest.fixture(params=["small", "medium", "large"])
def sizes(request, monkeypatch):
    """With "large" nothing is small enough to broadcast or to merge on one
    worker, so that rows are hashed and sorted in ranges. With "medium" some
    inputs are."""
    limit = {"medium": 45, "large": 0}.get(request.param)
    if limit is not None:
        monkeypatch.setattr(cost, "BROADCAST_MAX_ROWS", limit)
        monkeypatch.setattr(cost, "MERGE_ON_ONE_MAX_ROWS", limit)
    return request.param


def staged(query):
    return plan_distributed(query._get_optimized_plan())


QUERIES = {
    "scan": lambda f, d: f,
    "filter": lambda f, d: f.filter(col("x") > 0).select("id", "g"),
    "filter_nothing": lambda f, d: f.filter(col("id") < 0),
    "keyless": lambda f, d: f.agg(
        col("x").sum().alias("s"),
        col("x").std().alias("sd"),
        col("i32").sum().alias("n"),
        col("id").min().alias("lo"),
        (col("x").sum() / col("id").count()).alias("ratio"),
    ),
    "keyless_nothing": lambda f, d: f.filter(col("id") < 0).agg(
        col("x").sum().alias("s"),
        col("id").min().alias("lo"),
        col("id").count().alias("n"),
    ),
    # the first partitions have no row that matches
    "keyless_late": lambda f, d: f.filter(col("id") > 480).agg(
        col("id").min().alias("lo"), col("id").max().alias("hi")
    ),
    "group_sort": lambda f, d: (
        f.group_by("g")
        .agg(col("x").mean().alias("m"), col("x").var().alias("v"))
        .sort("g")
    ),
    "group_sort_desc": lambda f, d: (
        f.group_by("k").agg(col("x").max().alias("m")).sort("k", descending=True)
    ),
    "group_two_keys": lambda f, d: (
        f.group_by("g", "k").agg(col("x").count().alias("n")).sort("k", "g")
    ),
    "group_not_split": lambda f, d: (
        f.group_by("k")
        .agg(col("x").median().alias("m"), col("i32").sum().alias("n"))
        .sort("k")
    ),
    "case": lambda f, d: f.agg(
        when(col("g") == "a").then(col("x")).otherwise(0).sum().alias("s")
    ),
    "join_group": lambda f, d: (
        f.join(d, on="k").group_by("name").agg(col("x").sum().alias("s")).sort("name")
    ),
    "left_join": lambda f, d: f.join(d, on="k", how="left").sort("id"),
    "outer_join": lambda f, d: (
        f.join(d, on="k", how="outer")
        .group_by("k")
        .agg(col("id").count().alias("n"), col("name").max().alias("m"))
        .sort("k")
    ),
    "anti_join": lambda f, d: f.join(d, on="k", how="anti").agg(
        col("id").count().alias("n")
    ),
    "shared": lambda f, d: _shared(f),
}


def _shared(f):
    totals = f.group_by("k").agg(col("x").sum().alias("s"))
    best = totals.agg(col("s").max().alias("best"))
    return totals.join(best, left_on="s", right_on="best").select("k", "s")


@pytest.mark.parametrize("n", [1, 3, 11, 30])
@pytest.mark.parametrize("name", list(QUERIES))
def test_simulated_query_is_the_query(fact, dim, sizes, name, n):
    query = QUERIES[name](fact, dim)
    plan = staged(query)
    whole = query.collect(use_physical_planner=True)
    tm.assert_frame_equal(simulate(plan, n), whole, rtol=1e-9)


@pytest.mark.parametrize("n", [1, 3, 30])
@pytest.mark.parametrize(
    "query",
    [
        lambda f: f.head(50),
        lambda f: f.slice(30, 50),
        lambda f: f.tail(50),
        lambda f: f.distinct("k"),
        lambda f: f.select("g").distinct(),
        lambda f: f.top_k(20, by="i32"),
        lambda f: f.group_by("k").head(2),
        lambda f: f.group_by("k").agg(col("x").first().alias("o")),
    ],
    ids="head slice tail distinct_k distinct top_k group_head first".split(),
)
def test_row_order_of_consecutive_partitions(fact, query, n):
    # ties, first rows and group order all come from the order of the file
    whole = query(fact).collect(use_physical_planner=True)
    tm.assert_frame_equal(simulate(staged(query(fact)), n), whole)


# Queries that show where each row is, over inputs whose rows are hashed.
# "k" repeats on both sides of the joins with ``f``, so that a position needs
# the rows of both.
ROW_ORDER = {
    "inner": lambda f, d: f.join(d, on="k"),
    "many": lambda f, d: f.join(_other(f), on="k"),
    "left": lambda f, d: f.join(_other(f), on="k", how="left"),
    "right": lambda f, d: f.join(_other(f), on="k", how="right"),
    "semi": lambda f, d: f.join(d, on="k", how="semi"),
    "anti": lambda f, d: f.join(d, on="k", how="anti"),
    # the small left input is the one sent to every worker
    "small_left": lambda f, d: _other(f).head(9).join(f, on="k"),
    "small_left_group": lambda f, d: (
        _other(f).head(9).join(f, on="k").group_by("g").agg(col("x").first().alias("a"))
    ),
    "chain": lambda f, d: f.join(_other(f), on="k").join(
        d, left_on="name2", right_on="name"
    ),
    "right_then_left": lambda f, d: d.join(_other(f), on="k", how="right").join(
        f.select("k", col("id").alias("id3")).head(90), on="k", how="left"
    ),
    "self": lambda f, d: f.join(f.select("k", col("x").alias("x2")), on="k"),
    "group": lambda f, d: (
        f.join(_other(f), on="k").group_by("name2").agg(col("x").sum().alias("s"))
    ),
    "group_first": lambda f, d: (
        f.join(_other(f), on="k")
        .group_by("name2")
        .agg(col("x").first().alias("a"), col("id2").last().alias("b"))
    ),
    "group_not_split": lambda f, d: (
        f.join(d, on="k").group_by("g").agg(col("x").median().alias("m"))
    ),
    "group_twice": lambda f, d: (
        f.group_by("k", "g")
        .agg(col("x").sum().alias("s"))
        .group_by("g")
        .agg(col("s").first().alias("first"), col("s").max().alias("hi"))
    ),
    "distinct": lambda f, d: f.join(d, on="k").select("g", "name").distinct(),
    "distinct_on": lambda f, d: f.join(d, on="k").distinct("name"),
    "sort_ties": lambda f, d: f.join(_other(f), on="k").sort("g"),
    "top_ties": lambda f, d: f.join(d, on="k").top_k(30, by="name"),
    "head": lambda f, d: f.join(_other(f), on="k").head(70),
    "tail": lambda f, d: f.join(_other(f), on="k").tail(70),
    "group_head": lambda f, d: f.join(d, on="k").group_by("name").head(2),
    "filter_select": lambda f, d: (
        f.join(d, on="k")
        .filter(col("x") > 0)
        .select("id", (col("x") * 2).alias("twice"))
    ),
    "concat": lambda f, d: concat([f, f]),
    "concat_of_joins": lambda f, d: concat(
        [
            f.select("id", "k"),
            f.join(_other(f), on="k").select("id", "k"),
            f.join(d, on="k").select("id", "k"),
        ]
    ),
    "concat_group": lambda f, d: (
        concat([f, f]).group_by("g").agg(col("id").count().alias("n"))
    ),
}


def _other(f):
    return f.filter(col("i32") < 40).select(
        "k", col("id").alias("id2"), (col("i32") % 7).alias("name2")
    )


@pytest.mark.parametrize("n", [1, 3, 30])
@pytest.mark.parametrize("name", list(ROW_ORDER))
def test_rows_come_back_in_order(fact, dim, sizes, name, n):
    query = ROW_ORDER[name](fact, dim)
    whole = query.collect(use_physical_planner=True)
    assert len(whole)
    tm.assert_frame_equal(simulate(staged(query), n), whole, rtol=1e-9)


def test_only_ordered_steps_have_positions(fact, dim, monkeypatch):
    monkeypatch.setattr(cost, "BROADCAST_MAX_ROWS", 0)
    joined = fact.join(dim, on="k")
    sorts = joined.sort("id", "name").select("id")
    assert carries_positions(staged(joined).root)
    totals = joined.agg(col("x").sum().alias("s"))
    for query in (fact, totals):
        assert not any(map(carries_positions, staged(query).steps))
    # the sort sees the order of the join, and nothing above the sort does
    by_node = {type(s.node).__name__: s for s in staged(sorts).steps}
    assert carries_positions(by_node["Join"])
    assert not carries_positions(by_node["Sort"])


def test_positions_that_are_refused(fact, dim, monkeypatch):
    monkeypatch.setattr(cost, "BROADCAST_MAX_ROWS", 0)
    with pytest.raises(NotImplementedError, match="order of an outer join"):
        simulate(staged(fact.join(dim, on="k", how="outer")), 3)
    clash = fact.select("k", col("id").alias("__row_position_0__"))
    with pytest.raises(NotImplementedError, match="starts with"):
        simulate(staged(clash.join(dim, on="k")), 3)


@pytest.mark.parametrize("n", [1, 3])
def test_missing_values_in_a_column_planned_as_integers(tmp_path, n):
    # a row with a missing key is in no group, and its total is missing
    frame = pd.DataFrame({"k": range(12), "x": [1.0, np.nan, 2.0] * 4})
    frame.to_parquet(tmp_path / "t.parquet", row_group_size=2)
    total = col("k").cum_sum().over("x").alias("total")
    query = scan(tmp_path / "t.parquet").with_columns(total)
    for last in (col("k").shift(1), col("total").cum_sum(), col("total").min()):
        whole = query.with_columns(last.alias("last"))
        expected = whole.collect(use_physical_planner=True)
        try:
            result = simulate(staged(whole), n)
        except NotImplementedError:
            continue
        tm.assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    "value",
    [
        lit(1).sum().over("k"),
        # the largest of all rows, or the row before: not known to a worker that has
        # only the rows of its groups
        col("x").max().sum().over("k"),
        (col("x") - col("x").max()).min().over("k"),
        col("id").shift(1).sum().over("k"),
        # of one row, on every worker
        lit(1).sum(),
        lit(2).cum_sum(),
        lit(1).sum().over(),
    ],
)
def test_windows_and_constants(fact, value):
    query = fact.with_columns(value.alias("r"))
    whole = query.collect(use_physical_planner=True)
    tm.assert_frame_equal(simulate(staged(query), 3), whole)


def test_concat_with_rows_that_one_worker_has(fact):
    small = pd.DataFrame({"id": [1, 5], "k": [2, 3]})
    ours = fact.select("id", "k")
    top = ours.sort("id", descending=True).head(3)
    for frames in ([ours, small.lazy()], [small.lazy(), ours], [top, ours, top]):
        both = concat(frames)
        sums = both.group_by("k").agg(col("id").sum().alias("s")).sort("k")
        for query in (both, sums, both.agg(col("id").sum().alias("s"))):
            result = simulate(staged(query), 3)
            tm.assert_frame_equal(result, query.collect())


def test_what_it_cannot_run_raises(tables, fact):
    with pytest.raises(NotImplementedError, match="index"):
        simulate(staged(fact.set_index("k")), 2)
    with pytest.raises(ValueError, match="at least 1"):
        simulate(staged(fact), 0)


def test_equal_keys_of_any_type_go_to_one_worker():
    frames = [
        pd.DataFrame({"a": pd.array([0, 1, 2, None], dtype=dtype), "t": text})
        for dtype in ("Int64", "float64", "Float32", "int64[pyarrow]")
        for text in (
            pd.array(["u", "v", None, "w"], dtype="str"),
            pd.Series(["u", "v", None, "w"], dtype="object"),
            pd.Categorical(["u", "v", None, "w"]),
        )
    ]
    where = set()
    for frame in frames:
        parts, worker = by_hash(frame, ("a", "t"), 5)
        where.add(tuple(worker))
        for i, part in enumerate(parts):
            tm.assert_frame_equal(part, frame[worker == i].reset_index(drop=True))
        tm.assert_frame_equal(before_hash(together(parts), worker), frame)
    assert len(where) == 1


def test_equal_text_goes_to_one_worker():
    values = ["a", "", "\u00e9" * 9, None, "http://x/" * 20, "b"]
    dtypes = [
        "str",
        "object",
        "category",
        "string[python]",
        "string[pyarrow]",
        *(pd.ArrowDtype(t) for t in (pa.string(), pa.large_string())),
    ]
    where = set()
    for dtype in dtypes:
        column = pd.Series(values, dtype=dtype)
        # also when the values start within a buffer
        for frame in (column, pd.concat([column, column])[len(values) :]):
            frame = frame.reset_index(drop=True).to_frame("t")
            where.add(tuple(by_hash(frame, ("t",), 1000)[1]))
    # beside values that are not text
    mixed = pd.DataFrame({"t": pd.Series([*values, 1.5, b"a"], dtype=object)})
    where.add(tuple(by_hash(mixed, ("t",), 1000)[1][: len(values)]))
    assert len(where) == 1
    assert len(set(where.pop())) == len(values)


def test_text_that_is_not_utf8():
    frame = pd.DataFrame({"t": pd.Series(["\ud800", "a", "\ud800"], dtype=object)})
    worker = by_hash(frame, ("t",), 1000)[1]
    assert worker[0] == worker[2] != worker[1]


@pytest.mark.parametrize(
    "categories, dtype",
    [
        ([1, 2], "float64"),
        ([1.5, 2.0], "float64"),
        (pd.to_datetime(["2020", "2021"]), "datetime64[ms]"),
    ],
)
def test_categories_go_where_their_values_go(categories, dtype):
    column = pd.Series(pd.Categorical.from_codes([0, 1, -1, 0], categories))
    plain = column.astype(dtype)
    workers = [by_hash(c.to_frame("a"), ("a",), 1000)[1] for c in (column, plain)]
    tm.assert_numpy_array_equal(*workers)


@pytest.mark.parametrize("descending", [True, False])
def test_ranges_follow_the_sort(descending):
    frame = pd.DataFrame({"a": [3.0, np.nan, 1.0, 2.0, 3.0, 5.0, 1.0]})
    # the ranges are the same however the rows are cut into partitions
    frames = [frame[:2], frame[2:2], frame[2:]]
    ends = range_ends([sample(f, ["a"]) for f in frames], 3)
    cut = [by_range(f, f["a"], descending, ends["a"], 3) for f in frames]
    parts = [pd.concat(shares) for shares in zip(*cut, strict=True)]
    together = pd.concat([p.sort_values("a", ascending=not descending) for p in parts])
    expected = frame.sort_values("a", ascending=not descending)
    assert together["a"].tolist()[:-1] == expected["a"].tolist()[:-1]
    assert np.isnan(together["a"].iloc[-1])
    # equal keys share a worker
    assert all(sum((p["a"] == v).any() for p in parts) == 1 for v in (1, 2, 3, 5))


@pytest.mark.parametrize("descending", [True, False])
@pytest.mark.parametrize("dtype", ["Int64", "str", "datetime64[us]", "category"])
def test_ranges_of_other_types(dtype, descending):
    values = pd.Series(np.random.default_rng(0).integers(0, 50, 300))
    if dtype == "category":
        # sorted in the order of the categories, which is not that of the text
        order = pd.CategoricalDtype([str(v) for v in range(50)][::-1])
        values = values.astype("str").astype(order)
    else:
        values = values.astype(dtype)
    frame = pd.DataFrame({"a": values.mask(np.arange(300) % 7 == 0)})
    frames = [frame[:100], frame[100:]]
    ends = range_ends([sample(f, ["a"]) for f in frames], 4)
    cut = [by_range(f, f["a"], descending, ends["a"], 4) for f in frames]
    parts = [pd.concat(shares) for shares in zip(*cut, strict=True)]
    assert min(map(len, parts)) > 30
    ordered = [p.sort_values("a", ascending=not descending) for p in parts]
    expected = frame.sort_values("a", ascending=not descending)
    tm.assert_series_equal(pd.concat(ordered)["a"], expected["a"], check_index=False)


def test_categories_of_another_order_are_not_sorted_by():
    frames = [
        pd.DataFrame({"a": pd.Categorical(["x", "y"], categories=categories)})
        for categories in (["x", "y"], ["y", "x"])
    ]
    with pytest.raises(NotImplementedError, match="different categories"):
        range_ends([sample(f, ["a"]) for f in frames], 2)


def test_ranges_of_positions():
    # rows of three partitions with positions of two columns, many of them
    # with the same first one
    rng = np.random.default_rng(1)
    whole = pd.DataFrame({"p": rng.integers(0, 4, 500), "q": rng.integers(0, 90, 500)})
    frames = [
        whole[i::3].sort_values(["p", "q"]).reset_index(drop=True) for i in range(3)
    ]
    ends = range_ends([sample(f, ["p", "q"]) for f in frames], 5)
    cut = [by_position(f, ("p", "q"), ends, 5) for f in frames]
    parts = [
        pd.concat(shares).sort_values(["p", "q"]) for shares in zip(*cut, strict=True)
    ]
    assert min(map(len, parts)) > 70
    expected = whole.sort_values(["p", "q"], ignore_index=True)
    tm.assert_frame_equal(pd.concat(parts, ignore_index=True), expected)


def test_partitions_of_different_types_are_refused():
    frames = [pd.DataFrame({"a": [1]}), pd.DataFrame({"a": [1.5]})]
    with pytest.raises(NotImplementedError, match="'a': int64 and float64"):
        together(frames)
    # one without rows has no say
    assert together([frames[0], frames[1][:0]])["a"].dtype == "int64"


@pytest.mark.parametrize(
    "test, groups",
    [
        (lambda: col("a") == 3, 2),
        (lambda: (col("a") > 5) & (col("t").str.len() == 1), 3),
        # which groups can hold one of many values depends on the pyarrow version
        (lambda: col("a").isin(list(range(2, 2000))), None),
        (lambda: col("a") > 100, 0),
        # nothing that statistics can tell
        (lambda: col("t").str.len() == 1, 10),
    ],
)
def test_row_groups_that_cannot_match_are_not_divided(tmp_path, test, groups):
    frame = pd.DataFrame({"a": np.arange(400) // 50, "t": "x", "x": np.arange(400)})
    frame.to_parquet(tmp_path / "f.parquet", row_group_size=40)
    query = scan(str(tmp_path / "f.parquet")).filter(test())
    plan = plan_distributed(query._get_optimized_plan())
    tasks = Tasks(plan, 2, None)
    (step,) = [s for s in plan.steps if isinstance(s.node, ParquetSource)]
    parts = tasks._parts(step.node, step)
    counts = [sum(len(f.row_groups) for f in p.files) for p in parts]
    assert groups is None or sum(counts) == groups
    assert max(counts) - min(counts) <= 1
    tm.assert_frame_equal(simulate(plan, 3), query.collect(use_physical_planner=True))
