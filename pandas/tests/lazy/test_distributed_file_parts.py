"""Partitions of files that are in the order of a key: no value of it is on two of them,
so that groups and joins by it need no exchange."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm

pytest.importorskip("pyarrow")

from pandas.lazy import (
    col,
    cost,
    scan,
)
from pandas.lazy.distributed import plan_distributed
from pandas.lazy.distributed.file_parts import (
    apart_by,
    parts_of,
)
from pandas.lazy.distributed.run import Run
from pandas.lazy.distributed.simulate import _InTurn
from pandas.lazy.frame import LazyDataFrame

N = 6_000


@pytest.fixture(autouse=True)
def small_sizes(monkeypatch):
    monkeypatch.setattr(cost, "KEYS_FIRST_MIN_ROWS", 1_000)
    monkeypatch.setattr(cost, "BROADCAST_MAX_ROWS", 10)
    monkeypatch.setattr(cost, "MERGE_ON_ONE_MAX_ROWS", 10)


def _lines():
    """Five lines an order; 20 orders a row group."""
    order = np.arange(N) // 5 * 3
    return pd.DataFrame({"order": order, "x": np.arange(N) % 37})


def _write(frame, path, per_group=100):
    frame.to_parquet(path, row_group_size=per_group)
    return scan(str(path))


def _frame(plan):
    return LazyDataFrame(plan, plan.resolve_schema())


def _source(query):
    return query._get_optimized_plan()


def _run(query, n=4):
    """Runs ``query``, checks it, and returns what moved: the kinds of exchange."""
    if "how='outer'" in query.explain():
        # the order of its rows is not known, so all of them are counted
        names = query.columns
        query = query.group_by(*names).agg(col(names[0]).count().alias("n"))
        query = query.sort(*names)
    plan = plan_distributed(query._get_optimized_plan())
    run = Run(plan, n, _InTurn())
    expected = query.collect(use_physical_planner=True)
    tm.assert_frame_equal(run.result(), expected)
    return [exchange.kind for exchange in run.plan.exchanges]


@pytest.mark.parametrize("dtype", ["int64", "int32", "datetime64[us]"])
def test_no_value_in_two_parts(tmp_path, dtype):
    frame = _lines()
    frame["order"] = frame["order"].astype("int64").astype(dtype)
    source = _source(_write(frame, tmp_path / "lines.parquet"))
    apart = apart_by(source, 4)
    assert apart.columns == {"order"}
    parts = parts_of(source, 4, "order")
    values = [set(_frame(source.part(part)).collect()["order"]) for part in parts]
    assert sum(map(len, values)) == frame["order"].nunique()
    assert [min(v) for v in values[1:]] == [pd.Series([c])[0] for c in apart.cuts]


@pytest.mark.parametrize(
    "change", ["unsorted", "missing", "overlap", "few", "text", "float"]
)
def test_cut_by_rows(tmp_path, change):
    frame = _lines()
    per_group = 100
    if change == "unsorted":
        frame = frame.iloc[::-1]
    elif change == "missing":
        frame["order"] = frame["order"].astype("Int64")
        frame.loc[50, "order"] = None
    elif change == "overlap":
        # every row group ends in the middle of an order
        per_group = 101
        frame["order"] = np.arange(N) // 101 + (np.arange(N) % 101 == 100)
    elif change == "few":
        # one value has most of the rows
        frame["order"] = np.maximum(np.arange(N) - 4_500, 0)
    else:
        kind = "str" if change == "text" else "float64"
        frame["order"] = (frame["order"] + 10_000).astype(kind)
    query = _write(frame, tmp_path / "lines.parquet", per_group)
    source = _source(query)
    assert apart_by(source, 4) is None
    assert len(parts_of(source, 4, None)) == 4
    _run(query.group_by("order").agg(col("x").sum().alias("s")))


def test_cut_inside_and_between_files(tmp_path):
    frame = _lines()
    folder = tmp_path / "lines"
    folder.mkdir()
    for i in range(3):
        part = frame.iloc[i * 2_000 : (i + 1) * 2_000]
        part.to_parquet(folder / f"part-{i}.parquet", row_group_size=130)
    query = scan(str(folder / "*.parquet"))
    source = _source(query)
    assert apart_by(source, 3).cuts == (1_200, 2_400)
    # (the other row groups end in the middle of an order, but for every 10th)
    kinds = _run(query.group_by("order").agg(col("x").sum().alias("s")), 3)
    assert kinds == ["gather"]


def test_operations_without_exchange(tmp_path):
    lines = _write(_lines(), tmp_path / "lines.parquet")
    other = lines.select(col("order").alias("o"), "x").filter(col("x") > 3)
    queries = [
        lines.group_by("order").agg(col("x").median().alias("m")),
        other.group_by("o", "x").agg(col("x").count().alias("n")),
        lines.select("order", "x").distinct(),
        lines.with_columns(col("x").sum().over("order").alias("s")),
        lines.group_by("order").head(2),
    ]
    for query in queries:
        assert set(_run(query)) <= {"gather"}
    # not by another column, nor by what is made of this one
    assert len(_run(lines.group_by("x").agg(col("order").sum().alias("s")))) > 1
    made = lines.select((col("order") % 7).alias("order"), "x")
    assert len(_run(made.group_by("order").agg(col("x").median().alias("m")))) > 1


@pytest.mark.parametrize("how", ["inner", "left", "right", "outer", "semi", "anti"])
@pytest.mark.parametrize("same_name", [True, False])
def test_join_where_rows_are(tmp_path, how, same_name):
    lines = _write(_lines(), tmp_path / "lines.parquet")
    sums = lines.group_by("order").agg(col("x").sum().alias("total"))
    sums = sums.filter(col("total") > 80)
    if same_name:
        joined = lines.join(sums, on="order", how=how)
    else:
        sums = sums.select(col("order").alias("o"), "total")
        joined = lines.join(sums, left_on="order", right_on="o", how=how)
    for query in (
        joined,
        sums.join(lines, left_on=sums.columns[0], right_on="order", how=how),
    ):
        kinds = _run(query)
        # (the rows of an outer join are put in order at the end)
        assert "hash" not in kinds or how == "outer"
        for key in {"order", "o"} & set(query.columns):
            _run(query.group_by(key).agg(col(query.columns[-1]).sum().alias("s")))


def test_files_cut_at_other_values(tmp_path):
    lines = _write(_lines(), tmp_path / "lines.parquet")
    orders = pd.DataFrame({"o": np.arange(2_000), "day": np.arange(2_000) % 9})
    orders = _write(orders, tmp_path / "orders.parquet")
    for how in ("inner", "left", "right", "outer"):
        joined = lines.join(orders, left_on="order", right_on="o", how=how)
        assert "hash" in _run(joined)
        _run(joined.group_by("order").agg(col("day").sum().alias("s")))


def test_filtered_scans(tmp_path):
    # a filter that leaves out row groups moves the cuts
    lines = _write(_lines(), tmp_path / "lines.parquet")
    late = lines.filter(col("order") > 1_500)
    late = late.group_by("order").agg(col("x").sum().alias("total"))
    _run(lines.join(late, on="order"))
    _run(late.join(lines, on="order", how="right"))


@pytest.mark.parametrize("used", [True, False])
def test_few_groups_first(tmp_path, used, monkeypatch):
    """The groups that pass a filter leave out rows of another file, if few."""
    monkeypatch.setattr(cost, "BROADCAST_MAX_ROWS", 200)
    lines = _write(_lines(), tmp_path / "lines.parquet")
    ids = np.random.default_rng(3).permutation(4_000)
    orders = pd.DataFrame({"o": ids, "customer": np.arange(4_000) % 900})
    orders = _write(orders, tmp_path / "orders.parquet")
    customers = pd.DataFrame({"c": np.arange(900), "name": np.arange(900) * 2})
    customers = _write(customers, tmp_path / "customers.parquet")
    large = lines.group_by("order").agg(col("x").sum().alias("total"))
    large = large.filter(col("total") > (150 if used else 20))
    query = orders.join(customers, left_on="customer", right_on="c").join(
        large, left_on="o", right_on="order"
    )
    plan = plan_distributed(query._get_optimized_plan())
    run = Run(plan, 4, _InTurn())
    tm.assert_frame_equal(run.result(), query.collect(use_physical_planner=True))
    moved = sorted(
        sum(part.rows for part in run.stage_runs if part.stage == stage)
        for stage in {part.stage for part in run.stage_runs}
    )
    assert (moved[-1] < 1_000) == used, moved
