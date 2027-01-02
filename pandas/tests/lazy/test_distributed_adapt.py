"""Planning the rest of a query again when the sizes of stages are known."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    cost,
    scan,
)

pytest.importorskip("pyarrow")

from pandas.lazy.distributed import (
    DistributedPlan,
    Exchange,
    plan_distributed,
)
from pandas.lazy.distributed.planner import Planner
from pandas.lazy.distributed.run import (
    Run,
    _better_later,
)
from pandas.lazy.distributed.simulate import _InTurn
from pandas.lazy.distributed.sizes import Sizes
from pandas.lazy.distributed.tasks import Tasks
from pandas.lazy.plan import (
    Aggregate,
    Join,
    ParquetSource,
)


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    path = tmp_path_factory.mktemp("adapt")
    rng = np.random.default_rng(3)
    n = 4000
    fact = pd.DataFrame(
        {"k": rng.integers(0, 400, n), "j": rng.integers(0, 50, n), "x": np.arange(n)}
    )
    dim = pd.DataFrame({"k": np.arange(400), "g": np.arange(400) % 7})
    for name, frame in {"fact": fact, "dim": dim}.items():
        frame.to_parquet(path / f"{name}.parquet", row_group_size=len(frame) // 8)
    return scan(path / "fact.parquet"), scan(path / "dim.parquet")


@pytest.fixture
def small_limits(monkeypatch):
    monkeypatch.setattr(cost, "BROADCAST_MAX_ROWS", 50)
    monkeypatch.setattr(cost, "MERGE_ON_ONE_MAX_ROWS", 50)


def run(query, n=4, adapt=True):
    """The final plan, after checking the result."""
    plan = plan_distributed(query._get_optimized_plan())
    execution = Run(plan, n, _InTurn())
    expected = query.collect(use_physical_planner=True)
    tm.assert_frame_equal(execution.result(adapt), expected)
    return execution


def kinds(plan):
    return sorted(e.kind for e in plan.exchanges)


# -- sizes -------------------------------------------------------------------


def test_join_with_a_small_table_is_not_small(tables):
    fact, dim = tables
    plan = fact.join(dim, on="k")._get_optimized_plan()
    # the engine takes the smaller input's
    assert plan.estimate_row_count() == 400
    assert Sizes({}).rows(plan) == 4000
    filtered = fact.join(dim.filter(col("k") < 100), on="k")._get_optimized_plan()
    assert 500 < Sizes({}).rows(filtered) < 2000


@pytest.mark.parametrize(
    "how, rows",
    [("inner", 4000), ("left", 4000), ("right", 4000), ("outer", 4000), ("anti", 4000)],
)
def test_join_sizes(tables, how, rows):
    fact, dim = tables
    assert Sizes({}).rows(fact.join(dim, on="k", how=how)._plan) == rows


def test_known_sizes_reach_the_nodes_above(tables):
    fact, dim = tables
    query = fact.filter(col("x") > 10).join(dim, on="k").filter(col("g") == 1)
    plan = query._plan
    (join,) = plan.children()
    known = Sizes({id(join.left): 40})
    assert known.rows(join) == 40
    assert known.rows(plan) < 40
    # the plan itself is as it was
    assert Sizes({}).rows(join) > 40


# -- plans -------------------------------------------------------------------


def test_input_that_turns_out_small_is_broadcast(tables, small_limits):
    fact, dim = tables
    # thought to keep a third of the rows
    few = dim.filter(col("k") + col("g") > 400)
    query = fact.join(few, on="k")
    assert "hash" in kinds(plan_distributed(query._get_optimized_plan()))
    execution = run(query)
    assert kinds(execution.plan) == ["broadcast", "gather"]
    # the large input was not stored on its own
    assert len(execution.stage_runs) == 2 * 4
    assert "hash" in kinds(run(query, adapt=False).plan)


def test_groups_that_turn_out_many_are_not_merged_on_one_worker(tables, small_limits):
    fact, _ = tables
    query = fact.group_by("k", "j").agg(col("x").sum().alias("s"))
    planner = Planner(query._get_optimized_plan(), n_partitions=4)
    for expected, kind in ((10, "gather"), (4000, "hash")):
        planner = planner.again(4)
        stage = planner.plan().stages[0]
        planner.start(stage)
        planner.finish(stage, expected)
        (moved,) = (e for e in planner.plan().exchanges if e.why != "result")
        assert moved.kind == kind
    run(query)


def test_filter_on_groups_is_known_before_the_other_input_moves(tables, small_limits):
    fact, dim = tables
    groups = fact.group_by("k").agg(col("x").sum().alias("s"))
    few = groups.filter(col("s") > 32_000).select(col("k").alias("big"))
    query = fact.join(few, left_on="k", right_on="big")
    assert 0 < len(few.collect(use_physical_planner=False)) < 50
    execution = run(query)
    (join,) = (s for s in execution.plan.steps if isinstance(s.node, Join))
    assert not isinstance(join.inputs[0], Exchange)
    assert join.inputs[1].kind == "broadcast"


def test_broadcast_when_it_moves_fewer_rows(tables, small_limits):
    fact, dim = tables
    query = fact.join(dim, on="k")
    # 400 rows are over the limit of 50, but 4 times 400 are fewer than 4000
    assert "hash" not in kinds(run(query, 4).plan)
    assert "hash" in kinds(run(query, 16).plan)


def test_started_stages_stay(tables, small_limits):
    fact, dim = tables
    query = fact.join(dim, on="k").group_by("j").agg(col("x").max().alias("m"))
    planner = Planner(query._get_optimized_plan(), n_partitions=16)
    plan = planner.plan()
    first = plan.stages[0]
    planner.start(first)
    for rows in (1, 10**9):
        planner.finish(first, rows)
        again = planner.plan()
        assert first.root in [stage.root for stage in again.stages]
        assert next(s for s in again.stages if s.root is first.root).number == 1
        assert len({s.number for s in again.stages}) == len(again.stages)


def test_inputs_that_wait_for_each_other(tables, small_limits):
    # each join would have the other one's input run first
    fact, dim = tables
    a, b = fact.filter(col("x") > 5), dim.filter(col("g") < 6)
    query = a.join(b, on="k").join(a.join(b, on="k", how="semi"), on="x")
    run(query, 16)
    plan = plan_distributed(query._get_optimized_plan())
    tasks = Tasks(plan, 16, _InTurn().store)
    everything = {stage.number for stage in plan.stages}
    assert _better_later(tasks, everything) == set()


def test_aggregate_nodes_keep_their_first_half(tables, small_limits):
    fact, _ = tables
    query = fact.group_by("k").agg(col("x").sum().alias("s"))
    execution = run(query)
    partial = [
        s
        for s in execution.plan.steps
        if isinstance(s.node, Aggregate) and s.role == "partial"
    ]
    assert len(partial) == 1
    # run once on each partition
    runs = [(r.stage, r.partition) for r in execution.stage_runs]
    assert len(runs) == len(set(runs))


# -- rows stored once --------------------------------------------------------


def test_equal_scans_run_once(tables, small_limits):
    fact, _ = tables

    def late():
        return scan(fact._plan.path).filter(col("x") > 100).select("k", "x")

    totals = late().group_by("k").agg(col("x").median().alias("m"))
    query = late().join(totals, on="k")
    plan = plan_distributed(query._get_optimized_plan())
    scans = [s for s in plan.steps if isinstance(s.node, ParquetSource)]
    assert len(scans) == 1
    run(query)


def test_scans_that_differ_stay_apart(tables):
    fact, _ = tables
    for one, other in [
        (fact.filter(col("x") > 1), fact.filter(col("x") > 2)),
        (fact.filter(col("x") == 1), fact.filter(col("x") == 1.0)),
        (fact.select("k", "x"), fact.select("k", "j")),
    ]:
        query = one.join(other, on="k")._get_optimized_plan()
        steps = plan_distributed(query).steps
        assert sum(isinstance(s.node, ParquetSource) for s in steps) == 2


def test_hashed_rows_are_stored_once(tables, small_limits):
    fact, dim = tables
    query = fact.join(dim, on="k")
    plan = plan_distributed(query._get_optimized_plan())
    runtime = _InTurn()
    result = Run(plan, 16, runtime).result()
    tm.assert_frame_equal(result, query.collect(use_physical_planner=True))
    assert {name.split("-")[0] for name in runtime.store._values} == {"stage"}


@pytest.mark.parametrize("ordered", [True, False])
def test_stage_cut_for_a_hash_can_be_moved_otherwise(tables, ordered):
    fact, _ = tables
    query = fact.filter(col("x") > 7)
    if not ordered:
        query = query.select("k", "x").sort("x")
    planner = Planner(query._get_optimized_plan(), n_partitions=3)
    (scanned, *_) = planner.plan().steps
    store = _InTurn().store
    hashed = planner.move(scanned, "hash", ("k",), ordered=ordered)
    first = Tasks(DistributedPlan(scanned, hashed), 3, store)
    (stage,) = first.plan.stages
    number = first.cut_at_once(stage)
    for i in range(3):
        first.run_stage(stage.number, (), None, number, i)
    assert first.is_cut(hashed)

    expected = query.collect(use_physical_planner=False)
    gathered = planner.move(scanned, "gather", ordered=True)
    second = DistributedPlan(scanned, gathered, {scanned: stage.number})
    result = Tasks(second, 3, store, 1, first).result()
    tm.assert_frame_equal(result, expected)

    # by other keys, from the rows as they were
    other = planner.move(scanned, "hash", ("x",), ordered=True)
    third = Tasks(DistributedPlan(scanned, other), 3, store, 2, first)
    assert not third.is_cut(other)
    for i in range(3):
        third.cut(0, None, i)
    parts = [third.received(other, i) for i in range(3)]
    assert all(part.frame["x"].is_monotonic_increasing for part in parts)
    rows = pd.concat([part.frame[expected.columns] for part in parts])
    rows = rows.sort_values("x", ignore_index=True)
    tm.assert_frame_equal(rows, expected)


def test_shared_cut_with_and_without_positions(tables):
    fact, _ = tables
    planner = Planner(fact._get_optimized_plan(), n_partitions=3)
    (scanned,) = planner.plan().steps
    tasks = Tasks(DistributedPlan(scanned, None), 3, _InTurn().store)
    plain = planner.move(scanned, "hash", ("k",), ordered=False)
    numbered = planner.move(scanned, "hash", ("k",), ordered=True)
    tasks.plan.exchanges += [plain, numbered]
    tasks._numbers = {id(plain): 0, id(numbered): 1}
    (stage,) = tasks.plan.stages
    number = tasks.cut_at_once(stage)
    assert number == 1
    for i in range(3):
        tasks.run_stage(stage.number, (), None, number, i)
    assert tasks.is_cut(plain) and tasks.is_cut(numbered)
    for i in range(3):
        one, other = tasks.received(plain, i), tasks.received(numbered, i)
        assert not one.positions and len(other.positions) == 1
        tm.assert_frame_equal(one.frame, other.frame[one.frame.columns])


def test_scan_that_moves_and_is_read_in_place(tables, small_limits):
    # the groups come from the scan where it is, the join hashes its rows
    fact, dim = tables
    query = fact.join(dim, on="k").join(
        fact.group_by("j").agg(col("x").max().alias("m")), on="j"
    )
    groups = fact.select("k", "x").group_by("k").agg(col("x").max().alias("m"))
    other = fact.select("k", "x").join(groups, on="k")
    monotone = fact.join(fact.distinct("j"), on="j", how="semi")
    for each in (query, other, monotone):
        for n in (1, 16):
            run(each, n)
            run(each, n, adapt=False)


def test_rows_are_not_cut_when_they_may_stay(tables, small_limits):
    fact, dim = tables
    # expected to be fewer than 500 rows, which is ten times the limit
    few = fact.filter(col("k") + col("j") > 440)
    plan = plan_distributed(dim.join(few, on="k")._get_optimized_plan())
    tasks = Tasks(plan, 16, _InTurn().store)
    moved = [e for e in plan.exchanges if e.kind == "hash"]
    assert len(moved) == 2
    left, right = (tasks.sender(exchange) for exchange in moved)
    for one, other in ((left, right), (right, left)):
        small = other.root.rows <= 500
        assert (tasks.cut_at_once(one, set()) is None) == small
        assert tasks.cut_at_once(one, {other.number}) is not None
        assert tasks.cut_at_once(one) is not None
    assert any(stage.root.rows <= 500 for stage in (left, right))
