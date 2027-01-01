"""Cutting a query into stages for several workers."""

import ast
import json
from pathlib import Path

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
import pandas.lazy
from pandas.lazy import (
    col,
    concat,
    cost,
    scan,
)
from pandas.lazy.distributed import (
    parts,
    plan_distributed,
)
from pandas.lazy.distributed.placement import (
    ONE_WORKER,
    Placement,
    join_placement,
)
from pandas.lazy.distributed.properties import (
    CARRY_FUNCTIONS,
    MERGEABLE_AGGREGATES,
)
from pandas.lazy.distributed.summary import _FUNCTIONS
from pandas.lazy.expr_props import (
    ORDER_FREE_AGGREGATES,
    ORDER_SENSITIVE_FUNCTIONS,
    ROW_WISE_FUNCTIONS,
)
from pandas.lazy.plan import Join

pytest.importorskip("pyarrow")


@pytest.fixture
def tables(tmp_path):
    """A large and a small table in files, and one like the large."""
    n = 60
    big = pd.DataFrame(
        {
            "k": np.arange(n) % 7,
            "g": np.arange(n) % 3,
            "x": np.arange(n, dtype="float64"),
            "t": pd.date_range("2020", periods=n),
        }
    )
    paths = {"big": big, "other": big.rename(columns={"x": "y"}), "small": big[:5]}
    for name, frame in paths.items():
        frame.to_parquet(tmp_path / f"{name}.parquet")
    return {name: scan(str(tmp_path / f"{name}.parquet")) for name in paths}


@pytest.fixture
def all_large(monkeypatch):
    """Nothing is small enough to broadcast or to merge on one worker."""
    monkeypatch.setattr(cost, "BROADCAST_MAX_ROWS", 0)
    monkeypatch.setattr(cost, "MERGE_ON_ONE_MAX_ROWS", 0)


def staged(frame):
    return plan_distributed(frame._get_optimized_plan())


def moves(frame):
    """The kinds of the exchanges, without the one that returns the result."""
    plan = staged(frame)
    return sorted(e.kind for e in plan.exchanges if e is not plan.result)


def test_every_function_has_a_class():
    # rank needs the whole order, linear interpolation the next valid value
    # and its distance; an aggregate that does not merge needs whole groups
    everything = {"rank", "dense_rank", "interpolate_linear"}
    unmerged = {"median", "quantile", "n_unique"}
    known = ORDER_SENSITIVE_FUNCTIONS | ORDER_FREE_AGGREGATES
    classes = [CARRY_FUNCTIONS, MERGEABLE_AGGREGATES, everything, unmerged]
    assert frozenset().union(*classes) == known
    assert sum(map(len, classes)) == len(known)
    assert not known & ROW_WISE_FUNCTIONS
    # the functions planned with a summary are those that it can compute
    rolling = {name for name in CARRY_FUNCTIONS if name.startswith("rolling_")}
    assert CARRY_FUNCTIONS - rolling == _FUNCTIONS


def test_row_wise_query_only_returns_its_result(tables):
    plan = staged(tables["big"].filter(col("x") > 3).select("k", "x"))
    assert len(plan.stages) == 1
    assert plan.stages[0].split
    assert plan.result.kind == "gather"
    assert plan.result.with_positions


def test_frame_in_memory_stays_on_one_worker():
    df = pd.DataFrame({"k": [1, 2], "x": [1.0, 2.0]})
    plan = staged(df.lazy().group_by("k").agg(col("x").sum().alias("s")))
    assert plan.exchanges == []
    assert not plan.stages[0].split


def test_merging_aggregate(tables, all_large):
    frame = tables["big"].group_by("k").agg(col("x").mean().alias("m"))
    plan = staged(frame)
    assert moves(frame) == ["hash"]
    assert [step.role for step in plan.steps] == ["whole", "partial", "merge"]
    assert plan.exchanges[0].keys == ("k",)


def test_small_merge_runs_on_one_worker(tables):
    frame = tables["big"].group_by("k").agg(col("x").sum().alias("s"))
    plan = staged(frame)
    assert moves(frame) == ["gather"]
    assert plan.result is None
    assert plan.fallbacks == []


def test_aggregate_that_does_not_merge_moves_rows(tables, all_large):
    frame = tables["big"].group_by("k").agg(col("x").median().alias("m"))
    assert moves(frame) == ["hash"]
    assert [step.role for step in staged(frame).steps] == ["whole", "whole"]


def test_whole_table_median_is_not_split(tables):
    plan = staged(tables["big"].agg(col("x").median().alias("m")))
    assert len(plan.fallbacks) == 1


def test_groups_already_together_are_not_moved(tables, all_large):
    big, other = tables["big"], tables["other"]
    frame = (
        big.join(other.select("k", "y"), on="k")
        .group_by("k", "g")
        .agg(col("y").sum().alias("s"))
        .group_by("k")
        .agg(col("s").max().alias("m"))
    )
    # the join puts equal k together, which is enough for both group-bys
    assert moves(frame) == ["hash", "hash"]


def test_placement_is_lost_with_its_column(tables, all_large):
    big = tables["big"]
    frame = (
        big.group_by("k", "g")
        .agg(col("x").sum().alias("s"))
        .select((col("k") + 1).alias("k"), "s")
        .group_by("k")
        .agg(col("s").sum().alias("s"))
    )
    assert moves(frame) == ["hash", "hash"]


def test_grouping_by_part_of_the_hashed_keys_moves(tables, all_large):
    frame = (
        tables["big"]
        .group_by("k", "g")
        .agg(col("x").sum().alias("s"))
        .group_by("k")
        .agg(col("s").sum().alias("s"))
    )
    # equal k with different g are on different workers
    assert moves(frame) == ["hash", "hash"]


@pytest.mark.parametrize(
    "how, expected",
    [
        ("inner", "broadcast"),
        ("left", "broadcast"),
        ("semi", "broadcast"),
        ("anti", "broadcast"),
        # its unmatched rows are in the result: once, not once per worker
        ("right", "hash"),
        ("outer", "hash"),
    ],
)
def test_small_right_input(tables, monkeypatch, how, expected):
    monkeypatch.setattr(cost, "BROADCAST_MAX_ROWS", 10)
    small = tables["small"].select("k", col("x").alias("z"))
    frame = tables["big"].join(small, on="k", how=how)
    assert set(moves(frame)) == {expected}


def test_small_left_input_of_right_join(tables, monkeypatch):
    monkeypatch.setattr(cost, "BROADCAST_MAX_ROWS", 10)
    small = tables["small"].select("k", col("x").alias("z"))
    assert moves(small.join(tables["big"], on="k", how="right")) == ["broadcast"]


def test_second_join_on_the_same_key_moves_one_input(tables, all_large):
    big, other = tables["big"], tables["other"]
    a = other.select(col("k").alias("k2"), col("y").alias("y2"))
    frame = big.join(a, left_on="k", right_on="k2").join(
        other.select(col("k").alias("k3"), "y"), left_on="k2", right_on="k3"
    )
    assert moves(frame) == ["hash", "hash", "hash"]


def test_groups_are_made_where_the_next_join_reads_them(tables, all_large):
    big, other = tables["big"], tables["other"]
    right = other.select("k", "y")
    once = big.distinct("k", "g", "x")
    assert moves(once.join(right, on="k")) == ["hash", "hash"]
    grouped = big.group_by("g", "k").agg(col("x").sum().alias("x"))
    renamed = grouped.filter(col("x") > 1).select(col("k").alias("q"), "x")
    joined = renamed.join(right, left_on="q", right_on="k")
    assert moves(joined) == ["hash", "hash"]
    # a join by something else that the groups have
    assert moves(grouped.join(right, left_on="x", right_on="y")) == ["hash"] * 3


def test_groups_move_by_all_keys_before_a_small_join(tables, monkeypatch):
    monkeypatch.setattr(cost, "BROADCAST_MAX_ROWS", 10)
    monkeypatch.setattr(cost, "MERGE_ON_ONE_MAX_ROWS", 0)
    once = tables["big"].distinct("k", "g", "x")
    plan = staged(once.join(tables["small"].select("k", "t"), on="k"))
    (moved,) = (e for e in plan.exchanges if e.kind == "hash")
    assert moved.keys == ("k", "g", "x")


def test_number_of_parts(tables, all_large, monkeypatch):
    big, other = tables["big"], tables["other"]
    joined = staged(big.join(other.select("k", "y"), on="k"))
    # four columns of eight bytes in the larger input
    for part_bytes, expected in ((1 << 30, 12), (60 * 32 // 36, 36), (1, 120)):
        monkeypatch.setattr(parts, "PART_BYTES", part_bytes)
        assert parts.parts_for(joined, 12) == expected
    assert parts.parts_for(joined, 500) == 500
    # no rows move but those of the groups
    assert parts.parts_for(staged(big.filter(col("x") > 1)), 12) == 12


def test_sort_and_top_k(tables, all_large):
    assert moves(tables["big"].sort("x")) == ["range"]
    top = tables["big"].sort("x").head(3)
    assert moves(top) == ["gather"]
    assert staged(top).fallbacks == []


@pytest.mark.parametrize("rows", ["head", "tail"])
def test_head_and_tail_cut_each_partition_first(tables, rows):
    plan = staged(getattr(tables["big"], rows)(3))
    assert [step.role for step in plan.steps] == ["whole", "partial", "merge"]


def test_running_total_keeps_rows_in_place(tables):
    frame = tables["big"].select(col("x").cum_sum().alias("c"))
    assert moves(frame) == ["summary"]


def test_running_total_after_a_shuffle(tables, all_large):
    other = tables["other"].select("k", "y")
    frame = tables["big"].join(other, on="k").select(col("y").cum_sum().alias("c"))
    # neighbouring rows are apart after the join
    assert moves(frame) == ["hash", "hash", "range", "summary"]


def test_compare_with_whole_column_mean(tables):
    frame = tables["big"].filter(col("x") > col("x").mean())
    assert moves(frame) == ["summary"]


def test_windows_share_an_exchange(tables, all_large):
    frame = tables["big"].select(
        col("x").sum().over("k").alias("a"),
        col("x").rank().over(["k", "g"]).alias("b"),
    )
    plan = staged(frame)
    assert moves(frame) == ["hash"]
    assert plan.exchanges[0].keys == ("k",)


@pytest.mark.parametrize(
    "exprs",
    [
        [col("x").rank().alias("r")],
        [col("x").sum().over("k").alias("a"), col("x").sum().over("g").alias("b")],
        [col("x").sum().over("k").alias("a"), col("x").cum_sum().alias("b")],
        [col("x").shift().cum_sum().alias("a")],
    ],
)
def test_no_strategy_runs_on_one_worker(tables, exprs):
    plan = staged(tables["big"].select(*exprs))
    assert len(plan.fallbacks) == 1
    assert plan.result is None


def test_time_operations(tables, all_large):
    big, other = tables["big"], tables["other"]
    right = other.select("k", "t", "y")
    assert moves(big.join_asof(right, on="t", by="k")) == ["hash", "hash"]
    assert len(staged(big.join_asof(right, on="t")).fallbacks) == 1


def test_concat_of_split_inputs(tables, all_large):
    frame = concat([tables["big"], tables["small"]])
    assert moves(frame) == []
    assert moves(frame.distinct("k")) == ["hash"]


@pytest.mark.parametrize(
    "build, seen",
    [
        # the keys of the sort tell all groups apart
        (lambda f: f.group_by("k").agg(col("x").sum().alias("s")).sort("k"), False),
        # groups with equal sums stay in the order of their first rows
        (lambda f: f.group_by("k").agg(col("x").sum().alias("s")).sort("s"), True),
        # nor does a running sum over the groups come out the same in any order
        (
            lambda f: (
                f.group_by("k")
                .agg(col("x").sum().alias("s"))
                .sort(col("s").cum_sum(), "k")
            ),
            True,
        ),
        (lambda f: f.group_by("k").agg(col("x").sum().alias("s")), True),
        (lambda f: f.group_by("k").agg(col("x").first().alias("s")).sort("k"), True),
        (lambda f: f.agg(col("x").sum().alias("s")), False),
        (lambda f: f.agg(col("x").last().alias("s")), True),
        (lambda f: f.distinct().sort("k", "g", "x", "t"), False),
        (lambda f: f.distinct("k").sort("k"), True),
    ],
)
def test_rows_carry_positions_only_where_order_is_seen(tables, all_large, build, seen):
    plan = staged(build(tables["big"]))
    assert plan.exchanges[0].with_positions is seen


def test_shared_subplan_is_one_stage(tables, all_large):
    totals = tables["big"].group_by("k").agg(col("x").sum().alias("s"))
    best = totals.agg(col("s").max().alias("s"))
    plan = plan_distributed(totals.join(best, on="s")._plan)
    partials = [s for s in plan.steps if s.role == "partial" and "'k'" in repr(s.node)]
    assert len(partials) == 1
    assert "in place" not in plan.to_text().split("Stage 2")[0]
    numbers = [stage.number for stage in plan.stages]
    assert numbers == list(range(1, len(numbers) + 1))
    for stage in plan.stages:
        assert all(read.number < stage.number for read in stage.reads)


def test_explain(tables):
    frame = tables["big"].group_by("k").agg(col("x").sum().alias("s"))
    text = frame.explain(distributed=True)
    assert "Stage 1 (every worker)" in text
    assert "<- stage 1: gather" in text
    parsed = json.loads(frame.explain(distributed=True, format="json"))
    assert [stage["split"] for stage in parsed["stages"]] == [True, False]
    with pytest.raises(ValueError, match="Unknown format"):
        frame.explain(distributed=True, format="tree")
    with pytest.raises(ValueError, match="cannot both"):
        frame.explain(distributed=True, physical=True)


# ---------------------------------------------------------------------------
# What the planner claims about a join's output, checked on real rows
# ---------------------------------------------------------------------------

N_PARTS = 3


def _part_of(frame, columns):
    """The worker each row's ``columns`` hash to; missing values are 0."""
    values = frame[list(columns)].astype("float64").fillna(0)
    weights = np.arange(1, len(values.columns) + 1)
    return (values.to_numpy() @ weights).astype("int64") % N_PARTS


JOIN_KEYS = [
    {"on": ("a",)},
    {"on": ("a", "b")},
    {"left_on": ("a",), "right_on": ("c",)},
    {"left_on": ("a", "b"), "right_on": ("b", "a")},
]


def _sides():
    rng = np.random.default_rng(3)
    left = pd.DataFrame(rng.integers(0, 9, (40, 3)), columns=["a", "b", "u"])
    right = pd.DataFrame(rng.integers(4, 13, (40, 3)), columns=["a", "b", "c"])
    # a column with the value of a key on one side only
    left["b"] = np.where(left["u"] > 4, left["a"], left["b"])
    return left, right


@pytest.mark.parametrize("keys", JOIN_KEYS, ids=str)
@pytest.mark.parametrize("how", ["inner", "left", "right", "outer", "semi", "anti"])
@pytest.mark.parametrize("moved", ["both", "left", "right"])
def test_join_placement_holds(how, keys, moved):
    left, right = _sides()
    if (moved == "left" and how not in ("inner", "right")) or (
        moved == "right" and how in ("right", "outer")
    ):
        pytest.skip("not an input this join may broadcast")
    node = Join(left.lazy()._plan, right.lazy()._plan, how=how, **keys)
    pairs = node.key_pairs()
    left_keys, right_keys = zip(*pairs, strict=True)
    left_part, right_part = _part_of(left, left_keys), _part_of(right, right_keys)

    def side(names, broadcast):
        if broadcast:
            return ONE_WORKER
        return Placement(True, tuple(frozenset({n}) for n in names), in_order=False)

    placement = join_placement(
        node,
        side(left_keys, moved == "left"),
        side(right_keys, moved == "right"),
        pairs,
    )
    parts = []
    for i in range(N_PARTS):
        mine = left if moved == "left" else left[left_part == i]
        theirs = right if moved == "right" else right[right_part == i]
        joined = mine.lazy().join(theirs.lazy(), how=how, **_as_lists(keys))
        parts.append(joined.collect(use_physical_planner=True))
    whole = (
        left.lazy()
        .join(right.lazy(), how=how, **_as_lists(keys))
        .collect(use_physical_planner=False)
    )

    # the partitions together have the rows of the whole join
    together = pd.concat([part.astype("float64") for part in parts])
    order = list(whole.columns)
    tm.assert_frame_equal(
        together.sort_values(order).reset_index(drop=True),
        whole.astype("float64").sort_values(order).reset_index(drop=True),
    )
    # and each row is where the placement's columns say, whichever is taken
    if how in ("inner", "left", "semi", "anti", "right") or "on" in keys:
        assert placement.keys
    for pick in (min, max):
        names = [pick(entry) for entry in placement.keys]
        for i, part in enumerate(parts):
            if names:
                assert (_part_of(part, names) == i).all()


def _as_lists(keys):
    return {name: list(value) for name, value in keys.items()}


@pytest.mark.parametrize("how", ["inner", "left", "right", "semi", "anti"])
@pytest.mark.parametrize("moved", ["left", "right"])
def test_broadcast_join_keeps_runs_of_rows(how, moved):
    left, right = _sides()
    if (moved == "left") != (how == "right") and how != "inner":
        pytest.skip("not an input this join may broadcast")
    node = Join(left.lazy()._plan, right.lazy()._plan, on=("a",), how=how)
    sides = [Placement(True), Placement(True)]
    sides[0 if moved == "left" else 1] = ONE_WORKER
    placement = join_placement(node, *sides, node.key_pairs())
    stays = right if moved == "left" else left
    parts = []
    for rows in np.array_split(np.arange(len(stays)), N_PARTS):
        sides = (left, stays.iloc[rows]) if moved == "left" else (left, right)
        if moved == "right":
            sides = (stays.iloc[rows], right)
        joined = sides[0].lazy().join(sides[1].lazy(), on="a", how=how)
        parts.append(joined.collect(use_physical_planner=False).astype("float64"))
    whole = (
        left.lazy()
        .join(right.lazy(), on="a", how=how)
        .collect(use_physical_planner=False)
    )
    same = pd.concat(parts, ignore_index=True).equals(whole.astype("float64"))
    assert same is placement.in_order


def test_nothing_below_imports_the_distributed_planner():
    root = Path(pandas.lazy.__file__).parent
    allowed = {"frame.py"}
    importers = set()
    for path in root.rglob("*.py"):
        name = path.relative_to(root).as_posix()
        # captured code calls the engine from above, like a user
        if name.startswith(("distributed/", "capture/")):
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            modules = []
            if isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            if any(m.startswith("pandas.lazy.distributed") for m in modules):
                importers.add(name)
    assert importers == allowed
