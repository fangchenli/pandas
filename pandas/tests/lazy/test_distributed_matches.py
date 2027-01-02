"""Rows of a large join input that are looked up in the keys of the other input before
they move, and the cutting of rows on several threads."""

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
from pandas.lazy.distributed import (
    exchange,
    plan_distributed,
)
from pandas.lazy.distributed.exchange import (
    KeyFilter,
    before_hash,
    by_hash,
    keys_in,
)
from pandas.lazy.distributed.local import LocalWorkers
from pandas.lazy.distributed.run import Run
from pandas.lazy.distributed.simulate import _InTurn

N = 20_000


@pytest.fixture(autouse=True)
def small_sizes(monkeypatch):
    monkeypatch.setattr(cost, "KEYS_FIRST_MIN_ROWS", 10_000)
    monkeypatch.setattr(cost, "BROADCAST_MAX_ROWS", 10)
    monkeypatch.setattr(cost, "MERGE_ON_ONE_MAX_ROWS", 10)


@pytest.fixture(scope="module", params=["int64", "Int64", "str", "datetime64[ns]"])
def tables(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp("matches")
    rng = np.random.default_rng(3)
    lines = pd.DataFrame({"k": rng.integers(0, 5_000, N), "x": rng.normal(size=N)})
    orders = pd.DataFrame({"o": rng.permutation(5_000), "day": np.arange(5_000) % 50})
    for frame, key in ((lines, "k"), (orders, "o")):
        if request.param == "str":
            frame[key] = "order " + frame[key].astype("str")
        elif request.param == "datetime64[ns]":
            frame[key] = pd.to_datetime(frame[key], unit="D")
        else:
            frame[key] = frame[key].astype(request.param)
        if request.param in ("Int64", "str"):
            frame.loc[::70, key] = None
    lines.to_parquet(folder / "lines.parquet", row_group_size=3_000)
    orders.to_parquet(folder / "orders.parquet", row_group_size=700)
    return scan(str(folder / "lines.parquet")), scan(str(folder / "orders.parquet"))


def _joined(tables, how, lines_first):
    lines, orders = tables
    few = orders.filter(col("day") < 5)
    if lines_first:
        return lines.join(few, left_on="k", right_on="o", how=how)
    return few.join(lines, left_on="o", right_on="k", how=how)


def _sent(query, n=4):
    """The most rows that a stage returned but the last, which joins."""
    plan = plan_distributed(query._get_optimized_plan())
    run = Run(plan, n, _InTurn())
    expected = query.collect(use_physical_planner=True)
    tm.assert_frame_equal(run.result(), expected)
    # (what the keys were stored as is gone too)
    assert not [name for name in run.runtime.store._values if name.startswith("keys")]
    last = max(part.stage for part in run.stage_runs)
    rows = {}
    for part in run.stage_runs:
        rows[part.stage] = rows.get(part.stage, 0) + part.rows
    return max(n_rows for stage, n_rows in rows.items() if stage != last)


@pytest.mark.parametrize(
    "how, lines_first, fewer",
    [
        ("inner", True, True),
        ("inner", False, True),
        ("semi", True, True),
        ("semi", False, True),
        ("right", True, True),
        ("left", False, True),
        ("anti", False, True),
        # every row of the large input is needed
        ("left", True, False),
        ("anti", True, False),
        ("right", False, False),
    ],
)
def test_rows_without_a_match_stay(tables, how, lines_first, fewer):
    sent = _sent(_joined(tables, how, lines_first))
    assert sent < N * 0.15 if fewer else sent == N


def test_not_for_most_rows(tables, monkeypatch):
    monkeypatch.setattr(cost, "MATCHES_MOST", 0.01)
    assert _sent(_joined(tables, "inner", True)) == N


def test_not_for_many_copies_of_the_keys(tables, monkeypatch):
    monkeypatch.setattr(cost, "KEYS_SENT_MOST", 0.01)
    assert _sent(_joined(tables, "inner", True)) == N


def test_rows_that_others_read_too(tables):
    lines, orders = tables
    few = orders.filter(col("day") < 5)
    groups = lines.group_by("k").agg(col("x").max().alias("most"))
    joined = lines.join(few, left_on="k", right_on="o").join(groups, on="k")
    _sent(joined.sort("k", "x"))


def test_no_keys_at_all(tables):
    lines, orders = tables
    none = orders.filter((col("day") > 20) & (col("day") * 2 < 10))
    _sent(lines.join(none, left_on="k", right_on="o"))


def test_on_worker_processes(tables):
    query = _joined(tables, "inner", True)
    plan = plan_distributed(query._get_optimized_plan())
    with LocalWorkers(2, threads=2, n_partitions=3) as workers:
        result = workers.run(plan)
        last = max(part.stage for part in workers.stage_runs)
        most = max(part.rows for part in workers.stage_runs if part.stage != last)
    tm.assert_frame_equal(result, query.collect(use_physical_planner=True))
    assert most < N / 3 * 0.15


@pytest.mark.parametrize("slice_rows", [7, 1 << 17])
@pytest.mark.parametrize("rows", [0, 1, 7, 1_000])
def test_cut_in_slices(monkeypatch, slice_rows, rows):
    monkeypatch.setattr(exchange, "SLICE", slice_rows)
    rng = np.random.default_rng(1)
    numbers = rng.integers(-50, 50, rows)
    frame = pd.DataFrame(
        {
            "i": numbers,
            "f": numbers / 4,
            "t": pd.array(numbers.astype(str), dtype="str"),
            "o": pd.Series([None if v == 3 else v for v in numbers], dtype=object),
            "c": pd.Categorical(numbers % 5),
            "m": pd.array(numbers, dtype="Int64"),
            "d": numbers.astype("M8[s]"),
            "z": pd.to_datetime(numbers, unit="s", utc=True),
            "b": numbers > 0,
        },
        index=np.arange(rows) + 5,
    )
    for keys in (("i",), ("f", "t"), ("o", "c"), ("m", "d", "z", "b")):
        shares, worker = by_hash(frame, keys, 5)
        assert len(shares) == 5
        for i, share in enumerate(shares):
            expected = frame[worker == i].reset_index(drop=True)
            tm.assert_frame_equal(share, expected)
        # equal keys are on one worker
        places = frame.assign(worker=worker).groupby(list(keys), dropna=False)
        assert (places["worker"].nunique() == 1).all()
        whole = before_hash(pd.concat(shares), worker)
        tm.assert_frame_equal(whole, frame.reset_index(drop=True))


def test_key_filter():
    rng = np.random.default_rng(2)
    there = pd.DataFrame({"a": rng.permutation(1 << 18)[: 1 << 16]})
    parts = [keys_in(part, ("a",)) for part in (there[:100], there[100:], there[:0])]
    found = KeyFilter(parts)
    others = pd.DataFrame({"b": np.arange(1 << 18, dtype="float64")})
    rows = found.rows(others, ("b",))
    assert (np.diff(rows) > 0).all()
    assert set(there["a"]) <= set(rows)
    # few others pass
    assert len(rows) - len(there) < 0.05 * len(others)
