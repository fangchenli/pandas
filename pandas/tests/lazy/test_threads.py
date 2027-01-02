"""``compute.lazy.threads`` sets how many threads every parallel stage of
the lazy engine uses."""

import os
import signal
import sys
import threading
import time

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
    threads,
)
from pandas.lazy.cost import MAX_WORKERS


def test_default_is_usable_cpus_capped():
    assert pd.get_option("compute.lazy.threads") is None
    assert threads.thread_count() == min(MAX_WORKERS, threads.usable_cpus())


@pytest.mark.parametrize("n", [1, 2, 3])
def test_option_sets_thread_count(n):
    with pd.option_context("compute.lazy.threads", n):
        assert threads.thread_count() == n
    assert threads.thread_count() == min(MAX_WORKERS, threads.usable_cpus())


@pytest.mark.parametrize("bad", [0, -1, 1.5, "4", True])
def test_option_rejects(bad):
    with pytest.raises(ValueError, match="positive integer or None"):
        pd.set_option("compute.lazy.threads", bad)


def test_shared_pool_follows_the_option(monkeypatch):
    monkeypatch.setattr(threads, "usable_cores", lambda: 8)
    try:
        with pd.option_context("compute.lazy.threads", 2):
            pool = threads.shared_pool("lazy-test")
            assert pool._max_workers == 2
            assert threads.shared_pool("lazy-test") is pool
            assert threads.shared_pool("lazy-test-capped", 1)._max_workers == 1
            assert threads.shared_pool("lazy-test-fixed", workers=5)._max_workers == 5
        with pd.option_context("compute.lazy.threads", 3):
            again = threads.shared_pool("lazy-test")
            assert again is not pool
            assert again._max_workers == 3
            assert threads.shared_pool("lazy-test-fixed", workers=5)._max_workers == 5
    finally:
        for name in ("lazy-test", "lazy-test-capped", "lazy-test-fixed"):
            threads._pools.pop(name).shutdown()


@pytest.mark.parametrize("n", [1, 2, 5])
def test_queries_agree_at_any_thread_count(n):
    rng = np.random.default_rng(0)
    rows = 400_000
    df = pd.DataFrame(
        {
            "k": rng.integers(0, 50, rows),
            "j": rng.integers(0, 2_000, rows),
            "v": rng.integers(0, 1_000, rows).astype(np.float64),
            "d": rng.integers(0, 3_000, rows),
        }
    )
    dim = pd.DataFrame({"j": np.arange(2_000), "w": np.arange(2_000) % 7})

    def run():
        return (
            df.lazy()
            .filter((col("d") >= 100) & (col("d") <= 2_500))
            .join(dim.lazy(), on="j")
            .group_by("k", "w")
            .agg(col("v").sum().alias("s"), col("v").count().alias("c"))
            .sort("k", "w")
            .collect(use_physical_planner=True)
        )

    expected = run()
    before = {t.name for t in threading.enumerate()}
    with pd.option_context("compute.lazy.threads", n):
        result = run()
        after = {t.name for t in threading.enumerate()} - before
    tm.assert_frame_equal(result, expected)
    # no pool grew past the option
    for prefix in ("lazy-join", "lazy-groupby", "lazy-arrow-elementwise"):
        named = [name for name in after if name.startswith(prefix + "_")]
        assert len(named) <= n, (prefix, named)


def test_threads_for_the_rows(monkeypatch):
    monkeypatch.setattr(threads, "usable_cores", lambda: 16)
    with pd.option_context("compute.lazy.threads", 16):
        found = [threads.threads_for(n, 100) for n in (0, 99, 100, 199, 200, 400, 9000)]
        assert found == [1, 1, 4, 7, 8, 16, 16]
        # no part has fewer rows than one of four has at the least number of rows
        spans = threads.in_parts(150, lambda lo, hi: (lo, hi), 100)
        assert spans == [(0, 25), (25, 50), (50, 75), (75, 100), (100, 125), (125, 150)]
    with pd.option_context("compute.lazy.threads", 2):
        assert threads.threads_for(9000, 100) == 2
    # one for each core, not for each of its hardware threads
    monkeypatch.setattr(threads, "usable_cores", lambda: 8)
    with pd.option_context("compute.lazy.threads", 16):
        assert threads.threads_for(9000, 100) == 8
    with pd.option_context("compute.lazy.threads", 4):
        assert threads.threads_for(9000, 100) == 4


def test_usable_cores():
    assert 1 <= threads.usable_cores() <= threads.usable_cpus()


@pytest.mark.parametrize(
    "limits, expected",
    [
        ({"cpu.max": "150000 100000\n"}, 2),
        ({"cpu.max": "max 100000\n"}, None),
        ({"cpu.cfs_quota_us": "300000\n", "cpu.cfs_period_us": "100000\n"}, 3),
        ({"cpu.cfs_quota_us": "-1\n", "cpu.cfs_period_us": "100000\n"}, None),
        ({}, None),
    ],
)
def test_cpus_of_a_container(monkeypatch, tmp_path, limits, expected):
    inner = tmp_path / "pod"
    inner.mkdir()
    for name, value in limits.items():
        (inner / name).write_text(value, encoding="ascii")
    monkeypatch.setattr(threads, "control_groups", lambda kind: [inner, tmp_path])
    found = threads._cpus_of_container.__wrapped__()
    assert found == expected
    monkeypatch.setattr(threads, "_cpus_of_container", lambda: found)
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: range(64), raising=False)
    assert threads.usable_cpus() == (expected or 64)
    assert threads.thread_count() == (expected or MAX_WORKERS)


def test_arrow_use_threads():
    from concurrent.futures import ThreadPoolExecutor

    with pd.option_context("compute.lazy.threads", 2):
        assert threads.arrow_use_threads()
        # inside one of the engine's pools the cores are taken
        with ThreadPoolExecutor(1, thread_name_prefix="lazy-test") as pool:
            assert not pool.submit(threads.arrow_use_threads).result()
    with pd.option_context("compute.lazy.threads", 1):
        assert not threads.arrow_use_threads()


def test_pool_map_runs_tasks_on_the_caller_too():
    # the caller takes tasks instead of waiting, and they run as if on the
    # pool (no fan-out from inside it)
    pool = threads.shared_pool("lazy-test-map", workers=2)
    try:
        caller = threading.current_thread().name

        def where(i):
            return i, threading.current_thread().name, threads.on_engine_thread()

        got = list(pool.map(where, range(4)))
        assert [i for i, _, _ in got] == [0, 1, 2, 3]
        assert all(name == caller or name.startswith("lazy-test") for _, name, _ in got)
        assert all(on for _, _, on in got)
        assert list(pool.map(where, [7])) == [(7, caller, True)]
        assert not threads.on_engine_thread()
        assert list(pool.map(where, [])) == []
        assert list(pool.map(lambda a, b: a + b, [1, 2], [10, 20])) == [11, 22]
    finally:
        threads._pools.pop("lazy-test-map").shutdown()


@pytest.mark.parametrize("failing", [0, 2])
def test_pool_map_raises_in_order(failing):
    pool = threads.shared_pool("lazy-test-raise", workers=2)
    try:

        def run(i):
            if i == failing:
                raise ValueError(i)
            return i

        results = pool.map(run, range(4))  # raised in its turn
        seen = []
        with pytest.raises(ValueError, match=str(failing)):
            seen.extend(results)
        assert seen == list(range(failing))
    finally:
        threads._pools.pop("lazy-test-raise").shutdown()


def test_pool_tasks_after_a_failed_one_do_not_run():
    pool = threads.shared_pool("lazy-test-raise", workers=1)
    ran = []

    def run(i):
        ran.append(i)
        if i == 1:
            raise ValueError(i)

    try:
        with pytest.raises(ValueError, match="1"):
            list(pool.map(run, range(5)))
        assert ran == [0, 1]
    finally:
        threads._pools.pop("lazy-test-raise").shutdown()


def test_no_more_tasks_at_once_than_threads(monkeypatch):
    # (two callers, each with a pool of its own, as for the inputs of a join)
    monkeypatch.setattr(threads, "_LONGEST_WAIT", 20)
    names = ["lazy-test-a", "lazy-test-b"]
    lock = threading.Lock()
    running, most = 0, 0

    def run():
        nonlocal running, most
        with threads.core_turn(), lock:  # (its own turn: not a second one)
            running += 1
            most = max(most, running)
        time.sleep(0.002)
        with lock:
            running -= 1

    with pd.option_context("compute.lazy.threads", 2):
        try:
            pools = [threads.shared_pool(n, workers=4, takes_turns=True) for n in names]
            for task in [pool.submit(run) for _ in range(10) for pool in pools]:
                task.result(timeout=20)
        finally:
            for name in names:
                threads._pools.pop(name).shutdown()
    assert most == 2


def test_turn_not_waited_for_for_ever(monkeypatch):
    # who holds the turns may wait for the one that asks
    monkeypatch.setattr(threads, "_LONGEST_WAIT", 0.01)
    with pd.option_context("compute.lazy.threads", 1):
        pool = threads.shared_pool("lazy-test-turn", workers=1, takes_turns=True)
        try:
            with threads.core_turn():
                assert pool.submit(int).result(timeout=20) == 0
            with threads.core_turn():  # (given back once)
                assert threads._turns[1].empty()
        finally:
            threads._pools.pop("lazy-test-turn").shutdown()
    assert threads._turns[1].qsize() == 1


def test_pool_map_does_not_wait_for_a_thread_without_a_turn(monkeypatch):
    monkeypatch.setattr(threads, "_LONGEST_WAIT", 20)
    with pd.option_context("compute.lazy.threads", 1):
        pool = threads.shared_pool("lazy-test-turn", workers=2, takes_turns=True)
        try:
            with threads.core_turn():
                began = time.perf_counter()
                assert list(pool.map(abs, [-1, -2, -3])) == [1, 2, 3]
                assert time.perf_counter() - began < 10
        finally:
            threads._pools.pop("lazy-test-turn").shutdown()


def test_pool_shut_down_by_its_own_thread():
    # as when garbage of a failed query is collected there
    pool = threads.LazyPool(max_workers=2)
    assert pool.submit(pool.shutdown).result(timeout=20) is None
    with pytest.raises(RuntimeError, match="after shutdown"):
        pool.submit(int)


def test_input_threads_fan_out():
    # a thread that runs an input of a join is no worker of the pools it waits for
    pool = threads.shared_pool(threads.INPUTS_PREFIX, workers=8)
    assert pool.submit(threads.on_engine_thread).result() is False
    other = threads.shared_pool("lazy-other", workers=2)
    assert other.submit(threads.on_engine_thread).result() is True


@pytest.mark.skipif(sys.platform != "linux", reason="processes are forked on Linux")
@pytest.mark.filterwarnings("ignore:.*fork:DeprecationWarning")
def test_a_fork_after_a_query_runs_queries(tmp_path):
    # It waited forever for the threads of the parent, which it does not have
    pytest.importorskip("pyarrow")
    path = tmp_path / "rows.parquet"
    df = pd.DataFrame({"k": np.arange(40_000) % 7, "v": np.arange(40_000.0)})
    df.to_parquet(path, row_group_size=4_000)
    want = df[df["v"] > 9].groupby("k", as_index=False)["v"].sum()

    def query():
        rows = scan(path).filter(col("v") > 9)
        return rows.group_by("k").agg(col("v").sum().alias("v")).sort("k").collect()

    tm.assert_frame_equal(query(), want)
    child = os.fork()
    if child == 0:
        os._exit(0 if query().equals(want) else 1)
    for _ in range(600):
        ended, status = os.waitpid(child, os.WNOHANG)
        if ended:
            assert status == 0
            return
        time.sleep(0.05)
    os.kill(child, signal.SIGKILL)
    os.waitpid(child, 0)
    pytest.fail("the query of the forked process did not end")
