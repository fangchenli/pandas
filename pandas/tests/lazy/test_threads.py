"""``compute.lazy.threads`` sets how many threads every parallel stage of
the lazy engine uses."""

import threading

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import threads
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


def test_shared_pool_follows_the_option():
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
    from pandas.lazy import col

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


def test_arrow_use_threads():
    from concurrent.futures import ThreadPoolExecutor

    with pd.option_context("compute.lazy.threads", 2):
        assert threads.arrow_use_threads()
        # inside one of the engine's pools the cores are taken
        with ThreadPoolExecutor(1, thread_name_prefix="lazy-test") as pool:
            assert not pool.submit(threads.arrow_use_threads).result()
    with pd.option_context("compute.lazy.threads", 1):
        assert not threads.arrow_use_threads()


def test_pool_map_runs_its_first_task_on_the_caller():
    # the caller does a share instead of waiting, and that share runs as if
    # on the pool (no fan-out from inside it)
    pool = threads.shared_pool("lazy-test-map", workers=2)
    try:
        caller = threading.current_thread().name

        def where(i):
            return i, threading.current_thread().name, threads.on_engine_thread()

        got = list(pool.map(where, range(4)))
        assert [i for i, _, _ in got] == [0, 1, 2, 3]
        assert got[0][1] == caller
        assert all(on for _, _, on in got)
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

        results = pool.map(run, range(4))  # nothing raised yet
        seen = []
        with pytest.raises(ValueError, match=str(failing)):
            seen.extend(results)
        assert seen == list(range(failing))
    finally:
        threads._pools.pop("lazy-test-raise").shutdown()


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
