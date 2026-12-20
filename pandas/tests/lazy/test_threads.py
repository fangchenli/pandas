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


def test_sized_pool_follows_the_option():
    pool = None
    try:
        with pd.option_context("compute.lazy.threads", 2):
            pool = threads.sized_pool(pool, "lazy-test")
            assert pool._max_workers == 2
            assert threads.sized_pool(pool, "lazy-test") is pool
            capped = threads.sized_pool(None, "lazy-test", 1)
            assert capped._max_workers == 1
            capped.shutdown()
        with pd.option_context("compute.lazy.threads", 3):
            again = threads.sized_pool(pool, "lazy-test")
            assert again is not pool
            assert again._max_workers == 3
            pool = again
    finally:
        if pool is not None:
            pool.shutdown()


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


def test_arrow_use_threads():
    from concurrent.futures import ThreadPoolExecutor

    with pd.option_context("compute.lazy.threads", 2):
        assert threads.arrow_use_threads()
        # inside one of the engine's pools the cores are taken
        with ThreadPoolExecutor(1, thread_name_prefix="lazy-test") as pool:
            assert not pool.submit(threads.arrow_use_threads).result()
    with pd.option_context("compute.lazy.threads", 1):
        assert not threads.arrow_use_threads()
