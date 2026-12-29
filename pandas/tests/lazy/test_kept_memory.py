"""Memory of freed columns, used again while a query runs (``backends/kept_memory.py``),
and the memory that a query may have in a container (``backends/budget.py``)."""

import os
import threading
import time

import numpy as np
import pytest

from pandas._libs import (
    lazy_memory,
    lazy_morsel,
)

from pandas import DataFrame
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.backends import (
    budget,
    kept_memory as kept_memory_module,
)
from pandas.lazy.backends.budget import MemoryBudget
from pandas.lazy.backends.kept_memory import kept_memory

_MANY = 1 << 20


@pytest.fixture
def kept():
    """Arrays of the test come from the kept memory."""
    before = lazy_memory.use_kept_memory()
    if before is None:
        pytest.skip("NumPy has another memory handler, or the system none of ours")
    lazy_memory.give_back_idle()
    lazy_memory.keep_idle(1 << 28)
    yield
    lazy_memory.use_memory_of(before)
    lazy_memory.keep_idle(0)
    lazy_memory.give_back_idle()


def _address(arr):
    return arr.__array_interface__["data"][0]


def test_block_is_used_again(kept):
    first = np.ones(_MANY)
    address = _address(first)
    del first
    assert lazy_memory.idle_bytes() >= 8 * _MANY
    second = np.empty(_MANY - 1000)
    assert _address(second) == address
    assert lazy_memory.idle_bytes() == 0
    # much smaller arrays do not take a large block
    del second
    small = np.empty(_MANY // 8)
    assert _address(small) != address


def test_buffers_of_the_morsels(kept):
    # those of a worker are used by the next one, and by arrays
    buffers = lazy_morsel.MorselScratch(3, 1 << 16)
    assert lazy_memory.idle_bytes() == 0
    del buffers
    idle = lazy_memory.idle_bytes()
    assert idle >= (5 + 3 + 4) * 8 << 16
    buffers = lazy_morsel.MorselScratch(3, 1 << 16)
    assert lazy_memory.idle_bytes() == 0
    del buffers
    assert lazy_memory.idle_bytes() == idle


@pytest.mark.parametrize("n", [100, _MANY // 16, _MANY, 32 * _MANY])
def test_zeros_are_zeros(kept, n):
    used = np.ones(n)
    del used
    assert not np.zeros(n).any()


def test_resized(kept):
    arr = np.arange(100)
    for n in (_MANY, 4 * _MANY, 2 * _MANY, 50):
        kept_values = min(len(arr), n)
        arr.resize(n, refcheck=False)
        expected = np.arange(kept_values)
        # (what was cut off before came back as zeros)
        shown = arr[:kept_values]
        assert ((shown == expected) | (shown == 0)).all()
        assert (arr[:50] == np.arange(50)).all()


def test_least_recent_blocks_give_way(kept):
    lazy_memory.keep_idle(20 << 20)
    old, new = np.ones(_MANY), np.ones(2 * _MANY)
    address = _address(new)
    del old
    del new  # (both together are more than may be kept)
    assert lazy_memory.idle_bytes() <= 20 << 20
    assert _address(np.empty(2 * _MANY)) == address
    lazy_memory.keep_idle(1 << 20)
    used = np.ones(_MANY)
    del used
    assert lazy_memory.idle_bytes() <= 1 << 20


def test_on_threads(kept):
    failed = []

    def work(value):
        before = lazy_memory.use_kept_memory()
        try:
            for i in range(200):
                arr = np.full(_MANY // 8 + 1000 * (i % 7), value)
                if not (arr == value).all():
                    failed.append(value)
        finally:
            lazy_memory.use_memory_of(before)

    threads = [threading.Thread(target=work, args=(value,)) for value in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failed


def test_given_back_after_the_last_query(monkeypatch):
    monkeypatch.setattr(kept_memory_module, "_KEPT_SECONDS", 0.05)
    with kept_memory(MemoryBudget(1 << 30, explicit=False)):
        used = np.ones(_MANY)
        del used
        held = lazy_memory.idle_bytes()
        result = np.ones(_MANY)
    if not held:
        pytest.skip("no kept memory here")
    deadline = time.monotonic() + 10
    while kept_memory_module._giving_back and time.monotonic() < deadline:
        time.sleep(0.02)
    assert lazy_memory.idle_bytes() == 0
    # an array that outlives the query still is good, and goes with its last use
    assert result.sum() == _MANY
    del result
    assert lazy_memory.idle_bytes() == 0


def test_results_do_not_change():
    rng = np.random.default_rng(5)
    n = 300_000
    df = DataFrame({"k": rng.integers(0, 70_000, n), "v": rng.integers(0, 9, n)})
    lf = df.lazy().group_by("k").agg(col("v").sum().alias("s")).sort("k")
    expected = df.groupby("k", as_index=False).agg(s=("v", "sum"))
    results = [lf.collect() for _ in range(5)]
    for result in results:
        tm.assert_frame_equal(result, expected)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_child_process(kept):
    used = np.ones(_MANY)
    child = os.fork()
    if child == 0:
        good = np.ones(_MANY).sum() == _MANY == used.sum()
        os._exit(0 if good else 1)
    _, status = os.waitpid(child, 0)
    assert os.waitstatus_to_exitcode(status) == 0


class TestContainerLimit:
    @pytest.fixture(autouse=True)
    def _machine(self, monkeypatch, tmp_path):
        monkeypatch.setattr(budget, "_machine_memory", lambda: 100_000)
        monkeypatch.setattr(budget, "_memory_limits", lambda: self.limits)
        self.limits = []

    def _group(self, path, limit, **files):
        path.mkdir()
        for name, value in files.items():
            (path / name.replace("_", ".", 1)).write_text(value, encoding="ascii")
        self.limits.append((path, limit))

    def test_no_limit(self):
        assert budget.available_memory() == 100_000

    def test_what_the_limit_leaves(self, tmp_path):
        self._group(tmp_path / "a", 50_000, memory_current="20000\n")
        assert budget.available_memory() == 30_000
        # (files that were read again give way too)
        stat = "anon 5\ninactive_file 1000\nactive_file 3000\n"
        self._group(tmp_path / "b", 40_000, memory_current="30000", memory_stat=stat)
        assert budget.available_memory() == 14_000

    def test_a_large_limit(self, tmp_path):
        self._group(tmp_path / "a", 500_000, memory_current="20000")
        assert budget.available_memory() == 100_000

    def test_over_the_limit(self, tmp_path):
        self._group(tmp_path / "a", 50_000, memory_current="60000")
        assert budget.available_memory() == 1


def test_memory_is_given_back_for_what_the_query_holds(monkeypatch):
    # the tables were there before, whatever their size
    held, given = [10_000], []
    monkeypatch.setattr(budget, "_resident_bytes", lambda: held[0])
    monkeypatch.setattr(budget, "trim_heap", lambda: given.append(held[0]))
    monkeypatch.setattr(budget, "_LOOK_EVERY", -1)
    own = MemoryBudget(1000, explicit=False)
    own.trim()
    held[0] = 10_400
    own.trim()
    assert given == []
    held[0] = 10_600
    own.trim()
    assert given == [10_600]
    MemoryBudget(1000).trim()
    assert len(given) == 2
