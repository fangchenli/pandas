"""
End-to-end regressions for the December 2026 correctness review.

One section per finding. Each test builds its expectation with plain eager
pandas and runs the query through the public lazy API.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import itertools
from pathlib import Path
import sys
import threading
import warnings

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.backends.convert import (
    LazyFallbackWarning,
    StrictModeError,
    conversion_ledger,
    record_fallback,
)
from pandas.lazy.physical import bounds
from pandas.lazy.threads import (
    LazyPool,
    in_context,
)

pa = pytest.importorskip("pyarrow")

PHYSICAL = [
    {"use_physical_planner": True},
    {"use_physical_planner": True, "optimize": False},
]
ALL_MODES = [{}, *PHYSICAL]


def _collect(q, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return q.collect(**kw)


# ---------------------------------------------------------------------------
# 1. a join whose order is visible keeps eager's order
# ---------------------------------------------------------------------------


def _join_tables():
    left = pd.DataFrame({"k": [2, 1], "bucket": [7, 7], "payload": [20, 10]})
    fact = pd.DataFrame({"k": np.tile([1, 2], 50_000)})
    dim = pd.DataFrame({"k": [1, 2]})
    return left, fact, dim


@pytest.mark.parametrize("kw", ALL_MODES)
def test_subset_distinct_after_joins_keeps_first_row(kw):
    left, fact, dim = _join_tables()
    q = (
        left.lazy()
        .join(fact.lazy(), on="k")
        .join(dim.lazy(), on="k")
        .distinct("bucket")
        .sort("bucket")
    )
    expected = (
        left.merge(fact, on="k")
        .merge(dim, on="k")
        .drop_duplicates("bucket")
        .reset_index(drop=True)
    )
    assert expected["payload"].tolist() == [20]
    tm.assert_frame_equal(_collect(q, **kw), expected)


@pytest.mark.parametrize("kw", ALL_MODES)
def test_sort_after_joins_keeps_tied_rows_in_join_order(kw):
    left, fact, dim = _join_tables()
    q = (
        left.lazy()
        .join(fact.lazy(), on="k")
        .join(dim.lazy(), on="k")
        .sort("bucket")
        .head(4)
    )
    expected = (
        left.merge(fact, on="k")
        .merge(dim, on="k")
        .sort_values("bucket", kind="stable")
        .head(4)
        .reset_index(drop=True)
    )
    tm.assert_frame_equal(_collect(q, **kw), expected)


def _chain_is_order_free(q, check_ties: bool = False) -> list[bool]:
    """``order_free`` of each join chain as it ran. Without ``check_ties``
    the decision layer does not let a sort check for ties in place of the
    chain's order (the strict rule)."""
    from pandas.lazy.engine import decisions
    from pandas.lazy.physical.join import chain as join_chain

    seen = []
    original = join_chain.PhysicalJoinChain.execute
    annotate = decisions.annotate_decisions

    def spy(self, context):
        seen.append(self.order_free)
        return original(self, context)

    def strict(graph, order_relaxed=False, check_ties=False):
        return annotate(graph, order_relaxed, False)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(join_chain.PhysicalJoinChain, "execute", spy)
        if not check_ties:
            mp.setattr(decisions, "annotate_decisions", strict)
        _collect(q, use_physical_planner=True)
    return seen


def test_order_free_join_needs_sort_keys_that_cannot_tie():
    left, fact, dim = _join_tables()
    joined = left.lazy().join(fact.lazy(), on="k").join(dim.lazy(), on="k")
    grouped = joined.group_by("bucket", "payload").agg(col("k").sum().alias("s"))
    # sorted on every group key: no two rows tie, the join's order is hidden
    assert _chain_is_order_free(grouped.sort("payload", "bucket")) == [True]
    # sorted on the aggregate, or on some of the keys: ties keep group order
    assert _chain_is_order_free(grouped.sort("s")) == [False]
    assert _chain_is_order_free(grouped.sort("bucket")) == [False]
    # a renamed key still counts; a recomputed one does not
    renamed = grouped.select(
        col("bucket").alias("b"), col("payload").alias("p"), col("s")
    )
    assert _chain_is_order_free(renamed.sort("b", "p")) == [True]
    recomputed = grouped.select((col("bucket") * 0).alias("bucket"), "payload", "s")
    assert _chain_is_order_free(recomputed.sort("bucket", "payload")) == [False]
    # subset distinct picks rows by order; whole-row distinct does not
    assert _chain_is_order_free(joined.distinct("bucket").sort("bucket")) == [False]
    assert _chain_is_order_free(joined.distinct().sort("k", "bucket", "payload")) == [
        True
    ]
    assert _chain_is_order_free(joined.distinct().sort("k")) == [False]
    # a sort that checks for ties lets the chain drop its order; when two
    # rows tie, the query runs again keeping it
    assert _chain_is_order_free(grouped.sort("s"), check_ties=True)[0]
    assert _chain_is_order_free(grouped.sort("bucket"), check_ties=True) == [
        True,
        False,
    ]


def test_relaxed_order_lets_a_final_sort_place_ties_freely():
    left, fact, dim = _join_tables()
    q = (
        left.lazy()
        .join(fact.lazy(), on="k")
        .join(dim.lazy(), on="k")
        .sort("bucket")
        .head(4)
    )
    result = _collect(q, use_physical_planner=True, order="relaxed")
    assert result["bucket"].tolist() == [7, 7, 7, 7]
    assert set(result["payload"]) <= {10, 20}


# ---------------------------------------------------------------------------
# 2. fused grouped aggregation returns groups in first-appearance order
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kw", PHYSICAL)
@pytest.mark.parametrize("n", [3, 300_000])
@pytest.mark.parametrize("key_dtype", ["string[pyarrow]", "str", "category", "int64"])
def test_filtered_group_by_keeps_first_appearance_order(key_dtype, n, kw):
    labels = np.array(["B", "A", "B"] * (n // 3))
    if key_dtype == "int64":
        key = pd.Series(np.where(labels == "B", 9, 4))
    else:
        key = pd.Series(labels).astype(key_dtype)
    df = pd.DataFrame({"g": key, "v": np.tile([10.0, 20.0, 30.0], n // 3)})
    q = df.lazy().filter(col("v") > 0).group_by("g").agg(col("v").sum().alias("s"))
    expected = (
        df[df["v"] > 0]
        .groupby("g", sort=False, observed=True)
        .agg(s=("v", "sum"))
        .reset_index()
    )
    result = _collect(q, **kw)
    assert result["g"].tolist() == expected["g"].tolist()
    tm.assert_series_equal(result["s"], expected["s"])
    first = _collect(q.head(1), **kw)
    assert first["g"].tolist() == expected["g"].tolist()[:1]


@pytest.mark.parametrize("kw", PHYSICAL)
def test_group_order_follows_first_kept_row_not_first_row(kw):
    # "A" appears first in the table, but its first row fails the filter
    n = 200_000
    df = pd.DataFrame(
        {
            "g": pd.array(["A", "B", "C", "A"] * (n // 4), dtype="string[pyarrow]"),
            "v": np.r_[-1.0, 1.0, -1.0, 1.0, np.ones(n - 4)],
        }
    )
    q = df.lazy().filter(col("v") > 0).group_by("g").agg(col("v").sum().alias("s"))
    expected = df[df["v"] > 0].groupby("g", sort=False).agg(s=("v", "sum"))
    result = _collect(q, **kw)
    assert result["g"].tolist() == expected.index.tolist() == ["B", "A", "C"]


# ---------------------------------------------------------------------------
# 3. count(expression) counts the expression's non-missing values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kw", ALL_MODES)
@pytest.mark.parametrize("n", [3, 300_000])
def test_count_of_computed_expression(n, kw):
    df = pd.DataFrame({"x": np.arange(n) % 3, "v": np.tile([1.0, np.nan, 3.0], n // 3)})
    q = df.lazy().filter(col("x") >= 0).select((col("v") * col("v")).count().alias("n"))
    result = _collect(q, **kw)
    assert result["n"].iloc[0] == (df["v"] * df["v"]).count() == n // 3 * 2

    grouped = (
        df.lazy()
        .filter(col("x") >= 0)
        .group_by("x")
        .agg((col("v") * col("v")).count().alias("n"), col("v").sum().alias("s"))
    )
    result = _collect(grouped, **kw)
    assert result["n"].tolist() == [n // 3, 0, n // 3]


# ---------------------------------------------------------------------------
# 4. fused predicates select exactly the rows eager pandas selects
# ---------------------------------------------------------------------------

_I64 = np.iinfo(np.int64)


def _predicate_frame(n: int) -> pd.DataFrame:
    reps = -(-n // 12)
    ints = np.array(
        [
            _I64.min,
            _I64.min + 1,
            -3,
            -1,
            0,
            1,
            2,
            3,
            7,
            2**53 + 1,
            _I64.max - 1,
            _I64.max,
        ]
    )
    floats = np.array(
        [-np.inf, -1e300, -1.5, -0.0, 0.0, 0.1, 0.5, 1.0, 2.5, 1e300, np.inf, np.nan]
    )
    f32 = np.array(
        [
            -np.inf,
            -3.5,
            -0.1,
            0.0,
            0.1,
            0.1,
            0.2,
            1.0,
            16777216.0,
            3e38,
            np.inf,
            np.nan,
        ],
        dtype=np.float32,
    )
    stamps = pd.DatetimeIndex(
        [
            pd.Timestamp(text) if text else pd.NaT
            for text in (
                "1700-01-01",
                "1969-12-31 23:59:59.999999",
                "1970-01-01",
                "1970-01-01 00:00:00.000001",
                "1999-12-31 23:59:59",
                "2000-01-01",
                "2000-01-01 00:00:01",
                "2100-06-01",
                "2149-12-31 23:59:59",
                "2150-01-01",
                "2200-01-01",
                None,
            )
        ]
    )
    return pd.DataFrame(
        {
            "i": np.tile(ints, reps)[:n],
            "f": np.tile(floats, reps)[:n],
            "f32": np.tile(f32, reps)[:n],
            "ds": np.tile(stamps.as_unit("s"), reps)[:n],
            "dms": np.tile(stamps.as_unit("ms"), reps)[:n],
            "dus": np.tile(stamps.as_unit("us"), reps)[:n],
            "dns": np.tile(stamps.as_unit("ns"), reps)[:n],
            "one": np.ones(n, dtype=np.int64),
            "v": np.ones(n),
        }
    )


_INT_LITERALS = [
    0,
    -1,
    3,
    _I64.min,
    _I64.max,
    2.5,
    -2.5,
    0.0,
    float(2**53),
    1e30,
    -1e30,
    np.nan,
    np.inf,
    -np.inf,
    np.int32(2),
    np.float32(2.5),
    np.uint64(3),
    np.uint8(3),
]
_FLOAT_LITERALS = [
    0,
    1,
    0.1,
    -0.0,
    0.5,
    np.nan,
    np.inf,
    -np.inf,
    1e300,
    np.float32(0.1),
    np.float64(0.1),
    np.int64(1),
    2**53 + 1,
]
_TIME_LITERALS = [
    pd.Timestamp("2150-01-01"),
    pd.Timestamp("2000-01-01"),
    pd.Timestamp("1970-01-01"),
    pd.Timestamp("1969-12-31 23:59:59.999999"),
    pd.Timestamp("2000-01-01 00:00:00.000000001"),
    pd.Timestamp("1970-01-01 00:00:00.000001"),
    pd.Timestamp("1600-01-01").as_unit("s"),
    np.datetime64("2000-01-01T00:00:01", "s"),
    np.datetime64("2100-06-01", "D"),
]
_PREDICATE_CASES = [
    *(("i", lit) for lit in _INT_LITERALS),
    *(("f", lit) for lit in _FLOAT_LITERALS),
    *(("f32", lit) for lit in _FLOAT_LITERALS),
    *((c, lit) for c in ("ds", "dms", "dus", "dns") for lit in _TIME_LITERALS),
]
_OPS = {
    "lt": lambda a, b: a < b,
    "le": lambda a, b: a <= b,
    "gt": lambda a, b: a > b,
    "ge": lambda a, b: a >= b,
    "eq": lambda a, b: a == b,
}


def _case_id(case):
    column, literal = case
    return f"{column}-{type(literal).__name__}-{literal!r}"[:60]


@pytest.mark.parametrize("n", [12, 120_000])
@pytest.mark.parametrize("case", _PREDICATE_CASES, ids=_case_id)
def test_fused_predicate_matches_eager(case, n):
    column, literal = case
    df = _predicate_frame(n)
    for name, op in _OPS.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mask = np.asarray(op(df[column], literal), dtype=bool)
        want_sum = float(mask.sum())
        for kw in PHYSICAL:
            what = f"{column} {name} {literal!r} n={n} {kw}"
            # filter + grouped aggregate (the fused aggregate kernels)
            got = _collect(
                df.lazy()
                .filter(op(col(column), literal))
                .group_by("one")
                .agg(col("v").sum().alias("s"), col("v").count().alias("c")),
                **kw,
            )
            got_sum = float(got["s"].iloc[0]) if len(got) else 0.0
            assert got_sum == want_sum, (what, got_sum, want_sum)
            # filter + ungrouped aggregate
            got = _collect(
                df.lazy()
                .filter(op(col(column), literal))
                .select(col("v").sum().alias("s")),
                **kw,
            )
            got_sum = float(got["s"].iloc[0]) if len(got) else 0.0
            assert got_sum == want_sum, what
            # a second predicate beside it (range intersection)
            got = _collect(
                df.lazy()
                .filter(op(col(column), literal) & (col("v") > 0))
                .group_by("one")
                .agg(col("v").sum().alias("s")),
                **kw,
            )
            got_sum = float(got["s"].iloc[0]) if len(got) else 0.0
            assert got_sum == want_sum, what


@pytest.mark.parametrize("case", _PREDICATE_CASES, ids=_case_id)
def test_closed_range_is_exact_or_declined(case):
    # the lowering used by the fused kernels, directly: a range it returns
    # must select eager's rows on every value, edge values included
    column, literal = case
    values = _predicate_frame(12)[column]
    dtype = values.dtype
    raw = values.to_numpy()
    for name, op in _OPS.items():
        closed = bounds.closed_range(dtype, name, literal)
        if closed is None:
            continue
        lo, hi = closed
        whole = bounds.unbounded(dtype)
        assert whole is not None
        if dtype.kind == "M":
            ints = raw.view("i8")
            got = (ints >= max(lo, whole[0])) & (ints <= min(hi, whole[1]))
        else:
            # the kernels compare float columns as float64
            wide = raw.astype(np.float64) if dtype.kind == "f" else raw
            got = (wide >= lo) & (wide <= hi)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            want = np.asarray(op(values, literal), dtype=bool)
        assert got.tolist() == want.tolist(), (column, name, literal, closed)


def test_closed_range_declines_what_it_cannot_express():
    i8 = np.dtype("int64")
    f8 = np.dtype("float64")
    assert bounds.closed_range(f8, "gt", np.nan) is None
    assert bounds.closed_range(i8, "lt", np.nan) is None
    assert bounds.closed_range(i8, "eq", "a") is None
    assert bounds.closed_range(np.dtype("M8[us]"), "lt", 5) is None
    assert (
        bounds.closed_range(
            np.dtype("M8[us]"), "lt", pd.Timestamp("2000-01-01", tz="UTC")
        )
        is None
    )
    assert bounds.unbounded(np.dtype("int32")) is None
    # INT64 min is an ordinary integer, and the missing value of a datetime
    assert bounds.closed_range(i8, "lt", 0) == (_I64.min, -1)
    assert bounds.unbounded(np.dtype("M8[ns]")) == (_I64.min + 1, _I64.max)


# ---------------------------------------------------------------------------
# 5. the engine's helper columns never shadow a user's column
# ---------------------------------------------------------------------------

_HELPER_NAMES = [
    "__first_row__",
    "__first_row__1",
    "__lazy_grp_code__",
    "__gid__",
    "__semi_pos__",
    "__sum_v__",
    "__count_v__",
    "__sum___first_row____",
    "__pre_0__",
    "__agg_0__",
    "__sort_key_0__",
    "__left_index_0__",
    "__fused_0",
]


@pytest.mark.parametrize("kw", ALL_MODES)
@pytest.mark.parametrize("key_dtype", ["int64", "string[pyarrow]", "str"])
@pytest.mark.parametrize("value_dtype", ["int64", "int64[pyarrow]", "float64"])
@pytest.mark.parametrize("name", _HELPER_NAMES)
def test_helper_named_column_aggregates_as_user_data(name, value_dtype, key_dtype, kw):
    keys = pd.Series(["a", "b", "a", "b", "a"]).astype(
        "string[pyarrow]" if key_dtype != "int64" else "object"
    )
    if key_dtype == "int64":
        keys = pd.Series([5, 3, 5, 3, 5])
    elif key_dtype == "str":
        keys = keys.astype("str")
    df = pd.DataFrame(
        {"g": keys, name: pd.array([10, 20, 30, 40, 50], dtype=value_dtype)}
    )
    q = (
        df.lazy()
        .group_by("g")
        .agg(
            col(name).sum().alias("s"),
            col(name).mean().alias("m"),
            col(name).count().alias("n"),
            col(name).n_unique().alias("u"),
        )
    )
    result = _collect(q, **kw)
    assert result["g"].tolist() == keys.tolist()[:2]
    assert result["s"].tolist() == [90, 60]
    assert result["m"].tolist() == [30.0, 30.0]
    assert result["n"].tolist() == [3, 2]
    assert result["u"].tolist() == [3, 2]
    # and as the name of an output
    q = df.lazy().group_by("g").agg(col(name).sum().alias(name))
    assert _collect(q, **kw)[name].tolist() == [90, 60]


@pytest.mark.parametrize("kw", ALL_MODES)
def test_helper_named_column_streamed_aggregation(kw):
    n = 200_000
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "g": pd.array(rng.choice(["a", "b", "c"], n), dtype="string[pyarrow]"),
            "__first_row__": pd.array(rng.integers(0, 100, n), dtype="int64[pyarrow]"),
            "__sum_v__": rng.normal(size=n),
            "v": rng.normal(size=n),
        }
    )
    q = (
        df.lazy()
        .filter(col("v") > -10)
        .group_by("g")
        .agg(
            col("__first_row__").sum().alias("s"),
            col("v").mean().alias("__count_v__"),
            col("__sum_v__").mean().alias("m"),
        )
    )
    expected = (
        df.groupby("g", sort=False)
        .agg(
            s=("__first_row__", "sum"),
            __count_v__=("v", "mean"),
            m=("__sum_v__", "mean"),
        )
        .reset_index()
    )
    result = _collect(q, **kw)
    tm.assert_frame_equal(result, expected, check_dtype=False, check_exact=False)


def test_semi_join_helper_name_is_free_for_keys():
    left = pd.DataFrame({"__semi_pos__": [1, 2, 3, 4], "v": [1.0, 2.0, 3.0, 4.0]})
    right = pd.DataFrame({"__semi_pos__": [2, 4, 4]})
    q = left.lazy().join(right.lazy().distinct(), on="__semi_pos__")
    for kw in ALL_MODES:
        assert _collect(q, **kw)["v"].tolist() == [2.0, 4.0]


def test_selection_column_name_is_reserved():
    df = pd.DataFrame({"__lazy_selection__": [1, 2]})
    with pytest.raises(NotImplementedError, match="__lazy_selection__"):
        df.lazy()


def test_fresh_name():
    from pandas.lazy.naming import (
        fresh_name,
        fresh_names,
    )

    assert fresh_name("__x__", {"a"}) == "__x__"
    assert fresh_name("__x__", {"__x__", "__x__1"}) == "__x__2"
    assert fresh_names(["__x__", "__x__"], {"__x__"}) == ["__x__1", "__x__2"]


# ---------------------------------------------------------------------------
# 6. strict mode and the conversion ledger belong to one query
# ---------------------------------------------------------------------------


def _strict_frames():
    df = pd.DataFrame({"g": [1, 1, 2] * 1000, "v": np.arange(3000.0)})
    df["b"] = df["v"] % 3 == 0
    # a grouped median of booleans has no kernel: handed to eager pandas,
    # which strict refuses
    falls_back = df.lazy().group_by("g").agg(col("b").median().alias("p"))
    native = df.lazy().group_by("g").agg(col("v").sum().alias("p"))
    return falls_back, native


def test_strict_query_is_not_failed_by_another_threads_fallback():
    falls_back, native = _strict_frames()
    with pytest.raises(StrictModeError):
        falls_back.collect(use_physical_planner=True, strict=True)
    native.collect(use_physical_planner=True, strict=True)

    stop = threading.Event()
    other = {"raised": 0, "passed": 0}

    def keep_falling_back():
        while not stop.is_set():
            try:
                falls_back.collect(use_physical_planner=True, strict=True)
                other["passed"] += 1
            except StrictModeError:
                other["raised"] += 1

    thread = threading.Thread(target=keep_falling_back)
    thread.start()
    try:
        for _ in range(200):
            native.collect(use_physical_planner=True, strict=True)
    finally:
        stop.set()
        thread.join()
    assert other["raised"] > 0
    assert other["passed"] == 0


def test_ledgers_of_concurrent_queries_do_not_mix():
    falls_back, native = _strict_frames()
    barrier = threading.Barrier(2)
    seen = {}

    def run(name, query):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with conversion_ledger() as ledger:
                barrier.wait()
                for _ in range(50):
                    query.collect(use_physical_planner=True)
        seen[name] = len(ledger.fallback_events)

    threads = [
        threading.Thread(target=run, args=("falls_back", falls_back)),
        threading.Thread(target=run, args=("native", native)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert seen["native"] == 0
    assert seen["falls_back"] >= 50


def test_nested_ledgers_both_record_and_unwind():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LazyFallbackWarning)
        with conversion_ledger() as outer:
            record_fallback("a", "outer only")
            with conversion_ledger() as inner:
                record_fallback("b", "both")
            record_fallback("c", "outer again")
        record_fallback("d", "nobody")
    assert [e.op for e in outer.fallback_events] == ["a", "b", "c"]
    assert [e.op for e in inner.fallback_events] == ["b"]


def test_nested_strict_scope_ends_with_its_block():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LazyFallbackWarning)
        with conversion_ledger() as outer:
            with conversion_ledger(raise_on_fallback=True):
                with pytest.raises(StrictModeError):
                    record_fallback("a", "strict inside")
            record_fallback("b", "lenient outside")
    assert [e.op for e in outer.fallback_events] == ["a", "b"]


def test_worker_thread_fallback_reaches_the_submitting_querys_ledger():
    pool = LazyPool(max_workers=2, thread_name_prefix="lazy-test")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", LazyFallbackWarning)
            with conversion_ledger() as ledger:
                pool.submit(record_fallback, "in-worker", "reason").result()
                list(pool.map(lambda i: record_fallback(f"map-{i}", "r"), range(3)))
            # the same (reused) worker threads, now outside any ledger
            pool.submit(record_fallback, "after", "reason").result()
            with conversion_ledger(raise_on_fallback=True):
                with pytest.raises(StrictModeError):
                    pool.submit(record_fallback, "strict", "reason").result()
    finally:
        pool.shutdown()
    assert sorted(e.op for e in ledger.fallback_events) == [
        "in-worker",
        "map-0",
        "map-1",
        "map-2",
    ]


def test_hand_started_thread_carries_the_ledger():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LazyFallbackWarning)
        with conversion_ledger() as ledger:
            carried = threading.Thread(
                target=in_context(lambda: record_fallback("carried", "r"))
            )
            bare = threading.Thread(target=lambda: record_fallback("bare", "r"))
            for t in (carried, bare):
                t.start()
                t.join()
    # (a thread of a free-threaded Python starts with the context by itself)
    inherits = getattr(sys.flags, "thread_inherit_context", False)
    expected = ["carried", "bare"] if inherits else ["carried"]
    assert [e.op for e in ledger.fallback_events] == expected


def test_strict_fallback_inside_a_worker_fails_only_its_query():
    # a fallback raised from the engine's own worker threads
    n = 400_000
    df = pd.DataFrame({"x": np.arange(n), "s": ["a", "b"] * (n // 2)})
    mixed = pd.DataFrame(
        {"x": np.arange(n), "y": pd.array(np.arange(n), dtype="int64[pyarrow]")}
    )
    native = df.lazy().filter(col("x") % 7 == 0).select((col("x") * 2).alias("d"))
    # NumPy and Arrow operands in one expression: a recorded coercion
    coerced = mixed.lazy().select((col("x") + col("y")).alias("d"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with conversion_ledger() as probe:
            coerced.collect(use_physical_planner=True)
    if not probe.fallback_events:
        pytest.skip("mixed-storage arithmetic no longer falls back")

    def strict(query):
        try:
            query.collect(use_physical_planner=True, strict=True)
            return "ok"
        except StrictModeError:
            return "strict"

    with ThreadPoolExecutor(4) as callers:
        jobs = [callers.submit(strict, coerced if i % 2 else native) for i in range(24)]
        results = [j.result() for j in jobs]
    assert results[0::2] == ["ok"] * 12
    assert results[1::2] == ["strict"] * 12


def test_every_engine_pool_carries_context():
    # a bare ThreadPoolExecutor would drop the query's ledgers in its workers
    root = Path(pd.__file__).parent / "lazy"
    offenders = [
        str(path.relative_to(root))
        for path in root.rglob("*.py")
        if path.name != "threads.py" and "ThreadPoolExecutor(" in path.read_text()
    ]
    assert offenders == []
    for a, b in itertools.pairwise([LazyPool, ThreadPoolExecutor]):
        assert issubclass(a, b)


# ---------------------------------------------------------------------------
# A group-by over a join sees the join's row order
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_right", [60, 5_000])
@pytest.mark.parametrize("optimize", [True, False])
@pytest.mark.parametrize("sort", [None, "k", "m"])
def test_group_by_over_join_with_small_left(n_right, optimize, sort):
    # a string group key and a left side under a quarter of the right: the
    # fused join-aggregate builds on the left and probes with the right
    rng = np.random.default_rng(4)
    left = pd.DataFrame({"k": [5, 1, 0, 6, 2, 3, 1], "v": np.arange(7.0)})
    right = pd.DataFrame(
        {
            "k": rng.integers(0, 12, n_right),
            "g": pd.array(rng.choice(["a", "b", "c"], n_right), dtype="str"),
            "x": np.arange(n_right),
        }
    )
    query = (
        left.lazy()
        .join(right.lazy(), on="k")
        .group_by("g", "k")
        .agg(col("x").first().alias("f"), col("v").max().alias("m"))
    )
    expected = (
        left.merge(right, on="k")
        .groupby(["g", "k"], sort=False)
        .agg(f=("x", "first"), m=("v", "max"))
        .reset_index()
    )
    if sort is not None:
        query = query.sort(sort)
        expected = expected.sort_values(sort, kind="stable", ignore_index=True)
    result = query.collect(use_physical_planner=True, optimize=optimize)
    tm.assert_frame_equal(result, expected)


@pytest.mark.parametrize("physical", [True, False])
def test_extremes_of_times_with_a_time_zone(physical):
    # an object column of Timestamps with a NaT (np.nanmin stands +inf in)
    times = pd.Series(pd.to_datetime(["2024-01-02", None, "2024-01-01"]))
    for column in (times, pd.Series(pd.to_datetime([None, None]))):
        frame = pd.DataFrame({"t": column.dt.tz_localize("Europe/Berlin")})
        got = (
            frame.lazy()
            .agg(col("t").min().alias("lo"), col("t").max().alias("hi"))
            .collect(use_physical_planner=physical)
        )
        for name, expected in {"lo": frame["t"].min(), "hi": frame["t"].max()}.items():
            value = got[name].iloc[0]
            assert value is pd.NaT if expected is pd.NaT else value == expected


@pytest.mark.parametrize("dtype", ["Int64", "UInt64"])
@pytest.mark.parametrize("how", ["min", "max", "sum", "last"])
def test_masked_integers_beyond_2_53_stay_exact(dtype, how):
    # eager's cast from Arrow to a masked array rounds some of them
    values = [2**53, None, 2**53 + 1, 2**53 + 2, None, 5]
    keys = [0, 1, 2, 3, 3, 4]
    frame = pd.DataFrame({"k": keys, "v": pd.array(values, dtype=dtype), "f": 0.5})
    if how != "sum":
        # (a group without a value stays missing)
        expected = [2**53, None, 2**53 + 1, 2**53 + 2, 5]
    else:
        expected = [2**53, 0, 2**53 + 1, 2**53 + 2, 5]
    result = (
        frame.lazy()
        .group_by("k")
        .agg(getattr(col("v"), how)().alias("v"), col("f").first().alias("f"))
        .sort("k")
        .collect()
    )
    tm.assert_extension_array_equal(
        result["v"].array, pd.array(expected, dtype=dtype), check_dtype=False
    )
    tm.assert_series_equal(frame.lazy().sort("k").collect()["v"], frame["v"])
