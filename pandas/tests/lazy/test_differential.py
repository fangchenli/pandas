"""
Differential tests across execution configurations.

Every query runs under several engine configurations that must not
change the answer: sequential vs morsel-parallel, tiny morsels with
ragged tails, deferred vs gathered filters, streaming aggregation in
small blocks, size gates lowered so the large-data paths (conjunct
ordering, semi-join reduction, count-before-join, join reordering,
parallel group-by / take / sort) run on test-sized data, and the
optimizer switched off.

Two comparisons per query:

- every configuration against the default physical execution, exactly
  (row order included: the engine's stable-order contract), with float
  values compared to a relative tolerance;
- the default physical execution against eager pandas (``collect()``
  without the physical planner), ignoring row order and dtype.

The corpus is a fixed list of hand-written queries plus seeded random
pipelines. A failing case prints its query and configuration; the seed
reproduces a random case.
"""

from __future__ import annotations

import contextlib
import functools
import os
import warnings

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    lit,
    when,
)

pytest.importorskip("pyarrow")

N_FACT = 3001  # odd, so every morsel size leaves a ragged tail
N_DIM = 40


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


@functools.cache
def _tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(1234)
    n = N_FACT
    f = rng.normal(100, 30, n)
    f[rng.random(n) < 0.05] = np.nan
    a_int = rng.integers(-50, 50, n)
    a_null = rng.random(n) < 0.05
    words = np.array(["alpha", "beta", "gamma", "delta", "epsilon", "zeta"])
    fact = pd.DataFrame(
        {
            # NumPy-stored
            "k": rng.integers(0, N_DIM + 5, n),  # some keys miss the dim
            "g": rng.integers(0, 7, n),
            "x": rng.integers(0, 1000, n),
            "f": f,
            # Arrow-stored
            "a": pd.array(
                np.where(a_null, None, a_int).tolist(), dtype="int64[pyarrow]"
            ),
            "s": pd.array(
                words[rng.integers(0, len(words), n)], dtype="string[pyarrow]"
            ),
            "t": pd.array(
                [f"id{i % 97:03d}" for i in range(n)], dtype="string[pyarrow]"
            ),
        }
    )
    dim = pd.DataFrame(
        {
            "k": np.arange(N_DIM),
            "w": rng.integers(1, 10, N_DIM),
            "region": pd.array(
                np.array(["east", "west", "north"])[np.arange(N_DIM) % 3],
                dtype="string[pyarrow]",
            ),
        }
    )
    return fact, dim


# ---------------------------------------------------------------------------
# configurations
# ---------------------------------------------------------------------------


def _sequential(mp):
    import pandas.lazy.engine.parallel as par

    mp.setattr(par, "pipeline_is_morsel_parallel", lambda p: False)


def _tiny_morsels(mp, stack):
    """Force every row-wise pipeline morsel-parallel in 97-row morsels and
    stream aggregation inputs in small ragged blocks."""
    from pandas.lazy.engine.graph import PrecomputedBatches
    import pandas.lazy.engine.parallel as par
    from pandas.lazy.physical.groupby import acero_batches

    mp.setattr(par, "MIN_PARALLEL_ROWS", 64)
    mp.setattr(par, "_chain_has_compute_bound", lambda p: True)
    mp.setattr(PrecomputedBatches, "COALESCE_ROWS", 150)
    mp.setattr(acero_batches, "_BLOCK_ROWS", 113)
    stack.enter_context(pd.option_context("compute.lazy.morsel_size", 97))


def _no_deferral(mp):
    from pandas.lazy.planning import planner

    mp.setattr(planner, "mark_deferred_selections", lambda plan: None)


def _always_defer(mp):
    from pandas.lazy.physical import fused

    mp.setattr(fused, "DEFER_SELECTION_MIN_FRACTION", 0.0)


def _low_gates(mp):
    """Run the large-input physical paths on test-sized data."""
    from pandas.lazy import threads
    from pandas.lazy.backends import zones
    from pandas.lazy.backends.arrow import codes
    import pandas.lazy.backends.arrow.core as acore
    from pandas.lazy.backends.numpy import (
        core as ncore,
        first_of_groups,
        reductions,
        slices,
    )
    import pandas.lazy.backends.numpy.datetime as ndatetime
    import pandas.lazy.backends.numpy.join as njoin
    from pandas.lazy.physical import (
        fused,
        gather,
        project_filter,
        string_keys,
    )
    from pandas.lazy.physical.groupby import (
        aggregate as gb,
        gates as gb_gates,
        keys as gb_keys,
        reduce as gb_reduce,
    )

    mp.setattr(fused, "_CONJUNCT_MIN_ROWS", 0)
    mp.setattr(project_filter, "_PARALLEL_PROJECT_MIN_ROWS", 0)
    mp.setattr(fused, "_CONJUNCT_GATHER_BELOW", 0.5)
    mp.setattr(fused, "_CONJUNCT_GATHER_COLUMNS_BELOW", 0.5)
    mp.setattr(codes, "_MIN_ROWS", 0)
    mp.setattr(gb_gates, "PARALLEL_GROUPBY_MIN_ROWS", 0)
    mp.setattr(gb_gates, "PARALLEL_GROUPBY_MIN_RATIO", 0.0)
    mp.setattr(gb_gates, "GLOBAL_AGGREGATES_PARALLEL_ROWS", 0)
    mp.setattr(gb, "_TEXT_DISTINCT_MIN_ROWS", 0)
    mp.setattr(gb_gates, "BALANCED_BUCKETS_MIN_ROWS", 0)
    mp.setattr(gb_gates, "SMALL_KEYS_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.backends.numpy.objects.REPEATED_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.backends.numpy.objects._SHARED_MIN_ROWS", 0)
    mp.setattr(njoin, "PARALLEL_JOIN_MIN_ROWS", 0)
    mp.setattr(njoin, "_FAR_PROBES_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.backends.numpy.words._MIN_ROWS", 50)
    mp.setattr("pandas.lazy.backends.numpy.words._PART_ROWS", 16)
    mp.setattr("pandas.lazy.physical.join.chain._IN_TWO_MIN_ROWS", 1)
    mp.setattr("pandas.lazy.physical.join.members._ON_THREADS_MIN_ROWS", 10)
    mp.setattr("pandas.lazy.physical.join.members._BITS_MIN_ROWS", 1)
    mp.setattr("pandas.lazy.physical.join.members._MANY_TIMES", 1)
    mp.setattr(gb_reduce, "_SPREAD_ON_THREADS_MIN_ROWS", 10)
    mp.setattr(acore, "_PARALLEL_TEXTS_MIN_ROWS", 10)
    mp.setattr("pandas.lazy.engine.morsel.jointree._KEYS_ABOVE_MIN_ROWS", 1)
    mp.setattr("pandas.lazy.engine.morsel.jointree._KEYS_ABOVE_TIMES", 1)
    mp.setattr(gather, "PARALLEL_TAKE_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.backends.numpy.sort.RADIX_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.backends.numpy.sort.RANK_MIN_ROWS", 1)
    mp.setattr("pandas.lazy.backends.arrow.text_sort.TEXT_SORT_MIN_ROWS", 1)
    mp.setattr(threads, "SLICED_MIN_ROWS", 0)
    mp.setattr(threads, "SLICE_ROWS", 7)
    mp.setattr(njoin, "_SLICED_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.backends.array_eval._REUSED_ARRAY_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.optimize.early_groups._EARLY_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.optimize.early_groups._KEYS_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.optimize.early_groups._DISTINCT_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.optimize.early_groups._ROWS_PER_GROUP", 0)
    mp.setattr("pandas.lazy.optimize.early_groups._ROWS_PER_TEXT", 0)
    mp.setattr("pandas.lazy.optimize.early_groups._ROWS_PER_NUMBER", 0)
    mp.setattr("pandas.lazy.optimize.computed_early._MIN_ROWS", 0)
    mp.setattr("pandas.lazy.optimize.computed_early._ROWS_PER_ROW", 0)
    mp.setattr("pandas.lazy.optimize.totals_of_unions._UNION_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.optimize.joins_of_unions._UNION_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.optimize.one_row_groups._GROUPED_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.optimize.skipped_parts._FILE_MIN_ROWS", 1)
    mp.setattr("pandas.lazy.optimize.few_keys_first._ROWS_FOR_A_KEY", 1)
    mp.setattr("pandas.lazy.optimize.few_keys_first._MOST_KEPT", 1)
    mp.setattr("pandas.lazy.optimize.matched_first._CUT_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.optimize.matched_first._MOST_MATCHED", 1e9)
    mp.setattr("pandas.lazy.optimize.smaller_groups_first._GROUPED_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.optimize.smaller_groups_first._MOST_KEPT", 1)
    mp.setattr("pandas.lazy.physical.groupby.places._ROWS_PER_PIECE", 1)
    mp.setattr("pandas.lazy.physical.groupby.place_ranges._RANGES_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.physical.groupby.place_ranges._PLACES_PER_ROW", 1_000)
    mp.setattr("pandas.lazy.physical.groupby.place_ranges._SHIFT", 3)
    mp.setattr("pandas.lazy.engine.key_filters._MIN_ROWS", 0)
    mp.setattr("pandas.lazy.physical.sort.order.RADIX_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.backends.numpy.sort.RADIX_PARALLEL_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.backends.arrow.string._CHAIN_MIN_ROWS", 0)
    from pandas.lazy.engine.morsel import (
        jointree,
        key_lookup,
        row_order,
        table_pipeline,
    )

    mp.setattr(jointree, "_MIN_ROWS", 0)
    mp.setattr(table_pipeline, "get_morsel_size", lambda: 5)
    mp.setattr(table_pipeline, "_STEP_ROWS", 3)
    mp.setattr(jointree, "_LONE_MAX_BUILD", 1e9)
    mp.setattr(table_pipeline, "_PARALLEL_COLLECT_MIN_ROWS", 0)
    mp.setattr(key_lookup, "_PARALLEL_SPARSE_MIN_KEYS", 0)
    mp.setattr(key_lookup, "_PARALLEL_HASH_BUILD_MIN_KEYS", 0)
    mp.setattr(key_lookup, "_LEAN_HASH_MIN_KEYS", 0)
    mp.setattr(key_lookup, "_HASH_REGION_SLOTS", 16)
    mp.setattr(row_order, "_RANK_SORT_PARALLEL_MIN_ROWS", 0)
    mp.setattr(row_order, "_RANK_BUCKET_ROWS", 64)
    mp.setattr(gb_reduce, "_DENSE_COUNT_KERNEL_MAX_ROWS", 0)
    mp.setattr("pandas.lazy.engine.group_batches._TABLE_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.engine.group_batches._COMPUTED_GROUPS_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.engine.group_batches._DISTINCT_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.engine.group_batches._TEXT_GROUPS_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.engine.group_batches._SOME_GROUPS_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.physical.groupby.places._SHARED_ROWS", 0)
    mp.setattr("pandas.lazy.physical.groupby.places._TURN_ROWS", 3)
    mp.setattr("pandas.lazy.physical.scan.parquet._PLACED_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.physical.scan.first_rows._MIN_ROWS", 1)
    mp.setattr("pandas.lazy.planning.first_groups._MIN_ROWS", 1)
    mp.setattr("pandas.lazy.planning.first_groups._SAMPLE_ROWS", 20)
    mp.setattr("pandas.lazy.backends.numpy.core._ISIN_HASHED_MIN_ROWS", 1)
    mp.setattr("pandas.lazy.physical.scan.parquet_late._FEW_OF_MIN_ROWS", 1)
    mp.setattr("pandas.lazy.physical.scan.parquet_filter._SHARED_TEXT_MIN_ROWS", 1)
    mp.setattr("pandas.lazy.physical.scan.tasks._PLACED_ROWS", 7)
    mp.setattr("pandas.lazy.backends.arrow.coded_text._ROWS", 7)
    mp.setattr("pandas.lazy.backends.arrow.regex_compat._PARALLEL_MIN_ROWS", 0)
    mp.setattr("pandas.lazy.backends.numpy.join._INCREASING_MIN_ROWS", 0)
    from pandas.lazy.physical import late

    mp.setattr(late, "_LATE_MIN_ROWS", 0)
    from pandas.lazy.backends.numpy import (
        distinct,
        grouped_rank,
    )

    mp.setattr(distinct, "_PARALLEL_MIN_ROWS", 0)
    mp.setattr(first_of_groups, "FIRST_MIN_ROWS", 0)
    mp.setattr(first_of_groups, "FIRST_MIN_TIMES", 0)
    mp.setattr(grouped_rank, "_PARALLEL_MIN_ROWS", 0)
    from pandas.lazy.physical import (
        filter_tests,
        range_mask,
    )

    # filters hand over kept rows (to join chains, and shared ones to
    # aggregates); column-against-column filters write rows directly
    mp.setattr(fused, "_CHAIN_SELECTION_MIN_ROWS", 0)
    mp.setattr(range_mask, "_COMPARE_ROWS_MIN_ROWS", 0)
    # every other size gate that picks a code path for long inputs
    from pandas.lazy.backends import array_eval
    from pandas.lazy.engine import pipeline
    from pandas.lazy.physical.sort import order

    for mod, names in (
        (
            gb_reduce,
            (
                "_PARALLEL_NUNIQUE_MIN_ROWS",
                "_BY_PLACE_MIN_ROWS",
                "_GROUP_RANGES_MIN_GROUPS",
            ),
        ),
        (gb_gates, ("PARALLEL_FACTORIZE_MIN_ROWS",)),
        (gb_keys, ("_SLICED_ENCODE_MIN_ROWS",)),
        (key_lookup, ("_PARALLEL_MEMBER_MIN_KEYS", "_PARALLEL_BUILD_MIN_SLOTS")),
        (table_pipeline, ("_FLUSH_MIN_ROWS", "_EVAL_MIN_ROWS")),
        (filter_tests, ("_PARALLEL_MIN_TESTS",)),
        (range_mask, ("_COMPARE_KEEP_PARALLEL_MIN_ROWS", "_PARALLEL_RANGE_MIN_ROWS")),
        (
            njoin,
            ("_SORTED_PROBE_MIN_ROWS", "_PRESCREEN_MIN_ROWS", "_SHARED_BUILD_MIN_KEYS"),
        ),
        (
            gather,
            (
                "_PARALLEL_INDEX_MIN_ROWS",
                "_PARALLEL_INDEX_MIN_ROWS_BIG_SOURCE",
                "_PARALLEL_STRING_TAKE_MIN_ROWS",
            ),
        ),
        (string_keys, ("CODE_KEYS_MIN_ROWS",)),
        (
            order,
            (
                "_TOPK_PREFILTER_MIN_ROWS",
                "_RANK_BY_VALUE_MIN_ROWS",
            ),
        ),
        (codes, ("_PARALLEL_MIN_ROWS",)),
        (pipeline, ("_CONCURRENT_INPUT_MIN_ROWS",)),
        (array_eval, ("_PARALLEL_UFUNC_MIN_ROWS", "_CHUNKED_PREDICATE_MIN_ROWS")),
        (acore, ("_PARALLEL_ELEMENTWISE_MIN_ROWS",)),
        (
            fused,
            ("_CHAIN_PENDING_MIN_ROWS",),
        ),
        (
            slices,
            (
                "_KERNEL_NONZERO_MIN_ROWS",
                "_PARALLEL_NONZERO_MIN_ROWS",
                "_PARALLEL_NONZERO_MIN_KEPT",
            ),
        ),
        (
            ncore,
            (
                "_ISIN_TABLE_MIN_ROWS",
                "_ISIN_PARALLEL_MIN_ROWS",
            ),
        ),
        (reductions, ("_SLICED_REDUCE_MIN_ROWS", "_PARTED_N_UNIQUE_MIN_ROWS")),
        (ndatetime, ("_PARALLEL_FLOOR_MIN_ROWS",)),
        (zones, ("_PARALLEL_MIN_ROWS",)),
    ):
        for name in names:
            mp.setattr(mod, name, 1)
    mp.setattr(gather, "_SPLIT_STRING_TAKE_MIN_ROWS", 2)
    mp.setattr(ncore, "_TAKE_CLIP_MIN_ROWS", 1)
    mp.setattr(array_eval, "_PREDICATE_CHUNK_ROWS", 7)  # several slices


def _low_optimizer_gates(mp):
    """Let the size-gated rewrites (semi-join reduction, count-before-join,
    join reordering) fire on test-sized data."""
    from pandas.lazy.optimize import (
        eager_agg,
        join_reorder,
        semijoin,
    )
    from pandas.lazy.planning import totals_in_one

    mp.setattr(totals_in_one, "_MIN_ROWS", 0)
    mp.setattr(semijoin, "_MIN_ROWS", 0)
    mp.setattr(semijoin, "_MAX_KEPT", 1.0)
    mp.setattr(eager_agg, "_MIN_RIGHT_ROWS", 0)
    mp.setattr(join_reorder, "_MIN_REORDER_ROWS", 0)


def _serial_pipelines(stack):
    stack.enter_context(pd.option_context("compute.lazy.concurrent_pipelines", False))


CONFIGS = {
    "sequential": lambda mp, st: (_sequential(mp), _serial_pipelines(st)),
    "serial_pipelines": lambda mp, st: _serial_pipelines(st),
    "tiny_morsels": _tiny_morsels,
    "no_deferral": lambda mp, st: _no_deferral(mp),
    "always_defer": lambda mp, st: _always_defer(mp),
    "low_gates": lambda mp, st: _low_gates(mp),
    "low_optimizer_gates": lambda mp, st: _low_optimizer_gates(mp),
    "all_low": lambda mp, st: (
        _tiny_morsels(mp, st),
        _always_defer(mp),
        _low_gates(mp),
        _low_optimizer_gates(mp),
    ),
    "unoptimized": None,  # collect(optimize=False)
}


# Size gates the lowered configurations leave alone, on purpose.
_GATES_NOT_LOWERED = {
    # the definitions; lowered in the modules that import them
    ("pandas.lazy.cost", "RADIX_MIN_ROWS"),
    ("pandas.lazy.cost", "PARALLEL_TAKE_MIN_ROWS"),
    # only for plans on several workers; lowered in test_distributed_keys_first.py
    ("pandas.lazy.cost", "KEYS_FIRST_MIN_ROWS"),
    # the numexpr evaluator has tests of its own (it is an optional install)
    ("pandas.lazy.backends.array_eval", "_NUMEXPR_MIN_ELEMENTS"),
}


def test_all_low_lowers_every_size_gate(monkeypatch):
    """A code path behind a ``..._MIN_ROWS`` gate runs on test-sized data
    only if ``all_low`` lowers that gate. Twenty-two newer gates were
    missing here, so the matrix and the seeded pipelines never reached the
    paths behind them: a new gate is lowered in ``_low_gates`` or listed
    above with its reason."""
    import importlib
    import pathlib
    import re

    import pandas.lazy

    root = pathlib.Path(pandas.lazy.__file__).parent
    pattern = re.compile(
        r"^(_?[A-Z][A-Z_]*MIN_(?:ROWS|KEYS|ELEMENTS)[A-Z_]*) = ", re.MULTILINE
    )
    gates = []
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root).with_suffix("").parts
        module = ".".join(("pandas.lazy", *parts)).removesuffix(".__init__")
        gates.extend(
            (module, name) for name in pattern.findall(path.read_text(encoding="utf-8"))
        )
    assert len(gates) > 30
    before = {
        gate: getattr(importlib.import_module(gate[0]), gate[1]) for gate in gates
    }
    with contextlib.ExitStack() as stack:
        CONFIGS["all_low"](monkeypatch, stack)
        unchanged = {
            gate
            for gate in gates
            if getattr(importlib.import_module(gate[0]), gate[1]) == before[gate]
        }
    assert unchanged == _GATES_NOT_LOWERED


def _collect(query, optimize=True):
    fact, dim = _tables()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return query(fact.lazy(), dim.lazy()).collect(
            use_physical_planner=True, optimize=optimize
        )


def _run_config(query, name):
    if name == "unoptimized":
        return _collect(query, optimize=False)
    with pytest.MonkeyPatch.context() as mp, contextlib.ExitStack() as stack:
        CONFIGS[name](mp, stack)
        return _collect(query)


def _coercions(run):
    """The mixed-storage fallbacks (op, reason) a run records."""
    from pandas.lazy.backends.convert import conversion_ledger

    with conversion_ledger() as ledger:
        run()
    return sorted({(e.op, e.reason) for e in ledger.coercions})


def _eager(query):
    fact, dim = _tables()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return query(fact.lazy(), dim.lazy()).collect(use_physical_planner=False)


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.reset_index(drop=True)
    keyed = df.astype(object).where(df.notna(), None)
    order = sorted(
        range(len(df)),
        key=lambda i: tuple(
            (v is None, str(type(v)), v if v is not None else 0) for v in keyed.iloc[i]
        ),
    )
    return df.iloc[order].reset_index(drop=True)


def _nulls_as_none(df: pd.DataFrame) -> pd.DataFrame:
    """Eager collect and the physical engine may represent a missing float
    as NaN or as NA; compare values only."""
    return df.astype(object).where(df.notna(), None)


def _assert_same(left, right, *, ordered: bool, what: str, values_only=False):
    left = left.reset_index(drop=True)
    right = right.reset_index(drop=True)
    if values_only:
        left, right = _nulls_as_none(left), _nulls_as_none(right)
    if not ordered:
        left, right = _sorted(left), _sorted(right)
    try:
        tm.assert_frame_equal(
            left,
            right,
            check_dtype=False,
            check_index_type=False,
            check_column_type=False,
            check_exact=False,
            rtol=1e-9,
            atol=1e-9,
        )
    except AssertionError as err:
        raise AssertionError(f"{what}\n{err}") from None


# ---------------------------------------------------------------------------
# hand-written corpus
# ---------------------------------------------------------------------------

Q = {}


def query(fn):
    Q[fn.__name__] = fn
    return fn


@query
def filter_string_project(f, d):
    return f.filter(col("s").str.contains("ta")).with_columns(
        col("s").str.upper().alias("S"), (col("x") * 2 + col("g")).alias("y")
    )


@query
def filter_conjuncts(f, d):
    return f.filter(
        (col("x") > 100) & (col("s") == "beta") & (col("t").str.startswith("id0"))
    ).select("x", "s", "t")


@query
def filter_or_nulls(f, d):
    return f.filter((col("a") > 10) | col("f").is_null()).select("a", "f")


@query
def window_after_filter(f, d):
    return f.filter(col("s") != "zeta").with_columns(
        col("x").shift().alias("prev"),
        col("x").diff().alias("dx"),
        col("x").cum_sum().alias("cx"),
        col("s").str.len().alias("ls"),
    )


@query
def rolling_and_string(f, d):
    return f.with_columns(
        col("f").rolling_mean(5).alias("rm"),
        col("x").pct_change().alias("pc"),
        col("t").str.slice(0, 3).alias("tp"),
    )


@query
def broadcast_aggregate(f, d):
    return f.filter(col("g") < 5).with_columns(
        (col("x") - col("x").mean()).alias("xc"), col("s").str.upper().alias("S")
    )


@query
def case_when_project(f, d):
    return f.with_columns(
        when(col("x") > 500).then(col("x").shift()).otherwise(lit(0)).alias("cw"),
        when(col("s") == "alpha").then(lit(1)).otherwise(lit(2)).alias("c2"),
    )


@query
def groupby_after_string_filter(f, d):
    return (
        f.filter(col("s").str.upper() != "BETA")
        .group_by("g")
        .agg(
            col("x").sum().alias("sx"),
            col("f").mean().alias("mf"),
            col("a").count().alias("ca"),
            col("x").max().alias("mx"),
        )
    )


@query
def groupby_arrow_streaming(f, d):
    return (
        f.filter(col("t").str.contains("1"))
        .group_by("s")
        .agg(col("a").sum().alias("sa"), col("a").min().alias("mn"))
    )


@query
def groupby_high_cardinality(f, d):
    return (
        f.filter(col("s").str.len() > 4)
        .group_by("t")
        .agg(col("a").sum().alias("sa"), col("x").mean().alias("mx"))
    )


@query
def groupby_multi_key_nunique(f, d):
    return f.group_by("g", "s").agg(
        col("x").n_unique().alias("nu"), col("f").std().alias("sd")
    )


@query
def derived_then_groupby(f, d):
    return (
        f.filter(col("x") % 3 == 0)
        .with_columns((col("x") * col("g")).alias("xg"))
        .group_by("g")
        .agg(col("xg").sum().alias("sxg"))
    )


@query
def join_inner_project(f, d):
    return f.join(d, on="k").with_columns((col("x") * col("w")).alias("xw"))


@query
def join_left_filter(f, d):
    return f.join(d, on="k", how="left").filter(col("w").is_null() | (col("w") > 4))


@query
def join_then_groupby(f, d):
    return (
        f.join(d, on="k")
        .filter(col("region") != "west")
        .group_by("region")
        .agg(col("x").sum().alias("sx"), col("a").sum().alias("sa"))
    )


@query
def join_count_per_key(f, d):
    return d.join(f, on="k", how="left").group_by("k").agg(col("x").count().alias("n"))


@query
def semi_join_shape(f, d):
    big = f.group_by("k").agg(col("x").sum().alias("sx"))
    return (
        f.filter(col("s") == "gamma")
        .join(big, on="k")
        .join(d.filter(col("w") > 5), on="k")
        .select("k", "x", "sx", "w")
    )


@query
def self_join_chain(f, d):
    d2 = d.rename({"w": "w2", "region": "r2"})
    return f.join(d, on="k").join(d2, on="k").filter(col("w") + col("w2") > 6)


@query
def sort_head(f, d):
    return (
        f.filter(col("s").str.contains("a"))
        .sort("x", "t", descending=[True, False])
        .head(37)
    )


@query
def distinct_strings(f, d):
    return f.filter(col("g") > 2).select("s", "g").distinct()


@query
def global_aggregate(f, d):
    return f.filter(col("s").str.endswith("a")).select(
        col("x").sum().alias("sx"), col("f").mean().alias("mf")
    )


@query
def group_top(f, d):
    # the top-k hands its groups to the group-by (ties by first row)
    return (
        f.group_by("k", "s")
        .agg(col("x").count().alias("n"), col("x").sum().alias("sx"))
        .sort("n", descending=True)
        .head(7)
    )


@query
def group_limit(f, d):
    return f.group_by("g", "s").agg(col("x").count().alias("n")).head(5)


ORDERED = {
    "sort_head",
    "window_after_filter",
    "rolling_and_string",
    "group_top",
    "group_limit",
}


@pytest.mark.parametrize("config", list(CONFIGS))
@pytest.mark.parametrize("name", list(Q))
def test_config_matches_default(name, config):
    q = Q[name]
    expected = _collect(q)
    result = _run_config(q, config)
    _assert_same(result, expected, ordered=True, what=f"{name} under {config}")


@pytest.mark.parametrize("name", list(Q))
def test_coercions_do_not_depend_on_config(name):
    # which operations need a NumPy/Arrow coercion is a property of the
    # query's types, not of how it is executed. (No config may convert a
    # column's storage either: the conftest ledger fails any test that does.)
    q = Q[name]
    expected = _coercions(lambda: _collect(q))
    for config in ("sequential", "tiny_morsels", "always_defer"):
        got = _coercions(lambda c=config: _run_config(q, c))
        assert got == expected, f"{name} under {config}: {got} != {expected}"


@pytest.mark.parametrize("name", list(Q))
def test_default_matches_eager(name):
    q = Q[name]
    _assert_same(
        _collect(q),
        _eager(q),
        ordered=name in ORDERED,
        what=f"{name} vs eager",
        values_only=True,
    )


# ---------------------------------------------------------------------------
# random pipelines
# ---------------------------------------------------------------------------

_NUM = ["x", "g", "a", "f"]


def _rand_numeric(rng, depth=0):
    r = rng.random()
    c = col(_NUM[rng.integers(len(_NUM))])
    if depth > 1 or r < 0.3:
        return c
    if r < 0.55:
        op = rng.integers(3)
        other = (
            _rand_numeric(rng, depth + 1)
            if rng.random() < 0.5
            else lit(int(rng.integers(1, 9)))
        )
        return [c + other, c - other, c * other][op]
    if r < 0.7:
        return [c.shift(), c.diff(), c.cum_sum(), c.rolling_sum(3)][rng.integers(4)]
    if r < 0.8:
        return c - c.mean()
    if r < 0.9:
        return col("s").str.len() + c
    return abs(c)


def _rand_predicate(rng):
    r = rng.random()
    if r < 0.25:
        return col(_NUM[rng.integers(len(_NUM))]) > int(rng.integers(-20, 600))
    if r < 0.45:
        return col("s").str.contains(["a", "ta", "el", "z"][rng.integers(4)])
    if r < 0.6:
        return col("t").str.endswith(str(rng.integers(10)))
    if r < 0.75:
        return (col("g") != int(rng.integers(7))) & (col("s") != "beta")
    if r < 0.85:
        return col("f").is_null() | (col("x") < 300)
    return _rand_numeric(rng) > int(rng.integers(0, 200))


def _random_query(seed):
    rng = np.random.default_rng(seed)

    def q(f, d):
        lf = f
        if rng.random() < 0.3:
            lf = lf.join(d, on="k", how=["inner", "left"][rng.integers(2)])
        n_derived = 0
        for _ in range(rng.integers(1, 4)):
            r = rng.random()
            if r < 0.08:
                lf = lf.sort("t", "x").head(int(rng.integers(50, 2500)))
            elif r < 0.14:
                lf = lf.with_columns(
                    when(_rand_predicate(rng))
                    .then(_rand_numeric(rng))
                    .otherwise(lit(-1))
                    .alias("cw")
                )
            elif r < 0.55:
                lf = lf.filter(_rand_predicate(rng))
            else:
                n_derived += 1
                lf = lf.with_columns(
                    _rand_numeric(rng).alias(f"d{n_derived}"),
                    col("s").str.upper().alias("S"),
                )
        end = rng.random()
        if end < 0.45:
            keys = [["g"], ["s"], ["g", "s"], ["t"]][rng.integers(4)]
            vals = ["x", "a", "f"] + [f"d{i}" for i in range(1, n_derived + 1)]
            v = vals[rng.integers(len(vals))]
            aggs = [
                col(v).sum().alias("sum_v"),
                col(v).count().alias("cnt_v"),
            ]
            if rng.random() < 0.5:
                aggs.append(col("x").mean().alias("mean_x"))
            lf = lf.group_by(*keys).agg(*aggs)
            if rng.random() < 0.3:
                lf = lf.filter(col("cnt_v") > 1)
        elif end < 0.55:
            lf = lf.sort("x", "t").head(int(rng.integers(1, 60)))
        elif end < 0.62:
            lf = lf.select("g", "s").distinct()
        elif end < 0.7:
            agg = f.group_by("k").agg(col("x").sum().alias("kx"))
            lf = lf.join(agg, on="k", how=["inner", "left"][rng.integers(2)])
        return lf

    rng_state = rng.bit_generator.state

    def fresh(f, d):
        rng.bit_generator.state = rng_state  # same query on every call
        return q(f, d)

    return fresh


# LAZY_DIFF_SEEDS=2000 runs a longer bug hunt locally
_RANDOM_SEEDS = list(range(int(os.environ.get("LAZY_DIFF_SEEDS", "60"))))
_RANDOM_CONFIGS = [
    "sequential",
    "serial_pipelines",
    "tiny_morsels",
    "no_deferral",
    "all_low",
]


@pytest.mark.parametrize("seed", _RANDOM_SEEDS)
def test_random_pipeline(seed):
    q = _random_query(seed)
    try:
        expected = _collect(q)
    except (NotImplementedError, TypeError, ValueError, KeyError) as err:
        pytest.skip(f"seed {seed}: default execution raised {err!r}")
    for config in _RANDOM_CONFIGS:
        _assert_same(
            _run_config(q, config),
            expected,
            ordered=True,
            what=f"random seed {seed} under {config}",
        )
    _assert_same(
        _collect(q, optimize=False),
        expected,
        ordered=False,
        what=f"random seed {seed} unoptimized",
    )
    try:
        eager = _eager(q)
    except TypeError as err:
        # pandas core: BooleanArray & bool[pyarrow] with nulls raises
        # "boolean value of NA is ambiguous" (the reflected op works)
        if "boolean value of NA is ambiguous" not in str(err):
            raise
        return
    _assert_same(
        expected,
        eager,
        ordered=False,
        what=f"random seed {seed} vs eager",
        values_only=True,
    )
