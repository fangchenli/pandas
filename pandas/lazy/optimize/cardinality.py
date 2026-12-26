"""
Predicate-aware selectivity estimation for cardinality propagation.

Logical nodes' ``estimate_row_count`` feed the physical decision layer — join
build-side selection today, parallelism degree and grace-hash partitioning as
those mature. A ``Filter`` previously multiplied its input by a flat ``0.3``
regardless of predicate; this module refines that into a per-predicate
estimate so a selective equality and a broad range no longer look alike.

Reference: P. Griffiths Selinger, M. M. Astrahan, D. D. Chamberlin, R. A.
Lorie & T. G. Price, "Access Path Selection in a Relational Database
Management System", SIGMOD 1979 — the System R optimizer, which introduced
this constant-selectivity model. The constants are its textbook defaults and
remain the fallback. When column statistics are available
(``compute_column_stats`` for in-memory frames, Parquet footer metadata for
scans) the estimate is refined: equality by ``1/NDV``, ranges by an equi-depth
histogram (or min/max interpolation), ``is_null`` by the null fraction.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import (
    TYPE_CHECKING,
    Any,
)

if TYPE_CHECKING:
    from pandas import Series
    from pandas.lazy.ir import IRNode

import numpy as np

from pandas.lazy.backends.numpy.distinct import (
    distinct_count,
    sorted_distinct,
)
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
    Literal,
)

# Constant selectivities (System R defaults).
SEL_EQ = 0.1  # col == value
SEL_NEQ = 0.9  # col != value
SEL_RANGE = 1.0 / 3.0  # col <, <=, >, >= value
SEL_IS_NULL = 0.05
SEL_IS_NOT_NULL = 0.95
SEL_STR_MATCH = 0.1  # contains / startswith / endswith
SEL_DEFAULT = 0.3  # unknown predicate (the previous flat estimate)

# Rows sampled to estimate per-column statistics at plan time. Exact NDV is a
# full hash pass (~430 ms at 10M on a high-cardinality column) — far too much
# to spend planning; a random sample of this many rows costs <1 ms and is
# exact for the low-cardinality columns that actually flip join build sides.
STATS_SAMPLE_SIZE = 65_536

# Equi-depth histogram buckets. Each holds ~1/N of the data, so dense regions
# get narrow buckets and sparse regions wide ones — range selectivity then
# tracks skew, where flat min/max interpolation is catastrophically wrong on a
# long tail (col < median of a lognormal estimates 0.001 vs the true 0.5).
HIST_BUCKETS = 32

_RANGE_OPS = frozenset({"less", "less_equal", "greater", "greater_equal"})
_STRING_MATCH_OPS = frozenset({"str_contains", "str_startswith", "str_endswith"})
_RANGE_FLIP = {
    "less": "greater",
    "less_equal": "greater_equal",
    "greater": "less",
    "greater_equal": "less_equal",
}

# A column-statistics lookup: name -> ColumnStats or None when unavailable.
StatsLookup = Callable[[str], "ColumnStats | None"]


@dataclass(frozen=True)
class ColumnStats:
    """Per-column statistics used to refine selectivity estimates.

    Any field may be ``None`` when unknown. ``ndv`` (number of distinct
    values) may be sampled — ``approximate`` flags that — so it ranks plans
    rather than predicting exact counts.
    """

    row_count: int | None = None
    ndv: int | None = None
    min_val: float | None = None
    max_val: float | None = None
    null_count: int | None = None
    approximate: bool = False
    # Equi-depth bucket edges (HIST_BUCKETS + 1 ascending floats), or None.
    # Used for range selectivity on skewed columns.
    histogram: np.ndarray | None = None
    # Whether each of several row groups of a file holds a range of values of its
    # own, as those of a sorted column do.
    in_ranges: bool = False


def _field_and_literal(ir: Call) -> tuple[str, object, bool] | None:
    """For a binary comparison, return (column, literal, field_is_left)."""
    if len(ir.args) != 2:
        return None
    left, right = ir.args
    if isinstance(left, FieldRef) and isinstance(right, Literal):
        return left.name, right.value, True
    if isinstance(left, Literal) and isinstance(right, FieldRef):
        return right.name, left.value, False
    return None


def _fraction_below(
    value: float, lo: Any, hi: Any, hist: np.ndarray | None
) -> float | None:
    """Fraction of rows with ``col < value``.

    Uses the equi-depth histogram when present (each bucket holds 1/B of the
    data, so this tracks skew); otherwise falls back to uniform interpolation
    over ``[lo, hi]``.
    """
    if hist is not None:
        edges = hist
        buckets = len(edges) - 1
        if buckets < 1:
            return None
        if value <= edges[0]:
            return 0.0
        if value >= edges[-1]:
            return 1.0
        i = min(max(int(np.searchsorted(edges, value)) - 1, 0), buckets - 1)
        width = edges[i + 1] - edges[i]
        frac = (value - edges[i]) / width if width > 0 else 0.0
        return (i + frac) / buckets

    if lo is None or hi is None or hi <= lo:
        return None
    return min(1.0, max(0.0, (value - lo) / (hi - lo)))


def _range_selectivity(
    fn: str,
    value: Any,
    field_left: bool,
    lo: Any,
    hi: Any,
    hist: np.ndarray | None = None,
) -> float | None:
    """Selectivity for ``col <op> value`` from histogram or [lo, hi]."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    if not field_left:  # "value <op> col" == "col <flipped-op> value"
        fn = _RANGE_FLIP[fn]
    below = _fraction_below(value, lo, hi, hist)
    if below is None:
        return None
    if fn in ("less", "less_equal"):
        return below
    return max(0.0, 1.0 - below)  # greater / greater_equal


def estimate_selectivity(ir: IRNode, stats: StatsLookup | None = None) -> float:
    """Estimate the fraction of rows a boolean predicate keeps, in ``(0, 1]``.

    Boolean combinators compose under the standard independence assumption:
    ``AND`` multiplies, ``OR`` uses inclusion-exclusion, ``NOT`` complements.
    Leaf comparisons use column statistics when ``stats`` is supplied —
    ``1/NDV`` for equality, min/max interpolation for ranges, the null
    fraction for ``is_null`` — and fall back to System R constants otherwise.
    """
    if isinstance(ir, Alias):
        return estimate_selectivity(ir.arg, stats)
    if not isinstance(ir, Call):
        return SEL_DEFAULT

    fn = ir.function

    # Boolean combinators recurse into their sub-predicates.
    if fn == "and_":
        sel = 1.0
        for arg in ir.args:
            sel *= estimate_selectivity(arg, stats)  # P(A and B) = sA * sB
        return sel
    if fn == "or_":
        sel = 0.0
        for arg in ir.args:
            sa = estimate_selectivity(arg, stats)
            sel = sel + sa - sel * sa  # P(A or B) = sA + sB - sA*sB
        return sel
    if fn == "invert":
        if not ir.args:
            return SEL_DEFAULT
        return max(0.0, 1.0 - estimate_selectivity(ir.args[0], stats))

    if fn == "equal":
        if stats is not None:
            fl = _field_and_literal(ir)
            if fl is not None:
                st = stats(fl[0])
                if st is not None and st.ndv:
                    return min(1.0, 1.0 / st.ndv)
        return SEL_EQ
    if fn == "not_equal":
        if stats is not None:
            fl = _field_and_literal(ir)
            if fl is not None:
                st = stats(fl[0])
                if st is not None and st.ndv:
                    return max(0.0, 1.0 - 1.0 / st.ndv)
        return SEL_NEQ
    if fn in _RANGE_OPS:
        if stats is not None:
            fl = _field_and_literal(ir)
            if fl is not None:
                name, value, field_left = fl
                st = stats(name)
                if st is not None:
                    range_sel = _range_selectivity(
                        fn,
                        value,
                        field_left,
                        st.min_val,
                        st.max_val,
                        st.histogram,
                    )
                    if range_sel is not None:
                        return range_sel
        return SEL_RANGE
    if fn == "is_null":
        if stats is not None and len(ir.args) == 1:
            arg = ir.args[0]
            if isinstance(arg, FieldRef):
                st = stats(arg.name)
                if st is not None and st.null_count is not None and st.row_count:
                    return min(1.0, st.null_count / st.row_count)
        return SEL_IS_NULL
    if fn == "is_not_null":
        return SEL_IS_NOT_NULL
    if fn in _STRING_MATCH_OPS:
        return SEL_STR_MATCH
    if fn == "isin":
        values = (ir.kwargs or {}).get("values")
        k = len(values) if values is not None else 1
        if stats is not None and ir.args and isinstance(ir.args[0], FieldRef):
            st = stats(ir.args[0].name)
            if st is not None and st.ndv:
                return min(1.0, k / st.ndv)
        # k disjoint equalities, capped so a huge IN-list never exceeds !=.
        return min(SEL_NEQ, k * SEL_EQ)

    return SEL_DEFAULT


def _sorted_quantiles(ordered: np.ndarray, count: int) -> np.ndarray:
    """``np.quantile(values, np.linspace(0, 1, count))`` of the sorted
    ``ordered`` (one sort; ``np.quantile`` partitions once per quantile,
    7x slower for 65 of them)."""
    pos = np.linspace(0.0, len(ordered) - 1, count)
    low = np.floor(pos).astype(np.intp)
    high = np.minimum(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def _categorical_stats(
    codes: np.ndarray, categories: int, rows: np.ndarray | None
) -> ColumnStats:
    """``ColumnStats`` of a categorical from its codes: no values are built,
    and the number of categories bounds the number of distinct values."""
    n = len(codes)
    sample = codes if rows is None else codes[rows]
    seen = distinct_count(sample)
    missing = sample == -1
    has_missing = bool(missing.any())
    ndv = seen - has_missing
    if rows is not None and ndv >= (len(sample) - has_missing) * 0.95:
        ndv = int(ndv * n / len(sample))
    ndv = min(ndv, categories)
    return ColumnStats(
        row_count=n,
        ndv=max(1, ndv),
        null_count=int(missing.sum() / len(sample) * n),
        approximate=rows is not None,
    )


def _distinct_of_sample(distinct: int, size: int, rows: int) -> int:
    """The number of distinct values of a column of ``rows``, of which a sample of
    ``size`` has ``distinct``.

    If all values are equally frequent, a sample of ``size`` has
    ``d * (1 - exp(-size / d))`` of the ``d`` values. A sample with hardly a value
    twice says little: all values are taken to be different.
    """
    if size - distinct < 10:
        return rows
    low, high = float(distinct), float(rows)
    for _ in range(40):
        middle = (low + high) / 2
        if middle * -math.expm1(-size / middle) < distinct:
            low = middle
        else:
            high = middle
    return min(rows, round(high))


def compute_column_stats(
    series: Series, sample_size: int = STATS_SAMPLE_SIZE
) -> ColumnStats:
    """Sampled ``ColumnStats`` for an in-memory pandas Series.

    NDV is from a random sample (exact for low cardinality, else what
    ``_distinct_of_sample`` makes of it).
    min/max are exact for NumPy numeric dtypes (cheap, and ranges want the
    true span); the null fraction is sampled.
    """
    import pandas as pd

    n = len(series)
    if n == 0:
        return ColumnStats(row_count=0)

    # Random sample (not strided): a stride aliases against periodic or sorted
    # data — e.g. ``arange(n) % 7`` strided by 7 samples only zeros. Indices
    # are de-duplicated so ``sample_n`` counts distinct positions; a unique
    # column then saturates exactly (every position a distinct value), which
    # the extrapolation below relies on. A fixed seed keeps planning
    # deterministic. Only the sample is materialized — a full ``to_numpy`` on a
    # 10M-row column is ~5 ms and dominated planning when sizing joins.
    rows = None
    if n > sample_size:
        rows = sorted_distinct(np.random.default_rng(0).integers(0, n, sample_size))
    dtype = getattr(series, "dtype", None)
    if isinstance(dtype, pd.CategoricalDtype):
        codes = series.cat.codes.to_numpy()
        return _categorical_stats(codes, len(dtype.categories), rows)
    if rows is None:
        sample = (
            series.to_numpy() if hasattr(series, "to_numpy") else np.asarray(series)
        )
        approximate = False
    else:
        if hasattr(series, "iloc"):
            sample = series.iloc[rows].to_numpy()
        else:
            sample = np.asarray(series)[rows]
        approximate = True
    sample_n = len(sample)

    try:
        sample_distinct = len(pd.unique(sample))
    except (TypeError, ValueError):
        return ColumnStats(row_count=n)

    ndv = sample_distinct
    if approximate:
        ndv = _distinct_of_sample(sample_distinct, sample_n, n)

    min_val = max_val = None
    histogram = None
    if sample.dtype.kind in ("i", "u", "f"):
        try:
            # min/max from the sample, not the full column: a full-array scan
            # is O(n) (~10 ms on 10M rows x2) and dominates planning, while the
            # range model is already sample-based (the histogram below). Exact
            # when the column fits in the sample.
            present = sample[~np.isnan(sample)] if sample.dtype.kind == "f" else sample
            if len(present):
                min_val, max_val = float(present.min()), float(present.max())
        except (ValueError, TypeError):
            pass
        # Equi-depth histogram from the finite values. Cheap (quantiles of
        # ~64k values, ~1 ms); only kept when the column actually has spread.
        try:
            clean = sample.astype(np.float64)
            clean = clean[np.isfinite(clean)]
            if clean.size >= HIST_BUCKETS and clean.min() < clean.max():
                histogram = _sorted_quantiles(np.sort(clean), HIST_BUCKETS + 1)
        except (ValueError, TypeError):
            histogram = None

    null_count = None
    if sample.dtype.kind == "f":
        null_count = int(np.isnan(sample).sum() / sample_n * n)

    return ColumnStats(
        row_count=n,
        ndv=max(1, ndv),
        min_val=min_val,
        max_val=max_val,
        null_count=null_count,
        approximate=approximate,
        histogram=histogram,
    )
