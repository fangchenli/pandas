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
from dataclasses import (
    dataclass,
    replace,
)
import datetime
from functools import lru_cache
import math
from typing import (
    TYPE_CHECKING,
    Any,
)

if TYPE_CHECKING:
    import pyarrow as pa

    from pandas import Series
    from pandas.lazy.ir import IRNode

import numpy as np

from pandas.compat._optional import import_optional_dependency

import pandas as pd
from pandas.lazy.backends.arrow.core import arrow_take
from pandas.lazy.backends.arrow.text_hashes import text_hashes
from pandas.lazy.backends.numpy.distinct import (
    distinct_count,
    sorted_distinct,
)
from pandas.lazy.backends.types import is_text_type
from pandas.lazy.expr_props import split_conjuncts
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
    Literal,
)

if not TYPE_CHECKING:
    pa = import_optional_dependency("pyarrow")
pc = import_optional_dependency("pyarrow.compute")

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

# Dates that are Python objects are slow to look at (0.5 us each).
_DATE_OBJECTS = 4_096
_EPOCH = datetime.date(1970, 1, 1).toordinal()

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


def as_number(value: object) -> float | None:
    """A constant as the statistics have it: a time in seconds since 1970 (of the
    clock if it has no zone), a duration in seconds. None for text and the like."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        if isinstance(value, datetime.datetime):  # (or a Timestamp)
            if value.tzinfo is None:
                value = value.replace(tzinfo=datetime.UTC)
            return value.timestamp()
        if isinstance(value, datetime.date):
            return (value.toordinal() - _EPOCH) * 86_400.0
        if isinstance(value, datetime.timedelta):
            return value.total_seconds()
    except (ValueError, OverflowError):  # (NaT)
        pass
    return None


def computed_statistics(ir: IRNode, stats: StatsLookup) -> ColumnStats | None:
    """The statistics of ``ir``, whose columns have ``stats``: for a column, one moved
    by a constant, one with a constant for some of its rows, and ``is_null``."""
    if isinstance(ir, FieldRef):
        return stats(ir.name)
    if not isinstance(ir, Call):
        return None
    if ir.function == "is_null":
        return ColumnStats(ndv=2)
    if ir.function in ("add", "subtract"):
        found = _field_and_literal(ir)
        if found is None or (ir.function == "subtract" and not found[2]):
            return None
        name, constant, _ = found
        return _moved(stats(name), as_number(constant), ir.function == "subtract")
    if ir.function == "fill_null":
        return _with_constants([*ir.args], stats)
    if ir.function == "case_when":
        values = [value for _, value in ir.kwargs["cases"]]
        return _with_constants([*values, ir.kwargs["otherwise"]], stats)
    return None


def _moved(of: ColumnStats | None, by: float | None, down: bool) -> ColumnStats | None:
    if of is None or by is None:
        return None
    by = -by if down else by
    return replace(
        of,
        min_val=None if of.min_val is None else of.min_val + by,
        max_val=None if of.max_val is None else of.max_val + by,
        histogram=None if of.histogram is None else of.histogram + by,
    )


def _with_constants(values: list[IRNode], stats: StatsLookup) -> ColumnStats | None:
    """Those of rows that hold one column or else a constant."""
    names = {value.name for value in values if isinstance(value, FieldRef)}
    constants = [value.value for value in values if isinstance(value, Literal)]
    of = stats(names.pop()) if len(names) == 1 else None
    if of is None or len(constants) + 1 < len(values):
        return None
    numbers = [as_number(value) for value in constants if value is not None]
    low = high = None
    if None not in (of.min_val, of.max_val, *numbers):
        low = min([of.min_val, *numbers])  # type: ignore[type-var]
        high = max([of.max_val, *numbers])  # type: ignore[type-var]
    return replace(
        of,
        ndv=of.ndv and of.ndv + len(numbers),
        min_val=low,
        max_val=high,
        null_count=None,
        histogram=None,
        in_ranges=False,
    )


def _share_below(ir: Call, stats: StatsLookup) -> tuple[str, str, float] | None:
    """For a comparison of a column with a constant: the column, "less" or "greater",
    and the share of its rows below the constant."""
    found = _field_and_literal(ir)
    if found is None:
        return None
    name, constant, field_left = found
    value, st = as_number(constant), stats(name)
    if value is None or st is None:
        return None
    below = _fraction_below(value, st.min_val, st.max_val, st.histogram)
    if below is None:
        return None
    fn = ir.function if field_left else _RANGE_FLIP[ir.function]
    return name, fn.removesuffix("_equal"), below


def _range_selectivity(ir: Call, stats: StatsLookup | None) -> float:
    """The share of rows that a comparison with a constant keeps."""
    found = None if stats is None else _share_below(ir, stats)
    if found is None:
        return SEL_RANGE
    _, side, below = found
    return below if side == "less" else 1.0 - below


def wanted_values(test: IRNode) -> tuple[str, set[object]] | None:
    """The column of a ``test`` that asks for some of its values, and these: ``x == 1``,
    ``x.isin([1, 2])`` or several such tests of one column with "or"."""
    if not isinstance(test, Call) or not test.args:
        return None
    if test.function == "or_":
        parts = [part for arg in test.args if (part := wanted_values(arg)) is not None]
        names = {name for name, _ in parts}
        if len(parts) < len(test.args) or len(names) > 1:
            return None
        return names.pop(), set().union(*(values for _, values in parts))
    values: object = None
    if test.function == "equal":
        found = _field_and_literal(test)
        if found is None:
            return None
        name, values = found[0], [found[1]]
    elif test.function == "isin" and isinstance(test.args[0], FieldRef):
        name, values = test.args[0].name, test.kwargs.get("values")
    else:
        return None
    if not isinstance(values, (list, tuple)):
        return None
    try:
        return name, set(values)
    except TypeError:  # (a value that has no hash)
        return None


def _share_of_values(name: str, count: int, stats: StatsLookup | None) -> float:
    """The share of rows that have one of ``count`` values in the column ``name``."""
    known = None if stats is None else stats(name)
    if known is not None and known.ndv:
        return min(1.0, count / known.ndv)
    return min(SEL_NEQ, count * SEL_EQ)


def _all_selectivity(tests: list[IRNode], stats: StatsLookup | None) -> float:
    """The share of rows that pass all of ``tests``, taken to be independent but for
    those of one column: ``x >= a`` and ``x <= b`` keep what lies between, and two
    lists of its values keep what both have."""
    kept = 1.0
    bounds: dict[str, tuple[float, float]] = {}
    wanted: dict[str, set[object]] = {}
    for test in tests:
        asked = wanted_values(test)
        if asked is not None:
            name, values = asked
            wanted[name] = wanted[name] & values if name in wanted else values
            continue
        found = None
        if stats is not None and isinstance(test, Call) and test.function in _RANGE_OPS:
            found = _share_below(test, stats)
        if found is None:
            kept *= estimate_selectivity(test, stats)
            continue
        name, side, below = found
        low, high = bounds.get(name, (0.0, 1.0))
        if side == "less":
            high = min(high, below)
        else:
            low = max(low, below)
        bounds[name] = low, high
    for name, (low, high) in bounds.items():
        assert stats is not None
        st = stats(name)
        # (both ends are kept, so at least one value is)
        one = 1.0 / st.ndv if st is not None and st.ndv else 0.0
        kept *= min(1.0, max(high - low + (one if low > 0.0 else 0.0), one))
    for name, values in wanted.items():
        kept *= _share_of_values(name, max(len(values), 1), stats)
    return kept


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
        return _all_selectivity(list(split_conjuncts(ir)), stats)
    asked = wanted_values(ir)
    if asked is not None:
        return _share_of_values(asked[0], len(asked[1]), stats)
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
        return _range_selectivity(ir, stats)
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


def distinct_of_sample(distinct: int, size: int, rows: int) -> int:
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


@lru_cache(maxsize=8)
def _sampled_rows(n: int, size: int) -> np.ndarray:
    """Up to ``size`` of ``n`` rows, in order, the same ones each time."""
    # Not strided: a stride aliases against periodic or sorted data (``arange(n) % 7``
    # strided by 7 is only zeros). Each row once: a unique column then has as many
    # values as the sample has rows, which ``distinct_of_sample`` relies on.
    rows = sorted_distinct(np.random.default_rng(0).integers(0, n, size))
    rows.flags.writeable = False
    return rows


def _sample(
    series: Series, rows: np.ndarray | None
) -> tuple[np.ndarray | pa.ChunkedArray, int]:
    """The values at ``rows`` (None: all) that are not missing, and how many rows were
    looked at. Times and dates are seconds since 1970, texts of Arrow stay there."""
    values = series.array
    in_arrow = getattr(values, "_pa_array", None)
    mask = getattr(values, "_mask", None)
    if in_arrow is not None:
        kind = in_arrow.type
        # (Arrow's own take looks for the piece of each row again and again)
        chosen = in_arrow if rows is None else arrow_take(in_arrow, rows)
        present = chosen.drop_null()
        if is_text_type(kind):
            return present, len(chosen)
        return _in_seconds(present.to_numpy()), len(chosen)
    if mask is not None:
        data, gaps = values._data, mask  # type: ignore[attr-defined]
        if rows is not None:
            data, gaps = data[rows], gaps[rows]
        return data[~gaps], len(data)
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        series = series.dt.tz_convert("UTC").dt.tz_localize(None)
    plain = series.to_numpy()
    if plain.dtype == object:
        step = max(1, -(-len(plain) // _DATE_OBJECTS))
        few = plain[::step] if rows is None else plain[rows[::16]]
        present = few[~pd.isna(few)]
        if len(present) and type(present[0]) is datetime.date:
            try:
                return _in_seconds(present.astype("M8[D]")), len(few)
            except (TypeError, ValueError):
                return present, len(few)
    chosen = plain if rows is None else plain[rows]
    if chosen.dtype.kind == "f":
        return chosen[~np.isnan(chosen)], len(chosen)
    if chosen.dtype.kind in "mM":
        return _in_seconds(chosen[~np.isnat(chosen)]), len(chosen)
    return chosen, len(chosen)


def _in_seconds(values: np.ndarray) -> np.ndarray:
    """Times and durations of NumPy as floats, other values as they are."""
    if values.dtype.kind not in "mM":
        return values
    second = np.timedelta64(1, "s")
    if values.dtype.kind == "M":
        values = values - np.datetime64(0, "s")
    return values / second


def compute_column_stats(
    series: Series, sample_size: int = STATS_SAMPLE_SIZE
) -> ColumnStats:
    """Sampled ``ColumnStats`` for an in-memory pandas Series.

    NDV is from a random sample (exact for low cardinality, else what
    ``distinct_of_sample`` makes of it).
    So are the smallest and largest value, the histogram and the share of missing
    values. Times and dates count in seconds (``as_number``).
    """
    n = len(series)
    if n == 0:
        return ColumnStats(row_count=0)

    # (only the sample is read: all of a 10M-row column takes longer than planning)
    rows = _sampled_rows(n, sample_size) if n > sample_size else None
    if isinstance(series.dtype, pd.CategoricalDtype):
        codes = series.cat.codes.to_numpy()
        return _categorical_stats(codes, len(series.dtype.categories), rows)
    approximate = rows is not None
    texts = getattr(series.array, "_pa_array", None)
    if rows is not None and texts is not None and pa.types.is_large_string(texts.type):
        # (to build a column of the sampled texts takes longer than to hash them)
        hashes = text_hashes(texts, rows)
        if not len(hashes):
            return ColumnStats(row_count=n, ndv=1, null_count=n, approximate=True)
        ndv = distinct_of_sample(distinct_count(hashes), len(hashes), n)
        return ColumnStats(row_count=n, ndv=ndv, approximate=True)
    sample, size = _sample(series, rows)
    if not len(sample):
        return ColumnStats(row_count=n, ndv=1, null_count=n, approximate=approximate)
    min_val = max_val = None
    histogram = null_count = None
    if isinstance(sample, np.ndarray) and sample.dtype.kind in "iuf":
        ordered = np.sort(sample)
        ndv = 1 + int(np.count_nonzero(ordered[1:] != ordered[:-1]))
        # (from the sample: a scan of the column would take longer than to plan)
        min_val, max_val = float(ordered[0]), float(ordered[-1])
        null_count = int((1 - len(sample) / size) * n)
        # Equi-depth histogram of the finite values, if they differ.
        clean = ordered.astype(np.float64)
        if not (math.isfinite(min_val) and math.isfinite(max_val)):
            clean = clean[np.isfinite(clean)]
        if clean.size >= HIST_BUCKETS and clean[0] < clean[-1]:
            histogram = _sorted_quantiles(clean, HIST_BUCKETS + 1)
    else:
        try:
            ndv = (
                pc.count_distinct(sample).as_py()
                if isinstance(sample, pa.ChunkedArray)
                else len(pd.unique(sample))
            )
        except (TypeError, ValueError, pa.ArrowNotImplementedError):
            return ColumnStats(row_count=n)
    if len(sample) < n:
        ndv = distinct_of_sample(ndv, len(sample), n)

    return ColumnStats(
        row_count=n,
        ndv=max(1, ndv),
        min_val=min_val,
        max_val=max_val,
        null_count=null_count,
        approximate=approximate,
        histogram=histogram,
    )
