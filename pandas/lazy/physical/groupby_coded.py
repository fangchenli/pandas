"""The coded group-by: aggregates of NumPy and Arrow columns over the dense
group ids of ``groupby_keys``, in place of Arrow's hash aggregate."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends.arrow.core import grouped_text_extremes
from pandas.lazy.backends.convert import (
    in_one_piece,
    selection_to_numpy,
)
from pandas.lazy.naming import (
    fresh_name,
)
from pandas.lazy.physical import groupby_gates as gates
from pandas.lazy.physical import late as late_columns
from pandas.lazy.physical.groupby_keys import (
    _combine_key_codes,
    _dense_value_codes,
    _first_appearance_key_codes,
    _first_appearance_remap,
    _first_rows_of_ordered_codes,
    _hashed_key_tuple_codes,
    _is_sorted,
    _mostly_selected,
    _selected_text_key_codes,
    groupby_pool,
)
from pandas.lazy.physical.groupby_reduce import (
    _CODED_AGGS,
    _CODED_DISTINCT_AGGS,
    _CODED_MINMAX_AGGS,
    _CODED_POSITION_AGGS,
    _arrow_number_as_numpy,
    _arrow_sum_in_eager_type,
    _bincount_totals,
    _grouped_min_max,
    _grouped_nunique,
    _grouped_nunique_wide,
    _one_row_totals,
    _reorder_selected,
    _reorder_selected_in_order,
)
from pandas.lazy.physical.groupby_sorted import (
    _sorted_key_aggs,
)
from pandas.lazy.physical.late import (
    with_late,
)
from pandas.lazy.threads import (
    arrow_use_threads,
    on_engine_thread,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import (
        Mapping,
    )

    from pandas.lazy.backends.types import (
        AggSpec,
        ArrayDict,
    )


# What acero computes per group for an Arrow value column of a group-by
# whose other columns are NumPy (text among numbers)
_ARROW_BY_CODES = {
    "min": "min",
    "max": "max",
    "n_unique": "count_distinct",
    "nunique": "count_distinct",
    "count_distinct": "count_distinct",
    "mean": "mean",
    "sum": "sum",
}


def _aggregates_in_arrow(v: object, func: str) -> bool:
    """Whether aggregate ``func`` of value column ``v`` is acero's to compute
    on the coded group ids: the min, max or distinct count of Arrow text, or
    the mean (a text length) or sum of an Arrow integer column."""
    if func not in _ARROW_BY_CODES or not isinstance(v, (pa.Array, pa.ChunkedArray)):
        return False
    t = v.type
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        return func not in ("mean", "sum")
    # (the sum of an integer column with missing values)
    return func in ("mean", "sum") and pa.types.is_integer(t)


def _coded_beats_acero(
    input_arrays: ArrayDict, group_cols: list[str], agg_specs: list[AggSpec]
) -> bool:
    """Whether an all-Arrow group-by on a text key goes through the coded
    group-by (parallel text-key codes, counts and means by codes, text
    min / max by row shares) rather than acero's single-threaded hash
    group-by: at ``gates.PARALLEL_GROUPBY_MIN_ROWS`` rows or more (ClickBench
    q29 as the eager capture writes it: 240 -> ~100 ms). A distinct
    count keeps the hybrid path."""
    if not group_cols or any(f in _CODED_DISTINCT_AGGS for _, _, f in agg_specs):
        return False
    first = input_arrays.get(group_cols[0])
    if not isinstance(first, (pa.Array, pa.ChunkedArray)) or len(first) < (
        gates.PARALLEL_GROUPBY_MIN_ROWS
    ):
        return False
    return any(
        isinstance(input_arrays.get(c), (pa.Array, pa.ChunkedArray))
        and _is_text(input_arrays[c])
        for c in group_cols
    )


def _is_text(v: pa.Array | pa.ChunkedArray) -> bool:
    return pa.types.is_string(v.type) or pa.types.is_large_string(v.type)


def _arrow_number_for_sum(v: pa.Array | pa.ChunkedArray) -> np.ndarray | None:
    """An Arrow integer column with no missing value, or an Arrow float
    column (a missing value as NaN, which a sum skips and a count or mean
    does not count), as NumPy for a grouped sum or a float's mean. None
    otherwise."""
    t = v.type
    if pa.types.is_integer(t):
        # (with missing values acero sums by the codes: a 0 in place of a
        # missing value would be counted by a count of the same column)
        return _arrow_number_as_numpy(v)
    if pa.types.is_floating(t):
        if not v.null_count:
            return _arrow_number_as_numpy(v)
        if isinstance(v, pa.ChunkedArray):
            return np.concatenate(
                [c.to_numpy(zero_copy_only=False) for c in v.chunks]
                or [np.empty(0, dtype=t.to_pandas_dtype())]
            )
        return v.to_numpy(zero_copy_only=False)
    return None


def _validity_as_float(v: pa.Array | pa.ChunkedArray) -> np.ndarray:
    """0.0 for a row with a value, NaN for a missing one: counted like a
    float column."""
    missing = v.is_null().to_numpy(zero_copy_only=False)
    return np.where(missing, np.nan, 0.0)


def _arrow_by_codes(
    codes: np.ndarray,
    n_groups: int,
    columns: dict[str, pa.Array | pa.ChunkedArray],
    agg_specs: list[AggSpec],
    dropped: bool,
) -> ArrayDict | None:
    """The aggregates ``agg_specs`` of Arrow ``columns`` per group code, in
    code order. ``codes`` are ``0..n_groups-1``, with ``n_groups`` itself for
    a row that is dropped (``dropped``: there are such rows). None when acero
    has no kernel for a column."""
    if not agg_specs:
        return {}
    key = fresh_name("__lazy_grp_code__", set(columns))
    table = pa.table({key: pa.array(codes), **columns})
    wanted = list(dict.fromkeys((c, _ARROW_BY_CODES[f]) for _, c, f in agg_specs))
    try:
        grouped = table.group_by(key, use_threads=arrow_use_threads()).aggregate(
            [
                (c, f, pc.CountOptions(mode="only_valid"))
                if f == "count_distinct"
                else (c, f)
                for c, f in wanted
            ]
        )
    except pa.ArrowNotImplementedError:
        return None
    found = selection_to_numpy(grouped.column(key))
    if dropped:
        keep = found < n_groups
        if not keep.all():
            grouped = grouped.filter(pa.array(keep))
            found = found[keep]
    if len(found) != n_groups:
        return None
    # acero returns the groups in any order: put them in code order
    order = pa.array(np.argsort(found, kind="stable"))
    out: ArrayDict = {}
    for out_name, in_col, func in agg_specs:
        name = f"{in_col}_{_ARROW_BY_CODES[func]}"
        arr = grouped.column(name).take(order)
        if isinstance(arr, pa.ChunkedArray):
            arr = in_one_piece(arr)
        if func in _CODED_DISTINCT_AGGS:
            out[out_name] = selection_to_numpy(arr).astype(np.int64, copy=False)
        elif func == "sum":
            # a group with no value sums to 0, as eager's
            out[out_name] = _arrow_sum_in_eager_type(
                pc.fill_null(arr, 0), columns[in_col].type
            )
        else:
            out[out_name] = arr
    return out


def _keys_beside_values(keys: ArrayDict, values: ArrayDict) -> ArrayDict:
    """``{**keys, **values}`` that leaves late key columns (physical/late.py)
    ungathered: a top-k above keeps a few of the groups, and gathering a long
    text key for every group first was most of its cost."""
    out: dict[str, Any] = {}
    late_columns.raw_update(out, keys)
    late_columns.raw_update(out, values)
    return with_late(out)


def _grouped_at_position(
    gid: np.ndarray,
    valid: np.ndarray,
    all_valid: bool,
    v: np.ndarray,
    n_groups: int,
    reps: np.ndarray,
    func: str,
) -> np.ndarray:
    """Each group's first or last non-missing value of the NumPy column
    ``v`` (eager ``first`` / ``last`` skip NaN and NaT); missing where a
    group has none. ``reps`` are the groups' first rows."""
    n = len(v)
    present = None
    if v.dtype.kind == "f":
        present = ~np.isnan(v)
    elif v.dtype.kind in "mM":
        present = ~np.isnat(v)
    if present is not None and present.all():
        present = None
    if func == "first" and present is None:
        return v[reps]
    keep = valid if present is None else valid & present
    every = all_valid and present is None
    rows = np.arange(n, dtype=np.int64) if every else np.flatnonzero(keep)
    groups = gid if every else gid[keep]
    position = np.full(n_groups, -1, dtype=np.int64)
    if func == "first":
        position[groups[::-1]] = rows[::-1]  # the last write of a slot wins
    else:
        position[groups] = rows
    found = position >= 0
    out = v[np.where(found, position, 0)] if n else v[:0].repeat(n_groups)
    if not found.all():
        out = out.astype(np.float64) if v.dtype.kind in "iub" else out.copy()
        out[~found] = np.nan if out.dtype.kind == "f" else np.array("NaT", out.dtype)
    return out


def _coded_grouped_arrays(
    input_arrays: ArrayDict,
    group_cols: list[str],
    agg_specs: list[AggSpec],
    selection: np.ndarray | None = None,
) -> tuple[ArrayDict, np.ndarray] | None:
    """Grouped sum/count/mean/min/max/nunique for NumPy value columns on
    first-appearance group codes (eager ``groupby(keys, sort=False)``
    semantics: null keys dropped, NaN values skipped). Returns
    ``(result, reps)`` - result value columns are NumPy and keys are left to
    the caller to gather at ``reps`` - or None to fall back to the pandas
    path.

    ``selection`` is a boolean row mask from a deferred filter: unselected rows
    are dropped like null keys, without gathering the selected rows."""
    if not agg_specs or not {f for _, _, f in agg_specs} <= _CODED_AGGS:
        return None
    if selection is None:
        fast = _sorted_key_aggs(input_arrays, group_cols, agg_specs)
        if fast is not None:
            return fast
    values = {}  # columns summed / counted / averaged
    distinct = {}  # columns counted distinct
    extremes = {}  # columns whose min / max is taken
    placed = {}  # columns whose first / last value is taken
    in_arrow: dict[str, pa.Array | pa.ChunkedArray] = {}  # see _arrow_by_codes
    arrow_specs: list[AggSpec] = []
    text_extremes: dict[tuple[str, str], pa.Array | pa.ChunkedArray] = {}
    arrow_typed: dict[str, pa.DataType] = {}  # Arrow columns summed in NumPy
    for spec in agg_specs:
        _, in_col, func = spec
        v = input_arrays.get(in_col)
        if isinstance(v, (pa.Array, pa.ChunkedArray)):
            if func in _CODED_MINMAX_AGGS and _is_text(v):
                text_extremes[(in_col, func)] = v
                continue
            plain = (
                _arrow_number_for_sum(v)
                if func == "sum" or (func == "mean" and pa.types.is_floating(v.type))
                else _arrow_number_as_numpy(v)
                if func in ("mean", "count")
                else None
            )
            if plain is not None:
                if func in ("sum", "mean"):
                    # summed in NumPy, handed back in Arrow (the plan's
                    # storage: a NumPy column would turn a later
                    # ``otherwise(None)`` into object)
                    arrow_typed[in_col] = v.type
                v = plain
            elif func == "count":
                # only whether a row has a value counts
                if in_col not in values:
                    values[in_col] = _validity_as_float(v)
                continue
        if _aggregates_in_arrow(v, func):
            in_arrow[in_col] = v
            arrow_specs.append(spec)
            continue
        if not isinstance(v, np.ndarray):
            return None
        if func in _CODED_MINMAX_AGGS:
            if v.dtype.kind not in "iufmM":
                return None
            extremes[in_col] = v
        elif func in _CODED_POSITION_AGGS:
            if v.dtype.kind not in "iubfmM":
                return None
            placed[in_col] = v
        elif func in _CODED_DISTINCT_AGGS:
            if v.dtype.kind not in "iubfOUSMm":
                return None
            distinct[in_col] = v
        else:
            if v.dtype.kind not in "iubf":
                return None
            values[in_col] = v
    n = len(
        next(
            iter(
                {
                    **values,
                    **distinct,
                    **extremes,
                    **placed,
                    **in_arrow,
                    **{c: v for (c, _), v in text_extremes.items()},
                }.values()
            )
        )
    )
    if n == 0:
        return None

    in_place = None
    if selection is not None:
        in_place = _selected_text_key_codes(
            [input_arrays[k] for k in group_cols], selection
        )
        if in_place is None and not _mostly_selected(selection):
            # a sparse mask handed on for text keys that turned out short
            # (``defer_sparse_selection``): coding every row costs more
            # than gathering the kept ones (the caller does)
            return None
    combined: tuple[np.ndarray, int] | None
    if in_place is not None:
        # the kept rows are already numbered; dropped rows are -1
        combined = (in_place[0], in_place[1])
    else:
        combined = _hashed_key_tuple_codes([input_arrays[k] for k in group_cols], n)
    if combined is None:
        code_list, n_list = [], []
        for k in group_cols:
            res = _first_appearance_key_codes(input_arrays[k], len(group_cols) == 1)
            if res is None:
                return None
            code_list.append(res[0])
            n_list.append(res[1])
        combined = _combine_key_codes(code_list, n_list, n)
        if combined is None:
            return None
    gid, n_groups = combined
    known_reps = None
    if in_place is not None:
        known_reps = in_place[2]
    elif selection is not None:
        masked = np.where(selection, gid, -1)
        reordered = (
            _reorder_selected_in_order(gid, masked, n_groups)
            if _is_sorted(gid)
            else _reorder_selected(masked, n_groups)
        )
        if reordered is None:
            # many groups: renumber over the selected rows with the general
            # first-appearance remap (reps follow below)
            gid, n_groups = _first_appearance_remap(masked, n_groups)
        else:
            gid, n_groups, known_reps = reordered
    if n_groups == 0:
        return None
    valid = gid >= 0
    all_valid = bool(valid.all())

    # every row its own group, in row order (a unique key such as an id):
    # each group's aggregate is its one row's value, no counting needed
    one_row_groups = False
    if known_reps is not None:
        reps = known_reps
    elif all_valid and n_groups == n and _is_sorted(gid):
        one_row_groups = True
        reps = np.arange(n, dtype=np.int64)
    elif all_valid and (n_groups == 1 or _is_sorted(gid)):
        # codes in row order (run codes of a sorted key): each group's first
        # row is where its run starts
        reps = np.empty(n_groups, dtype=np.int64)
        reps[0] = 0
        reps[1:] = np.flatnonzero(gid[1:] != gid[:-1]) + 1
    else:
        reps = _first_rows_of_ordered_codes(gid, valid, all_valid, n_groups)

    # Dropped rows (null key / deselected) go to an extra trash bucket
    # (index n_groups) rather than being compressed out of every column.
    trash = n_groups
    g_all = gid if all_valid else np.where(valid, gid, trash)
    # a column that is only counted needs no sum, and a mean is a float
    # anyway: only an integer ``sum`` has to come out exact
    summed = {c for _, c, f in agg_specs if f in ("sum", "mean")}
    exact = {c for _, c, f in agg_specs if f == "sum"}
    if one_row_groups:
        totals = _one_row_totals(values, summed, exact)
    else:
        found = _bincount_totals(values, g_all, trash, n_groups, summed, exact)
        if found is None:
            return None
        totals = found
    counts, sums, wide_sums, float_sums = totals

    nuniques: dict[str, np.ndarray] = {}
    for col, v in distinct.items():
        counted = _grouped_nunique_wide(gid, valid, v, n_groups)
        if counted is None:
            vcodes, n_values = _dense_value_codes(v)
            counted = _grouped_nunique(gid, valid, vcodes, n_values, n_groups)
        if counted is None:
            return None
        nuniques[col] = counted

    minmax: dict[tuple[str, str], np.ndarray] = {}
    for spec in agg_specs:
        _, in_col, func = spec
        if spec in arrow_specs or (in_col, func) in text_extremes:
            continue
        if func in _CODED_MINMAX_AGGS and (in_col, func) not in minmax:
            extreme = _grouped_min_max(gid, extremes[in_col], n_groups, func)
            if extreme is None:
                return None
            minmax[(in_col, func)] = extreme

    at_rows: dict[tuple[str, str], np.ndarray] = {}
    for _, in_col, func in agg_specs:
        if func in _CODED_POSITION_AGGS and (in_col, func) not in at_rows:
            at_rows[(in_col, func)] = _grouped_at_position(
                gid, valid, all_valid, placed[in_col], n_groups, reps, func
            )

    from_arrow = _arrow_by_codes(
        g_all, n_groups, in_arrow, arrow_specs, dropped=not all_valid
    )
    if from_arrow is None:
        return None
    texts = {}
    for (in_col, func), v in text_extremes.items():
        found_text = grouped_text_extremes(v, g_all, n_groups, func == "max")
        if found_text is None:
            return None
        texts[(in_col, func)] = found_text

    out: ArrayDict = {}
    used: set[int] = set()
    for spec in agg_specs:
        out_name, in_col, func = spec
        if spec in arrow_specs:
            out[out_name] = from_arrow[out_name]
            continue
        if (in_col, func) in texts:
            out[out_name] = texts[(in_col, func)]
            continue
        if func in _CODED_MINMAX_AGGS:
            arr = minmax[(in_col, func)]
        elif func in _CODED_POSITION_AGGS:
            arr = at_rows[(in_col, func)]
        elif func in _CODED_DISTINCT_AGGS:
            arr = nuniques[in_col]
        elif func == "count":
            arr = counts[in_col]
        elif func == "sum":
            arr = sums[in_col]
        else:  # mean
            with np.errstate(invalid="ignore", divide="ignore"):
                if in_col in float_sums:
                    arr = float_sums[in_col] / counts[in_col]
                elif in_col in wide_sums:
                    arr = (wide_sums[in_col] / counts[in_col]).astype(
                        sums[in_col].dtype, copy=False
                    )
                else:
                    arr = sums[in_col] / counts[in_col]
        if func in ("sum", "mean") and in_col in arrow_typed:
            out[out_name] = _summed_as_arrow(arr, arrow_typed[in_col], func)
            continue
        # shared buffers (NaN-free counts, a column summed twice) must not
        # become aliased output columns
        if id(arr) in used:
            arr = arr.copy()
        used.add(id(arr))
        out[out_name] = arr
    return out, reps


def _summed_as_arrow(arr: np.ndarray, value_type: pa.DataType, func: str) -> pa.Array:
    """A grouped sum or mean of an Arrow column computed in NumPy, in the
    Arrow type the plan gives it: an integer sum as acero's would be, a
    float column's own float type, a mean as float64 (float32 for float32);
    a mean of a group with no value is missing."""
    if func == "sum" and pa.types.is_integer(value_type):
        return _arrow_sum_in_eager_type(pa.array(arr), value_type)
    target = pa.float32() if pa.types.is_float32(value_type) else pa.float64()
    return pa.array(arr.astype(target.to_pandas_dtype(), copy=False), from_pandas=True)


def _quantiles_together(
    input_arrays: ArrayDict,
    agg_specs: list[AggSpec],
    quantiles: Mapping[str, tuple[float, str]],
) -> dict[str, np.generic]:
    """Several whole-column quantiles of one NumPy number column (a
    ``describe``) in one ``np.nanquantile`` call: one copy without the NaN
    and one partition for every quantile, not one each. The same values as
    the kernel gives one at a time. Output name to value."""
    by_column: dict[tuple[str, str], list[tuple[str, float]]] = {}
    for output_name, col_name, agg_func in agg_specs:
        if agg_func != "quantile" or output_name not in quantiles:
            continue
        arr = input_arrays.get(col_name)
        if (
            not isinstance(arr, np.ndarray)
            or arr.dtype.kind not in "iuf"
            or not len(arr)
        ):
            continue
        q, interpolation = quantiles[output_name]
        by_column.setdefault((col_name, interpolation), []).append((output_name, q))
    jobs = [(key, wanted) for key, wanted in by_column.items() if len(wanted) > 1]

    def run(job: tuple[tuple[str, str], list[tuple[str, float]]]) -> np.ndarray:
        (col_name, interpolation), wanted = job
        return np.nanquantile(
            input_arrays[col_name],
            [q for _, q in wanted],
            method=interpolation,  # type: ignore[call-overload]
        )

    if (
        len(jobs) > 1
        and len(input_arrays[jobs[0][0][0]]) >= gates.GLOBAL_AGGREGATES_PARALLEL_ROWS
        and thread_count() > 1
        and not on_engine_thread()
    ):
        # the columns side by side (np.partition holds no lock)
        results = list(groupby_pool().map(run, jobs))
    else:
        results = [run(job) for job in jobs]
    out: dict[str, np.generic] = {}
    for (_, wanted), found in zip(jobs, results, strict=True):
        for (output_name, _), value in zip(wanted, found, strict=True):
            out[output_name] = value
    return out
