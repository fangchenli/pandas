"""The coded group-by: aggregates of NumPy and Arrow columns over the dense
group ids of ``groupby_keys``, in place of Arrow's hash aggregate."""

from __future__ import annotations

from dataclasses import (
    dataclass,
    field,
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas._libs.lazy_rows import number_keys

from pandas.lazy.backends.arrow.chunks import unsliced
from pandas.lazy.backends.arrow.codes import index_codes
from pandas.lazy.backends.arrow.core import arrow_take
from pandas.lazy.backends.arrow.string import grouped_text_extremes
from pandas.lazy.backends.convert import (
    mask_nan_to_null,
    missing_values,
    selection_to_numpy,
)
from pandas.lazy.backends.ledger import (
    copied_to_arrow,
    copied_to_numpy,
)
from pandas.lazy.backends.numpy.grouped_window import (
    _with_missing,
    register_partition_aggregate,
)
from pandas.lazy.backends.numpy.slices import (
    joined,
    taken,
)
from pandas.lazy.backends.types import (
    is_arrow,
    is_text,
    is_text_type,
)
from pandas.lazy.naming import (
    fresh_name,
)
from pandas.lazy.physical import late as late_columns
from pandas.lazy.physical.gather import take_all_columns
from pandas.lazy.physical.groupby import gates
from pandas.lazy.physical.groupby.keys import (
    _combine_key_codes,
    _dense_value_codes,
    _first_appearance_key_codes,
    _first_appearance_remap,
    _first_rows_of_ordered_codes,
    _hashed_key_tuple_codes,
    _is_sorted,
    _mostly_selected,
    _remember_groups,
    _selected_text_key_codes,
    groupby_pool,
    known_complete,
    known_first_rows,
    known_group_sizes,
    late_text_key_codes,
)
from pandas.lazy.physical.groupby.place_ranges import aggregates_by_ranges
from pandas.lazy.physical.groupby.places import aggregates_by_place
from pandas.lazy.physical.groupby.reduce import (
    _CODED_AGGS,
    _CODED_DISTINCT_AGGS,
    _CODED_MINMAX_AGGS,
    _CODED_ORDER_AGGS,
    _CODED_POSITION_AGGS,
    _CODED_SPREAD_AGGS,
    _CODED_TRUTH_AGGS,
    GroupRuns,
    _arrow_number_as_numpy,
    _arrow_sum_in_eager_type,
    _bincount_totals,
    _grouped_min_max,
    _grouped_nunique,
    _grouped_nunique_wide,
    _grouped_spread,
    _one_row_totals,
    _reorder_selected,
    _reorder_selected_in_order,
    grouped_any_all,
    grouped_codes,
    grouped_quantiles,
)
from pandas.lazy.physical.groupby.sorted_keys import _sorted_key_aggs
from pandas.lazy.physical.groupby.top_groups import (
    GroupKeys,
    TopGroups,
    top_group_rows,
)
from pandas.lazy.physical.late import (
    LateColumn,
    with_late,
)
from pandas.lazy.threads import (
    arrow_use_threads,
    in_parts,
    on_engine_thread,
    thread_count,
)

if TYPE_CHECKING:
    from collections.abc import (
        Mapping,
    )

    from pandas._typing import ArrayLike

    from pandas.lazy.backends.types import (
        AggSpec,
        ArrayDict,
        PyArrowArray,
    )
    from pandas.lazy.physical.groupby.places import Ends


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
    if func not in _ARROW_BY_CODES or not is_arrow(v):
        return False
    t = v.type
    if is_text_type(t):
        return func not in ("mean", "sum")
    # (the sum of an integer column with missing values)
    return func in ("mean", "sum") and pa.types.is_integer(t)


def _coded_beats_acero(
    input_arrays: ArrayDict, group_cols: list[str], agg_specs: list[AggSpec]
) -> bool:
    """Whether an all-Arrow group-by goes through the coded group-by (keys numbered
    on all threads) rather than acero's hash group-by. Sums of floats do, as acero
    does not make up for rounding (and is no faster, but for many float keys). With
    many rows so do those on a text key (ClickBench q29 as the eager capture writes
    it: 240 -> ~100 ms) or on whole numbers with many groups (2.5M rows, 2.1M groups:
    464 -> 172 ms). A distinct count keeps the hybrid path."""
    if not group_cols or any(f in _CODED_DISTINCT_AGGS for _, _, f in agg_specs):
        return False
    first = input_arrays[group_cols[0]]
    if _sums_floats(input_arrays, agg_specs) and (
        len(first) < _FLOAT_KEY_ROWS
        or not any(_is_float(input_arrays[c]) for c in group_cols)
    ):
        return True
    if not is_arrow(first) or len(first) < (gates.PARALLEL_GROUPBY_MIN_ROWS):
        return False
    keys = [input_arrays.get(c) for c in group_cols]
    if any(is_text(k) for k in keys):
        return True
    return {f for _, _, f in agg_specs} <= _MANY_GROUP_AGGS and _many_groups(keys)


def _sums_floats(input_arrays: ArrayDict, agg_specs: list[AggSpec]) -> bool:
    return any(
        func in ("sum", "mean") and _is_float(dict.get(input_arrays, name))
        for _, name, func in agg_specs
    )


def _is_float(v: object) -> bool:
    return is_arrow(v) and pa.types.is_floating(v.type)


# Float keys (which only one thread numbers) stay in acero from this many rows on
_FLOAT_KEY_ROWS = 500_000

# Aggregates that are faster by codes than in acero with many groups, and the share
# of a sample of rows that must have a key of its own for that
_MANY_GROUP_AGGS = {"sum", "count", "mean", "min", "max"}
_MANY_GROUPS = 0.5
_KEY_SAMPLE = 8192


def _many_groups(keys: list[ArrayLike | None]) -> bool:
    """Whether a sample of rows shows many groups of ``keys``, which are whole
    numbers, dates, times or bools of Arrow."""
    sample = {}
    for i, key in enumerate(keys):
        if not is_arrow(key):
            return False
        if not (
            pa.types.is_integer(key.type)
            or pa.types.is_date32(key.type)
            or pa.types.is_timestamp(key.type)
            or pa.types.is_boolean(key.type)
        ):
            return False
        step = max(len(key) // _KEY_SAMPLE, 1)
        sample[str(i)] = arrow_take(key, np.arange(0, len(key), step))
    table = pa.table(sample)
    groups = table.group_by(table.column_names, use_threads=False).aggregate([])
    return groups.num_rows >= _MANY_GROUPS * table.num_rows


def _arrow_number_for_sum(v: pa.Array | pa.ChunkedArray) -> np.ndarray | None:
    """An Arrow integer or float column as NumPy for a grouped sum or mean, a
    missing value as NaN, which a sum skips and a count or mean does not count.
    None for others, and for integers with missing values whose sums may not be
    exact as floats (acero adds them by the codes)."""
    t = v.type
    if not v.null_count:
        return _arrow_number_as_numpy(v)
    if pa.types.is_integer(t):
        low, high = (x.as_py() or 0 for x in pc.min_max(v).values())
        if max(-low, high) * len(v) >= 2**53:
            return None
    if pa.types.is_integer(t) or pa.types.is_floating(t):
        if isinstance(v, pa.ChunkedArray):
            return np.concatenate(
                [copied_to_numpy(c, "values") for c in v.chunks]
                or [np.empty(0, dtype=t.to_pandas_dtype())]
            )
        return copied_to_numpy(v, "values")
    return None


def _validity_as_float(v: pa.Array | pa.ChunkedArray) -> np.ndarray:
    """0.0 for a row with a value, NaN for a missing one (NaN is one too):
    counted like a float column."""
    missing = copied_to_numpy(v.is_null(nan_is_null=True), "mask")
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
            arr = unsliced(arr)
        if func in _CODED_DISTINCT_AGGS:
            if pa.types.is_null(columns[in_col].type):
                # (where Arrow counts the missing value)
                out[out_name] = np.zeros(n_groups, dtype=np.int64)
            else:
                out[out_name] = selection_to_numpy(arr).astype(np.int64, copy=False)
        elif func == "sum":
            # a group with no value sums to 0, as eager's
            total = _arrow_sum_in_eager_type(pc.fill_null(arr, 0), columns[in_col].type)
            # (infinities of both signs add up to NaN, which is missing in Arrow)
            out[out_name] = mask_nan_to_null(total)
        else:
            out[out_name] = mask_nan_to_null(arr)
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
    missing = missing_values(v)
    present = None if missing is None else ~missing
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


@dataclass
class _ValueColumns:
    """The value columns of a coded group-by, sorted by how each is
    aggregated (``_value_columns``)."""

    values: dict[str, np.ndarray] = field(default_factory=dict)  # sum/count/mean
    distinct: dict[str, np.ndarray] = field(default_factory=dict)  # n_unique
    # min / max / std / var
    extremes: dict[str, np.ndarray] = field(default_factory=dict)
    placed: dict[str, np.ndarray] = field(default_factory=dict)  # first / last
    ordered: dict[str, np.ndarray] = field(default_factory=dict)  # median / quantile
    truths: dict[str, np.ndarray] = field(default_factory=dict)  # any / all
    # aggregated by Arrow over the codes (``_arrow_by_codes``)
    in_arrow: dict[str, pa.Array | pa.ChunkedArray] = field(default_factory=dict)
    arrow_specs: list[AggSpec] = field(default_factory=list)
    text_extremes: dict[tuple[str, str], pa.Array | pa.ChunkedArray] = field(
        default_factory=dict
    )
    # Arrow columns summed in NumPy, handed back in their Arrow type
    arrow_typed: dict[str, pa.DataType] = field(default_factory=dict)
    # Arrow number columns whose min / max / first / last / std / var /
    # median / quantile run on NumPy values (``_arrow_numbers``), handed
    # back in Arrow
    arrow_numbers: dict[str, pa.DataType] = field(default_factory=dict)
    # Arrow columns whose first / last are taken at the rows found from
    # their row numbers in ``placed`` (NaN where a value is missing)
    arrow_placed: dict[str, pa.Array | pa.ChunkedArray] = field(default_factory=dict)
    # the ``ddof`` of a (column, std / var) other than 1
    ddof: dict[tuple[str, str], int] = field(default_factory=dict)
    # categoricals aggregated on their codes (``_category_codes``): the
    # dictionary type and dictionary the per-group codes are read back with
    categories: dict[str, tuple[pa.DictionaryType, pa.Array]] = field(
        default_factory=dict
    )
    category_codes: dict[str, np.ndarray] = field(default_factory=dict)
    # the (column, min / max / first / last) of those, done on the codes
    on_codes: set[tuple[str, str]] = field(default_factory=set)

    def rows(self) -> int:
        """The rows of the columns (all have as many)."""
        for group in (
            self.values,
            self.distinct,
            self.extremes,
            self.placed,
            self.in_arrow,
            self.category_codes,
            self.ordered,
            self.truths,
        ):
            for v in group.values():
                return len(v)
        for v in self.text_extremes.values():
            return len(v)
        return 0


def _category_on_codes(v: pa.Array | pa.ChunkedArray, func: str) -> bool:
    """A categorical's ``first`` / ``last`` / ``n_unique`` (and ``min`` /
    ``max`` of an ordered one: a category's code is its rank) are those
    of its codes."""
    if not pa.types.is_dictionary(v.type):
        return False
    if func in _CODED_MINMAX_AGGS:
        return bool(v.type.ordered)
    return func in _CODED_POSITION_AGGS or func in _CODED_DISTINCT_AGGS


def _category_codes(
    v: pa.Array | pa.ChunkedArray,
) -> tuple[np.ndarray, pa.Array] | None:
    """The codes of a dictionary column as int64, -1 where missing, and its
    dictionary; None when its pieces have dictionaries of their own."""
    chunks = v.chunks if isinstance(v, pa.ChunkedArray) else [v]
    if not chunks:
        return None
    dictionary = chunks[0].dictionary
    if dictionary.null_count or any(
        not chunk.dictionary.equals(dictionary) for chunk in chunks[1:]
    ):
        return None
    codes = [index_codes(chunk.indices) for chunk in chunks]
    return (codes[0] if len(codes) == 1 else np.concatenate(codes)), dictionary


def _codes_as_categories(
    arr: np.ndarray, dtype: pa.DictionaryType, dictionary: pa.Array
) -> pa.DictionaryArray:
    """Per-group codes (float64, NaN where a group has no value) read back
    as the column's categories."""
    missing = np.isnan(arr)
    indices = copied_to_arrow(
        np.where(missing, 0, arr).astype(dtype.index_type.to_pandas_dtype()),
        "codes",
        type=dtype.index_type,
        mask=missing if missing.any() else None,
    )
    return pa.DictionaryArray.from_arrays(indices, dictionary, ordered=dtype.ordered)


def _text_as_numbers(v: pa.Array | pa.ChunkedArray) -> np.ndarray | None:
    """A number for each distinct text, NaN where missing: Arrow's grouped count of
    distinct texts is slow (2M rows of 400,000 names: 2.9 s, by numbers 0.15)."""
    coded = _first_appearance_key_codes(v, False)
    if coded is None:
        return None
    codes = coded[0]
    missing = codes < 0
    return np.where(missing, np.nan, codes) if missing.any() else codes


def _value_columns(
    input_arrays: ArrayDict,
    agg_specs: list[AggSpec],
    arguments: Mapping[str, Mapping[str, int]] | None = None,
) -> _ValueColumns | None:
    """Each aggregated column by how it is aggregated; None when a column's
    type is not one the coded group-by takes. ``arguments`` are an
    output's aggregate arguments other than the defaults (a std's
    ``ddof``)."""
    cols = _ValueColumns()
    ddofs: dict[tuple[str, str], int] = {}
    for spec in agg_specs:
        out_name, in_col, func = spec
        if func in _CODED_SPREAD_AGGS:
            ddof = (arguments or {}).get(out_name, {}).get("ddof", 1)
            if ddofs.setdefault((in_col, func), ddof) != ddof:
                return None  # (one column's std with two ddofs)
            if ddof != 1:
                cols.ddof[(in_col, func)] = ddof
        v = input_arrays.get(in_col)
        if is_arrow(v) and _category_on_codes(v, func):
            if not _add_category(cols, in_col, v, func):
                return None
            continue
        if is_arrow(v):
            v = _add_arrow(cols, in_col, v, func)
            if v is None:
                continue
        if _aggregates_in_arrow(v, func):
            cols.in_arrow[in_col] = v
            cols.arrow_specs.append(spec)
        elif not isinstance(v, np.ndarray) or not _add_numpy(cols, in_col, v, func):
            return None
    return cols


def _add_category(cols: _ValueColumns, in_col: str, v: PyArrowArray, func: str) -> bool:
    """Add a categorical, aggregated on its codes; False when it has none."""
    if in_col not in cols.categories:
        coded = _category_codes(v)
        if coded is None:
            return False
        codes, dictionary = coded
        cols.categories[in_col] = (v.type, dictionary)
        cols.category_codes[in_col] = codes
    codes = cols.category_codes[in_col]
    if func in _CODED_DISTINCT_AGGS:
        cols.distinct[in_col] = np.where(codes < 0, np.nan, codes)
    else:
        cols.on_codes.add((in_col, func))
    return True


def _add_arrow(
    cols: _ValueColumns, in_col: str, v: PyArrowArray, func: str
) -> PyArrowArray | np.ndarray | None:
    """Add an Arrow column, None then; or its values in NumPy, or the column as it is,
    for the caller to add."""
    if func in _CODED_MINMAX_AGGS and is_text(v):
        cols.text_extremes[(in_col, func)] = v
        return None
    if func in _CODED_DISTINCT_AGGS and is_text(v):
        if in_col in cols.distinct:
            return None
        numbers = _text_as_numbers(v)
        if numbers is not None:
            cols.distinct[in_col] = numbers
            return None
    if func in ("sum", "mean"):
        plain = _arrow_number_for_sum(v)
        if plain is not None:
            # summed in NumPy, handed back in Arrow (the plan's storage: a NumPy
            # column would turn a later ``otherwise(None)`` into object)
            cols.arrow_typed[in_col] = v.type
            return plain
    elif func == "count":
        plain = _arrow_number_as_numpy(v)
        if plain is not None:
            return plain
        # only whether a row has a value counts
        if in_col not in cols.values:
            cols.values[in_col] = _validity_as_float(v)
        return None
    elif func in _ARROW_NUMBER_AGGS:
        numbers = _arrow_numbers(v, func)
        if numbers is not None:
            if func not in _CODED_DISTINCT_AGGS:
                cols.arrow_numbers[in_col] = v.type
            return numbers
        if func in _CODED_POSITION_AGGS:
            if in_col not in cols.arrow_placed:
                cols.arrow_placed[in_col] = v
                cols.placed[in_col] = _row_numbers(v)
            return None
    return v


def _add_numpy(cols: _ValueColumns, in_col: str, v: np.ndarray, func: str) -> bool:
    """Add a NumPy column; False for a type that ``func`` does not take."""
    kind, double = v.dtype.kind, v.dtype == np.float64
    if func in _CODED_MINMAX_AGGS:
        taken, to = kind in "iufmM", cols.extremes
    elif func in _CODED_POSITION_AGGS:
        taken, to = kind in "iubfmM", cols.placed
    elif func in _CODED_ORDER_AGGS:
        taken, to = kind in "iu" or double, cols.ordered
    elif func in _CODED_TRUTH_AGGS:
        taken, to = kind in "biuf", cols.truths
    elif func in _CODED_SPREAD_AGGS:
        # (float32: eager's type rules for it differ between std and var)
        taken, to = kind in "iub" or double, cols.extremes
    elif func in _CODED_DISTINCT_AGGS:
        taken, to = kind in "iubfOUSMm", cols.distinct
    else:
        if func == "count" and kind in "mM":
            # only whether a row has a time counts: its ticks when none is
            # NaT (an int column is counted, not read)
            ticks = v.view(np.int64)
            nat = ticks == np.iinfo(np.int64).min
            v = np.where(nat, np.nan, 0.0) if nat.any() else ticks
        taken, to = v.dtype.kind in "iubf", cols.values
    if taken:
        to[in_col] = v
    return taken


class _GroupIds(NamedTuple):
    """The group ids of a coded group-by (``_coded_group_ids``)."""

    gid: np.ndarray  # a row's group, -1 where dropped
    n_groups: int
    known_reps: np.ndarray | None  # each group's first row, when known
    # the rows ``gid`` numbers when it numbers only the kept rows of a
    # deferred filter (its value columns are then gathered at them)
    kept: np.ndarray | None = None


def _coded_group_ids(
    input_arrays: ArrayDict,
    group_cols: list[str],
    n: int,
    selection: np.ndarray | None,
    ordered: bool = True,
    counted: bool = False,
) -> _GroupIds | None:
    """The group of every row (-1 where dropped), the number of groups and
    each group's first row when already known, ids in order of first
    appearance over the selected rows. None when the keys cannot be coded,
    or no group is left. Not ``ordered``: ids may be in any order
    when their groups' first rows are known (``known_first_rows``). With
    ``counted`` there may be no ids, only the groups' first rows and sizes."""
    in_place = None
    if selection is not None:
        in_place = _selected_text_key_codes(
            [input_arrays[k] for k in group_cols], selection, ordered
        )
        if in_place is None and not _mostly_selected(selection):
            # a sparse mask handed on for text keys that turned out short
            # (``defer_sparse_selection``): coding every row costs more
            # than gathering the kept ones (the caller does)
            return None
    if in_place is not None:
        # the kept rows are already numbered
        return _GroupIds(*in_place) if in_place[1] else None
    ordered = ordered or selection is not None
    if selection is None and len(group_cols) == 1:
        late = late_text_key_codes(_raw_column(input_arrays, group_cols[0]))
        if late is not None:
            return _GroupIds(*late) if late[1] else None
    combined = _hashed_key_tuple_codes(
        [input_arrays[k] for k in group_cols], n, ordered, counted
    )
    if combined is None:
        code_list, n_list = [], []
        for k in group_cols:
            alone = len(group_cols) == 1
            res = _first_appearance_key_codes(
                input_arrays[k], alone and ordered, alone, alone and counted
            )
            if res is None:
                return None
            code_list.append(res[0])
            n_list.append(res[1])
        combined = _combine_key_codes(code_list, n_list, n, counted)
        if combined is None:
            return None
    gid, n_groups = combined
    if not ordered and len(group_cols) == 1:
        known = known_first_rows(gid)
        if known is None or len(known) != n_groups:
            # (a coding that does not number by first appearance itself:
            # its ids may leave gaps)
            gid, n_groups = _first_appearance_remap(gid, n_groups)
    known_reps: np.ndarray | None = None
    if selection is not None:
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
    return _GroupIds(gid, n_groups, known_reps) if n_groups else None


def _group_first_rows(
    gid: np.ndarray, valid: np.ndarray, all_valid: bool, n_groups: int
) -> tuple[np.ndarray, bool]:
    """Each group's first row, and whether every row is its own group in
    row order (a unique key such as an id: each group's aggregate is its
    one row's value, no counting needed)."""
    n = len(gid)
    if all_valid and n_groups == n and _is_sorted(gid):
        return np.arange(n, dtype=np.int64), True
    if all_valid and (n_groups == 1 or _is_sorted(gid)):
        # codes in row order (run codes of a sorted key): each group's first
        # row is where its run starts
        reps = np.empty(n_groups, dtype=np.int64)
        reps[0] = 0
        reps[1:] = np.flatnonzero(gid[1:] != gid[:-1]) + 1
        return reps, False
    known = known_first_rows(gid)
    if known is not None and len(known) == n_groups:
        return known, False
    return _first_rows_of_ordered_codes(gid, valid, all_valid, n_groups), False


def _raw_column(input_arrays: ArrayDict, name: str) -> object:
    """A column as stored: a ``LateColumn`` stays ungathered."""
    return dict.get(input_arrays, name) if isinstance(input_arrays, dict) else None


def grouped_by_place(
    input_arrays: ArrayDict,
    group_cols: list[str],
    agg_specs: list[AggSpec],
    selection: np.ndarray | None,
    top: TopGroups | None,
    ordered: bool = True,
) -> tuple[ArrayDict, np.ndarray] | None:
    """``_coded_grouped_arrays`` where the keys have few possible values."""
    key_ends: Ends = {}
    placed = aggregates_by_place(
        input_arrays, group_cols, agg_specs, selection, key_ends
    )
    if placed is None:
        placed = aggregates_by_ranges(
            input_arrays,
            group_cols,
            agg_specs,
            selection,
            ordered and top is None,
            key_ends,
        )
    if placed is None or top is None:
        return placed
    return _only_top(*placed, top, GroupKeys(input_arrays, group_cols))


def _coded_grouped_arrays(
    input_arrays: ArrayDict,
    group_cols: list[str],
    agg_specs: list[AggSpec],
    selection: np.ndarray | None = None,
    quantiles: Mapping[str, tuple[float, str]] | None = None,
    top: TopGroups | None = None,
    arguments: Mapping[str, Mapping[str, int]] | None = None,
    ordered: bool = True,
) -> tuple[ArrayDict, np.ndarray] | None:
    """Grouped sum/count/mean/min/max/nunique for NumPy value columns on
    first-appearance group codes (eager ``groupby(keys, sort=False)``
    semantics: null keys dropped, NaN values skipped). Returns
    ``(result, reps)`` - result value columns are NumPy and keys are left to
    the caller to gather at ``reps`` - or None to fall back to the pandas
    path.

    ``selection`` is a boolean row mask from a deferred filter: unselected rows
    are dropped like null keys, without gathering the selected rows.

    With ``top`` only the groups it keeps come back, in its order; the
    groups need no numbering by first appearance then (their first rows
    break the ties). They may also come in any order if not ``ordered``."""
    keys = GroupKeys(input_arrays, group_cols)
    funcs = {f for _, _, f in agg_specs}
    if not agg_specs or not funcs <= _CODED_AGGS:
        return None
    if "quantile" in funcs and quantiles is None:
        return None
    if (
        selection is None
        and not arguments
        and not any(
            isinstance(_raw_column(input_arrays, k), LateColumn) for k in group_cols
        )
    ):
        fast = _sorted_key_aggs(input_arrays, group_cols, agg_specs)
        if fast is not None:
            return fast
    if not arguments:
        placed = grouped_by_place(
            input_arrays, group_cols, agg_specs, selection, top, ordered
        )
        if placed is not None:
            return placed
    cols = _value_columns(input_arrays, agg_specs, arguments)
    if cols is None:
        return None
    n = cols.rows()
    if n == 0:
        return None
    only_counted = _counts_rows(cols, agg_specs)
    coded = _coded_group_ids(
        input_arrays,
        group_cols,
        n,
        selection,
        ordered=ordered and top is None,
        counted=only_counted and selection is None,
    )
    if coded is None:
        return None
    gid, n_groups, known_reps, kept = coded
    sizes = known_group_sizes(gid) if only_counted else None
    if sizes is not None and len(sizes) == n_groups:
        firsts = known_first_rows(gid)
        assert firsts is not None
        if kept is not None:
            firsts = kept[firsts]
        counts: ArrayDict = {name: sizes.copy() for name, _, _ in agg_specs}
        return (counts, firsts) if top is None else _only_top(counts, firsts, top, keys)
    if kept is not None and len(kept) != n:
        # ids of the kept rows only: their values gathered to match
        of_kept = _kept_values(cols, kept)
        if of_kept is None:
            # (values that cannot be gathered here: ids for every row)
            full = np.full(n, -1, dtype=np.int64)
            full[kept] = gid
            gid = full
            if known_reps is not None:
                known_reps = kept[known_reps]
            kept = None
        else:
            cols = of_kept
    if known_complete(gid):
        valid = np.ones(len(gid), dtype=bool)
        all_valid = True
    else:
        valid = gid >= 0
        all_valid = bool(valid.all())
    one_row_groups = False
    if known_reps is not None:
        reps = known_reps
    else:
        reps, one_row_groups = _group_first_rows(gid, valid, all_valid, n_groups)
    if top is not None and not cols.ordered:
        rows_of = reps if kept is None else kept[reps]
        picked = _top_groups_first(
            cols,
            agg_specs,
            gid,
            valid,
            all_valid,
            reps,
            rows_of,
            one_row_groups,
            top,
            keys,
        )
        if picked is not None:
            return picked
    out = _aggregates_on_ids(
        cols,
        agg_specs,
        gid,
        valid,
        all_valid,
        n_groups,
        reps,
        one_row_groups,
        quantiles,
    )
    if out is None:
        return None
    if kept is not None:
        reps = kept[reps]  # (rows of the input)
    return (out, reps) if top is None else _only_top(out, reps, top, keys)


def _counts_rows(cols: _ValueColumns, agg_specs: list[AggSpec]) -> bool:
    """Whether every aggregate is the number of rows of the group: the count of a
    column that cannot have a missing value."""
    return all(
        func == "count"
        and name in cols.values
        and cols.values[name].dtype.kind in "iub"
        for _, name, func in agg_specs
    )


def _only_top(
    out: ArrayDict, reps: np.ndarray, top: TopGroups, keys: GroupKeys
) -> tuple[ArrayDict, np.ndarray]:
    """The groups that ``top`` keeps, in its order."""
    rows = top_group_rows(out, reps, top, keys)
    return take_all_columns(out, rows, late=False), reps[rows]


def part_aggregates(
    arrays: ArrayDict,
    group_cols: list[str],
    agg_specs: list[AggSpec],
    quantiles: Mapping[str, tuple[float, str]],
    arguments: Mapping[str, Mapping[str, int]],
) -> ArrayDict | None:
    """The group-by of one part of rows split by a hash of integer keys, on one
    thread: the keys and aggregates of each group, in order of first
    appearance. The rows are numbered through one hash table for all keys
    (``lazy_rows.number_keys``): the range of a key says how many there are in
    all parts, not in this one, and a table for each key and one more for
    their pairs took most of the time. None for other keys, for a sorted one,
    whose runs are the groups, and for values without a kernel."""
    if agg_specs and not arguments:
        placed = aggregates_by_place(arrays, group_cols, agg_specs)
        if placed is not None:
            found, reps = placed
            return {**{name: arrays[name][reps] for name in group_cols}, **found}
    keys = []
    for name in group_cols:
        key = arrays[name]
        if not (
            isinstance(key, np.ndarray)
            and key.dtype.kind in "iu"
            and key.dtype != np.dtype("uint64")
        ):
            return None
        keys.append(np.ascontiguousarray(key, dtype=np.int64))
    if not len(keys[0]) or (len(keys) == 1 and _is_sorted(keys[0])):
        return None
    if not agg_specs or not {f for _, _, f in agg_specs} <= _CODED_AGGS:
        return None
    cols = _value_columns(arrays, agg_specs, arguments)
    if cols is None:
        return None
    gid, reps, sizes = number_keys(keys)
    _remember_groups(gid, reps, sizes)
    out = _aggregates_on_ids(
        cols,
        agg_specs,
        gid,
        np.ones(len(gid), dtype=bool),
        True,
        len(reps),
        reps,
        False,
        quantiles,
    )
    if out is None:
        return None
    return {**{name: arrays[name][reps] for name in group_cols}, **out}


def _aggregates_on_ids(
    cols: _ValueColumns,
    agg_specs: list[AggSpec],
    gid: np.ndarray,
    valid: np.ndarray,
    all_valid: bool,
    n_groups: int,
    reps: np.ndarray,
    one_row_groups: bool,
    quantiles: Mapping[str, tuple[float, str]] | None,
) -> ArrayDict | None:
    """Every aggregate's output column on the group ids ``gid``; None when
    one has no kernel for its column after all."""
    results = _coded_results(
        cols, agg_specs, gid, valid, all_valid, n_groups, reps, one_row_groups
    )
    if results is None:
        return None
    if cols.ordered:
        found = _order_statistics(cols, agg_specs, gid, n_groups, quantiles or {})
        if found is None:
            return None
        results.order_stats = found
    return _coded_outputs(cols, agg_specs, results)


# window functions that are the group-by's aggregate of each partition
_PARTITION_AGGREGATES = frozenset(
    {
        *("sum", "mean", "min", "max", "count", "std", "var"),
        *("median", "quantile", "n_unique", "first", "last"),
    }
)


def partition_aggregate(
    function: str,
    values: ArrayLike | pa.Array | pa.ChunkedArray,
    keys: list[np.ndarray | pa.Array | pa.ChunkedArray],
    options: Mapping[str, object],
) -> ArrayLike | pa.Array | pa.ChunkedArray | None:
    """``function`` of ``values`` over the partitions of ``keys`` (eager's
    ``groupby(keys, sort=False)[v].transform``): each partition's grouped
    aggregate, as the group-by computes it, at each of its rows; missing
    where a key is missing. None where the group-by has no kernel for it
    (the window then runs in eager pandas)."""
    func = function
    if func not in _PARTITION_AGGREGATES or not isinstance(
        values, (np.ndarray, pa.Array, pa.ChunkedArray)
    ):
        return None
    if func in _CODED_SPREAD_AGGS and options.get("ddof", 1) != 1:
        return None
    if (
        isinstance(values, np.ndarray)
        and values.dtype.kind in "iuf"
        and (values.dtype.itemsize != 8 or values.dtype.kind == "u")
    ):
        return None  # (eager's transform keeps a narrow type the group-by widens)
    quantiles = None
    if func == "quantile":
        q = options.get("q", 0.5)
        if not isinstance(q, (int, float)):
            return None
        quantiles = {"out": (float(q), str(options.get("interpolation", "linear")))}
    names = [f"k{i}" for i in range(len(keys))]
    arrays: ArrayDict = {**dict(zip(names, keys, strict=True)), "v": values}
    specs: list[AggSpec] = [("out", "v", func)]
    cols = _value_columns(arrays, specs)
    n = len(values)
    if cols is None or n == 0:
        return None
    coded = _coded_group_ids(arrays, names, n, None)
    if coded is None:
        return None
    gid, n_groups = coded.gid, coded.n_groups
    if known_complete(gid):
        valid = np.ones(n, dtype=bool)
        all_valid = True
    else:
        valid = gid >= 0
        all_valid = bool(valid.all())
    if coded.known_reps is not None:
        reps, one_row_groups = coded.known_reps, False
    else:
        reps, one_row_groups = _group_first_rows(gid, valid, all_valid, n_groups)
    out = _aggregates_on_ids(
        cols, specs, gid, valid, all_valid, n_groups, reps, one_row_groups, quantiles
    )
    if out is None:
        return None
    per_group = out["out"]
    if is_arrow(values) and isinstance(per_group, np.ndarray) and not all_valid:
        # (a count of an Arrow column: a row with no group is missing in
        # the column's storage, as eager reindexes it)
        per_group = copied_to_arrow(per_group, "result", from_pandas=True)
    return _at_group_rows(per_group, gid, valid, all_valid)


def _at_group_rows(
    per_group: ArrayLike | pa.Array | pa.ChunkedArray,
    gid: np.ndarray,
    valid: np.ndarray,
    all_valid: bool,
) -> ArrayLike | pa.Array | pa.ChunkedArray | None:
    """Each row's group's value; missing where a row has no group (NumPy
    integers and booleans become float64 then, as eager's transform
    reindexes them; None for a NumPy type with no missing value)."""
    if is_arrow(per_group):
        if all_valid:
            return per_group.take(pa.array(gid))
        return per_group.take(pa.array(np.where(valid, gid, 0), mask=~valid))
    if not isinstance(per_group, np.ndarray):
        return None
    if all_valid:
        return per_group[gid]
    if per_group.dtype.kind not in "iufmM":
        return None  # (eager: object)
    return _with_missing(per_group[np.where(valid, gid, 0)], ~valid, True)


register_partition_aggregate(partition_aggregate)


def _top_groups_first(
    cols: _ValueColumns,
    agg_specs: list[AggSpec],
    gid: np.ndarray,
    valid: np.ndarray,
    all_valid: bool,
    reps: np.ndarray,
    rows_of: np.ndarray,
    one_row_groups: bool,
    top: TopGroups,
    keys: GroupKeys,
) -> tuple[ArrayDict, np.ndarray] | None:
    """The groups ``top`` keeps, found before the other aggregates are
    computed: the aggregate it orders by over every group, then the rest
    over the rows of the kept groups only (ClickBench q33: a sum and a
    mean of 2M groups for the top 10). ``reps`` are the groups' first rows
    in ``cols``, ``rows_of`` in the input. None when that saves nothing
    or the values cannot be gathered."""
    n_groups = len(reps)
    by_specs = [s for s in agg_specs if s[0] == top.by]
    if (top.by is not None and len(by_specs) != 1) or len(by_specs) == len(agg_specs):
        return None
    if not _all_in_numpy(cols):
        return None
    by_values: ArrayDict = {}
    if by_specs:
        first = _coded_results(
            cols, by_specs, gid, valid, all_valid, n_groups, reps, one_row_groups
        )
        if first is None:
            return None
        by_values = _coded_outputs(cols, by_specs, first)
    chosen = top_group_rows(by_values, rows_of, top, keys)
    k = len(chosen)
    if k * 2 > n_groups:
        return None

    def with_by(rest: ArrayDict) -> tuple[ArrayDict, np.ndarray]:
        found = {**take_all_columns(by_values, chosen, late=False), **rest}
        return {name: found[name] for name, _, _ in agg_specs}, rows_of[chosen]

    rest = [s for s in agg_specs if s[0] != top.by]
    marked = np.zeros(n_groups + 1, dtype=bool)
    marked[chosen] = True
    if {f for _, _, f in rest} <= _ADDED_UP:
        sample = gid[:: max(len(gid) // _KEPT_SAMPLE, 1)]
        if np.count_nonzero(marked[sample]) > _FEW_KEPT * len(sample):
            # (added up faster than most rows are gathered)
            results = _coded_results(
                cols, rest, gid, valid, all_valid, n_groups, reps, one_row_groups
            )
            if results is None:
                return None
            of_all = _coded_outputs(cols, rest, results)
            return with_by(dict(take_all_columns(of_all, chosen, late=False)))
    # the rows of the kept groups (a dropped row's id -1 reads the extra
    # slot), numbered 0 .. k-1 in the order kept
    rows = joined(
        in_parts(
            len(gid),
            lambda lo, hi: np.flatnonzero(marked[gid[lo:hi]]) + lo,
            gates.PARALLEL_GROUPBY_MIN_ROWS,
        )
    )
    of_rows = _kept_values(cols, rows)
    assert of_rows is not None
    renumber = np.empty(n_groups, dtype=np.int64)
    renumber[chosen] = np.arange(k, dtype=np.int64)
    sub_gid = taken(renumber, taken(gid, rows))
    # (each kept group's first row among ``rows``: rows ascend)
    sub_reps = np.searchsorted(rows, reps[chosen])
    results = _coded_results(
        of_rows,
        rest,
        sub_gid,
        np.ones(len(rows), dtype=bool),
        True,
        k,
        sub_reps,
        False,
    )
    if results is None:
        return None
    return with_by(_coded_outputs(of_rows, rest, results))


# Aggregates that take one quick pass over the rows, and the share of the rows that the
# kept groups have at most for these to be gathered first (as found in a sample)
_ADDED_UP = frozenset({"count", "size", "sum", "mean"})
_FEW_KEPT = 0.25
_KEPT_SAMPLE = 4096


def _all_in_numpy(cols: _ValueColumns) -> bool:
    return not (
        cols.in_arrow
        or cols.text_extremes
        or cols.categories
        or cols.category_codes
        or cols.arrow_specs
    )


def _kept_values(cols: _ValueColumns, kept: np.ndarray) -> _ValueColumns | None:
    """``cols`` at the rows ``kept``, when all are NumPy arrays; else None."""
    if not _all_in_numpy(cols):
        return None

    def take(group: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {c: taken(v, kept) for c, v in group.items()}

    return replace(
        cols,
        values=take(cols.values),
        distinct=take(cols.distinct),
        extremes=take(cols.extremes),
        placed=take(cols.placed),
        ordered=take(cols.ordered),
        truths=take(cols.truths),
    )


@dataclass
class _CodedResults:
    """Per-group results of a coded group-by, by kind (``_coded_results``)."""

    counts: dict[str, np.ndarray]
    sums: dict[str, np.ndarray]
    wide_sums: dict[str, np.ndarray]
    float_sums: dict[str, np.ndarray]
    nuniques: dict[str, np.ndarray]
    minmax: dict[tuple[str, str], np.ndarray]
    at_rows: dict[tuple[str, str], np.ndarray]
    from_arrow: ArrayDict
    texts: dict[tuple[str, str], Any]
    # median / quantile by output name (``_order_statistics``)
    order_stats: dict[str, np.ndarray] = field(default_factory=dict)


def _coded_results(
    cols: _ValueColumns,
    agg_specs: list[AggSpec],
    gid: np.ndarray,
    valid: np.ndarray,
    all_valid: bool,
    n_groups: int,
    reps: np.ndarray,
    one_row_groups: bool,
) -> _CodedResults | None:
    """Every aggregate's per-group values; None when one has no kernel for
    its column after all."""
    # Dropped rows (null key / deselected) go to an extra trash bucket
    # (index n_groups) rather than being compressed out of every column.
    trash = n_groups
    g_all = gid if all_valid else np.where(valid, gid, trash)
    # a column that is only counted needs no sum, and a mean is a float
    # anyway: only an integer ``sum`` has to come out exact
    summed = {c for _, c, f in agg_specs if f in ("sum", "mean")}
    exact = {c for _, c, f in agg_specs if f == "sum"}
    if one_row_groups:
        totals = _one_row_totals(cols.values, summed, exact)
    else:
        found = _bincount_totals(cols.values, g_all, trash, n_groups, summed, exact)
        if found is None:
            return None
        totals = found
    counts, sums, wide_sums, float_sums = totals

    nuniques: dict[str, np.ndarray] = {}
    counted_distinct = {c for _, c, f in agg_specs if f in _CODED_DISTINCT_AGGS}
    for col, v in cols.distinct.items():
        if col not in counted_distinct:
            continue
        counted = _grouped_nunique_wide(gid, valid, v, n_groups)
        if counted is None:
            vcodes, n_values = _dense_value_codes(v)
            counted = _grouped_nunique(gid, valid, vcodes, n_values, n_groups)
        if counted is None:
            return None
        nuniques[col] = counted

    minmax: dict[tuple[str, str], np.ndarray] = {}
    at_rows: dict[tuple[str, str], np.ndarray] = {}
    for spec in agg_specs:
        _, in_col, func = spec
        if (in_col, func) in cols.on_codes:
            into = minmax if func in _CODED_MINMAX_AGGS else at_rows
            if (in_col, func) not in into:
                into[(in_col, func)] = grouped_codes(
                    gid, cols.category_codes[in_col], n_groups, func
                )
            continue
        if spec in cols.arrow_specs or (in_col, func) in cols.text_extremes:
            continue
        if func in _CODED_MINMAX_AGGS and (in_col, func) not in minmax:
            extreme = _grouped_min_max(gid, cols.extremes[in_col], n_groups, func)
            if extreme is None:
                return None
            minmax[(in_col, func)] = extreme
        elif func in _CODED_SPREAD_AGGS and (in_col, func) not in minmax:
            minmax[(in_col, func)] = _grouped_spread(
                gid,
                cols.extremes[in_col],
                n_groups,
                func,
                cols.ddof.get((in_col, func), 1),
            )

    for _, in_col, func in agg_specs:
        if func in _CODED_TRUTH_AGGS and (in_col, func) not in at_rows:
            at_rows[(in_col, func)] = grouped_any_all(
                gid, cols.truths[in_col], n_groups, func
            )
        if func in _CODED_POSITION_AGGS and (in_col, func) not in at_rows:
            at_rows[(in_col, func)] = _grouped_at_position(
                gid, valid, all_valid, cols.placed[in_col], n_groups, reps, func
            )

    from_arrow = _arrow_by_codes(
        g_all, n_groups, cols.in_arrow, cols.arrow_specs, dropped=not all_valid
    )
    if from_arrow is None:
        return None
    texts = {}
    for (in_col, func), v in cols.text_extremes.items():
        found_text = grouped_text_extremes(v, g_all, n_groups, func == "max")
        if found_text is None:
            return None
        texts[(in_col, func)] = found_text
    return _CodedResults(
        counts,
        sums,
        wide_sums,
        float_sums,
        nuniques,
        minmax,
        at_rows,
        from_arrow,
        texts,
    )


def _order_statistics(
    cols: _ValueColumns,
    agg_specs: list[AggSpec],
    gid: np.ndarray,
    n_groups: int,
    quantiles: Mapping[str, tuple[float, str]],
) -> dict[str, np.ndarray] | None:
    """Each median / quantile output's per-group values: the quantiles of
    one column and interpolation in one pass of pandas' kernel (a
    ``describe``), a median as the midpoint quantile 0.5 (the same two
    order statistics, added and halved, as eager's median). None for a
    quantile of integers whose interpolation keeps them integers."""
    jobs: dict[tuple[str, str], list[tuple[str, float]]] = {}
    for out_name, in_col, func in agg_specs:
        if func not in _CODED_ORDER_AGGS:
            continue
        q, interpolation = (
            (0.5, "midpoint") if func == "median" else quantiles[out_name]
        )
        v = cols.ordered[in_col]
        integers = v.dtype.kind in "iu" or (
            in_col in cols.arrow_numbers
            and pa.types.is_integer(cols.arrow_numbers[in_col])
        )
        if integers and interpolation not in ("linear", "midpoint"):
            return None
        jobs.setdefault((in_col, interpolation), []).append((out_name, q))
    runs = GroupRuns.of(gid, n_groups)
    found: dict[str, np.ndarray] = {}
    for (in_col, interpolation), wanted in jobs.items():
        values = grouped_quantiles(
            cols.ordered[in_col], runs, [q for _, q in wanted], interpolation
        )
        for i, (out_name, _) in enumerate(wanted):
            found[out_name] = values[:, i].copy()
    return found


def _coded_outputs(
    cols: _ValueColumns, agg_specs: list[AggSpec], res: _CodedResults
) -> ArrayDict:
    """The output column of every aggregate, in the order asked."""
    out: ArrayDict = {}
    used: set[int] = set()
    for spec in agg_specs:
        out_name, in_col, func = spec
        if spec in cols.arrow_specs:
            out[out_name] = res.from_arrow[out_name]
            continue
        if (in_col, func) in res.texts:
            out[out_name] = res.texts[(in_col, func)]
            continue
        if func in _CODED_MINMAX_AGGS or func in _CODED_SPREAD_AGGS:
            arr = res.minmax[(in_col, func)]
        elif func in _CODED_POSITION_AGGS or func in _CODED_TRUTH_AGGS:
            arr = res.at_rows[(in_col, func)]
        elif func in _CODED_DISTINCT_AGGS:
            arr = res.nuniques[in_col]
        elif func in _CODED_ORDER_AGGS:
            arr = res.order_stats[out_name]
        elif func == "count":
            arr = res.counts[in_col]
        elif func == "sum":
            arr = res.sums[in_col]
        else:  # mean
            with np.errstate(invalid="ignore", divide="ignore"):
                if in_col in res.float_sums:
                    arr = res.float_sums[in_col] / res.counts[in_col]
                elif in_col in res.wide_sums:
                    arr = (res.wide_sums[in_col] / res.counts[in_col]).astype(
                        res.sums[in_col].dtype, copy=False
                    )
                else:
                    arr = res.sums[in_col] / res.counts[in_col]
        if func in ("sum", "mean") and in_col in cols.arrow_typed:
            out[out_name] = _summed_as_arrow(arr, cols.arrow_typed[in_col], func)
            continue
        if in_col in cols.arrow_placed and func in _CODED_POSITION_AGGS:
            out[out_name] = _taken_at_rows(cols.arrow_placed[in_col], arr)
            continue
        if in_col in cols.arrow_numbers and func in _ARROW_NUMBER_AGGS:
            out[out_name] = _numbers_as_arrow(arr, cols.arrow_numbers[in_col], func)
            continue
        if (in_col, func) in cols.on_codes:
            out[out_name] = _codes_as_categories(arr, *cols.categories[in_col])
            continue
        # shared buffers (NaN-free counts, a column summed twice) must not
        # become aliased output columns
        if id(arr) in used:
            arr = arr.copy()
        used.add(id(arr))
        out[out_name] = arr
    return out


# aggregates of an Arrow number column computed on its values in NumPy
_ARROW_NUMBER_AGGS = (
    _CODED_MINMAX_AGGS
    | _CODED_POSITION_AGGS
    | _CODED_SPREAD_AGGS
    | _CODED_ORDER_AGGS
    | _CODED_DISTINCT_AGGS
)


def _arrow_numbers(v: pa.Array | pa.ChunkedArray, func: str) -> np.ndarray | None:
    """An Arrow integer or float column's values for ``func`` in NumPy,
    which skips a missing value as the aggregates skip NaN: as they are
    with none missing (a view of one chunk), else as float64 with NaN for
    a missing value when that is exact (integers within 2**53, floats with
    no NaN of their own). None otherwise (the column is aggregated
    elsewhere)."""
    t = v.type
    if not (pa.types.is_integer(t) or pa.types.is_floating(t)) or (
        pa.types.is_float16(t)
    ):
        return None
    if pa.types.is_float32(t) and func not in (
        _CODED_MINMAX_AGGS | _CODED_POSITION_AGGS
    ):
        return None  # (eager's type rules for float32 statistics differ)
    if not v.null_count:
        return _arrow_number_as_numpy(v)
    if pa.types.is_integer(t):
        lo, hi = (x.as_py() for x in pc.min_max(v).values())
        if lo is not None and max(abs(lo), abs(hi)) >= 2**53:
            return None
    values = (
        np.concatenate(
            [copied_to_numpy(c, "values") for c in v.chunks]
            or [np.empty(0, dtype=np.float64)]
        )
        if isinstance(v, pa.ChunkedArray)
        else copied_to_numpy(v, "values")
    )
    values = values.astype(np.float64, copy=False)
    if pa.types.is_floating(t) and int(np.isnan(values).sum()) != v.null_count:
        return None  # (NaN beside missing values)
    return values


def _row_numbers(v: pa.Array | pa.ChunkedArray) -> np.ndarray:
    """Each row's number as float64, NaN where ``v`` is missing (NaN is missing too):
    a first / last of them is the row to take ``v`` at."""
    rows = np.arange(len(v), dtype=np.float64)
    if v.null_count or pa.types.is_floating(v.type):
        rows[selection_to_numpy(v.is_null(nan_is_null=True))] = np.nan
    return rows


def _taken_at_rows(
    v: pa.Array | pa.ChunkedArray, rows: np.ndarray
) -> pa.Array | pa.ChunkedArray:
    """``v`` at each group's row (``_row_numbers``), missing where a group
    has none."""
    missing = np.isnan(rows)
    at = np.where(missing, 0, rows).astype(np.int64)
    return v.take(pa.array(at, mask=missing) if missing.any() else pa.array(at))


def _numbers_as_arrow(arr: np.ndarray, value_type: pa.DataType, func: str) -> pa.Array:
    """A per-group aggregate of an Arrow number column computed in NumPy
    (``_arrow_numbers``), in Arrow: a min / max / first / last in the
    column's own type, a statistic as float64; NaN (a group with no value)
    missing."""
    if func in _CODED_DISTINCT_AGGS:
        return arr
    found = copied_to_arrow(arr, "result", from_pandas=True)
    if func in _CODED_SPREAD_AGGS or func in _CODED_ORDER_AGGS:
        return found if found.type == pa.float64() else pc.cast(found, pa.float64())
    return found if found.type == value_type else pc.cast(found, value_type)


def _summed_as_arrow(arr: np.ndarray, value_type: pa.DataType, func: str) -> pa.Array:
    """A grouped sum or mean of an Arrow column computed in NumPy, in the
    Arrow type the plan gives it: an integer sum as acero's would be, a
    float column's own float type, a mean as float64 (float32 for float32);
    a mean of a group with no value is missing."""
    if func == "sum" and pa.types.is_integer(value_type):
        return _arrow_sum_in_eager_type(copied_to_arrow(arr, "result"), value_type)
    target = pa.float32() if pa.types.is_float32(value_type) else pa.float64()
    return copied_to_arrow(
        arr.astype(target.to_pandas_dtype(), copy=False), "result", from_pandas=True
    )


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
