"""Physical plan — fused operators (split from physical.py)."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
import math
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    TypeAlias,
    cast,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas._libs.algos import groupsort_indexer

from pandas.lazy.backends.array_eval import ArrayEvaluator
from pandas.lazy.backends.arrow.codes import (
    coded_test_column,
    column_codes,
    selection,
    selection_table,
)
from pandas.lazy.backends.arrow.core import string_literals_mask
from pandas.lazy.backends.convert import (
    broadcast_scalar,
    in_one_piece,
    selection_mask,
    selection_to_numpy,
)
from pandas.lazy.backends.numpy.join import (
    inner_join_indexers_i8,
    key_member_mask,
)
from pandas.lazy.backends.types import (
    ArrayDict,
    is_index_col,
    n_rows as row_count,
)
from pandas.lazy.expr import (
    Expr,
    extract_output_name,
)
from pandas.lazy.expr_props import (
    is_row_wise,
    split_conjuncts,
)
from pandas.lazy.ir import (
    Alias,
    Call,
    FieldRef,
    Literal as IRLiteral,
)
from pandas.lazy.optimize.utils import (
    collect_columns,
    get_referenced_columns,
)
from pandas.lazy.physical import string_keys
from pandas.lazy.physical.base import (
    SELECTION_COL,
    ExecutionContext,
    PhysicalPlan,
    PrecomputedInput,
    take_finished,
)
from pandas.lazy.physical.gather import (
    parallel_index,
    parallel_take_many,
    take_all_columns,
)
from pandas.lazy.physical.groupby.keys import (
    groupby_pool,
    present_bytes,
    single_byte_string_codes,
)
from pandas.lazy.physical.join.composite import (
    SelectedArrays,
    selected_rows,
)
from pandas.lazy.physical.late import (
    BlankedText,
    LateColumns,
    passed_late,
    raw_items,
    with_late,
)
from pandas.lazy.physical.range_mask import (
    as_range,
    compare_keep_rows,
    compare_rows,
    merge_range_union,
    pair_ranges,
    range_mask,
    range_rows,
)
from pandas.lazy.physical.string_keys import (
    decode_group_keys,
    gathered_string_codes,
)
from pandas.lazy.threads import (
    elementwise_pool,
    on_elementwise_thread,
    thread_count,
)
from pandas.lazy.type_inference import is_value_dependent
from pandas.lazy.types import Schema

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from pandas.lazy.backends.types import ArrayLike
    from pandas.lazy.ir import IRNode
    from pandas.lazy.physical.base import ProjectionLevels
    from pandas.lazy.physical.groupby.aggregate import PhysicalHashAggregate
    from pandas.lazy.physical.join.hash_join import PhysicalHashJoin
    from pandas.lazy.types import LazyDtype


# =============================================================================
# Fused Pipeline (Operator Fusion)
# =============================================================================

# What ``_derive_group_codes`` returns: (codes, cards, key_decode, total_card,
# (key_bytes, luts)); either ``codes`` or the last item is None.
_GroupCodes: TypeAlias = tuple[
    "np.ndarray | None",
    list[int],
    list[tuple[Any, ...]],
    int,
    "tuple[list[np.ndarray], list[np.ndarray]] | None",
]


def has_no_missing(arr: ArrayLike | None) -> bool:
    """Whether ``arr`` provably holds no missing value (null, NaN, NaT, None)."""
    if arr is None:
        return False
    if isinstance(arr, (pa.Array, pa.ChunkedArray)):
        if arr.null_count:
            return False
        if pa.types.is_floating(arr.type):
            return not pc.any(pc.is_nan(arr)).as_py()
        return True
    arr = np.asarray(arr)
    kind = arr.dtype.kind
    if kind in "iub":
        return True
    if kind == "f":
        return not _any_nan(arr)
    if kind in "mM":
        return not np.isnat(arr).any()
    return False


def projected_schema(exprs: tuple[Expr, ...], schema: Schema | None) -> Schema | None:
    """The schema after a projection, or None when it cannot be inferred."""
    if schema is None:
        return None

    try:
        return Schema.from_exprs(exprs, schema)
    except (KeyError, TypeError, ValueError):
        return None


def runs_on_dropped_rows(ir: IRNode, schema: Schema | None) -> bool:
    """Whether ``ir`` may also see the rows an earlier filter drops: no
    other row's result, type or error changes."""
    if not is_row_wise(ir):
        return False
    return schema is not None and not is_value_dependent(ir, schema)


# The kept fraction above which deferring a filter (``defer_selection``)
# beats gathering the kept rows; below it, the projection would do too much
# work on rows that are dropped anyway.
DEFER_SELECTION_MIN_FRACTION = 0.5


@dataclass
class FusedOperation:
    """
    A single operation within a fused pipeline.

    Parameters
    ----------
    op_type : str
        Type of operation: "filter", "project", or "limit".
    predicate : Expr or None
        For filters: the predicate to evaluate.
    exprs : tuple[Expr, ...] or None
        For projects: the expressions to compute.
    limit_n : int or None
        For limits: number of rows to return.
    """

    op_type: Literal["filter", "project", "limit"]
    predicate: Expr | None = None
    exprs: tuple[Expr, ...] | None = None
    limit_n: int | None = None

    @property
    def filter_ir(self) -> IRNode:
        """The predicate of a filter operation."""
        assert self.predicate is not None
        return self.predicate._ir

    @property
    def projection(self) -> tuple[Expr, ...]:
        """The expressions of a project operation."""
        assert self.exprs is not None
        return self.exprs

    @property
    def is_row_wise(self) -> bool:
        """Whether its expressions may run on each batch of rows alone."""
        exprs = (self.predicate,) if self.predicate is not None else self.exprs
        return all(is_row_wise(e._ir) for e in exprs or ())


# Conjunct-at-a-time filtering pays from this many rows.
_CONJUNCT_MIN_ROWS = 100_000
# Below this kept share, string conjuncts run on the kept rows only: an
# Arrow string gather costs ~30x a row of a string comparison (q19's 514k
# of 6M rows: 19.5 ms to gather vs 7.7 ms to compare all).
_CONJUNCT_GATHER_BELOW = 0.03
_CONJUNCT_GATHER_COLUMNS_BELOW = 0.08
# Once the cheap tests run together keep less than this share of rows, the
# tests left run on those rows (ClickBench q41: a hash equality keeps a few
# hundred of 2M rows; a date range and an ``isin`` over every row after it
# cost more than the rest of the query).
_CONJUNCT_SPARSE_BELOW = 1 / 64
# A range keeping less than this (sampled) opens a filter in row positions.
_CONJUNCT_ROWS_BELOW = 0.2


# (NumPy's branches on each row: 1.0 ms for a mixed mask of 512K rows that
# the kernel writes in 0.3)
_KERNEL_NONZERO_MIN_ROWS = 10_000
_PARALLEL_NONZERO_MIN_ROWS = 2_000_000


# Below this many input rows a filter under a join chain gathers its rows
# itself: the columns are small enough that a second gather costs nothing.
_CHAIN_SELECTION_MIN_ROWS = 100_000
# From this many rows the filter itself waits for the chain, which may first
# narrow it to the rows whose join key the other side has (q10: a string
# test on 6M lineitem rows, 4% of which belong to the quarter's orders).
_CHAIN_PENDING_MIN_ROWS = 1_000_000


def _is_dense(mask: np.ndarray) -> bool:
    """Whether a filter keeps enough rows to hand its mask downstream.
    Kept rows given as positions (a lone range filter) are sparse by
    construction."""
    return bool(
        mask.dtype == bool
        and np.count_nonzero(mask) >= DEFER_SELECTION_MIN_FRACTION * len(mask)
    )


def nonzero_rows(mask: np.ndarray) -> np.ndarray:
    """``np.flatnonzero`` of a boolean mask, by row slices on the
    elementwise pool for large masks (3.5 ms serial at 6M rows)."""

    n = len(mask)
    if (
        n < _KERNEL_NONZERO_MIN_ROWS
        or mask.dtype != np.bool_
        or mask.ndim != 1
        or not mask.flags.c_contiguous
    ):
        return np.flatnonzero(mask)

    from pandas._libs.lazy_fused_agg import mask_rows

    if n < _PARALLEL_NONZERO_MIN_ROWS or on_elementwise_thread():
        rows = np.empty(int(np.count_nonzero(mask)), dtype=np.intp)
        mask_rows(mask.view(np.uint8), 0, n, rows, 0)
        return rows

    pool = elementwise_pool()
    step = -(-n // pool._max_workers)
    starts = range(0, n, step)
    counts = list(
        pool.map(lambda lo: int(np.count_nonzero(mask[lo : lo + step])), starts)
    )
    ats = np.concatenate(([0], np.cumsum(counts)))
    out = np.empty(int(ats[-1]), dtype=np.intp)
    bytes_ = mask.view(np.uint8)
    # each slice writes its rows straight into its share of the output
    list(
        pool.map(
            lambda j: mask_rows(
                bytes_, starts[j], min(starts[j] + step, n), out, int(ats[j])
            ),
            range(len(starts)),
        )
    )
    return out


def blanked_text_parts(ir: IRNode) -> tuple[IRNode, str] | None:
    """(condition, text column) of ``when(cond).then(col(text))
    .otherwise("")``, aliased or not; None for anything else."""
    if isinstance(ir, Alias):
        ir = ir.arg
    if not (isinstance(ir, Call) and ir.function == "case_when"):
        return None
    cases = ir.kwargs.get("cases", ())
    otherwise = ir.kwargs.get("otherwise")
    if len(cases) != 1 or not (
        isinstance(otherwise, IRLiteral) and otherwise.value == ""
    ):
        return None
    condition, value = cases[0]
    if not isinstance(value, FieldRef):
        return None
    return condition, value.name


def _blanked_text(
    evaluator: ArrayEvaluator, ir: IRNode, arrays: ArrayDict, n: int
) -> BlankedText | None:
    """``ir`` (``blanked_text_parts``) over every row, unbuilt: the text
    column in place and the condition (a missing one is false). None when
    the text is not one null-free Arrow string column."""
    parts = blanked_text_parts(ir)
    if parts is None:
        return None
    condition, name = parts
    text = dict.get(arrays, name)
    if not isinstance(text, (pa.Array, pa.ChunkedArray)) or not (
        pa.types.is_string(text.type) or pa.types.is_large_string(text.type)
    ):
        return None
    if text.null_count or len(text) != n:
        return None
    keep = evaluator.evaluate(condition)
    if isinstance(keep, (pa.Array, pa.ChunkedArray)):
        keep = selection_to_numpy(pc.fill_null(keep, False))
    if not isinstance(keep, np.ndarray) or keep.dtype != np.bool_ or len(keep) != n:
        return None
    if isinstance(text, pa.ChunkedArray):
        text = in_one_piece(text)
    return BlankedText(text, None, keep)


def _coded_mask(
    arrays: ArrayDict, part: IRNode, schema: Schema | None
) -> np.ndarray | None:
    """Selection mask of a test on a dictionary-coded string column (one
    byte per row); None when ``part`` is not such a test."""

    got = ArrayEvaluator(arrays, schema=schema)._coded_test(part)
    if got is None:
        return None
    return selection(got[1], got[0])


def _conjunct_cost(
    ir: IRNode, schema: Schema | None, arrays: ArrayDict | None = None
) -> int:
    """0: compares numbers/dates to literals, or tests a dictionary-coded
    string column; 1: compares columns to each other; 2: touches a string
    or object column (hashing, byte scans)."""

    if arrays is not None:
        name = coded_test_column(ir)
        if name is not None and column_codes(arrays.get(name)) is not None:
            return 0

    cols: set[str] = set()
    collect_columns(ir, cols)
    fields = schema.fields if schema is not None else {}
    for c in cols:
        dt = fields.get(c)
        if dt is None or dt.category not in ("numeric", "datetime", "boolean"):
            return 2
    return 0 if len(cols) <= 1 else 1


def _masked_string_test(
    arrays: ArrayDict, part: IRNode, mask: np.ndarray
) -> np.ndarray | None:
    """``mask & part`` for ``col == "literal"`` or ``col.isin([literals])``
    on an Arrow string column, testing only the rows ``mask`` keeps; None
    when ``part`` is not that shape."""

    if not isinstance(part, Call) or not part.args:
        return None
    col = part.args[0]
    if not isinstance(col, FieldRef):
        return None
    if part.function == "equal" and len(part.args) == 2 and not part.kwargs:
        lit = part.args[1]
        if not (isinstance(lit, IRLiteral) and isinstance(lit.value, str)):
            return None
        values = [lit.value]
    elif (
        part.function == "isin"
        and len(part.args) == 1
        and set(part.kwargs) == {"values"}
        and isinstance(part.kwargs["values"], (list, tuple))
    ):
        values = list(part.kwargs["values"])
    else:
        return None
    arr = arrays.get(col.name)
    if not isinstance(arr, (pa.Array, pa.ChunkedArray)) or len(arr) != len(mask):
        return None
    return string_literals_mask(arr, values, mask)


def _gather_columns(columns: ArrayDict, idx: np.ndarray) -> ArrayDict:
    """``columns`` at rows ``idx``; a NumPy column is gathered by row
    pieces on the pool (a test reads one or two columns, so splitting by
    column alone leaves cores idle)."""

    out: ArrayDict = {}
    rest: ArrayDict = {}
    for name, arr in columns.items():
        if isinstance(arr, np.ndarray) and arr.ndim == 1:
            out[name] = parallel_index(arr, idx)
        else:
            rest[name] = arr
    if rest:
        # (read right away by a test: gathered now)
        out.update(take_all_columns(rest, idx, late=False))
    return {name: out[name] for name in columns}


def _coded_rows(
    arrays: ArrayDict, part: IRNode, schema: Schema | None, idx: np.ndarray
) -> np.ndarray | None:
    """``_coded_mask`` for the rows ``idx`` only (their codes gathered: one
    byte each); None when ``part`` is not a test on a coded column."""

    name = coded_test_column(part)
    if name is None:
        return None
    column = column_codes(arrays.get(name), peek=True)
    if column is None:
        return None
    got = ArrayEvaluator(arrays, schema=schema)._coded_test(part)
    if got is None:
        return None
    table = selection_table(got[1], got[0])
    if table is None:
        return None
    return table[got[0].codes[idx]]


def _opening_range_rows(
    arrays: ArrayDict,
    parts: list[IRNode],
    order: list[int],
    costs: list[int],
    coded: Callable[[IRNode], bool],
    schema: Schema | None,
) -> tuple[np.ndarray | None, list[int]]:
    """The row positions a sparse range (``parts[order[0]]``) keeps, and
    the tests left to run on them; ``(None, order)`` when the range is not
    sparse.

    A sparse range opens in row positions: the tests after it then read
    only its rows (q12: a year of receipt dates, 15% of lineitem, then one
    byte per row for the ship mode and two date comparisons on the 4%
    left). A coded string test is read in the same pass: one more byte a
    row."""
    with_code = next((i for i in order[1:] if costs[i] == 0 and coded(parts[i])), None)
    table = code_column = None
    if with_code is not None:
        got = ArrayEvaluator(arrays, schema=schema)._coded_test(parts[with_code])
        if got is not None:
            table = selection_table(got[1], got[0])
            code_column = got[0].codes
        if table is None:
            with_code = code_column = None
    idx = range_rows(arrays, parts[order[0]], _CONJUNCT_ROWS_BELOW, code_column, table)
    if idx is None:
        return None, order
    return idx, [i for i in order[1:] if i != with_code]


def _cheap_tests_together(
    arrays: ArrayDict,
    parts: list[IRNode],
    order: list[int],
    costs: list[int],
    schema: Schema | None,
) -> tuple[np.ndarray | None, np.ndarray | None, list[int]]:
    """``(mask, rows, tests left)`` after the cheap tests of plain NumPy
    columns run together, slice by slice
    (``ArrayEvaluator._chunked_predicate``); the rest then reads the rows
    they keep (``rows`` when those are few). ``(None, None, order)`` when
    fewer than two such tests apply."""
    evaluator = ArrayEvaluator(arrays, schema=schema)
    together = [
        i
        for i in order
        if costs[i] == 0 and evaluator._predicate_tree(parts[i]) is not None
    ]
    if len(together) < 2:
        return None, None, order
    joined = parts[together[0]]
    for i in together[1:]:
        joined = Call("and_", (joined, parts[i]))
    assert isinstance(joined, Call)
    mask = evaluator._chunked_predicate(joined)
    if mask is None:
        return None, None, order
    order = [i for i in order if i not in together]
    idx = None
    n = len(mask)
    if order and np.count_nonzero(mask) < _CONJUNCT_SPARSE_BELOW * n:
        idx = nonzero_rows(mask)
    return mask, idx, order


def _conjunct_mask(
    arrays: ArrayDict, part: IRNode, schema: Schema | None, n: int
) -> np.ndarray:
    """One conjunct's mask over every row: a range, a coded string test,
    else the evaluator."""
    m = range_mask(arrays, part)
    if m is None:
        m = _coded_mask(arrays, part, schema)
    if m is None:
        value = ArrayEvaluator(arrays, schema=schema)
        m = selection_mask(value.evaluate(part), n)
    return m


def _conjunct_rows(
    arrays: ArrayDict, part: IRNode, schema: Schema | None, idx: np.ndarray
) -> np.ndarray:
    """The positions of ``idx`` whose rows pass one conjunct, testing only
    those rows."""
    kept = compare_keep_rows(arrays, part, idx)
    if kept is not None:
        return kept
    keep = _coded_rows(arrays, part, schema, idx)
    if keep is None:
        cols: set[str] = set()
        collect_columns(part, cols)
        sub = _gather_columns({c: arrays[c] for c in cols if c in arrays}, idx)
        value = ArrayEvaluator(sub, schema=schema)
        keep = selection_mask(value.evaluate(part), len(idx))
    return idx[keep]


def _conjunctive_mask(
    arrays: ArrayDict,
    ir: IRNode,
    schema: Schema | None,
    initial: np.ndarray | None = None,
    rows_ok: bool = False,
) -> np.ndarray | None:
    """Selection mask of an AND of row-wise predicates, evaluating the cheap
    conjuncts first and the rest only on the rows still kept.

    TPC-H q12 tests a one-year receipt-date range (15% of lineitem) next to
    a string ``isin`` and two date-column comparisons; q19 tests quantity
    ranges next to two string tests. Evaluating the strings on the kept
    rows only skips most of their scans. Each conjunct is row-wise, so its
    value on a kept row does not depend on the other rows. None when the
    predicate is not a multi-conjunct AND worth splitting.

    ``initial`` is a mask the result is ANDed with, as if a first conjunct
    had produced it (a join-key membership test): every conjunct, even a
    single one, then runs on the rows it keeps where that is cheaper.

    With ``rows_ok`` the result may be the kept rows' ascending positions
    (an integer array) instead of a boolean mask, when the tests ended up
    running on gathered rows.
    """

    parts = split_conjuncts(ir)
    if not arrays:
        return None
    n = row_count(arrays)
    if initial is None and (len(parts) < 2 or n < _CONJUNCT_MIN_ROWS):
        return None
    if not all(is_row_wise(p) for p in parts):
        return None
    # ranges on one column run in one pass: an OR of overlapping ranges is
    # the range it covers, and a lower and an upper bound become one test
    parts = pair_ranges([merge_range_union(p) for p in parts])
    costs = [_conjunct_cost(p, schema, arrays) for p in parts]
    if initial is None and len(set(costs)) == 1:
        if len(parts) == 1:
            # a lower and an upper bound on one column: one pass (None when
            # it is not a plain range, and the evaluator runs it)
            return range_mask(arrays, parts[0])

        if not any(
            column_codes(arrays.get(coded_test_column(p) or ""), peek=True) is not None
            for p in parts
        ):
            return None  # nothing cheaper to run first
        # tests on coded string columns: one byte a row here, a packed
        # Arrow mask each through the evaluator

    def coded(part: IRNode) -> bool:
        name = coded_test_column(part)
        return name is not None and (
            column_codes(arrays.get(name), peek=True) is not None
        )

    # cheapest first; among equals, plain ranges, then coded string tests
    is_range = [
        costs[i] == 0 and as_range(parts[i]) is not None for i in range(len(parts))
    ]
    order = sorted(
        range(len(parts)),
        key=lambda i: (costs[i], not is_range[i], not coded(parts[i])),
    )

    mask: np.ndarray | None = initial
    idx: np.ndarray | None = None  # kept rows, once gathered
    if mask is None and is_range[order[0]]:
        idx, order = _opening_range_rows(arrays, parts, order, costs, coded, schema)
    if idx is None and mask is None:
        mask, idx, order = _cheap_tests_together(arrays, parts, order, costs, schema)
    for i in order:
        part = parts[i]
        if idx is None and mask is not None and costs[i] == 2:
            # A string test against literals reads only the kept rows, in
            # place. Any other string test runs on the kept rows gathered,
            # once few enough remain (numeric tests stream through memory
            # faster than their rows can be gathered).
            narrowed = _masked_string_test(arrays, part, mask)
            if narrowed is not None:
                mask = narrowed
                continue
            if np.count_nonzero(mask) < _CONJUNCT_GATHER_BELOW * n:
                idx = nonzero_rows(mask)
        elif idx is None and mask is not None and costs[i] == 1:
            # A comparison of two columns reads both in full; once the
            # cheap tests keep few rows, gathering those is less to read.
            if np.count_nonzero(mask) < _CONJUNCT_GATHER_COLUMNS_BELOW * n:
                idx = nonzero_rows(mask)
        if idx is None:
            m = _conjunct_mask(arrays, part, schema, n)
            mask = m if mask is None else (mask & m)
            continue
        if not len(idx):
            break
        idx = _conjunct_rows(arrays, part, schema, idx)
    if idx is None:
        return mask
    if rows_ok:
        return idx
    out = np.zeros(n, dtype=bool)
    out[idx] = True
    return out


def kept_rows(
    arrays: ArrayDict, ir: IRNode, schema: Schema | None, among: np.ndarray | None
) -> np.ndarray | None:
    """The rows a predicate keeps among those of the mask ``among`` (all:
    None), as a mask or as ascending positions; None when it is not worth
    splitting into its conditions and the evaluator should run it."""
    return _conjunctive_mask(arrays, ir, schema, among, rows_ok=True)


def _merged_fused_parts(
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]], kinds: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(out, counts, first)`` of the whole input from the fused kernel's
    per-range results (in row order), merged into the first's arrays."""
    out, counts, first = parts[0]
    for po, pc_, pf in parts[1:]:
        counts += pc_
        # parts are in row order: a later part only supplies the
        # groups no earlier one has seen
        first = np.where(first < 0, pf, first)
        for k, kind in enumerate(kinds):
            if kind in (0, 1, 5, 6):
                out[k] += po[k]
            elif kind == 3:
                out[k] = np.fmin(out[k], po[k])
            elif kind == 4:
                out[k] = np.fmax(out[k], po[k])
    for k, kind in enumerate(kinds):
        if kind == 2:
            out[k] = counts.astype(np.float64)
    return out, counts, first


def _decoded_group_keys(
    group_cols: list[str],
    ids: np.ndarray,
    cards: list[int],
    key_decode: list[tuple[object, ...]],
) -> ArrayDict:
    """The key columns of the groups numbered ``ids`` (mixed-radix over
    the keys' cardinalities ``cards``, the last key fastest)."""
    built: ArrayDict = {}
    rem = ids.copy()
    for j in range(len(group_cols) - 1, -1, -1):
        cj = rem % cards[j]
        rem = rem // cards[j]
        how, decode = key_decode[j][:2]
        if how == "int":
            built[group_cols[j]] = cj + cast("int", decode)
        else:
            byte_values = cast("np.ndarray", decode)[cj]
            built[group_cols[j]] = np.array([chr(b) for b in byte_values], dtype=object)
    return built


def _narrowest(arrays: ArrayDict) -> tuple[str, ArrayLike]:
    """The column of ``arrays`` whose rows are the cheapest to gather."""

    def width(item: tuple[str, ArrayLike]) -> float:
        arr = item[1]
        # (NumPy text is objects)
        fixed = isinstance(arr, np.ndarray) and arr.dtype != object
        return arr.dtype.itemsize if fixed else math.inf

    return min(raw_items(arrays), key=width)


@dataclass
class PhysicalFusedPipeline(PhysicalPlan):
    """
    Fused execution of multiple operators in a single pass.

    Operator fusion combines chains of Filter, Project, and Limit operators
    into a single physical operator that processes data in one pass. This
    provides significant performance benefits:

    1. **Reduced allocations**: No intermediate arrays between operators
    2. **Better cache locality**: Data stays hot in CPU cache
    3. **Early termination**: Filter+Limit can stop as soon as enough rows pass
    4. **Simplified spilling**: Fewer intermediates to track

    Fuseable Patterns
    -----------------
    - Filter → Project: Evaluate predicate first, only compute expressions
      for rows that pass the filter
    - Project → Project: Combine expressions into single evaluation
    - Filter → Limit: Stop processing as soon as limit is reached
    - Filter → Filter: Combine predicates with AND

    Example
    -------
    Before fusion:
        Scan → Filter(x > 0) → Project(x, y*2) → Filter(y < 10) → Limit(100)

    After fusion:
        Scan → FusedPipeline([
            Filter(x > 0),
            Project(x, y*2),
            Filter(y < 10),
            Limit(100)
        ])

    The fused pipeline processes batches:
    1. Load batch from scan
    2. Apply Filter(x > 0) to get mask
    3. For passing rows, compute y*2
    4. Apply Filter(y < 10) on computed values
    5. Emit rows until 100 reached, then stop

    Parameters
    ----------
    input : PhysicalPlan
        The input plan (typically a scan or another non-fuseable operator).
    operations : tuple[FusedOperation, ...]
        Sequence of operations to apply in order.
    schema : Schema
        Output schema after all operations.
    """

    input: PhysicalPlan
    operations: tuple[FusedOperation, ...]
    schema: Schema
    # Set by the planner when the consumer is a grouped aggregate that takes a
    # selection mask (SELECTION_COL) instead of gathered rows. A dense filter
    # then leaves the rows in place, so the columns are not copied.
    defer_selection: bool = False
    # With ``defer_selection``, when every operation after the first filter
    # is a filter or plain columns and the aggregate groups by text: a
    # sparse filter's mask is handed on too. The aggregate hashes the kept
    # strings in place (``_selected_text_key_codes``); gathering them first
    # copied every kept string.
    defer_sparse_selection: bool = False
    # With ``defer_sparse_selection``: outputs of the last projection that
    # are ``when(cond).then(text).otherwise("")`` group keys. Each is handed
    # on unbuilt (``BlankedText``: the text in place and ``cond`` over every
    # row); the aggregate hashes it where it lies (ClickBench q40).
    blanked_text: frozenset[str] = frozenset()
    # With ``defer_selection``: the columns the aggregate reads. A mask not
    # handed on gathers only these: the columns only the filters read, and
    # the index a group-by drops, are left behind (q42 gathered nine
    # columns for two).
    selection_reads: frozenset[str] | None = None
    # Set by the planner on a filter (plus a projection of plain columns)
    # that feeds a join chain directly: ``execute`` then returns the columns
    # in place with the kept rows (``SelectedArrays``) and the chain gathers
    # payload columns once, after its joins.
    chain_selection: bool = False
    # With ``chain_selection`` on a pipeline several consumers share
    # (inside a ``PhysicalCachedSubplan``): the filter runs here, once,
    # instead of staying pending for one join chain to narrow.
    shared_selection: bool = False
    # The last mask ``_hands_on`` judged, and its answer (asked by the
    # projection and again for the selection column: a count of a 2M-row
    # mask is 0.4 ms).
    _dense_seen: tuple[np.ndarray, bool] | None = dataclasses.field(
        default=None, init=False, repr=False, compare=False
    )

    def projection_levels(self) -> ProjectionLevels | None:
        if self.defer_selection or self.chain_selection or not self.operations:
            return None
        if any(op.op_type != "project" or not op.exprs for op in self.operations):
            return None
        return tuple(op.exprs or () for op in self.operations)

    @property
    def supports_streaming(self) -> bool:
        return self.input.supports_streaming and all(
            op.is_row_wise for op in self.operations
        )

    def execute(self, context: ExecutionContext) -> ArrayDict:
        """Execute fused pipeline on full input."""
        input_arrays = self.input.execute(context)

        finished = take_finished(self, input_arrays)
        if finished is not None:
            return finished
        if self.chain_selection:
            selected = self._execute_selected(input_arrays)
            if selected is not None:
                return selected
        return self._execute_fused(input_arrays, context)

    def _execute_selected(self, input_arrays: ArrayDict) -> ArrayDict | None:
        """The pipeline's output as unfiltered columns plus the kept rows,
        for a join chain (``chain_selection``). None when the input is too
        small to matter."""
        if not input_arrays:
            return None
        n = row_count(input_arrays)
        if n < _CHAIN_SELECTION_MIN_ROWS:
            return None
        names = list(input_arrays)
        last = self.operations[-1]
        if last.op_type == "project":
            # the projection's column order: index columns, then its own
            names = [c for c in names if is_index_col(c)]
            names += [extract_output_name(e) for e in last.projection]
            if not all(c in input_arrays for c in names):
                return None
        schema = self.input.output_schema
        filters = [op for op in self.operations if op.op_type == "filter"]

        def select(member: np.ndarray | None) -> np.ndarray:
            # ``member``: rows an inner join can keep at all; each filter
            # (row-wise or not, it reads the whole input) is ANDed onto it
            mask = member
            if member is None and len(filters) == 1:
                rows = range_rows(input_arrays, filters[0].filter_ir)
                if rows is None:
                    rows = compare_rows(input_arrays, filters[0].filter_ir)
                if rows is not None:
                    return rows
            for op in filters:
                ir = op.filter_ir
                new_mask = _conjunctive_mask(
                    input_arrays, ir, schema, initial=mask, rows_ok=op is filters[-1]
                )
                if new_mask is None:
                    evaluator = ArrayEvaluator(input_arrays, schema=schema)
                    new_mask = selection_mask(
                        evaluator.evaluate(ir), row_count(input_arrays)
                    )
                    if mask is not None:
                        new_mask = mask & new_mask
                mask = new_mask
            mask = np.asarray(mask)
            return nonzero_rows(mask) if mask.dtype == bool else mask

        columns = {c: input_arrays[c] for c in names}
        if n >= _CHAIN_PENDING_MIN_ROWS and not self.shared_selection:
            return SelectedArrays(
                columns,
                select=select,
                filters=[op.filter_ir for op in filters],
                source=input_arrays,
                filter_schema=schema,
            )
        rows = select(None)
        if len(rows) == n:
            return columns  # every row kept: nothing to select
        return SelectedArrays(columns, rows)

    def execute_batches(self, context: ExecutionContext) -> Iterator[ArrayDict]:
        """Stream fused pipeline with early termination for limits."""
        if not self.supports_streaming:
            yield self.execute(context)
            return

        # Check if we have a limit operation
        limit_n = None
        for op in self.operations:
            if op.op_type == "limit" and op.limit_n is not None:
                limit_n = op.limit_n
                break

        rows_yielded = 0

        for batch in self.input.execute_batches(context):
            if not batch:
                continue

            remaining = limit_n - rows_yielded if limit_n else None
            result = self._execute_fused(batch, context, remaining=remaining)

            if result:
                batch_len = row_count(result)
                if batch_len > 0:
                    yield result
                    rows_yielded += batch_len

                    # Early termination for limit
                    if limit_n and rows_yielded >= limit_n:
                        return

    def _execute_fused(
        self,
        input_arrays: ArrayDict,
        context: ExecutionContext,
        remaining: int | None = None,
    ) -> ArrayDict:
        """
        Execute all fused operations on input arrays.

        Parameters
        ----------
        input_arrays : ArrayDict
            Input arrays to process.
        context : ExecutionContext
            Execution context.
        remaining : int or None
            For streaming with limit: how many more rows we need.

        Returns
        -------
        ArrayDict
            Result after applying all operations.
        """

        if not input_arrays:
            return {}

        # Track current arrays and mask through the pipeline
        current_arrays = input_arrays
        current_mask: np.ndarray | None = None  # Boolean mask of valid rows
        # the dtypes of current_arrays, for the evaluators
        schema: Schema | None = self.input.output_schema

        for i_op, op in enumerate(self.operations):
            if op.op_type == "filter":
                if current_mask is not None and not runs_on_dropped_rows(
                    op.filter_ir, schema
                ):
                    # an order- or whole-input-dependent predicate
                    # (cum_sum, x > x.mean()) must see only the rows the
                    # earlier filters kept, so apply their mask first
                    current_arrays = self._apply_mask(current_arrays, current_mask)
                    current_mask = None
                # A sparse filter may come back as the kept rows themselves
                # in place of a mask (``_apply_mask`` takes either), unless
                # its result is still to be ANDed with another filter's.
                rows_ok = (
                    current_mask is None
                    and not self.defer_sparse_selection
                    and (
                        i_op + 1 == len(self.operations)
                        or self.operations[i_op + 1].op_type != "filter"
                    )
                )
                new_mask = self._filter_mask(op, current_arrays, schema, rows_ok)
                # Combine with existing mask
                if current_mask is not None:
                    current_mask = current_mask & new_mask
                else:
                    current_mask = new_mask

            elif op.op_type == "project":
                current_arrays, current_mask, schema = self._project(
                    op, current_arrays, current_mask, schema
                )

            elif op.op_type == "limit":
                # Apply any pending mask first
                if current_mask is not None:
                    current_arrays = self._apply_mask(current_arrays, current_mask)
                    current_mask = None

                # Apply limit
                limit_n = op.limit_n
                assert limit_n is not None
                if remaining is not None:
                    limit_n = min(limit_n, remaining)

                if row_count(current_arrays) > limit_n:
                    current_arrays = self._slice_arrays(current_arrays, 0, limit_n)

        if self.defer_selection:
            return self._with_selection_column(current_arrays, current_mask)

        # Apply any remaining mask
        if current_mask is not None:
            current_arrays = self._apply_mask(current_arrays, current_mask)

        return current_arrays

    def _filter_mask(
        self,
        op: FusedOperation,
        arrays: ArrayDict,
        schema: Schema | None,
        rows_ok: bool,
    ) -> np.ndarray:
        """One filter's result over ``arrays``: a boolean mask, or (only
        when ``rows_ok``) the positions of the kept rows."""
        new_mask = None
        if rows_ok:
            # a lone range predicate. A pipeline that may hand its
            # mask downstream does so for a dense filter, which
            # stays a mask.

            new_mask = range_rows(
                arrays,
                op.filter_ir,
                DEFER_SELECTION_MIN_FRACTION / 4 if self.defer_selection else None,
            )
            if new_mask is None and not self.defer_selection:
                # one column against another, straight to rows
                new_mask = compare_rows(arrays, op.filter_ir)
        if new_mask is None:
            new_mask = _conjunctive_mask(arrays, op.filter_ir, schema, rows_ok=rows_ok)
        if new_mask is not None and new_mask.dtype != bool and self.defer_selection:
            n_rows = row_count(arrays)
            if len(new_mask) >= DEFER_SELECTION_MIN_FRACTION * n_rows:
                # the sample was wrong: back to a mask
                rows = new_mask
                new_mask = np.zeros(n_rows, dtype=bool)
                new_mask[rows] = True
        if new_mask is None:
            evaluator = ArrayEvaluator(arrays, schema=schema)
            # The mask is selection data (nulls -> False)
            new_mask = selection_mask(
                evaluator.evaluate(op.filter_ir), row_count(arrays)
            )
        return new_mask

    def _project(
        self,
        op: FusedOperation,
        current_arrays: ArrayDict,
        current_mask: np.ndarray | None,
        schema: Schema | None,
    ) -> tuple[ArrayDict, np.ndarray | None, Schema | None]:
        """Evaluate one projection. Returns the projected arrays, the mask
        still pending (a dense one stays pending when the selection is
        deferred) and the projected schema."""
        if (
            current_mask is not None
            and self.defer_selection
            and self._hands_on(current_mask)
        ):
            # Dense filter feeding a grouped aggregate: evaluate the
            # projection on every row and hand the mask downstream
            # rather than gathering the kept rows of each column.
            pass
        # Apply current mask to arrays before projection — but only
        # to the columns the projection actually references (plus
        # index columns). Masking first and projecting second spent
        # ~60% of filter+select runtime filtering payload columns
        # (often strings) that the projection immediately dropped.
        elif current_mask is not None:
            if op.exprs:
                needed: set[str] = set()
                for expr in op.exprs:
                    needed |= get_referenced_columns(expr)
                if needed.issubset(current_arrays.keys()):
                    read = with_late(
                        {
                            name: arr
                            for name, arr in raw_items(current_arrays)
                            if name in needed or is_index_col(name)
                        }
                    )
                    # (a row number or a literal reads no column, but there
                    # are as many as rows)
                    current_arrays = read or dict([_narrowest(current_arrays)])
                # else: a reference is missing (should not happen);
                # fall through and mask everything - safe fallback
            current_arrays = self._apply_mask(current_arrays, current_mask)
            current_mask = None  # Mask is now applied

        evaluator = ArrayEvaluator(current_arrays, schema=schema)
        # Keep index columns
        result: ArrayDict = {
            name: arr for name, arr in raw_items(current_arrays) if is_index_col(name)
        }
        arr_len = row_count(current_arrays)
        out_schema = projected_schema(op.projection, schema)
        passed = {}
        if isinstance(current_arrays, LateColumns) and current_mask is None:
            passed = passed_late(op.projection, current_arrays)
        blanking = current_mask is not None and bool(self.blanked_text)
        for expr in op.projection:
            name = extract_output_name(expr)
            if id(expr) in passed:
                result[name] = passed[id(expr)][1]
                continue
            if blanking and name in self.blanked_text:
                blanked = _blanked_text(evaluator, expr._ir, current_arrays, arr_len)
                if blanked is not None:
                    result[name] = blanked
                    continue
            value = evaluator.evaluate(expr._ir)
            if not isinstance(value, (np.ndarray, pa.Array, pa.ChunkedArray)):
                value = broadcast_scalar(
                    value,
                    arr_len,
                    out_schema.fields.get(name) if out_schema else None,
                )
            result[name] = value
        # (blanked texts are the group-by's: it reads the dict itself)
        return with_late(result) if passed else result, current_mask, out_schema

    def _hands_on(self, mask: np.ndarray) -> bool:
        """Whether a deferring pipeline passes ``mask`` downstream rather
        than gathering the kept rows: a dense one, or any boolean mask with
        ``defer_sparse_selection``."""
        if self.defer_sparse_selection:
            return mask.dtype == bool
        seen = self._dense_seen
        if seen is not None and seen[0] is mask:
            return seen[1]
        dense = _is_dense(mask)
        self._dense_seen = (mask, dense)
        return dense

    def _with_selection_column(
        self, arrays: ArrayDict, mask: np.ndarray | None
    ) -> ArrayDict:
        """Attach the selection column a deferring pipeline promises: the
        pending mask when it is dense, otherwise all True over the kept
        rows. Every batch carries the column, so materialized batches
        concat."""
        reads = self.selection_reads
        if reads is not None:
            # every batch alike (morsel results are concatenated)
            kept = {k: v for k, v in dict.items(arrays) if k in reads}
            if kept:
                late = isinstance(arrays, LateColumns)
                arrays = with_late(kept) if late else kept
        if mask is not None and self._hands_on(mask):
            return {**arrays, SELECTION_COL: mask}
        if mask is not None:
            arrays = self._apply_mask(arrays, mask)
        n = row_count(arrays)
        return {**arrays, SELECTION_COL: np.ones(n, dtype=bool)}

    def _apply_mask(self, arrays: ArrayDict, mask: np.ndarray) -> ArrayDict:
        """Apply boolean mask to all arrays.

        Converts the mask to indices once and delegates to
        take_all_columns: backend-preserving gathers (pc.take handles
        ChunkedArray directly - the previous per-column loop paid a
        combine_chunks copy and rebuilt the Arrow mask per column) and
        threshold-gated parallel fan-out across columns.
        """

        mask = np.asarray(mask)
        # a boolean mask, or the kept rows themselves (a lone range filter)
        indices = nonzero_rows(mask) if mask.dtype == bool else mask
        return take_all_columns(arrays, indices)

    def _slice_arrays(self, arrays: ArrayDict, start: int, end: int) -> ArrayDict:
        """Slice all arrays."""
        result: ArrayDict = {}
        for name, arr in arrays.items():
            result[name] = arr[start:end]
        return result

    def children(self) -> list[PhysicalPlan]:
        return [self.input]

    @property
    def output_schema(self) -> Schema:
        return self.schema


# Fuse an inner join feeding a hash aggregate: instead of materializing the full
# join output and re-reading it in the aggregate (the physical plan shows a
# Materialize breaker between the join and the group), compute the join indices
# and gather ONLY the columns the aggregate touches (group keys + agg values)
# straight into the group's Arrow table. Safe because a group is order-
# insensitive (it reorders rows anyway), so this dodges the eager row-order
# contract entirely. Probed in lazy_dev/docs/BUFFER_JOIN_AGG_PROBE.md: 0.43x->~1.0x vs
# Polars on the agg-terminated shape, scoped to the low-cardinality final group
# (high-card falls through to the existing parallel groupby path unchanged).
# Built only for the shapes where the plain plan loses (a semi/anti join
# between the join and the group, or string group keys carried as codes;
# planner ``_fuse_join_aggregates``).


# fused_filter_group_aggs kinds that add up (a NaN addend shows in the sum)
_SUM_KINDS = (0, 1, 5, 6)


def _any_nan(a: np.ndarray) -> bool:
    """``np.isnan(a).any()``, split across threads for large columns."""
    n = len(a)
    if n < 1_000_000:
        return bool(np.isnan(a).any())

    step = -(-n // 8)
    return any(
        groupby_pool().map(
            lambda lo: bool(np.isnan(a[lo : lo + step]).any()), range(0, n, step)
        )
    )


class FusedAggSpec:
    """Plan-time translation of filter+project+aggregate onto the fused
    Cython kernel (pandas._libs.lazy_fused_agg). Built by
    PhysicalPlanner._fuse_filter_aggregates; None fields mean untranslatable.
    """

    def __init__(self) -> None:
        # (col, lo, hi, dtype) closed int64 ranges
        self.i64_preds: list[tuple[Any, ...]] = []
        # (col, lo, hi, dtype) closed float64 ranges
        self.f64_preds: list[tuple[Any, ...]] = []
        # (out_name, kind, col_a, col_b, col_c)
        self.aggs: list[tuple[Any, ...]] = []
        # out_name -> (sum_slot, count_slot)
        self.mean_outs: dict[str, tuple[int, int]] = {}
        # source columns of the group keys (or empty)
        self.group_cols: list[str] = []


@dataclass
class PhysicalFusedFilterAgg(PhysicalPlan):
    """Single-pass fused filter+aggregate over a scan (no group keys).

    The probe behind this: q6's fused C loop ran 10.8 ms on 8 threads vs
    70 ms through materializing operators (~26 ms Polars). Bails to the
    original subplan at runtime when inputs are not cleanly numeric
    (nulls/NaNs would diverge from pandas skip-NaN semantics).
    """

    scan: PhysicalPlan
    spec: FusedAggSpec
    fallback: PhysicalPlan
    schema: Schema
    # Shape B (a projection of aggregates): one value per filtered row, as
    # the projection broadcasts it; Shape A (an aggregate): one row
    broadcast: bool = False

    def children(self) -> list[PhysicalPlan]:
        return [self.scan]

    @property
    def output_schema(self) -> Schema:
        return self.schema

    @staticmethod
    def _derive_group_codes(
        arrays: ArrayDict, spec: FusedAggSpec
    ) -> _GroupCodes | None:
        """(codes, cards, key_decode, total_card, key_bytes) or None (bail
        to fallback). When every key is a one-byte string, ``codes`` is
        None and ``key_bytes`` holds the keys' uint8 arrays and the code
        of each byte in use: the kernel
        forms the group ids itself, chunk by chunk (combined here they
        were a 48 MB int64 column for 6M rows, 8 ms to write)."""
        # Dense group codes: int64 keys with a small value range, or
        # 1-byte arrow strings (the data buffer IS the code array — q1's
        # returnflag/linestatus; dictionary_encode at 18M rows costs
        # ~194 ms, the buffer view is free).
        key_codes = []
        key_decode: list[tuple[Any, ...]] = []  # ("int", minv) | ("byte",)
        cards = []
        for name in spec.group_cols:
            arr = arrays.get(name)
            if isinstance(arr, (pa.Array, pa.ChunkedArray)):
                codes = None
                if pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type):
                    codes = single_byte_string_codes(arr)
                if codes is not None:
                    key_codes.append(codes)
                    key_decode.append(("byte",))
                    cards.append(256)
                    continue
                # other Arrow keys: the decoded key would come back as
                # NumPy, so leave them to the storage-native fallback
                return None
            a = np.asarray(arr)
            if a.dtype.kind not in "iu":
                return None
            mn, mx = int(a.min()), int(a.max())
            card = mx - mn + 1
            if card > 2_000_000:
                return None
            key_codes.append(a.astype(np.int64) - mn)
            key_decode.append(("int", mn))
            cards.append(card)
        total_card = 1
        for c in cards:
            total_card *= c
            if total_card > 4_000_000:
                return None

        if all(d[0] == "byte" for d in key_decode):
            # dense codes for the bytes in use: 256 slots a key made
            # 65,536 groups of q1's two flags (6 in use), each worker's
            # to clear and merge
            key_bytes, luts, cards, key_decode = [], [], [], []
            for k in key_codes:
                present = present_bytes(k)
                lut = np.full(256, 255, dtype=np.uint8)
                lut[present] = np.arange(len(present), dtype=np.uint8)
                key_bytes.append(np.ascontiguousarray(k, dtype=np.uint8))
                luts.append(lut)
                cards.append(max(len(present), 1))
                key_decode.append(("byte", present))
            total_card = 1
            for c in cards:
                total_card *= c
            return None, cards, key_decode, total_card, (key_bytes, luts)
        n = len(key_codes[0])
        codes = np.empty(n, dtype=np.int64)
        step = max(1 << 18, -(-n // 8))

        def combine(lo: Any) -> None:
            hi = min(lo + step, n)
            out = codes[lo:hi]
            out[:] = key_codes[0][lo:hi]
            for j in range(1, len(key_codes)):
                out *= cards[j]
                out += key_codes[j][lo:hi]

        list(groupby_pool().map(combine, range(0, n, step)))
        return codes, cards, key_decode, total_card, None

    def _execute_grouped_fused(
        self,
        arrays: ArrayDict,
        spec: FusedAggSpec,
        group_info: _GroupCodes,
        i64_cols: list[np.ndarray],
        il: np.ndarray,
        ih: np.ndarray,
        f64_cols: list[np.ndarray],
        fl: np.ndarray,
        fh: np.ndarray,
        kinds_arr: np.ndarray,
        agg_a: list[np.ndarray | None],
        agg_b: list[np.ndarray | None],
        agg_c: list[np.ndarray | None],
        n: int,
        n_workers: int,
        context: ExecutionContext,
    ) -> ArrayDict:
        from pandas._libs.lazy_fused_agg import fused_filter_group_aggs

        codes, cards, key_decode, total_card, key_bytes = group_info
        key_cards = key_luts = key_columns = None
        if key_bytes is not None:
            key_columns, key_luts = key_bytes
            key_cards = np.asarray(cards, dtype=np.int64)

        def run(s: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            return fused_filter_group_aggs(
                i64_cols,
                il,
                ih,
                f64_cols,
                fl,
                fh,
                kinds_arr,
                agg_a,
                agg_b,
                agg_c,
                codes,
                total_card,
                s[0],
                s[1],
                key_columns,
                key_cards,
                key_luts,
            )

        if n < 1_000_000 or n_workers == 1:
            out, counts, first = run((0, n))
        else:
            bounds = [
                (i * n // n_workers, (i + 1) * n // n_workers) for i in range(n_workers)
            ]
            parts = list(groupby_pool().map(run, bounds))
            out, counts, first = _merged_fused_parts(parts, kinds_arr)

        idx = np.flatnonzero(counts > 0)
        if len(idx) == 0:
            return self.fallback.execute(context)
        # groups in order of first appearance among the kept rows, as every
        # other group-by path gives them (the ids are in key order)
        idx = idx[np.argsort(first[idx], kind="stable")]
        for k, kind in enumerate(kinds_arr):
            # the kernel skips no NaN: a NaN sum means a NaN (or inf - inf)
            # among a group's kept rows, which the exact path handles
            if kind in _SUM_KINDS and np.isnan(out[k][idx]).any():
                return self.fallback.execute(context)
        built = _decoded_group_keys(spec.group_cols, idx, cards, key_decode)
        for k, (oname, kind, _a, _b, _c) in enumerate(spec.aggs):
            if oname in spec.mean_outs or oname.startswith("__fused_"):
                continue
            vals = out[k][idx]
            built[oname] = vals.astype(np.int64) if kind == 2 else vals
        for oname, (s_slot, c_slot) in spec.mean_outs.items():
            cnt = out[c_slot][idx]
            built[oname] = np.where(cnt > 0, out[s_slot][idx] / cnt, np.nan)
        return {name: built[name] for name in self.schema.names if name in built}

    def execute(self, context: ExecutionContext) -> ArrayDict:
        arrays = self.scan.execute(context)
        spec = self.spec

        # Grouped: derive group codes FIRST — the cardinality cap is the
        # common bail (q20's 600k x 30k key space), and bailing after the
        # predicate/agg fetches wasted ~100 ms of copies per run.
        group_info: _GroupCodes | None = None
        if spec.group_cols:
            group_info = self._derive_group_codes(arrays, spec)
            if group_info is None:
                return self.fallback.execute(context)

        inputs = _kernel_inputs(arrays, spec)
        n = row_count(arrays)
        if inputs is None or n == 0:
            return self.fallback.execute(context)
        n_workers = thread_count()

        if group_info is not None:
            return self._execute_grouped_fused(
                arrays,
                spec,
                group_info,
                inputs.i64_cols,
                inputs.i64_lo,
                inputs.i64_hi,
                inputs.f64_cols,
                inputs.f64_lo,
                inputs.f64_hi,
                inputs.kinds,
                inputs.agg_a,
                inputs.agg_b,
                inputs.agg_c,
                n,
                n_workers,
                context,
            )

        totals = _ungrouped_fused_aggs(inputs, n, n_workers)
        if totals is None:
            return self.fallback.execute(context)
        out, kept = totals
        length = int(kept) if self.broadcast else 1
        result: ArrayDict = {}
        slots = {}
        for k, (oname, kind, _a, _b, _c) in enumerate(spec.aggs):
            slots[oname] = out[k]
        for oname, kind, _a, _b, _c in spec.aggs:
            if oname in spec.mean_outs:
                continue
            if oname.startswith("__fused_"):
                continue
            if kind == 2:
                result[oname] = np.full(length, int(slots[oname]), dtype=np.int64)
            else:
                result[oname] = np.full(length, slots[oname], dtype=np.float64)
        for oname, (s_slot, c_slot) in spec.mean_outs.items():
            cnt = out[c_slot]
            result[oname] = np.full(
                length, out[s_slot] / cnt if cnt else float("nan"), dtype=np.float64
            )
        return {name: result[name] for name in self.schema.names if name in result}


def _kernel_column(arrays: ArrayDict, name: str) -> np.ndarray | None:
    """The column as the fused kernel reads it (a datetime as its int64
    values), or None."""
    arr = arrays.get(name)
    if arr is None:
        return None
    if isinstance(arr, (pa.Array, pa.ChunkedArray)):
        # the fused kernel reads NumPy buffers; an Arrow column keeps
        # its storage and runs on the regular (fallback) path
        return None
    arr = np.asarray(arr)
    if arr.dtype.kind == "M":
        return np.ascontiguousarray(arr).view("int64")
    return arr


def _planned_column(arrays: ArrayDict, name: str, dtype: np.dtype) -> np.ndarray | None:
    """``_kernel_column`` if the column still has the dtype its range was
    written for at plan time (the bounds are in that dtype's values: a
    datetime's unit, a float's width), else None."""
    arr = arrays.get(name)
    if not isinstance(arr, np.ndarray) or arr.dtype != dtype:
        return None
    return _kernel_column(arrays, name)


@dataclass
class _FusedInputs:
    """The arguments of the fused filter + aggregate kernels."""

    i64_cols: list[np.ndarray]
    i64_lo: np.ndarray
    i64_hi: np.ndarray
    f64_cols: list[np.ndarray]
    f64_lo: np.ndarray
    f64_hi: np.ndarray
    kinds: np.ndarray
    agg_a: list[Any]
    agg_b: list[Any]
    agg_c: list[Any]


def _kernel_inputs(arrays: ArrayDict, spec: FusedAggSpec) -> _FusedInputs | None:
    """Fetch the predicate and aggregate columns of ``spec`` in the form
    the kernels read. None when a column cannot go through them (Arrow
    storage, a dtype other than the planned one, a missing value the
    kernel would miscount)."""
    i64_cols, i64_lo, i64_hi = [], [], []
    for col, lo, hi, dtype in spec.i64_preds:
        a = _planned_column(arrays, col, dtype)
        if a is None or a.dtype != np.int64:
            return None
        i64_cols.append(np.ascontiguousarray(a, dtype=np.int64))
        i64_lo.append(lo)
        i64_hi.append(hi)
    f64_cols, f64_lo, f64_hi = [], [], []
    for col, lo, hi, dtype in spec.f64_preds:
        a = _planned_column(arrays, col, dtype)
        if a is None or a.dtype.kind != "f":
            return None
        # widening a float32 column is exact, and its bounds were
        # taken in float32 first
        f64_cols.append(np.ascontiguousarray(a, dtype=np.float64))
        f64_lo.append(lo)
        f64_hi.append(hi)
    agg_kinds: list[int] = []
    agg_a: list[np.ndarray | None] = []
    agg_b: list[np.ndarray | None] = []
    agg_c: list[Any] = []
    _f64_memo: dict[Any, np.ndarray | None] = {}

    # An ungrouped sum needs no NaN pre-pass over its columns: a NaN
    # among the kept rows makes the kernel's sum NaN, which is checked
    # by the caller and sent to the exact path (q6: two 6M-row passes
    # saved). Grouped sums are checked the same way, per group; min / max
    # keep the pre-pass (q1: four 6M-row passes saved).
    late_kinds = _SUM_KINDS if spec.group_cols else (0, 1)
    # columns a late-checked sum reads: a NaN in a kept row of one
    # shows in that sum, so a count of the column needs no pass either
    summed = {
        name
        for _o, kind, *names in spec.aggs
        if kind in late_kinds
        for name in names
        if name is not None
    }

    def fetch_f64(name: str, kind: int) -> np.ndarray | None:
        # Memoized per column: q1 references the same 4 columns from
        # ~10 agg slots — repeating the isnan pass and the arrow->numpy
        # copy per slot cost more than the fused kernel itself.
        check = kind not in late_kinds
        if (name, check) in _f64_memo:
            return _f64_memo[name, check]
        a = _kernel_column(arrays, name)
        # float64 only: a float32 sum is a float32 in eager pandas
        if a is None or a.dtype != np.float64 or (check and _any_nan(a)):
            res = None
        else:
            res = np.ascontiguousarray(a, dtype=np.float64)
        _f64_memo[name, check] = res
        return res

    for _out, kind, ca, cb, cc in spec.aggs:
        if kind == 2:
            # count: the kernel counts filter-passing rows. That equals the
            # non-null count only when the counted column has no missing
            # value, so for count(col) fall back to the exact aggregate
            # when it may have one.
            counted = arrays.get(ca)
            late = (
                ca in summed
                and isinstance(counted, np.ndarray)
                and counted.dtype == np.float64
            )
            if ca is not None and not late and not has_no_missing(counted):
                return None
            cols: list[np.ndarray | None] = [None, None, None]
        else:
            cols = []
            for cn in (ca, cb, cc):
                if cn is None:
                    cols.append(None)
                    continue
                f = fetch_f64(cn, kind)
                if f is None:
                    return None
                cols.append(f)
        agg_a.append(cols[0])
        agg_b.append(cols[1])
        agg_c.append(cols[2])
        agg_kinds.append(kind)
    return _FusedInputs(
        i64_cols,
        np.asarray(i64_lo, dtype=np.int64),
        np.asarray(i64_hi, dtype=np.int64),
        f64_cols,
        np.asarray(f64_lo, dtype=np.float64),
        np.asarray(f64_hi, dtype=np.float64),
        np.asarray(agg_kinds, dtype=np.int64),
        agg_a,
        agg_b,
        agg_c,
    )


def _ungrouped_fused_aggs(
    inputs: _FusedInputs, n: int, n_workers: int
) -> tuple[np.ndarray, int] | None:
    """Run the ungrouped kernel over ``n`` rows, in row ranges across
    threads from 1M rows. Returns one value per aggregate and the number
    of rows the filter kept; None when the exact path must decide."""
    from pandas._libs.lazy_fused_agg import fused_filter_aggs

    agg_kinds = inputs.kinds.tolist()
    agg_a = list(inputs.agg_a)
    for k, kind in enumerate(agg_kinds):
        if agg_a[k] is None and kind != 2:
            return None
        if agg_a[k] is None:
            agg_a[k] = np.empty(0)

    def run(lo: int, hi: int) -> tuple[np.ndarray, int]:
        return fused_filter_aggs(
            inputs.i64_cols,
            inputs.i64_lo,
            inputs.i64_hi,
            inputs.f64_cols,
            inputs.f64_lo,
            inputs.f64_hi,
            inputs.kinds,
            agg_a,
            inputs.agg_b,
            lo,
            hi,
        )

    if n < 1_000_000 or n_workers == 1:
        out, kept = run(0, n)
    else:
        bounds = [
            (i * n // n_workers, (i + 1) * n // n_workers) for i in range(n_workers)
        ]

        parts = list(groupby_pool().map(lambda s: run(s[0], s[1]), bounds))
        kept = sum(int(p[1]) for p in parts)
        out = np.zeros(len(agg_kinds))
        for k, kind in enumerate(agg_kinds):
            vals = [p[0][k] for p in parts]
            if kind in (0, 1):
                out[k] = np.sum(vals)  # a NaN part stays NaN
            elif kind == 2:
                out[k] = np.nansum(vals)
            elif kind == 3:
                out[k] = np.nanmin(vals)
            else:
                out[k] = np.nanmax(vals)
    if any(kind in (0, 1) and out[k] != out[k] for k, kind in enumerate(agg_kinds)):
        # a NaN among the summed rows (skipped by the exact aggregate),
        # or a sum that is NaN anyway: the exact path decides
        return None
    return out, int(kept)


@dataclass
class PhysicalFusedJoinAgg(PhysicalPlan):
    """Inner join feeding a hash aggregate, fused to skip the join's full
    materialization.

    The plan for ``agg(join(a, b))`` puts a Materialize breaker between the
    join and the group, so the join's entire output is built and re-read by the
    aggregate — but the aggregate only ever touches the group keys and the
    aggregate value columns; the rest of each joined row is built and
    discarded. This node computes the join indices and gathers ONLY those
    surviving columns straight off the indices (Arrow ``take``), then runs the
    unchanged group path on the narrow result.

    The aggregate sees the join's row order: groups come where their first row
    is, and ``first``/``last`` read it. A join built on its smaller left side
    has its row indices put back in the left's order, unless ``order_free``
    (set by the decision layer) says that nothing sees either. Probed in
    lazy_dev/docs/BUFFER_JOIN_AGG_PROBE.md: ~0.43x->1.0x vs Polars on the agg-terminated
    shape; scoped to a low-cardinality final group (high-card falls through to
    the same parallel-groupby kernel the plain path uses, since the group runs
    through the identical ``_execute_grouped_aggregation``).

    ``join`` and ``agg`` are the original nodes, kept only for their parameter
    helpers (key resolution, group execution); ``left``/``right`` are the join
    sides the pipeline compiler rebinds to precomputed inputs at runtime.
    ``fallback`` is the original ``agg`` subtree, run if the fused gather turns
    out inapplicable at runtime (rare given the planner's static gate).
    """

    left: PhysicalPlan
    right: PhysicalPlan
    join: PhysicalHashJoin
    agg: PhysicalHashAggregate
    fallback: PhysicalPlan
    schema: Schema
    # A semi/anti join (``reducer_join``, on one int key) that sat between
    # the join and the aggregate, and its right input: applied to the join's
    # row indices, before anything is gathered.
    reducer: PhysicalPlan | None = None
    reducer_join: PhysicalHashJoin | None = None
    # neither the aggregates nor anything downstream see the join's order
    order_free: bool = False

    def children(self) -> list[PhysicalPlan]:
        if self.reducer is not None:
            return [self.left, self.right, self.reducer]
        return [self.left, self.right]

    @property
    def output_schema(self) -> Schema:
        return self.schema

    @property
    def is_pipeline_breaker(self) -> bool:
        return True

    def _needed_columns(self) -> set[str]:
        """Every source column the group keys and aggregates reference."""

        needed: set[str] = set()
        for e in self.agg.group_by:
            needed |= get_referenced_columns(e)
        for e in self.agg.agg_exprs:
            needed |= get_referenced_columns(e)
        return needed

    def _coded_key_names(self) -> set[str]:
        """Group keys that are plain columns no aggregate reads: grouping
        needs only their equality, so a string one can travel as codes."""

        keys = {e._ir.name for e in self.agg.group_by if isinstance(e._ir, FieldRef)}
        if len(keys) != len(self.agg.group_by):
            return set()
        for e in self.agg.agg_exprs:
            keys -= get_referenced_columns(e)
        return keys

    def _reduce_rows(
        self, cols_idx: list[tuple[ArrayDict, np.ndarray]], reducer_arrays: ArrayDict
    ) -> np.ndarray | None:
        """Positions of the joined rows the semi/anti join keeps, or None
        when its key is not a NumPy integer column of one join side."""

        rj = self.reducer_join
        assert rj is not None
        lname = (rj.on or rj.left_on or ())[0]
        rname = (rj.on or rj.right_on or ())[0]
        present = reducer_arrays.get(rname)
        key = None
        for cols, idx in cols_idx:
            if lname in cols:
                key = cols[lname]
                rows = idx
                break
        if not (
            isinstance(key, np.ndarray)
            and isinstance(present, np.ndarray)
            and key.dtype.kind in "iu"
            and present.dtype.kind in "iu"
            and key.dtype != np.dtype("uint64")
            and present.dtype != np.dtype("uint64")
        ):
            return None
        at_rows = parallel_index(key, rows)
        member = key_member_mask(at_rows, present, 1 << 27)
        if member is None:
            member = np.isin(at_rows, present)
        return np.flatnonzero(member if rj.how == "semi" else ~member)

    def _build_narrow(
        self,
        left_arrays: ArrayDict,
        right_arrays: ArrayDict,
        reducer_arrays: ArrayDict | None = None,
        code_strings: bool = True,
    ) -> tuple[ArrayDict, dict[Any, Any]] | None:
        """Join indices + gather of only the referenced columns, each in its
        own storage. Returns the narrow columns and, for each string group
        key gathered as int codes, its dictionary."""
        left_cols = {n: a for n, a in left_arrays.items() if not is_index_col(n)}
        right_cols = {n: a for n, a in right_arrays.items() if not is_index_col(n)}

        resolved = self.join._join_key_arrays_i64(left_cols.get, right_cols.get)
        if resolved is None:
            return None
        lk64, rk64, key_pairs = resolved
        shared = {rn for ln, rn in key_pairs if ln == rn}
        if (set(left_cols) & set(right_cols)) - shared:
            return None  # overlapping payload names would need suffixing
        # An input may be a filter's unfiltered columns plus its kept rows
        # (``SelectedArrays``): join the keys at those rows, then address
        # the base columns, so nothing is gathered by the filter and a
        # string key's codes come from the base column (q16: brand and
        # type of the 30K parts kept out of 200K).

        left_rows = selected_rows(left_arrays)
        right_rows = selected_rows(right_arrays)
        if left_rows is not None:
            lk64 = lk64[left_rows]
        if right_rows is not None:
            rk64 = rk64[right_rows]

        needed = self._needed_columns()
        if any(c not in left_cols and c not in right_cols for c in needed):
            return None

        if len(rk64) <= 4 * len(lk64):
            left_idx, right_idx = inner_join_indexers_i8(lk64, rk64)
        else:
            # Build on the (smaller) left, probe with the right
            right_idx, left_idx = inner_join_indexers_i8(rk64, lk64)
            if not self.order_free:
                # a counting sort, which keeps each left row's matches in
                # the right's order
                order, _ = groupsort_indexer(
                    left_idx.astype(np.intp, copy=False), len(lk64)
                )
                left_idx, right_idx = parallel_take_many(
                    [(left_idx, order), (right_idx, order)]
                )

        if left_rows is not None:
            left_idx = left_rows[left_idx]
        if right_rows is not None:
            right_idx = right_rows[right_idx]

        if self.reducer_join is not None:
            if reducer_arrays is None:
                return None
            keep = self._reduce_rows(
                [(left_cols, left_idx), (right_cols, right_idx)], reducer_arrays
            )
            if keep is None:
                return None
            left_idx, right_idx = parallel_take_many(
                [(left_idx, keep), (right_idx, keep)]
            )

        # A string group key gathered for many more rows than its side has
        # travels as codes: the side's rows are coded once and the codes
        # gathered, instead of gathering and then hashing a string per
        # joined row (q16: brand and type of 30K parts for 118K rows).
        out: ArrayDict = {}
        dictionaries: ArrayDict = {}
        codable = self._coded_key_names() if code_strings else set()
        plain: tuple[dict[Any, Any], dict[Any, Any]] = ({}, {})
        # every NumPy gather (codes and plain columns) goes out as one
        # batch of row pieces: one at a time, each ran on one core (q16 at
        # SF-10: 1.2M joined rows, 20 ms)
        jobs: list[tuple[np.ndarray, np.ndarray]] = []
        finish: list[tuple[str, Callable[..., Any] | None]] = []
        for c in needed:
            side = 0 if c in left_cols else 1
            arr = (left_cols, right_cols)[side][c]
            idx = (left_idx, right_idx)[side]
            coded = None
            if c in codable and (
                len(idx) >= max(string_keys.CODE_KEYS_MIN_ROWS, len(arr) // 2)
                or column_codes(arr, peek=True) is not None
            ):
                coded = gathered_string_codes(arr, idx)
            if coded is not None:
                job, widen, dictionaries[c] = coded
                jobs.append(job)
                finish.append((c, widen))
            elif (
                isinstance(arr, np.ndarray)
                and arr.ndim == 1
                and arr.dtype.kind in ("iufbmM")
            ):
                jobs.append((arr, idx))
                finish.append((c, None))
            else:
                plain[side][c] = arr
        for (c, widened), taken in zip(finish, parallel_take_many(jobs), strict=True):
            out[c] = taken if widened is None else widened(taken)
        # (grouped on next: gathered now)
        out.update(take_all_columns(plain[0], left_idx, late=False))
        out.update(take_all_columns(plain[1], right_idx, late=False))
        return {c: out[c] for c in needed}, dictionaries

    def execute(self, context: ExecutionContext) -> ArrayDict:
        left_arrays = self.left.execute(context)
        right_arrays = self.right.execute(context)
        reducer_arrays = None
        if self.reducer is not None:
            reducer_arrays = self.reducer.execute(context)
        built = self._build_narrow(
            left_arrays,
            right_arrays,
            reducer_arrays,
            # index-preserving contexts turn the keys into index columns
            code_strings=not context.preserve_index,
        )
        if built is None:
            return self.fallback.execute(context)
        narrow, dictionaries = built
        # Re-run the original aggregate over the narrow gathered input so its
        # FULL logic (computed aggregates, backend choice, cardinality gate /
        # parallel kernel, index/result formatting) is reused unchanged — the
        # result is identical to grouping a materialized join, the only
        # difference is that the discarded payload columns were never gathered.
        from pandas.lazy.types import Schema as _Schema

        # the narrow input's schema: the join's fields, minus the keys that
        # now hold codes
        fields: dict[str, LazyDtype] = {}
        for side in (self.join.left, self.join.right):
            for n, t in side.output_schema.fields.items():
                if n in narrow and n not in dictionaries:
                    fields.setdefault(n, t)
        bound = dataclasses.replace(
            self.agg, input=PrecomputedInput(narrow, schema=_Schema(fields))
        )
        result = bound.execute(context)
        if not dictionaries:
            return result
        return decode_group_keys(result, dictionaries)
