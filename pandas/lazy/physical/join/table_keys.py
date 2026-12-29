"""
Group keys that all come from one table of a join chain, numbered on that table.

``GROUP BY c_customer_id, c_first_name, c_last_name, ..., d_year`` above a join of
three million sales with a hundred thousand customers: the columns of a customer are
the same for each of their sales. The chain computes the keys on the table, gives the
rows with the same keys one number, and hands the aggregate that one integer column.
The aggregate groups by it and takes the keys of each group from the table
(``PhysicalHashAggregate._over_table_keys``).
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    field,
)
import threading
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas._libs import lib
from pandas.compat._optional import import_optional_dependency

from pandas.lazy.backends.numpy.slices import taken
from pandas.lazy.ir import (
    Call,
    FieldRef,
    Literal,
    unaliased,
)
from pandas.lazy.naming import extract_output_name
from pandas.lazy.physical.base import PrecomputedInput
from pandas.lazy.physical.fused import (
    has_no_missing,
    projected_schema,
    runs_on_dropped_rows,
)
from pandas.lazy.physical.gather import (
    parallel_index,
    take_all_columns,
)
from pandas.lazy.physical.groupby.keys import (
    _combine_key_codes,
    _first_appearance_key_codes,
    _first_rows_of_ordered_codes,
    _keep,
)
from pandas.lazy.physical.late import (
    ComputedColumn,
    LateColumn,
    late_source,
    raw_items,
    with_late,
)
from pandas.lazy.physical.project_filter import PhysicalProject
from pandas.lazy.physical.projection_plan import (
    passed_through,
    plan_projection,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
    )
    from pandas.lazy.physical.base import (
        ExecutionContext,
        ProjectionLevels,
    )
    from pandas.lazy.physical.join.composite import CompositeJoin
    from pandas.lazy.types import Schema

pa = import_optional_dependency("pyarrow")

# Values that tell whether a key may be different in each row of its table
_SAMPLE = 1000
# Numbering pays for this many joined rows and more ...
_MIN_ROWS = 50_000
# ... if each row of the table is among them this many times.
_MIN_REPEATS = 2

# Columns -> whether no two rows are equal
_DIFFERENT: dict[Any, tuple[ArrayLike, bool]] = {}
_DIFFERENT_SIZE = 32
_DIFFERENT_LOCK = threading.Lock()


@dataclass
class TableKeys:
    """What the aggregate finds in the context (``ExecutionContext.table_keys``)."""

    # The keys. The column of the first one has the numbers (-1 where a key is missing),
    # the others are not there.
    names: tuple[str, ...]
    # Their values on the table, those that are there
    values: ArrayDict
    # What computes the others for some of its rows, when somebody reads them
    computed: dict[str, Callable[[np.ndarray], ArrayLike]] = field(default_factory=dict)
    # The table's row of each number, None if the rows are numbered as they are
    row_of: np.ndarray | None = None

    def at(self, numbers: np.ndarray) -> ArrayDict:
        """The keys with ``numbers``; texts are gathered when read."""
        rows = numbers if self.row_of is None else taken(self.row_of, numbers)
        late: dict[str, LateColumn] = {
            name: LateColumn(values, rows)
            for name, values in raw_items(self.values)
            if late_source(values)
        }
        rest = {n: v for n, v in raw_items(self.values) if n not in late}
        found = take_all_columns(rest, rows) if rest else {}
        late.update({n: ComputedColumn(f, rows) for n, f in self.computed.items()})
        return with_late({name: late.get(name, found.get(name)) for name in self.names})


@dataclass
class _Table:
    """The group keys that are columns of one table, or computed from them."""

    keys: tuple[str, ...]
    # the chain's columns that they read
    inputs: frozenset[str]
    levels: ProjectionLevels


@dataclass
class KeySplit:
    """The projection above a chain, in the keys of some tables and the rest."""

    tables: list[_Table]
    rest: ProjectionLevels

    @property
    def inputs(self) -> set[str]:
        return {name for table in self.tables for name in table.inputs}


def split_keys(
    keys: tuple[str, ...],
    levels: ProjectionLevels,
    schema: Schema,
    base_arrays: list[ArrayDict],
) -> KeySplit | None:
    """The ``keys`` (outputs of ``levels``) that may be numbered on their tables;
    None if no table is much smaller than the largest and has several, or one kept as
    Python dates."""
    sizes = []
    home: dict[str, int] = {}
    for i, arrays in enumerate(base_arrays):
        sizes.append(len(next(iter(dict.values(arrays)))) if arrays else 0)
        for name, _ in raw_items(arrays):
            home.setdefault(name, i)
    largest = max(sizes)
    if largest < _MIN_ROWS:
        return None
    by_table: dict[int, list[str]] = {}
    inputs: dict[int, set[str]] = {}
    for key in keys:
        read = _inputs_of(_only(levels, {key}), schema, set(home))
        tables = {home[name] for name in read}
        if len(tables) != 1:
            continue
        (table,) = tables
        if sizes[table] * _MIN_REPEATS <= largest:
            by_table.setdefault(table, []).append(key)
            inputs.setdefault(table, set()).update(read)
    found = [
        _Table(tuple(names), frozenset(inputs[i]), _only(levels, set(names)))
        for i, names in by_table.items()
        if len(names) > 1 or any(map(_holds_dates, _named(base_arrays[i], inputs[i])))
    ]
    outputs = {extract_output_name(e) for e in levels[-1]}
    outputs -= {name for table in found for name in table.keys}
    if not found or not outputs:
        return None
    rest = _only(levels, outputs)
    if (
        plan_projection(rest, schema, set(home)) is None
        and passed_through(rest, set(home)).keys() != outputs
    ):
        return None  # (not row by row)
    return KeySplit(found, rest)


def _named(arrays: ArrayDict, names: set[str]) -> list[ArrayLike]:
    return [arr for name, arr in raw_items(arrays) if name in names]


def _holds_dates(arr: ArrayLike) -> bool:
    """Whether ``arr`` has Python dates, which are slow to compare."""
    return (
        isinstance(arr, np.ndarray)
        and arr.dtype == object
        and lib.infer_dtype(arr, skipna=True) == "date"
    )


def _only(levels: ProjectionLevels, names: set[str]) -> ProjectionLevels:
    """``levels`` with only the outputs ``names``."""
    last = tuple(e for e in levels[-1] if extract_output_name(e) in names)
    return (*levels[:-1], last)


def _inputs_of(
    levels: ProjectionLevels, schema: Schema, available: set[str]
) -> set[str]:
    """The columns that the one output of ``levels`` reads; none if it cannot be
    computed for rows of its table that no row joins."""
    plan = plan_projection(levels, schema, available)
    if plan is None:
        return set(passed_through(levels, available).values())
    for exprs, types, _ in plan.steps:
        if not all(runs_on_dropped_rows(e._ir, types) for _, e in exprs):
            return set()
    return set(plan.inputs) | set(plan.passthrough.values())


def evaluated(
    levels: ProjectionLevels,
    columns: ArrayDict,
    schema: Schema,
    context: ExecutionContext,
) -> ArrayDict:
    """The outputs of ``levels`` over ``columns``."""
    plan = plan_projection(levels, schema, set(columns))
    raw = dict.__getitem__  # (late columns stay late)
    if plan is None:
        passed = passed_through(levels, set(columns))
        return with_late({name: raw(columns, src) for name, src in passed.items()})
    arrays = columns
    for named, types, _ in plan.steps:
        exprs = tuple(expr for _, expr in named)
        node = PhysicalProject(
            PrecomputedInput(arrays, schema=types),
            exprs,
            projected_schema(exprs, types) or schema,
        )
        arrays = node.execute(context)
    out = {name: raw(columns, src) for name, src in plan.passthrough.items()}
    out.update({name: raw(arrays, name) for name in plan.computed})
    return with_late(out)


def keys_of_joined_rows(
    table: _Table, comp: CompositeJoin, schema: Schema, context: ExecutionContext
) -> tuple[ArrayDict, TableKeys | None]:
    """The keys of ``table`` for each row of ``comp``: numbered, or their values."""
    base = comp.col_map[next(iter(table.inputs))]
    rows, arrays = comp.indices[base], comp.bases[base]
    n_rows = len(next(iter(dict.values(arrays))))
    if rows is not None and len(rows) >= max(_MIN_ROWS, _MIN_REPEATS * n_rows):
        columns = with_late(
            {name: arr for name, arr in raw_items(arrays) if name in table.inputs}
        )
        if _rows_are_different(table, columns):
            passed = passed_through(table.levels, set(columns))
            return {table.keys[0]: rows}, TableKeys(
                table.keys,
                with_late({n: dict.__getitem__(columns, c) for n, c in passed.items()}),
                {
                    name: _computed_at_rows(table.levels, name, columns, schema)
                    for name in table.keys
                    if name not in passed
                },
            )
        values = evaluated(table.levels, columns, schema, context)
        numbered = numbered_rows([values[name] for name in table.keys], n_rows)
        if numbered is not None:
            numbers, firsts = numbered
            found = TableKeys(table.keys, values, row_of=firsts)
            return {table.keys[0]: parallel_index(numbers, rows)}, found
    columns = comp.gather(table.inputs, late=True)
    return evaluated(table.levels, columns, schema, context), None


def _computed_at_rows(
    levels: ProjectionLevels, name: str, columns: ArrayDict, schema: Schema
) -> Callable[[np.ndarray], ArrayLike]:
    """What computes the output ``name`` for some rows of ``columns``."""
    plan = plan_projection(_only(levels, {name}), schema, set(columns))
    assert plan is not None
    read = {n: dict.__getitem__(columns, n) for n in plan.inputs}

    def compute(rows: np.ndarray) -> ArrayLike:
        return plan.evaluate(take_all_columns(read, rows), len(rows))[name]

    return compute


def _rows_are_different(table: _Table, columns: ArrayDict) -> bool:
    """Whether one of the keys has another value in each row of the table, and no key
    is missing."""
    unique = False
    passed = passed_through(table.levels, set(columns))
    for name in table.keys:
        if name not in passed:
            if not _is_filled(table.levels, name):
                return False
            continue
        values = columns[passed[name]]
        if not _can_be_numbered(values) or not has_no_missing(values):
            return False
        unique = unique or _all_different(values)
    return unique


def _is_filled(levels: ProjectionLevels, name: str) -> bool:
    """Whether the output ``name`` is never missing for how it is computed: SQL makes
    ``fill_null(k, 0), is_null(k)`` of a key ``k``."""
    for exprs in reversed(levels):
        node = next(e._ir for e in exprs if extract_output_name(e) == name)
        node = unaliased(node)
        if isinstance(node, FieldRef):
            name = node.name
            continue
        if not isinstance(node, Call):
            return False
        if node.function == "fill_null" and not node.kwargs:
            value = node.args[1]
            return isinstance(value, Literal) and isinstance(value.value, (int, str))
        return node.function in ("is_null", "is_not_null")
    return False


def _all_different(arr: ArrayLike) -> bool:
    """Whether no two rows of a column without missing values are equal; of an Arrow
    column, which never changes, it is found once."""
    if isinstance(arr, np.ndarray):
        return _has_different_rows(arr)
    chunks = arr.chunks if isinstance(arr, pa.ChunkedArray) else [arr]
    key = tuple(
        (c.offset, len(c), *(b and b.address for b in c.buffers())) for c in chunks
    )
    # (the joins of a query that share a table run side by side)
    with _DIFFERENT_LOCK:
        if key not in _DIFFERENT:
            # (the entry holds the column, so that no other gets its addresses)
            _keep(_DIFFERENT, key, (arr, _has_different_rows(arr)), _DIFFERENT_SIZE)
        return _DIFFERENT[key][1]


def _has_different_rows(arr: ArrayLike) -> bool:
    n = len(arr)
    some = np.asarray(arr[:: max(n // _SAMPLE, 1)])
    if len(set(some.tolist())) < len(some):
        return False
    coded = _first_appearance_key_codes(arr)
    return coded is not None and coded[1] == n


def numbered_rows(
    columns: list[ArrayLike], n: int
) -> tuple[np.ndarray, np.ndarray] | None:
    """A number for each row, the same for rows with the same values, -1 where one is
    missing, and the first row of each number. None for columns that cannot be
    numbered."""
    if not all(map(_can_be_numbered, columns)):
        return None
    codes, sizes = [], []
    for arr in columns:
        coded = _first_appearance_key_codes(arr, len(columns) == 1)
        if coded is None:
            return None
        codes.append(coded[0])
        sizes.append(coded[1])
    combined = _combine_key_codes(codes, sizes, n)
    if combined is None:
        return None
    groups, n_groups = combined
    valid = groups >= 0
    whole = bool(valid.all())
    return groups, _first_rows_of_ordered_codes(groups, valid, whole, n_groups)


def _can_be_numbered(arr: ArrayLike) -> bool:
    if isinstance(arr, np.ndarray):
        return arr.ndim == 1 and (arr.dtype.kind in "iubfM" or _holds_dates(arr))
    # (NaN and a missing value differ in Arrow floats)
    return not pa.types.is_floating(arr.type)
