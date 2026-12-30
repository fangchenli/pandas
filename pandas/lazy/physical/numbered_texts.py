"""
Columns of texts, or of objects such as dates, held as numbers between operators.

A group-by of texts knows a number for each text (its dictionary), and what comes next
often needs no more than that: TPC-DS q67 groups the same rows by eight columns, then by
seven of them, and so on, and of 9 million rows that all these have together it ranks
and returns a hundred. ``NumberedText`` is such a column. It is a ``LateColumn``, so it
becomes text where an operator reads it that knows nothing of this. Here is what the
others use:

- a group-by takes the numbers for its keys (``keys_as_numbers``)
- an expression of one such column is computed once for each text, and one that
  chooses between two chooses numbers (``late_values``)
- a window takes the numbers of what it is partitioned by (``partitions_as_numbers``),
  a filter tests each text once (``tests_of_texts``)
- a sort takes the ranks of the texts (``as_ranks``)
- a join numbers the texts of both sides alike (``shared_ranks``)
- a union puts the numbers of its inputs together (``union_of_texts``)
"""

from __future__ import annotations

import datetime
from functools import reduce
from typing import (
    TYPE_CHECKING,
    Any,
    cast,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

import pandas as pd
from pandas.lazy.backends.array_eval import ArrayEvaluator
from pandas.lazy.backends.arrow.codes import coded_test_column
from pandas.lazy.backends.convert import (
    arrow_booleans,
    selection_to_numpy,
)
from pandas.lazy.backends.ledger import (
    copied_to_arrow,
    copied_to_numpy,
)
from pandas.lazy.backends.numpy.objects import codes_of_objects
from pandas.lazy.backends.numpy.slices import (
    any_missing,
    any_row,
    by_slices,
    joined,
    row_numbers,
    taken,
    where,
)
from pandas.lazy.backends.types import (
    is_arrow,
    is_text,
)
from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import (
    child_nodes,
    is_row_wise,
    split_operands,
)
from pandas.lazy.ir import (
    Call,
    Cast,
    FieldRef,
    Literal,
    unaliased,
)
from pandas.lazy.naming import extract_output_name
from pandas.lazy.optimize.utils import get_referenced_columns
from pandas.lazy.physical import (
    late as late_columns,
    string_keys,
)
from pandas.lazy.physical.gather import (
    take_all_columns,
    take_column,
)
from pandas.lazy.physical.late import (
    LateColumn,
    LateColumns,
    NumberedText,
    few_values,
    late_source,
    passed_late,
    raw_items,
    with_late,
)

if TYPE_CHECKING:
    from collections.abc import (
        Collection,
        Iterable,
    )

    from pandas.lazy.backends.types import (
        ArrayDict,
        ArrayLike,
        PyArrowArray,
    )
    from pandas.lazy.ir import IRNode
    from pandas.lazy.types import Schema


def numbered_text(numbers: np.ndarray, texts: ArrayLike) -> NumberedText | ArrayLike:
    """The column of ``texts``, all different, at ``numbers``."""
    if few_values(texts, len(numbers)) or (
        len(numbers) >= late_columns._LATE_MIN_ROWS and late_source(texts)
    ):
        return NumberedText(texts, numbers)
    return take_column(texts, numbers)


def decode_group_keys(result: ArrayDict, dictionaries: ArrayDict) -> ArrayDict:
    """Replace coded group keys by their strings. A group whose code is -1
    had a null key, which a group-by drops."""
    keep = None
    for name in dictionaries:
        codes = np.asarray(result[name])
        if any_missing(codes):
            keep = codes >= 0 if keep is None else keep & (codes >= 0)
    if keep is not None:
        result = take_all_columns(result, np.flatnonzero(keep))
    out = dict(raw_items(result))
    for name, dictionary in dictionaries.items():
        codes = np.asarray(result[name]).astype(np.int64, copy=False)
        out[name] = numbered_text(codes, dictionary)
    return with_late(out)


# Objects that are equal only if they are the same value (1 == 1.0 == True)
_KINDS = (datetime.date, str, int, bytes)


def _distinct(values: ArrayLike) -> tuple[np.ndarray, ArrayLike] | None:
    """The number of each of ``values`` among the distinct ones, and these, with one
    missing value if there are any (the last one of objects). None for objects that are
    not of one kind."""
    if isinstance(values, np.ndarray):
        missing = pd.isna(values)
        kinds = set(map(type, values[~missing]))
        none = values[missing]
        if (
            len(kinds) > 1
            or not kinds.issubset(_KINDS)
            or len(set(map(type, none))) > 1
        ):
            return None
        numbers, distinct = pd.factorize(values)
        if len(none):
            numbers = np.where(missing, len(distinct), numbers)
            distinct = np.append(distinct, none[:1])
        return numbers.astype(np.int64, copy=False), distinct
    return _distinct_texts(values)


def _distinct_texts(values: PyArrowArray) -> tuple[np.ndarray, pa.Array]:
    if isinstance(values, pa.ChunkedArray):
        values = values.combine_chunks()
    coded = pc.dictionary_encode(values, null_encoding="encode")
    numbers = copied_to_numpy(coded.indices, "codes")
    return numbers.astype(np.int64, copy=False), coded.dictionary


def _numbered(values: ArrayLike, rows: np.ndarray) -> NumberedText | None:
    """``values``, of which some may be equal, at ``rows``."""
    found = _distinct(values)
    if found is None:
        return None
    numbers, distinct = found
    return NumberedText(distinct, taken(numbers, rows))


def _as_numbered(column: object) -> NumberedText | None:
    """A late column with its values numbered, if it has few."""
    if isinstance(column, NumberedText):
        return column
    if (
        type(column) is not LateColumn
        or not few_values(column.source, len(column))
        or any_missing(column.rows)
    ):
        return None
    return _numbered(column.source, column.rows)


def _numbered_column(arrays: ArrayDict, name: str) -> NumberedText | None:
    """The column ``name`` if it is late and has few values, numbered from now on."""
    raw = dict.get(arrays, name)
    column = _as_numbered(raw)
    if column is not None and column is not raw:
        dict.__setitem__(arrays, name, column)
    return column


def _in_one(columns: list[NumberedText]) -> list[NumberedText] | None:
    """The columns with numbers for the same values. None if these are of different
    types."""
    sources = {id(column.source): column.source for column in columns}
    if len(sources) == 1:
        return columns
    arrays = [
        source.combine_chunks() if isinstance(source, pa.ChunkedArray) else source
        for source in sources.values()
    ]
    first = arrays[0]
    if isinstance(first, np.ndarray):
        if not all(isinstance(array, np.ndarray) for array in arrays):
            return None
        found = _distinct(np.concatenate(arrays))
    else:
        if any(
            isinstance(array, np.ndarray) or array.type != first.type
            for array in arrays
        ):
            return None
        texts = [array for array in arrays if not isinstance(array, np.ndarray)]
        if max(texts, key=len).null_count <= 1:
            return _in_the_longest(columns, sources, texts)
        found = _distinct_texts(pa.concat_arrays(texts))
    if found is None:
        return None
    numbers, distinct = found
    ends = np.cumsum([len(array) for array in arrays])
    of_source = dict(zip(sources, np.split(numbers, ends[:-1]), strict=True))
    return [
        NumberedText(distinct, taken(of_source[id(column.source)], column.rows))
        for column in columns
    ]


def _in_the_longest(
    columns: list[NumberedText], sources: dict[int, ArrayLike], texts: list[pa.Array]
) -> list[NumberedText]:
    """The columns with the numbers that the longest of their ``sources`` (which are
    the ``texts``) gives its values, and new ones for those that it does not have."""
    at = max(range(len(texts)), key=lambda i: len(texts[i]))
    longest = texts[at]
    others = [i for i in range(len(texts)) if i != at]
    numbers, distinct = _distinct_texts(pa.concat_arrays([texts[i] for i in others]))
    # (the shorter one is the table to look in)
    found = selection_to_numpy(pc.index_in(longest, value_set=distinct).fill_null(-1))
    places = np.flatnonzero(found >= 0)
    place = np.full(len(distinct), -1, dtype=np.int64)
    place[found[places]] = places
    new = np.flatnonzero(place < 0)
    place[new] = np.arange(len(longest), len(longest) + len(new))
    source = longest
    if len(new):
        source = pa.concat_arrays([longest, distinct.take(pa.array(new))])
    ends = np.cumsum([len(texts[i]) for i in others])
    of_source = dict(
        zip(
            [list(sources)[i] for i in others],
            np.split(place.take(numbers), ends[:-1]),
            strict=True,
        )
    )
    return [
        NumberedText(source, taken(of_source[id(column.source)], column.rows))
        if id(column.source) in of_source
        else NumberedText(source, column.rows)
        for column in columns
    ]


def _raw(arrays: ArrayDict, name: str) -> object:
    return dict.get(arrays, name)


def _present(values: ArrayLike) -> np.ndarray | None:
    """Which of ``values`` are not missing; None if all are."""
    if isinstance(values, np.ndarray):
        present = pd.notna(values)
        return None if present.all() else present
    return selection_to_numpy(pc.is_valid(values)) if values.null_count else None


def _numbers(column: NumberedText, numbers: np.ndarray | None = None) -> np.ndarray:
    """The number of each row's value (or that of ``numbers`` for it), -1 for a missing
    one."""
    present = _present(column.source)
    if present is None and numbers is None:
        return column.rows
    if numbers is None:
        numbers = np.arange(len(column.source))
    if present is not None:
        numbers = np.where(present, numbers, -1)
    return taken(numbers, column.rows)


def _ranks(values: ArrayLike) -> np.ndarray:
    """The place of each of the distinct ``values`` in their order."""
    if isinstance(values, np.ndarray):
        present = pd.notna(values)
        order = np.flatnonzero(present)[np.argsort(values[present])]
    else:
        order = pc.sort_indices(values).to_numpy()
    ranks = np.zeros(len(values), dtype=np.int64)
    ranks[order] = np.arange(len(order))
    return ranks


def as_ranks(column: object) -> ArrayLike | None:
    """Numbers in the order of a late column's values, missing where these are. None if
    it has many."""
    numbered = _as_numbered(column)
    if numbered is None or len(numbered.source) > max(len(numbered), 1000):
        return None
    ranks = _numbers(numbered, _ranks(numbered.source))
    if not any_missing(ranks):
        return ranks
    return copied_to_arrow(ranks, "codes", mask=ranks < 0)


def shared_ranks(a: object, b: object) -> tuple[np.ndarray, np.ndarray] | None:
    """Two late columns as numbers in the order of their values, equal where these are,
    missing ones last. None if one has many values."""
    left, right = _as_numbered(a), _as_numbered(b)
    if left is None or right is None:
        return None
    both = _in_one([left, right])
    if both is None:
        return None
    values = both[0].source
    ranks = _ranks(values)
    present = _present(values)
    if present is not None:
        ranks = np.where(present, ranks, len(values))
    return taken(ranks, both[0].rows), taken(ranks, both[1].rows)


def keys_as_numbers(
    arrays: ArrayDict, keys: list[str], read: Collection[str]
) -> tuple[ArrayDict, dict[str, ArrayLike]]:
    """``arrays`` with numbers for the ``keys`` that are numbered texts, or texts of
    a much smaller table, -1 for a missing one, and the texts of these. Not for
    columns that are ``read`` as well."""
    texts: dict[str, ArrayLike] = {}
    out: dict[str, Any] = {}
    for name in keys:
        column = _raw(arrays, name)
        if name in read:
            continue
        if type(column) is LateColumn and len(column) >= max(
            string_keys.CODE_KEYS_MIN_ROWS, 2 * len(column.source)
        ):
            coded = string_keys.string_codes(column.source)
            if coded is not None and not any_missing(column.rows):
                out[name] = taken(coded[0], column.rows)
                texts[name] = coded[1]
                continue
            column = _as_numbered(column)
        if isinstance(column, NumberedText):
            source = column.source
            if isinstance(source, np.ndarray):
                # (no group has a missing key, and these are the last ones)
                source = source[: np.count_nonzero(pd.notna(source))]
            texts[name] = source
            out[name] = _numbers(column)
    if not out:
        return arrays, texts
    return LateColumns(
        {**{n: _raw(arrays, n) for n in dict.keys(arrays)}, **out}
    ), texts


def _with_numbers(arrays: ArrayDict, names: Iterable[str]) -> ArrayDict:
    """``arrays`` with a number for each value of the late columns among ``names``,
    missing where it is."""
    numbers: dict[str, Any] = {}
    for name in names:
        column = _numbered_column(arrays, name)
        if column is not None:
            found = _numbers(column)
            missing = found is not column.rows and any_missing(found)
            numbers[name] = (
                copied_to_arrow(found, "codes", mask=found < 0) if missing else found
            )
    if not numbers:
        return arrays
    return LateColumns({**{n: _raw(arrays, n) for n in dict.keys(arrays)}, **numbers})


def groups_as_numbers(test: IRNode, arrays: ArrayDict) -> ArrayDict:
    """``arrays`` to evaluate ``test`` with: the test for the first rows of each group
    (``optimize/first_rows.py``) needs no more of a key than its number."""
    if not isinstance(test, Call) or test.function != "may_be_first":
        return arrays
    keys = [arg.name for arg in test.args[1:] if isinstance(arg, FieldRef)]
    return _with_numbers(arrays, keys)


def partitions_as_numbers(exprs: Iterable[Expr], arrays: ArrayDict) -> ArrayDict:
    """``arrays`` to evaluate ``exprs`` with: a window needs no more of the columns that
    it is partitioned by than their numbers."""
    keys: set[str] = set()
    read: set[str] = set()

    def visit(node: IRNode) -> None:
        if isinstance(node, FieldRef):
            read.add(node.name)
        elif isinstance(node, Call) and node.function == "window":
            (inner,) = node.args
            nodes = [n for n in child_nodes(node) or () if n is not inner]
            by = node.kwargs.get("partition_by") or ()
            keys.update(n.name for n in by if isinstance(n, FieldRef))
            rest = [n for n in nodes if not any(n is key for key in by)]
            rest += [key for key in by if not isinstance(key, FieldRef)]
            if not isinstance(inner, Call) or inner.function != "row_number":
                rest.append(inner)
            for child in rest:
                visit(child)
        else:
            for child in child_nodes(node) or ():
                visit(child)

    for expr in exprs:
        visit(expr._ir)
    return _with_numbers(arrays, sorted(keys - read)) if keys else arrays


def _is_column(values: object) -> bool:
    return isinstance(values, np.ndarray) or is_arrow(values)


def tests_of_texts(
    test: IRNode, arrays: ArrayDict, schema: Schema | None
) -> tuple[np.ndarray | None, IRNode | None]:
    """The rows for which those parts of a filter hold that read one numbered column
    each, tested once for each text, and the rest of the filter."""
    mask = None
    rest = []
    for part in split_operands(test, "and_"):
        name = coded_test_column(part) or ""
        column = _raw(arrays, name)
        if not isinstance(column, NumberedText) or 2 * len(column.source) >= len(
            column
        ):
            rest.append(part)
            continue
        values = ArrayEvaluator({name: column.source}, schema=schema).evaluate(part)
        found = selection_to_numpy(values) if _is_column(values) else None
        if found is None or found.dtype != bool:
            rest.append(part)
        elif not found.all():
            found = taken(found, column.rows)
            mask = found if mask is None else mask & found
        elif mask is None:
            mask = np.ones(len(column), dtype=bool)
    if mask is None:
        return None, test
    return mask, reduce(lambda a, b: Call("and_", (a, b)), rest) if rest else None


def late_values(
    exprs: tuple[Expr, ...], arrays: LateColumns, schema: Schema | None
) -> dict[int, tuple[str, LateColumn | ArrayLike]]:
    """The expressions of ``exprs`` that pass on a late column of ``arrays``, or need
    only the texts of a numbered one, by id: the output's name and its values."""
    names = [extract_output_name(expr) for expr in exprs]
    if len(set(names)) != len(names):
        return {}
    done: dict[int, tuple[str, Any]] = dict(passed_late(exprs, arrays))
    for expr, name in zip(exprs, names, strict=True):
        if id(expr) not in done:
            value = _of_texts(expr, arrays, schema)
            if value is None:
                value = _chosen(expr, arrays, schema)
            if value is not None:
                done[id(expr)] = name, value
    return done


def _casts(node: IRNode) -> bool:
    return isinstance(node, Cast) or any(map(_casts, child_nodes(node) or ()))


# A text is looked for in the source of a numbered column with at most so many values
# for each row
_LOOKED_AT = 2


def _of_texts(
    expr: Expr, arrays: LateColumns, schema: Schema | None
) -> LateColumn | ArrayLike | None:
    """The values of ``expr``, computed for each text of the one column it reads."""
    read = get_referenced_columns(expr)
    # (a cast fails for a text that is no number: maybe one that no row has any more)
    if len(read) != 1 or not is_row_wise(expr._ir) or _casts(expr._ir):
        return None
    (name,) = read
    column = _numbered_column(arrays, name)
    if column is None or not 0 < len(column.source) <= _LOOKED_AT * len(column.rows):
        return None
    filled = _filled(column, unaliased(expr._ir))
    if filled is not None or 2 * len(column.source) >= len(column.rows):
        return filled
    values = ArrayEvaluator({name: column.source}, schema=schema).evaluate(expr._ir)
    if is_text(values) or getattr(values, "dtype", None) == object:
        return _numbered(values, column.rows)
    if not isinstance(values, np.ndarray):
        if not is_arrow(values) or not pa.types.is_boolean(values.type):
            return None
        if values.null_count:
            return None
        found = taken(selection_to_numpy(values), column.rows)
        return arrow_booleans(found)
    if len(values) != len(column.source):
        return None
    return taken(values, column.rows)


def _filled(column: NumberedText, node: IRNode) -> NumberedText | None:
    """``column`` with a text for its missing value, with the same texts and numbers as
    far as that goes. (Every level of a rollup asks for this: then the union of them
    needs no new numbers.)"""
    texts = column.source
    if not isinstance(node, Call) or node.function != "fill_null":
        return None
    if len(node.args) != 2 or not is_text(texts) or texts.null_count > 1:
        return None
    field, value = node.args
    if not isinstance(field, FieldRef) or not isinstance(value, Literal):
        return None
    if not isinstance(value.value, str):
        return None
    if not texts.null_count:
        return column
    same = pc.index(texts, pa.scalar(value.value, texts.type)).as_py()
    if same < 0:
        return NumberedText(pc.fill_null(texts, value.value), column.rows)
    missing = pc.index(pc.is_null(texts), True).as_py()
    rows = column.rows
    if not any_row(len(rows), lambda lo, hi: rows[lo:hi] == missing):
        return column

    def values(lo: int, hi: int) -> np.ndarray:
        part = rows[lo:hi]
        return np.where(part == missing, same, part)

    return NumberedText(texts, by_slices(len(rows), rows.dtype, values))


def _chosen(
    expr: Expr, arrays: LateColumns, schema: Schema | None
) -> NumberedText | None:
    """``when(test).then(column)``, otherwise another column or a missing value, of
    numbered texts, without reading these."""
    node = unaliased(expr._ir)
    if not isinstance(node, Call) or node.function != "case_when":
        return None
    cases, otherwise = node.kwargs["cases"], node.kwargs.get("otherwise")
    if len(cases) != 1:
        return None
    ((test, value),) = cases
    nothing = isinstance(otherwise, Literal) and otherwise.value is None
    columns = [
        _numbered_column(arrays, field.name)
        for field in (value, otherwise)
        if isinstance(field, FieldRef)
    ]
    numbered = [column for column in columns if column is not None]
    if len(numbered) != 2 - nothing:
        return None
    keep = _rows_where(test, arrays, schema)
    if keep is None or len(keep) != len(numbered[0]):
        return None
    if keep.all():
        return numbered[0]
    if nothing:
        rows = row_numbers(len(keep))
        return cast("NumberedText", numbered[0].take_or_missing(rows, ~keep))
    both = _in_one(numbered)
    if both is None:
        return None
    first, other = both
    return NumberedText(first.source, where(keep, first.rows, other.rows))


def _rows_where(
    test: IRNode, arrays: LateColumns, schema: Schema | None
) -> np.ndarray | None:
    """The rows for which ``test`` holds, if it can be told without late columns."""
    read = get_referenced_columns(Expr(test))
    if not is_row_wise(test):
        return None
    if any(isinstance(_raw(arrays, name), LateColumn) for name in read):
        found: Any = _of_texts(Expr(test), arrays, schema)
    else:
        found = ArrayEvaluator({n: arrays[n] for n in read}, schema=schema).evaluate(
            test
        )
    if not isinstance(found, np.ndarray) and not is_arrow(found):
        return None
    keep = selection_to_numpy(found)
    return keep if keep.dtype == bool else None


def union_of_texts(parts: Iterable[object]) -> NumberedText | None:
    """The rows of ``parts`` one after the other, if some are numbered texts and the
    others hold few texts. None: put them together as text."""
    parts = list(parts)
    if not any(isinstance(part, NumberedText) for part in parts):
        return None
    columns = []
    for part in parts:
        column = _as_numbered(part)
        if column is None:
            column = _short(part.gather() if isinstance(part, LateColumn) else part)
        if column is None:
            return None
        columns.append(column)
    sources = {id(column.source): column.source for column in columns}
    if 2 * sum(map(len, sources.values())) > sum(map(len, columns)):
        return None
    together = _in_one(columns)
    if together is None:
        return None
    return NumberedText(together[0].source, joined([part.rows for part in together]))


def _short(values: object) -> NumberedText | None:
    """A column of few rows with its values numbered."""
    if is_text(values):
        if len(values) and values.null_count == len(values):
            return NumberedText(
                pa.nulls(1, values.type), np.zeros(len(values), np.int64)
            )
        numbers, distinct = _distinct_texts(values)
        return NumberedText(distinct, numbers)
    if isinstance(values, np.ndarray):
        found = codes_of_objects(values)
        if found is not None:
            return NumberedText(found[1], found[0])
    return None
