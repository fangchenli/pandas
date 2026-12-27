"""
Text columns held as the numbers of their texts between operators.

A group-by of texts knows a number for each text (its dictionary), and what comes next
often needs no more than that: TPC-DS q67 groups the same rows by eight columns, then by
seven of them, and so on, and of 9 million rows that all these have together it ranks
and returns a hundred. ``NumberedText`` is such a column. It is a ``LateColumn``, so it
becomes text where an operator reads it that knows nothing of this. Here are the
operators that do:

- a group-by takes the numbers for its keys (``keys_as_numbers``)
- an expression of one such column is computed once for each text (``late_values``)
- a union puts the numbers of its inputs together (``union_of_texts``)
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends.array_eval import ArrayEvaluator
from pandas.lazy.backends.convert import selection_to_numpy
from pandas.lazy.backends.numpy.slices import (
    any_missing,
    as_int64,
    joined,
    taken,
)
from pandas.lazy.backends.types import (
    is_arrow,
    is_text,
    is_text_type,
)
from pandas.lazy.expr import Expr
from pandas.lazy.expr_props import (
    child_nodes,
    is_row_wise,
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
from pandas.lazy.physical.gather import take_all_columns
from pandas.lazy.physical.late import (
    LateColumn,
    LateColumns,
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
    )
    from pandas.lazy.ir import IRNode
    from pandas.lazy.types import Schema


class NumberedText(LateColumn):
    """A text column whose ``source`` has each text once (and one missing value, if
    there are any): ``rows`` are the numbers of the texts."""

    __slots__ = ()

    def take(self, idx: ArrayLike) -> NumberedText:
        if not isinstance(idx, np.ndarray):
            idx = selection_to_numpy(idx)
        return NumberedText(self.source, taken(self.rows, idx))


def numbered_text(numbers: np.ndarray, texts: pa.Array) -> NumberedText | pa.Array:
    """The column of ``texts``, all different, at ``numbers``."""
    if len(numbers) >= late_columns._LATE_MIN_ROWS and late_source(texts):
        return NumberedText(texts, numbers)
    return texts.take(pa.array(numbers))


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


def _numbered(texts: pa.Array | pa.ChunkedArray, rows: np.ndarray) -> NumberedText:
    """``texts``, which may have one text several times, at ``rows``."""
    if isinstance(texts, pa.ChunkedArray):
        texts = texts.combine_chunks()
    coded = pc.dictionary_encode(texts, null_encoding="encode")
    if len(coded.dictionary) == len(texts):
        return NumberedText(texts, rows)
    numbers = coded.indices.to_numpy(zero_copy_only=False).astype(np.int64)
    return NumberedText(coded.dictionary, taken(numbers, rows))


def _raw(arrays: ArrayDict, name: str) -> object:
    return dict.get(arrays, name)


def _missing(texts: pa.Array | pa.ChunkedArray) -> int | None:
    """The number of the missing value among ``texts``."""
    if not texts.null_count:
        return None
    return int(np.flatnonzero(selection_to_numpy(pc.is_null(texts)))[0])


def keys_as_numbers(
    arrays: ArrayDict, keys: list[str], read: Collection[str]
) -> tuple[ArrayDict, dict[str, pa.Array]]:
    """``arrays`` with numbers for the ``keys`` that are numbered texts, or texts of
    a much smaller table, -1 for a missing one, and the texts of these. Not for
    columns that are ``read`` as well."""
    texts = {}
    out: dict[str, Any] = {}
    for name in keys:
        column = _raw(arrays, name)
        if name in read:
            continue
        if isinstance(column, NumberedText):
            texts[name] = column.source
            missing = _missing(column.source)
            numbers = column.rows
            if missing is not None:
                numbers = np.where(numbers == missing, -1, numbers)
            out[name] = numbers
        elif type(column) is LateColumn and len(column) >= max(
            string_keys.CODE_KEYS_MIN_ROWS, 2 * len(column.source)
        ):
            coded = string_keys.string_codes(column.source)
            if coded is not None and not any_missing(column.rows):
                out[name] = taken(coded[0], column.rows)
                texts[name] = coded[1]
    if not out:
        return arrays, texts
    return LateColumns(
        {**{n: _raw(arrays, n) for n in dict.keys(arrays)}, **out}
    ), texts


def groups_as_numbers(test: IRNode, arrays: ArrayDict) -> ArrayDict:
    """``arrays`` to evaluate ``test`` with: the test for the first rows of each group
    (``optimize/first_rows.py``) needs no more of a key than its number."""
    if not isinstance(test, Call) or test.function != "may_be_first":
        return arrays
    keys = [arg.name for arg in test.args[1:] if isinstance(arg, FieldRef)]
    numbers = {
        name: column.rows
        for name in keys
        if isinstance(column := _raw(arrays, name), NumberedText)
    }
    if not numbers:
        return arrays
    return LateColumns({**{n: _raw(arrays, n) for n in dict.keys(arrays)}, **numbers})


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
                value = _texts_where(expr, arrays, schema)
            if value is not None:
                done[id(expr)] = name, value
    return done


def _casts(node: IRNode) -> bool:
    return isinstance(node, Cast) or any(map(_casts, child_nodes(node) or ()))


def _of_texts(
    expr: Expr, arrays: LateColumns, schema: Schema | None
) -> LateColumn | ArrayLike | None:
    """The values of ``expr``, computed for each text of the one column it reads."""
    read = get_referenced_columns(expr)
    # (a cast fails for a text that is no number: maybe one that no row has any more)
    if len(read) != 1 or not is_row_wise(expr._ir) or _casts(expr._ir):
        return None
    (name,) = read
    column = _raw(arrays, name)
    if not isinstance(column, NumberedText) or not 0 < 2 * len(column.source) < len(
        column.rows
    ):
        return None
    values = ArrayEvaluator({name: column.source}, schema=schema).evaluate(expr._ir)
    if is_text(values):
        return _numbered(values, column.rows)
    if not isinstance(values, np.ndarray):
        if not is_arrow(values) or not pa.types.is_boolean(values.type):
            return None
        if values.null_count:
            return None
        found = taken(selection_to_numpy(values), column.rows)
        return pa.array(found)
    if values.dtype == object or len(values) != len(column.source):
        return None
    return taken(values, column.rows)


def _texts_where(
    expr: Expr, arrays: LateColumns, schema: Schema | None
) -> NumberedText | None:
    """``when(test).then(column)`` of a numbered text, without reading the texts."""
    node = unaliased(expr._ir)
    if not isinstance(node, Call) or node.function != "case_when":
        return None
    cases, otherwise = node.kwargs["cases"], node.kwargs.get("otherwise")
    if (
        len(cases) != 1
        or not isinstance(otherwise, Literal)
        or otherwise.value is not None
    ):
        return None
    ((test, value),) = cases
    column = _raw(arrays, value.name) if isinstance(value, FieldRef) else None
    read = get_referenced_columns(Expr(test))
    if (
        not isinstance(column, NumberedText)
        or not is_row_wise(test)
        or any(isinstance(_raw(arrays, name), LateColumn) for name in read)
    ):
        return None
    found = ArrayEvaluator({n: arrays[n] for n in read}, schema=schema).evaluate(test)
    if not isinstance(found, np.ndarray) and not is_arrow(found):
        return None
    keep = selection_to_numpy(found)
    if keep.dtype != bool or len(keep) != len(column.rows):
        return None
    if keep.all():
        return column
    texts, missing = column.source, _missing(column.source)
    if missing is None:
        if isinstance(texts, pa.ChunkedArray):
            texts = texts.combine_chunks()
        missing = len(texts)
        texts = pa.concat_arrays([texts, pa.nulls(1, texts.type)])
    return NumberedText(texts, np.where(keep, column.rows, missing))


def union_of_texts(parts: Iterable[object]) -> NumberedText | None:
    """The rows of ``parts`` one after the other, if some are numbered texts and the
    others hold few texts. None: put them together as text."""
    parts = list(parts)
    numbered = [part for part in parts if isinstance(part, NumberedText)]
    if not numbered:
        return None
    kind = numbered[0].source.type
    sources: dict[int, tuple[pa.Array, int]] = {}
    rows = []
    total = n_texts = 0
    for part in parts:
        if isinstance(part, LateColumn) and not isinstance(part, NumberedText):
            part = part.gather()
        if isinstance(part, NumberedText):
            texts, at = part.source, part.rows
        elif is_text(part) and part.null_count == len(part):
            texts, at = pa.nulls(1, part.type), np.zeros(len(part), dtype=np.int64)
        elif is_text(part):
            texts, at = part, np.arange(len(part), dtype=np.int64)
        else:
            return None
        if texts.type != kind:
            return None
        if isinstance(texts, pa.ChunkedArray):
            texts = texts.combine_chunks()
        if id(texts) not in sources:
            sources[id(texts)] = texts, n_texts
            n_texts += len(texts)
        first = sources[id(texts)][1]
        rows.append(as_int64(at, less=-first) if first else at)
        total += len(at)
    if 2 * n_texts > total or not is_text_type(kind):
        return None
    texts = pa.concat_arrays([texts for texts, _ in sources.values()])
    return _numbered(texts, joined(rows))
