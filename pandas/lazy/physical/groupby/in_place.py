"""
Group-bys of Arrow number and time columns by the kernels for NumPy columns.

An Arrow column in one chunk with no missing value holds its values as a NumPy array
does, so a kernel can read them where they lie (``backends/arrow/views.py``). The column
stays in Arrow, and what is made of it is handed back in the Arrow type that Arrow's own
group-by gives (``in_arrow_types``).

NaN is a value in Arrow, so a column with no missing value may hold some: the kernels
skip them, and a NaN result is missing, as in ``acero.py``.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    cast,
)

import pyarrow as pa

from pandas.lazy.backends.arrow.views import number_view
from pandas.lazy.physical.groupby.coded import (
    _numbers_as_arrow,
    _summed_as_arrow,
)
from pandas.lazy.physical.groupby.reduce import _CODED_DISTINCT_AGGS

if TYPE_CHECKING:
    from pandas.lazy.backends.types import (
        AggSpec,
        ArrayDict,
        PyArrowArray,
    )

_COUNTS = _CODED_DISTINCT_AGGS | {"count"}
_AT_A_ROW = {"min", "max", "first", "last"}
_OF_NUMBERS = _COUNTS | _AT_A_ROW | {"sum", "mean", "std", "var"}


def group_views(
    arrays: ArrayDict, group_cols: list[str], agg_specs: list[AggSpec]
) -> ArrayDict | None:
    """Views of the keys and values of a group-by. None unless every one has a view and
    every aggregate is one that ``in_arrow_types`` can hand back."""
    for _, name, func in agg_specs:
        # (columns gathered late are read as they are: they have no view)
        kind = getattr(dict.get(arrays, name), "type", None)
        if func not in _OF_NUMBERS or (
            kind is not None
            and pa.types.is_timestamp(kind)
            and func not in _COUNTS | _AT_A_ROW
        ):
            return None
    found: ArrayDict = {}
    for name in dict.fromkeys([*group_cols, *(col for _, col, _ in agg_specs)]):
        view = number_view(dict.get(arrays, name))
        # (one thread numbers float keys: Arrow's group-by has more)
        if view is None or (name in group_cols and view.dtype.kind == "f"):
            return None
        found[name] = view
    return found


def _kind(arrays: ArrayDict, name: str) -> pa.DataType:
    """The type of an Arrow column."""
    return cast("PyArrowArray", dict.get(arrays, name)).type


def in_arrow_types(
    result: ArrayDict,
    arrays: ArrayDict,
    agg_specs: list[AggSpec],
) -> ArrayDict:
    """``result``, made of views of ``arrays``, in Arrow (a dict of the same class)."""
    made = {out: (_kind(arrays, col), func) for out, col, func in agg_specs}
    for name, values in dict.items(result):
        if name not in made:
            # a key
            found = pa.array(values, type=_kind(arrays, name))
        else:
            kind, func = made[name]
            if func in _COUNTS:
                found = pa.array(values)
            elif func in ("sum", "mean"):
                found = _summed_as_arrow(values, kind, func)
            else:
                found = _numbers_as_arrow(values, kind, func)
        dict.__setitem__(result, name, found)
    return result
