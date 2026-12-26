"""Reshaping of captured frames: melted, as a table of cells, or cut in bins."""

from __future__ import annotations

import functools
import operator
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas import (
    Categorical,
    CategoricalDtype,
    Index,
    IntervalIndex,
    Series,
)
from pandas.api.types import (
    is_integer,
    is_list_like,
)
from pandas.core.reshape import tile
from pandas.core.reshape.pivot import (
    _build_names_mapper,
    _get_names,
    _normalize,
)
from pandas.lazy.capture.base import (
    Now,
    captured,
    planned_method,
    wrap,
)
from pandas.lazy.capture.concat import _above_each_other
from pandas.lazy.capture.frame import CaptureFrame
from pandas.lazy.capture.reductions import (
    AGGREGATES,
    check_rows,
)
from pandas.lazy.capture.rows import Unsupported
from pandas.lazy.capture.series import CaptureSeries
from pandas.lazy.capture.time_bins import search
from pandas.lazy.capture.unrun import UNRUN
from pandas.lazy.capture.unrun_tables import stacked
from pandas.lazy.capture.unrun_wide import (
    COLUMN_VALUES,
    normalized,
    pivoted,
)
from pandas.lazy.capture.values import (
    as_names,
    dtype_of,
    is_label,
    labels_of,
    may_miss,
)
from pandas.lazy.expr import lit

if TYPE_CHECKING:
    from collections.abc import Hashable

    from pandas.lazy.capture.rows import Rows
    from pandas.lazy.capture.session import Capture
    from pandas.lazy.expr import Expr

_TEXT = Series(["a"]).dtype
# what makes one aggregate of the aggregates of parts of the rows
_OF_PARTS = {"sum": "sum", "count": "sum", "min": "min", "max": "max"}
# rows for which it pays to divide a column between the cores
_MANY_ROWS = 200_000


def melt(
    self: CaptureFrame,
    id_vars: Any = None,
    value_vars: Any = None,
    var_name: Any = None,
    value_name: Any = "value",
    col_level: Any = None,
    *,
    ignore_index: bool = True,
) -> CaptureFrame:
    """The value columns one below the other, beside the others repeated."""
    rows, columns = self._plan()
    kept = [] if id_vars is None else as_names(id_vars)
    if value_vars is None:
        values = [name for name in columns if name not in kept]
    else:
        values = list(dict.fromkeys(as_names(value_vars)))
    if col_level is not None or not {*kept, *values} <= {*columns}:
        raise Unsupported("columns that are not there")
    if not values:
        raise Unsupported("no column of values")
    if not (all(type(v) is str for v in values) or all(type(v) is int for v in values)):
        raise Unsupported("labels that are not names or numbers")
    if var_name is None:
        if UNRUN.get() and COLUMN_VALUES.get().names_columns:
            raise Unsupported("var_name has to be given")
        var_name = "variable" if self._columns_name is None else self._columns_name
    labels = [*kept, var_name, value_name]
    if value_name in columns:
        raise Unsupported("values named like a column")
    if not all(map(is_label, labels)) or len(set(labels)) < len(labels):
        raise Unsupported("labels that are there twice")
    if len(values) > 1:
        rows.compute()  # unless it only reads and filters, which costs little

    def part(name: Hashable) -> CaptureFrame:
        label = lit(name).cast(_TEXT if type(name) is str else np.dtype("int64"))
        given: dict[Hashable, Expr] = {key: columns[key] for key in kept}
        given |= {var_name: label, value_name: columns[name]}
        return CaptureFrame(self._session, rows, given)

    return _above_each_other(
        self._session,
        [part(name) for name in values],
        "outer",
        sort=False,
        ignore_index=ignore_index,
        keys=None,
        names=None,
    )


def pivot_table(
    self: CaptureFrame,
    values: Any = None,
    index: Any = None,
    columns: Any = None,
    aggfunc: Any = "mean",
    fill_value: Any = None,
    margins: bool = False,
    dropna: bool = True,
    margins_name: Hashable = "All",
    observed: bool = True,
    sort: bool = True,
) -> CaptureFrame | Now:
    """One plan for the cells; eager pandas lays them out."""
    rows, mine = self._plan()
    keys = [*labels_of(index), *labels_of(columns)]
    if sort is not True or dropna is not True or observed is not True:
        raise Unsupported("arguments")
    if not keys or len(set(keys)) != len(keys) or not {*keys} <= {*mine}:
        raise Unsupported("keys that are not columns")
    names = [name for name in mine if name not in keys]
    if values is not None:
        names = labels_of(values)
    if not names or {*names} & {*keys} or not {*names} <= {*mine}:
        raise Unsupported("values that are not columns")
    how = _of_cells(rows, [mine[name] for name in names], aggfunc, margins=margins)
    if UNRUN.get() and (margins or is_list_like(values) or values is None):
        raise Unsupported("margins, or columns of several levels")
    cells = _cells(self, keys, names, aggfunc)
    if UNRUN.get():
        return pivoted(
            cells, labels_of(index), labels_of(columns), values, aggfunc, fill_value
        )
    return Now(
        lambda: wrap(
            self._session,
            cells.to_pandas().pivot_table(
                values,
                index,
                columns,
                how,
                fill_value,
                margins=margins,
                margins_name=margins_name,
            ),
        )
    )


def crosstab(
    session: Capture,
    index: Any,
    columns: Any,
    values: Any = None,
    rownames: Any = None,
    colnames: Any = None,
    aggfunc: Any = None,
    margins: bool = False,
    margins_name: Hashable = "All",
    dropna: bool = True,
    normalize: Any = False,
) -> CaptureFrame | Now:
    """One plan for the cells; eager pandas lays them out."""
    across = [*index] if isinstance(index, (list, tuple)) else [index]
    down = [*columns] if isinstance(columns, (list, tuple)) else [columns]
    given = [*across, *down, *([] if values is None else [values])]
    if not given or not all(isinstance(item, CaptureSeries) for item in given):
        raise Unsupported("something that is not a column")
    if dropna is not True or (values is None) != (aggfunc is None):
        raise Unsupported("arguments")
    named = [Series(name=item.name, dtype=object) for item in (*across, *down)]
    rownames = _get_names(named[: len(across)], rownames, prefix="row")
    colnames = _get_names(named[len(across) :], colnames, prefix="col")
    if not UNRUN.get():
        to_rows, rownames, to_columns, colnames = _build_names_mapper(
            rownames, colnames
        )
    elif margins or len({*rownames, *colnames}) < len(given) - (values is not None):
        raise Unsupported("margins, or two keys of one name")
    plans = [item._plan() for item in given]
    rows = plans[0][0]
    if any(other is not rows for other, _ in plans):
        raise Unsupported("columns of different frames")
    keys = [*rownames, *colnames]
    if not all(map(is_label, keys)) or "value" in keys:
        raise Unsupported("names that are not labels")
    exprs = dict(zip(keys, (expr for _, expr in plans), strict=False))
    fill_value: int | None
    if values is None:
        exprs["value"] = lit(1)
        aggfunc, fill_value = "count", 0
    else:
        exprs["value"] = plans[-1][1]
        fill_value = None
    how = _of_cells(rows, [exprs["value"]], aggfunc, margins=margins)
    cells = _cells(CaptureFrame(session, rows, exprs), keys, ["value"], aggfunc)
    if UNRUN.get():
        out = pivoted(cells, [*rownames], [*colnames], "value", aggfunc, fill_value)
        return out if normalize is False else normalized(out, normalize)

    def table() -> Any:
        out = cells.to_pandas().pivot_table(
            "value",
            index=rownames,
            columns=colnames,
            aggfunc=how,
            margins=margins,
            margins_name=margins_name,
            observed=True,
            fill_value=fill_value,
        )
        if normalize is not False:
            out = _normalize(
                out, normalize=normalize, margins=margins, margins_name=margins_name
            )
        out = out.rename_axis(index=to_rows, axis=0)
        return wrap(session, out.rename_axis(columns=to_columns, axis=1))

    return Now(table)


def _of_cells(rows: Rows, values: list[Expr], func: Any, *, margins: bool) -> str:
    """How eager may put cells together that a plan made with ``func``."""
    if not isinstance(func, str) or func not in AGGREGATES:
        raise Unsupported("an aggregate that is not a name")
    if not margins:
        return "first"  # each cell is one row now
    if func not in _OF_PARTS:
        raise Unsupported(f"margins of {func}")
    # eager leaves the rows with a missing value out of the margins
    tests = [value.is_null() for value in values if may_miss(dtype_of(rows, value))]
    if tests:
        check_rows(rows, functools.reduce(operator.or_, tests))
    return _OF_PARTS[func]


def _cells(
    frame: CaptureFrame, keys: list[Hashable], values: list[Hashable], func: str
) -> CaptureFrame:
    grouped = planned_method(CaptureFrame, "groupby")(frame, keys, as_index=False)
    return grouped[values]._run(func, func)


# --- bins ---


def cut(
    values: Series,
    bins: Any,
    right: bool = True,
    labels: Any = None,
    **options: Any,
) -> tuple[Series, Any]:
    """``pd.cut`` with ``retbins``, by all cores."""
    options |= {"right": right, "labels": labels, "retbins": True}
    if isinstance(bins, IntervalIndex) or not _is_plain(values, labels):
        return tile.cut(values, bins, **options)
    few = values.iloc[:1]
    if not np.iterable(bins):  # that many between the ends
        few = Series([values.min(), values.max()], dtype=values.dtype)
        if few.isna().any():
            return tile.cut(values, bins, **options)
    like, edges = tile.cut(few, bins, **options)
    lowest = options.get("include_lowest", False)
    return _in_bins(values, edges, like, right=right, lowest=lowest), edges


def qcut(
    values: Series, q: Any, labels: Any = None, **options: Any
) -> tuple[Series, Any]:
    """``pd.qcut`` with ``retbins``, by all cores."""
    if not _is_plain(values, labels) or not is_integer(q) or q < 1:
        return tile.qcut(values, q, labels, retbins=True, **options)
    places = np.linspace(0, 1, q + 1)
    # as eager does: rounded up where a float is not the very fraction
    np.putmask(places, q * places != np.arange(q + 1), np.nextafter(places, 1))
    with np.errstate(invalid="ignore"):
        edges = values.quantile(places)
    if edges.isna().any():
        return tile.qcut(values, q, labels, retbins=True, **options)
    options |= {"labels": labels, "include_lowest": True, "retbins": True}
    like, given = tile.cut(values.iloc[:1], edges.to_numpy(), **options)
    return _in_bins(values, given, like, right=True, lowest=True), given


def _is_plain(values: Series, labels: Any) -> bool:
    """Whether ``_in_bins`` can do it, and there are enough values."""
    if len(values) < _MANY_ROWS or values.dtype not in (np.float64, np.int64):
        return False
    if labels is None or labels is False:
        return True
    return type(labels) in (list, tuple) and len(set(labels)) == len(labels)


def _in_bins(
    values: Series, edges: Any, like: Series, *, right: bool, lowest: bool
) -> Series:
    """The bin of each value, stored as in ``like``."""
    ends, numbers = Index(edges), values.to_numpy()
    codes = search(ends, numbers, "left" if right else "right")
    if lowest:
        codes[numbers == ends[0]] = 1
    codes[(codes == len(ends)) | (numbers != numbers)] = 0
    codes -= 1
    out: Any = codes
    if isinstance(like.dtype, CategoricalDtype):
        out = Categorical.from_codes(codes, dtype=like.dtype, validate=False)
    elif (codes < 0).any():
        out = np.where(codes < 0, np.nan, codes)
    return Series(out, index=values.index, name=values.name, copy=False)


def _laid_out(method: str) -> Any:
    """``stack``, ``unstack`` and ``asfreq``: they take the values, which eager moves at
    little cost, and a plan can start from the result."""

    def lay_out(self: CaptureFrame | CaptureSeries, *args: Any, **kwargs: Any) -> Any:
        if UNRUN.get() and method == "stack" and not args and not kwargs:
            return planned_method(CaptureFrame, "_stacked")(self)
        kind = self._ready()
        out = getattr(self.to_pandas(), method)(*args, **kwargs)
        self._session._record(kind, f"{self._kind}.{method}", "the rows laid out")
        return wrap(self._session, out)

    return lay_out


setattr(CaptureFrame, "_stacked", captured(stacked))
setattr(CaptureFrame, "asfreq", _laid_out("asfreq"))
setattr(CaptureSeries, "asfreq", _laid_out("asfreq"))
setattr(CaptureFrame, "stack", _laid_out("stack"))
setattr(CaptureFrame, "unstack", _laid_out("unstack"))
setattr(CaptureFrame, "melt", captured(melt))
setattr(CaptureFrame, "pivot_table", captured(pivot_table))
