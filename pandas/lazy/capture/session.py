"""The entry points of capture, and the record of what it could not plan."""

from __future__ import annotations

from collections import Counter
import inspect
import types
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

import pandas as pd
from pandas.lazy.backends.text_reading import (
    any_numbers,
    dates,
)

# These two are not called from here, but the stand-ins need them.
from pandas.lazy.capture import (  # noqa: F401
    derived,
    groupby,
    kinds,
    operators,
    reshape,
)
from pandas.lazy.capture.base import (
    CapturedClass,
    Now,
    call_eager,
    note_eager,
    unwrap,
    wrap,
)
from pandas.lazy.capture.categories import (
    CapturedCategorical,
    get_dummies,
)
from pandas.lazy.capture.columns import col
from pandas.lazy.capture.concat import stack_rows
from pandas.lazy.capture.file_objects import (
    holds_dates,
    holds_decimals,
)
from pandas.lazy.capture.files import read_parquet
from pandas.lazy.capture.frame import CaptureFrame
from pandas.lazy.capture.joins import asof_unrun
from pandas.lazy.capture.later_errors import cast_here
from pandas.lazy.capture.lines import Lines
from pandas.lazy.capture.query import with_names
from pandas.lazy.capture.rows import (
    REFUSALS,
    Rows,
    Unsupported,
    reason,
    with_new_numbers,
)
from pandas.lazy.capture.running import without_rows
from pandas.lazy.capture.series import CaptureSeries
from pandas.lazy.capture.small import is_small_call
from pandas.lazy.capture.unrun import (
    UNRUN,
    NeedsRows,
)
from pandas.lazy.capture.unrun_cut import (
    cut_unrun,
    qcut_unrun,
)
from pandas.lazy.capture.values import check_stored

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.distributed.run import Workers


class Session:
    """
    Run code written for eager pandas on lazy plans.

    Frames made with :meth:`frame` look like DataFrames. Calls on them add to
    a query plan, which runs when a result is needed. A call without a plan
    runs in eager pandas; :meth:`report` lists those and why.

    Values, row order and the index are eager's. Types follow the lazy rules
    where eager's depend on the data, and a sort keeps tied rows in order.
    Steps on tables of fewer than 30,000 rows run in eager pandas at once, if they
    give the same types and order there.

    Parameters
    ----------
    workers : LocalWorkers or RayWorkers, optional
        What queries over files read with ``Session().pandas.read_parquet``
        run on (see ``pandas.lazy.distributed``). By default they run in this
        process, as everything else does. A query that the workers cannot run
        does too, and :meth:`report` tells why.
    ignore_index : bool, default False
        What :meth:`run` does with row numbers. By default a result has the index
        that eager pandas gives it. Rows that were filtered or sorted keep the
        numbers they had, and to find those can take longer than the query itself.
        True numbers the rows of each result ``0, 1, ..., n - 1`` instead. Only an
        index of integers without a name is replaced: the keys of a group-by, dates
        and text stay.

    See Also
    --------
    pandas.lazy.capture.capture : Make one lazy query of a function, and run nothing.

    Examples
    --------
    >>> from pandas.lazy.capture import Session
    >>> session = Session()
    >>> df = session.frame(pd.DataFrame({"g": ["b", "a", "b"], "v": [1, 2, 3]}))
    >>> df[df["v"] > 1].groupby("g")["v"].sum()
    g
    a    2
    b    3
    Name: v, dtype: int64
    """

    def __init__(
        self, workers: Workers | None = None, *, ignore_index: bool = False
    ) -> None:
        self.ignore_index = ignore_index
        # results of two queries are compared with each other in captured code
        self.workers = None if workers is None else workers.steady()
        self.events: Counter[tuple[str, str, str]] = Counter()
        self._lines = Lines()

    def _record(self, kind: str, what: str, why: str) -> None:
        self.events[kind, what, why] += 1
        self._lines.record((kind, what, why))

    @property
    def fallbacks(self) -> list[str]:
        """The calls that ran in eager pandas."""
        return [what for kind, what, _ in self.events if kind == "fallback"]

    def report(self) -> str:
        """Every line that ran a query or eager pandas, by the time it took.

        ``run``: a query, because its result was needed. ``fallback``: a call
        that eager pandas ran, which ends a plan. ``direct``: a step on rows
        that were ready, such as ``df.loc["a"]``, where no plan would help.

        The time of a line includes the queries that a fallback needed first.
        """
        if not self.events:
            return "nothing was run"
        counts: Counter[str] = Counter()
        for (kind, _, _), count in self.events.items():
            counts[kind] += count
        total = sum(self._lines.seconds.values())
        listed = ", ".join(f"{kind} {count}" for kind, count in counts.items())
        return f"{total * 1e3:8.1f} ms  in all: {listed}\n{self._lines.report()}"

    def run(self, func: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        """
        Call ``func`` with its DataFrames captured, and give what pandas would.

        That includes DataFrames in a dict, list or tuple, such as named tables. The
        result is an ordinary DataFrame, Series or value.

        Examples
        --------
        >>> from pandas.lazy.capture import Session
        >>> def total(df):
        ...     return df[df["v"] > 1]["v"].sum()
        >>> int(Session().run(total, pd.DataFrame({"v": [1, 2, 3]})))
        5
        >>> def largest(df):
        ...     return df.sort_values("v", ascending=False).head(2)
        >>> Session(ignore_index=True).run(largest, pd.DataFrame({"v": [1, 2, 3]}))
           v
        0  3
        1  2
        """
        args = tuple(_captured(self, arg) for arg in args)
        kwargs = {name: _captured(self, arg) for name, arg in kwargs.items()}
        return _result(func(*args, **kwargs), ignore_index=self.ignore_index)

    def frame(self, df: pd.DataFrame) -> CaptureFrame:
        """A frame that stands for ``df`` as it is now."""
        return CaptureFrame(self, eager=df)

    @property
    def pandas(self) -> CapturedPandas:
        """The pandas module with captured inputs and outputs.

        ``pd = Session().pandas`` replaces ``import pandas as pd``.
        """
        return CapturedPandas(self)


class _CapturedModule:
    """A module of pandas, such as ``pd.api.types``."""

    def __init__(self, session: Session, module: types.ModuleType = pd) -> None:
        self._session = session
        self._module = module

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._module, name)
        if isinstance(value, types.ModuleType) and value.__name__.startswith("pandas."):
            return _CapturedModule(self._session, value)
        if isinstance(value, type):
            if issubclass(value, (pd.DataFrame, pd.Series, pd.Index, pd.Categorical)):
                return CapturedClass(self._session, value)
            return value
        if not callable(value):
            return value

        def call(*args: Any, **kwargs: Any) -> Any:
            note_eager(self._session, name, args, kwargs)
            return call_eager(self._session, value, args, kwargs)

        return call


class CapturedPandas(_CapturedModule):
    """The pandas namespace, taking and returning captured frames."""

    def read_parquet(self, path: Any, *args: Any, **kwargs: Any) -> Any:
        """A frame that reads the file when a result is needed."""
        session = self._session
        try:
            if args or not kwargs.keys() <= {"columns"}:
                raise Unsupported("arguments")

            def refused(why: str) -> None:
                session._record("local", "query over a file", why)

            columns = kwargs.get("columns")
            rows = read_parquet(path, columns, session.workers, refused)
            check_stored(without_rows(rows._plan).df)
            return CaptureFrame(
                session,
                Rows.unlabelled(rows),
                {name: col(name) for name in rows.columns},
            )
        except (*REFUSALS, OSError) as err:
            # an error of the call itself is eager's to raise
            why = reason(err)
            session._record("fallback", "read_parquet", why)
            with session._lines:
                return wrap(session, pd.read_parquet(path, *args, **kwargs))

    def to_datetime(self, arg: Any, *args: Any, **kwargs: Any) -> Any:
        if UNRUN.get() and isinstance(arg, CaptureSeries):
            return _dates_unrun(arg, args, kwargs)

        def read(values: pd.Series) -> pd.Series | None:
            if isinstance(values.dtype, np.dtype) and values.dtype.kind in "iuf":
                return pd.to_datetime(values, *args, **kwargs)
            if args or not _reads(kwargs, "format"):
                return None
            return dates(values, kwargs.get("format"))

        return self._read("to_datetime", read, arg, args, kwargs)

    def to_numeric(self, arg: Any, *args: Any, **kwargs: Any) -> Any:
        if UNRUN.get() and isinstance(arg, CaptureSeries):
            if holds_decimals(arg._dtype()) and not args and not kwargs:
                return arg._cast_unrun(arg._dtype(), float)

        def read(values: pd.Series) -> pd.Series | None:
            if args or not _reads(kwargs):
                return None
            return any_numbers(values)

        return self._read("to_numeric", read, arg, args, kwargs)

    def cut(self, x: Any, bins: Any, *args: Any, **kwargs: Any) -> Any:
        return self._binned("cut", x, (bins, *args), kwargs)

    def qcut(self, x: Any, q: Any, *args: Any, **kwargs: Any) -> Any:
        return self._binned("qcut", x, (q, *args), kwargs)

    def _binned(self, name: str, x: Any, args: Any, kwargs: dict[str, Any]) -> Any:
        """Bins of a column, which become a column of its rows."""
        if UNRUN.get() and isinstance(x, CaptureSeries):
            binned = cut_unrun if name == "cut" else qcut_unrun
            return binned(x, *args, **kwargs)
        if not isinstance(x, CaptureSeries) or len(args) > 2:
            return super().__getattr__(name)(x, *args, **kwargs)
        args, kwargs = unwrap(args), unwrap(kwargs)
        with_edges = kwargs.pop("retbins", False)
        edges = None

        def read(values: pd.Series) -> pd.Series:
            nonlocal edges
            out, edges = getattr(reshape, name)(values, *args, **kwargs)
            return out

        with self._session._lines:
            out = x._parsed(f"pandas.{name}", read, "the bins of the values")
        return (out, edges) if with_edges else out

    @property
    def Categorical(self) -> CapturedCategorical:
        return CapturedCategorical(self._session, pd.Categorical)

    def eval(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
        """Names in the text are those of the caller, which capture looks up."""
        kwargs = with_names(expr, kwargs)
        self._session._record("fallback", "pandas.eval", "not captured")
        return call_eager(self._session, pd.eval, (expr, *args), kwargs)

    def get_dummies(self, data: Any, *args: Any, **kwargs: Any) -> Any:
        if not isinstance(data, (CaptureFrame, CaptureSeries)):
            return super().__getattr__("get_dummies")(data, *args, **kwargs)
        given = (data, *unwrap(args))
        return self._planned("get_dummies", get_dummies, given, unwrap(kwargs))

    def merge_asof(self, left: Any, right: Any, *args: Any, **kwargs: Any) -> Any:
        if UNRUN.get() and isinstance(left, CaptureFrame):
            if args or not isinstance(right, CaptureFrame):
                raise NeedsRows("merge_asof with a table that the code itself makes")
            return asof_unrun(left, right, **kwargs)
        return super().__getattr__("merge_asof")(left, right, *args, **kwargs)

    def isna(self, obj: Any) -> Any:
        return (
            obj.isna()
            if isinstance(obj, (CaptureFrame, CaptureSeries))
            else pd.isna(obj)
        )

    def notna(self, obj: Any) -> Any:
        return (
            obj.notna()
            if isinstance(obj, (CaptureFrame, CaptureSeries))
            else pd.notna(obj)
        )

    isnull, notnull = isna, notna

    def melt(self, frame: Any, *args: Any, **kwargs: Any) -> Any:
        return self._of_frame("melt", frame, args, kwargs)

    def pivot_table(self, data: Any, *args: Any, **kwargs: Any) -> Any:
        return self._of_frame("pivot_table", data, args, kwargs)

    def _of_frame(self, name: str, frame: Any, args: Any, kwargs: Any) -> Any:
        """A function that is a method of its first argument too."""
        if isinstance(frame, CaptureFrame):
            return getattr(frame, name)(*args, **kwargs)
        return super().__getattr__(name)(frame, *args, **kwargs)

    def crosstab(self, *args: Any, **kwargs: Any) -> Any:
        return self._planned("crosstab", reshape.crosstab, args, kwargs)

    def _planned(
        self,
        name: str,
        plan: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        """What ``plan`` gives for the arguments, or else pandas' own function."""
        session = self._session
        with session._lines:
            if is_small_call(name, args, kwargs):
                session._record("direct", f"pandas.{name}", "few rows")
                return call_eager(session, getattr(pd, name), args, kwargs)
            try:
                inspect.signature(plan).bind(session, *args, **kwargs)
            except TypeError as err:
                why = f"arguments: {err}"
            else:
                try:
                    out = plan(session, *args, **kwargs)
                except REFUSALS as err:
                    why = reason(err)
                else:
                    return out.run() if isinstance(out, Now) else out
            session._record("fallback", name, why)
            return call_eager(session, getattr(pd, name), args, kwargs)

    def _read(
        self,
        name: str,
        read: Callable[[pd.Series], pd.Series | None],
        arg: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        """Text read by ``read``, or by eager pandas where that gives None."""
        if isinstance(arg, CaptureSeries):
            planned = arg._eager is None
            with self._session._lines:
                out = arg._parsed(f"pandas.{name}", read)
            if out is not None:
                return out
            if planned:  # its rows were computed just now
                self._session._record("fallback", f"pandas.{name}", "not captured")
                func = getattr(pd, name)
                return call_eager(self._session, func, (arg, *args), kwargs)
        return super().__getattr__(name)(arg, *args, **kwargs)

    def merge(self, left: Any, right: Any, *args: Any, **kwargs: Any) -> Any:
        if kinds.is_real_frame(left):
            left = self._session.frame(left)
        return left.merge(right, *args, **kwargs)

    def concat(self, objs: Any, *args: Any, **kwargs: Any) -> Any:
        if not isinstance(objs, (list, tuple, dict)):
            objs = list(objs)  # it can be read once
        return self._planned("concat", stack_rows, (objs, *args), kwargs)


def _reads(kwargs: dict[str, Any], *names: str) -> bool:
    """Whether the arguments leave readable text as it is read by default."""
    errors = kwargs.get("errors", "raise")
    return kwargs.keys() <= {"errors", *names} and errors in ("raise", "coerce")


_ISO = (None, "ISO8601", "%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S")


def _dates_unrun(
    text: CaptureSeries, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> CaptureSeries:
    """``to_datetime`` as a plan: of times, or of text in ISO's format."""
    dtype = text._dtype()
    if args or not kwargs.keys() <= {"format"} or kwargs.get("format") not in _ISO:
        raise NeedsRows("pandas.to_datetime with options, or not of ISO dates")
    if dtype.is_datetime():
        return text
    if holds_dates(dtype):
        # (the seconds are what pandas makes of datetime.date)
        return text._with(text._plan()[1].cast("datetime64[s]"), text.name)
    if not dtype.is_string():
        raise NeedsRows("pandas.to_datetime of something that is not text")
    return text._with(
        cast_here(text._plan()[1], "datetime64[us]", "to_datetime"), text.name
    )


def _captured(session: Session, value: Any) -> Any:
    if type(value) in (list, tuple):
        return type(value)(_captured(session, item) for item in value)
    if type(value) is dict:
        return {key: _captured(session, item) for key, item in value.items()}
    return wrap(session, value)


def _result(value: Any, *, ignore_index: bool) -> Any:
    """What captured code returned, with ordinary frames and columns."""
    if ignore_index:
        if isinstance(value, (CaptureFrame, CaptureSeries)):
            return value.to_pandas(ignore_index=True)
        if kinds.is_real_frame(value):
            return with_new_numbers(value)
        if kinds.is_real_series(value):
            return with_new_numbers(value)
        if type(value) in (list, tuple):
            return type(value)(_result(item, ignore_index=True) for item in value)
        if type(value) is dict:
            return {k: _result(item, ignore_index=True) for k, item in value.items()}
    return unwrap(value)
