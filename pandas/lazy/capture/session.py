"""The entry points of capture, and the record of what it could not plan."""

from __future__ import annotations

from collections import Counter
import functools
import re
import types
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

import pandas as pd

# These two are not called from here, but the stand-ins need them.
from pandas.lazy.capture import groupby  # noqa: F401
from pandas.lazy.capture import kinds
from pandas.lazy.capture import operators  # noqa: F401
from pandas.lazy.capture import reshape
from pandas.lazy.capture.base import (
    CapturedClass,
    call_eager,
    note_eager,
    unwrap,
    wrap,
)
from pandas.lazy.capture.categories import (
    CapturedCategorical,
    get_dummies,
)
from pandas.lazy.capture.concat import stack_rows
from pandas.lazy.capture.files import read_parquet
from pandas.lazy.capture.frame import CaptureFrame
from pandas.lazy.capture.lines import Lines
from pandas.lazy.capture.parse import (
    any_numbers,
    dates,
)
from pandas.lazy.capture.query import caller
from pandas.lazy.capture.rows import (
    REFUSALS,
    Rows,
    Unsupported,
    reason,
)
from pandas.lazy.capture.running import without_rows
from pandas.lazy.capture.series import CaptureSeries
from pandas.lazy.capture.values import check_stored
from pandas.lazy.expr import col

if TYPE_CHECKING:
    from collections.abc import Callable

    from pandas.lazy.distributed.run import Workers


class Capture:
    """
    Run code written for eager pandas on lazy plans.

    Frames made with :meth:`frame` look like DataFrames. Calls on them add to
    a query plan, which runs when a result is needed. A call without a plan
    runs in eager pandas; :meth:`report` lists those and why.

    Values, row order and the index are eager's. Types follow the lazy rules
    where eager's depend on the data, and a sort keeps tied rows in order.

    Parameters
    ----------
    workers : LocalWorkers or RayWorkers, optional
        What queries over files read with ``Capture().pandas.read_parquet``
        run on (see ``pandas.lazy.distributed``). By default they run in this
        process, as everything else does. A query that the workers cannot run
        does too, and :meth:`report` tells why.

    Examples
    --------
    >>> from pandas.lazy.capture import Capture
    >>> cap = Capture()
    >>> df = cap.frame(pd.DataFrame({"g": ["b", "a", "b"], "v": [1, 2, 3]}))
    >>> df[df["v"] > 1].groupby("g")["v"].sum()
    g
    a    2
    b    3
    Name: v, dtype: int64
    """

    def __init__(self, workers: Workers | None = None) -> None:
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

    def frame(self, df: pd.DataFrame) -> CaptureFrame:
        """A frame that stands for ``df`` as it is now."""
        return CaptureFrame(self, eager=df)

    @property
    def pandas(self) -> CapturedPandas:
        """The pandas module with captured inputs and outputs.

        ``pd = Capture().pandas`` replaces ``import pandas as pd``.
        """
        return CapturedPandas(self)


class _CapturedModule:
    """A module of pandas, such as ``pd.api.types``."""

    def __init__(self, session: Capture, module: types.ModuleType = pd) -> None:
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
        def read(values: pd.Series) -> pd.Series | None:
            if isinstance(values.dtype, np.dtype) and values.dtype.kind in "iuf":
                return pd.to_datetime(values, *args, **kwargs)
            if args or not _reads(kwargs, "format"):
                return None
            return dates(values, kwargs.get("format"))

        return self._read("to_datetime", read, arg, args, kwargs)

    def to_numeric(self, arg: Any, *args: Any, **kwargs: Any) -> Any:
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
        names = caller()
        for given in ("local_dict", "global_dict"):
            names.update(kwargs.pop(given, None) or {})
        used = set(re.findall(r"[^\W\d]\w*", expr)) if isinstance(expr, str) else set()
        kwargs["local_dict"] = {name: names[name] for name in used & names.keys()}
        self._session._record("fallback", "pandas.eval", "not captured")
        return call_eager(self._session, pd.eval, (expr, *args), kwargs)

    def get_dummies(self, data: Any, *args: Any, **kwargs: Any) -> Any:
        if not isinstance(data, (CaptureFrame, CaptureSeries)):
            return super().__getattr__("get_dummies")(data, *args, **kwargs)
        session = self._session
        with session._lines:
            try:
                return get_dummies(session, data, *unwrap(args), **unwrap(kwargs))
            except (*REFUSALS, TypeError) as err:
                session._record("fallback", "get_dummies", reason(err))
                return wrap(
                    session, call_eager(session, pd.get_dummies, (data, *args), kwargs)
                )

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
        session = self._session
        with session._lines:
            try:
                out = reshape.crosstab(session, *args, **kwargs)
            except REFUSALS as err:
                session._record("fallback", "crosstab", reason(err))
                return wrap(session, pd.crosstab(*unwrap(args), **unwrap(kwargs)))
            return out.run()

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
        try:
            return stack_rows(self._session, objs, *args, **kwargs)
        except REFUSALS as err:
            why = reason(err)
            self._session._record("fallback", "concat", why)
            with self._session._lines:
                return wrap(self._session, pd.concat(unwrap(objs), *args, **kwargs))


def _reads(kwargs: dict[str, Any], *names: str) -> bool:
    """Whether the arguments leave readable text as it is read by default."""
    errors = kwargs.get("errors", "raise")
    return kwargs.keys() <= {"errors", *names} and errors in ("raise", "coerce")


def _captured(session: Capture, value: Any) -> Any:
    if type(value) in (list, tuple):
        return type(value)(_captured(session, item) for item in value)
    if type(value) is dict:
        return {key: _captured(session, item) for key, item in value.items()}
    return wrap(session, value)


def capture(func: Callable[..., Any]) -> Callable[..., Any]:
    """
    Decorator: run ``func`` with its DataFrame arguments captured.

    That includes DataFrames in a dict, list or tuple, such as named tables.

    The result is an ordinary DataFrame, Series or scalar. The ``Capture`` of
    the last call is left on ``func.last_capture``.

    Examples
    --------
    >>> from pandas.lazy.capture import capture
    >>> @capture
    ... def total(df):
    ...     return df[df["v"] > 1]["v"].sum()
    >>> int(total(pd.DataFrame({"v": [1, 2, 3]})))
    5
    """

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        session = Capture()
        wrapper.last_capture = session  # type: ignore[attr-defined]
        args = tuple(_captured(session, arg) for arg in args)
        kwargs = {name: _captured(session, arg) for name, arg in kwargs.items()}
        return unwrap(func(*args, **kwargs))

    return wrapper
