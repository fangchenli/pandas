"""The entry points of capture, and the record of what it could not plan."""

from __future__ import annotations

from collections import Counter
import functools
import types
from typing import (
    TYPE_CHECKING,
    Any,
)

import pandas as pd

from pandas.lazy.capture.proxies import (
    CapturedClass,
    CaptureFrame,
    call_eager,
    unwrap,
    wrap,
)
from pandas.lazy.capture.rows import (
    Rows,
    Unsupported,
    as_output,
    stored_names,
)
from pandas.lazy.expr import col
from pandas.lazy.frame import concat

if TYPE_CHECKING:
    from collections.abc import Callable


class Capture:
    """
    Run code written for eager pandas on lazy plans.

    Frames made with :meth:`frame` look like DataFrames. Calls on them add to
    a query plan, which runs when a result is needed. A call without a plan
    runs in eager pandas; :meth:`report` lists those and why.

    Values, row order and the index are eager's. Types follow the lazy rules
    where eager's depend on the data, and a sort keeps tied rows in order.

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

    def __init__(self) -> None:
        self.events: Counter[tuple[str, str, str]] = Counter()

    def _record(self, kind: str, what: str, why: str) -> None:
        self.events[kind, what, why] += 1

    @property
    def fallbacks(self) -> list[str]:
        """The calls that ran in eager pandas."""
        return [what for kind, what, _ in self.events if kind == "fallback"]

    def report(self) -> str:
        """Every plan that was run and every call that had no plan."""
        lines = [
            f"{count:5d}  {kind:8s}  {what}: {why}"
            for (kind, what, why), count in self.events.items()
        ]
        return "\n".join(lines) or "nothing was run"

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
            return call_eager(self._session, value, args, kwargs)

        return call


class CapturedPandas(_CapturedModule):
    """The pandas namespace, taking and returning captured frames."""

    def merge(self, left: Any, right: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(left, pd.DataFrame):
            left = self._session.frame(left)
        return left.merge(right, *args, **kwargs)

    def concat(self, objs: Any, *args: Any, **kwargs: Any) -> Any:
        frames = list(objs) if isinstance(objs, (list, tuple)) else []
        try:
            if args or kwargs != {"ignore_index": True} or not frames:
                raise Unsupported("arguments")
            plans = []
            for frame in frames:
                if not isinstance(frame, CaptureFrame):
                    raise Unsupported("something that is not a captured frame")
                rows, columns = frame._plan()
                names = stored_names(columns)
                if any(name != label for label, name in names.items()):
                    raise Unsupported("column labels that are not strings")
                exprs = [
                    as_output(expr, names[label]) for label, expr in columns.items()
                ]
                plans.append(rows.reading(exprs).select(*exprs))
            if any(
                list(plan.columns) != list(plans[0].columns)
                or plan.schema.fields != plans[0].schema.fields
                for plan in plans
            ):
                raise Unsupported("frames of different columns or types")
            out = concat(plans)
        except Exception as err:
            why = str(err) if isinstance(err, Unsupported) else type(err).__name__
            self._session._record("fallback", "concat", why)
            return wrap(self._session, pd.concat(unwrap(objs), *args, **kwargs))
        return CaptureFrame(
            self._session,
            Rows.unlabelled(out),
            {name: col(name) for name in out.columns},
        )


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
