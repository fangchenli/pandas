"""``check(function, tables)``: whether a pandas function can become one query.

``capture`` stops at the first line that has no plan. Here the function runs statement
by statement, in two ways at once: in eager pandas, and as ``capture`` traces it. Where
the trace is refused, that is noted, and it goes on with the values of eager pandas.
Without such a line, the query runs too, and its result is compared with that of pandas.
"""

from __future__ import annotations

import ast
import contextlib
from dataclasses import (
    dataclass,
    field,
    replace,
)
import importlib
import inspect
import io
import linecache
from pathlib import Path
import textwrap
import time
import types
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

import pandas as pd
from pandas.lazy.capture import kinds
from pandas.lazy.capture.advice import advice_on
from pandas.lazy.capture.compared import differences
from pandas.lazy.capture.frame import CaptureFrame
from pandas.lazy.capture.lines import in_pandas
from pandas.lazy.capture.one_plan import (
    CaptureError,
    _Given,
    _queries_of,
    _Unrun,
    capture,
)
from pandas.lazy.capture.replacing import (
    Replacements,
    _line_of,
    _names_read,
)
from pandas.lazy.capture.rows import (
    Unsupported,
    row_numbers,
)
from pandas.lazy.capture.series import CaptureSeries
from pandas.lazy.capture.unrun import (
    UNRUN,
    NeedsRows,
    noted_refusals,
)
from pandas.lazy.capture.unrun_wide import (
    COLUMN_VALUES,
    ColumnValues,
)
from pandas.lazy.capture.values import (
    check_type,
    is_scalar,
)
from pandas.lazy.frame import LazyDataFrame

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Mapping,
    )

_NUMPY = str(Path(np.__file__).parent)
_SHOWN = 76  # characters of a line in the report


@dataclass(frozen=True)
class Problem:
    """A line that ``capture`` cannot make a part of the query."""

    file: str
    line: int
    reason: str
    fix: str = ""

    @property
    def code(self) -> str:
        return " ".join(linecache.getline(self.file, self.line).split())


@dataclass
class Check:
    """What ``check`` found. Print it to read it."""

    function: str
    problems: list[Problem] = field(default_factory=list)
    differences: list[str] = field(default_factory=list)
    # the query, or the container of queries, that ``capture`` gives
    query: Any = None
    seconds: dict[str, float] = field(default_factory=dict)
    # why lines after the last problem may be missing from the list
    unseen: str = ""
    # what is no reason to hold the query back
    note: str = ""
    file: str = ""

    @property
    def ok(self) -> bool:
        """Whether the query gives what pandas gives."""
        return not self.problems and not self.differences

    def __str__(self) -> str:
        if self.problems:
            return "\n".join(self._about_problems())
        out = []
        if self.differences:
            out.append(f"{self.function}: the query gives another result than pandas")
            out += [f"  {text}" for text in self.differences]
        else:
            out.append(f"{self.function}: ready, the query gives what pandas gives")
        times = [f"{name} {value:.2f} s" for name, value in self.seconds.items()]
        out.append(f"  {', '.join(times)}")
        if self.note:
            out.append(f"  {self.note}")
        for name, query in _named(self.query):
            columns = ", ".join(f"{k} ({v})" for k, v in _types_of(query).items())
            out.append(f"  {name}: {columns}")
        return "\n".join(out)

    __repr__ = __str__

    def _about_problems(self) -> Iterable[str]:
        n = len(self.problems)
        yield f"{self.function}: {n} line{'s' if n > 1 else ''} to change"
        for problem in self.problems:
            code = problem.code
            if len(code) > _SHOWN:
                code = f"{code[:_SHOWN]}..."
            where = f"line {problem.line}"
            if problem.file != self.file:
                where = f"{Path(problem.file).name}:{problem.line}"
            yield f"\n{where}  {code}".rstrip()
            yield f"    {problem.reason}"
            if problem.fix:
                yield f"    fix: {problem.fix}"
        if self.unseen:
            yield f"\nThere may be more: {self.unseen}"


def check(
    func: Callable[..., Any],
    /,
    *args: Any,
    column_values: Mapping[str, list[Any]] | None = None,
    **kwargs: Any,
) -> Check:
    """
    Tell whether ``capture`` can make a query of a pandas function, on a sample.

    The function runs on the tables in eager pandas, and is traced as ``capture``
    does. Each line that has no plan is listed, not only the first one. If there is
    none, the query runs, and its result is compared with that of eager pandas.

    Parameters
    ----------
    func, *args, column_values, **kwargs
        As for ``capture``. The tables are a sample, small enough for eager pandas.
        A ``LazyDataFrame``, such as ``scan(path)``, is read whole for eager pandas.

    Returns
    -------
    Check
        ``print`` shows the lines to change, or the time that both ways took and the
        columns of the result. ``ok`` tells whether the query gives what pandas
        gives, ``problems`` and ``differences`` what is in the way, and ``query`` is
        what ``capture`` returns, if there is no problem.

    See Also
    --------
    pandas.lazy.capture.capture : Make the query, without running anything.

    Notes
    -----
    The function really runs, so what it writes to files is written. Only the code
    that the sample leads to is looked at: a branch that it does not take may hold
    more lines without a plan. Of a line with several such steps, the first is named.

    Values that are numbers may differ by rounding, and types of columns may differ
    as those of a lazy query do.

    Examples
    --------
    >>> from pandas.lazy.capture import check
    >>> def total(orders):
    ...     return orders.groupby("city")["price"].sum()
    >>> orders = pd.DataFrame({"city": ["Rome", "Oslo"], "price": [3.0, 5.0]})
    >>> check(total, orders).ok
    True
    """
    name = getattr(func, "__name__", None) or type(func).__name__
    out = Check(name, file=getattr(getattr(func, "__code__", None), "co_filename", ""))
    inspect.signature(func).bind(*args, **kwargs)
    given = [_read(value) for value in args]
    named = {key: _read(value) for key, value in kwargs.items()}
    steps = None
    try:
        steps = _Steps(func, given, named, args, kwargs, column_values)
    except _NoSteps as err:
        out.unseen = str(err)
    if steps is not None:
        steps.run()
        out.problems = steps.problems
        if steps.unseen:
            names = ", ".join(sorted(steps.unseen))
            out.unseen = f"lines that use {names} were not looked at"
        if out.problems:
            return out
        result, out.seconds["pandas"] = steps.result, steps.seconds
    else:
        start = time.perf_counter()
        result = func(*given, **named)
        out.seconds["pandas"] = time.perf_counter() - start
    try:
        out.query = capture(func, *args, column_values=column_values, **kwargs)
    except CaptureError as err:
        line = getattr(getattr(func, "__code__", None), "co_firstlineno", 0)
        out.problems = [_problem_of(err.__context__ or err, out.file, line)]
        return out
    out.unseen = ""
    start = time.perf_counter()
    try:
        made = _collected(out.query)
    except Exception as err:
        out.differences = [f"it raises {type(err).__name__}: {err}"]
        return out
    out.seconds["one query"] = time.perf_counter() - start
    out.differences = differences(result, made)
    if out.differences and not differences(result, made, in_order=False):
        out.differences = []
        out.note = "the rows come in another order: sort by a key if it matters"
    return out


def _read(value: Any) -> Any:
    """An argument for eager pandas, which may write to it."""
    if isinstance(value, LazyDataFrame):
        return value.collect()
    if kinds.is_real_frame(value):
        return value.copy()
    if type(value) in (list, tuple):
        return type(value)(map(_read, value))
    if type(value) is dict:
        return {key: _read(item) for key, item in value.items()}
    return value


def _collected(query: Any) -> Any:
    if isinstance(query, LazyDataFrame):
        return query.collect()
    if type(query) is dict:
        return {name: part.collect() for name, part in query.items()}
    return type(query)(part.collect() for part in query)


def _named(query: Any) -> list[tuple[str, LazyDataFrame]]:
    if isinstance(query, LazyDataFrame):
        return [("columns", query)]
    if type(query) is dict:
        return [(str(name), part) for name, part in query.items()]
    return [(f"result {i}", part) for i, part in enumerate(query or (), 1)]


def _types_of(query: LazyDataFrame) -> dict[str, object]:
    schema = query.schema
    return {name: schema[name].to_pandas_dtype() for name in query.columns}


def _problem_of(err: BaseException, file: str, line: int) -> Problem:
    """``line`` of ``file`` is the statement, for an error that does not tell."""
    place = getattr(err, "line", None)
    trace = err.__traceback__ if place is None else None
    while trace is not None:
        name = trace.tb_frame.f_code.co_filename
        if not in_pandas(name) and not name.startswith(_NUMPY):
            place = name, trace.tb_lineno
        elif place is not None:
            break  # what the code called
        trace = trace.tb_next
    file, line = place or (file, line)
    reason = str(err)
    if not isinstance(err, (NeedsRows, Unsupported, CaptureError)):
        reason = f"raises {type(err).__name__} when it is planned: {err}"
    return Problem(file, line, reason, advice_on(reason, linecache.getline(file, line)))


class _NoSteps(Exception):
    """Why a function cannot run statement by statement."""


class _Left(Exception):
    """``return``, ``break`` or ``continue``."""


class _Returned(_Left): ...


class _Broken(_Left): ...


class _Continued(_Left): ...


_LEAVES = {ast.Return: _Returned, ast.Break: _Broken, ast.Continue: _Continued}
# names that no code has
_RESULT = "the result"
_ITEM = "the item"
# the turns of a loop that are traced, if what it goes through has no plan
_TURNS = 3
# methods that change what they belong to
_CHANGES = ("insert", "pop", "update", "append", "extend", "add", "setdefault")


class _Steps:
    """A function that runs statement by statement, in eager pandas and traced.

    Each way has its own variables. A statement whose trace is refused gets in the
    traced ones what eager pandas made, as a table of its own or as a column beside
    the rows that it belongs to.
    """

    def __init__(
        self,
        func: Callable[..., Any],
        args: list[Any],
        kwargs: dict[str, Any],
        given_args: tuple[Any, ...],
        given_kwargs: dict[str, Any],
        column_values: Mapping[str, list[Any]] | None,
    ) -> None:
        self._body = _statements_of(func)
        assert isinstance(func, types.FunctionType)
        self._code = func.__code__
        self._values = ColumnValues(column_values)
        self._session = _Unrun()
        self._given = _Given(self._session)
        self._replacements = Replacements(self._session)
        self.problems: list[Problem] = []
        self.seconds = 0.0
        self.result: Any = None
        self._only_eager = False  # in the later turns of a loop
        self._opaque: set[str] = set()  # traced variables without a value
        self.unseen: set[str] = set()

        bound = inspect.signature(func).bind(*args, **kwargs)
        bound.apply_defaults()
        closure = {}
        for name, cell in zip(
            self._code.co_freevars, func.__closure__ or (), strict=True
        ):
            try:
                closure[name] = cell.cell_contents
            except ValueError:
                continue
        self._eager = {**func.__globals__, **closure, **bound.arguments}
        outside = self._tables_outside({**func.__globals__, **closure})
        self._traced = self._variables(func, outside)
        bound = inspect.signature(func).bind(*given_args, **given_kwargs)
        for name, value in bound.arguments.items():
            parameter = bound.signature.parameters[name]
            stand_in = self._given.stand_in(parameter, value)
            self._traced[name] = self._replacements.of(stand_in)

    def _tables_outside(self, variables: dict[str, Any]) -> list[str]:
        """Tables that the function reads and was not given, which are noted."""
        names = [
            name
            for name in _names_read(self._code)
            if kinds.is_real_frame(variables.get(name))
            or isinstance(variables.get(name), LazyDataFrame)
        ]
        for name in names:
            err = NeedsRows(
                f"the table {name!r} is from outside the function: "
                "pass it as an argument"
            )
            err.line = _line_of(self._code, name)
            self._note(err, self._code.co_firstlineno)
        return names

    def _variables(
        self, func: types.FunctionType, outside: list[str]
    ) -> dict[str, Any]:
        """What the traced code reads, with stand-ins for ``pd`` and ``np``."""
        variables = {k: v for k, v in func.__globals__.items() if k not in outside}
        cells = tuple(
            types.CellType() if name in outside else cell
            for name, cell in zip(
                self._code.co_freevars, func.__closure__ or (), strict=True
            )
        )
        code, defaults = self._code, func.__defaults__
        copy = types.FunctionType(
            code, variables, func.__name__, defaults, cells or None
        )
        copy.__kwdefaults__ = func.__kwdefaults__
        copy.__module__ = func.__module__
        try:
            made = self._replacements.of(copy)
        except NeedsRows as err:  # (of a function that this one calls)
            raise _NoSteps(
                "the lines of the function itself were not looked at"
            ) from err
        out = dict(made.__globals__)
        for name, cell in zip(code.co_freevars, made.__closure__ or (), strict=True):
            try:
                out[name] = cell.cell_contents
            except ValueError:
                continue
        bound = inspect.signature(made).bind_partial()
        bound.apply_defaults()
        out.update(bound.arguments)
        for name in outside:
            value = self._eager[name]
            if isinstance(value, LazyDataFrame):
                value = self._eager[name] = value.collect()
            out[name] = self._stand_in(name, value, ())
        return out

    def run(self) -> None:
        token, values = UNRUN.set(True), COLUMN_VALUES.set(self._values)
        try:
            self._block(self._body)
            self._check_result(self._body[-1].end_lineno or 0)
        except _Returned:
            pass
        finally:
            UNRUN.reset(token)
            COLUMN_VALUES.reset(values)

    # --- one statement after the other ---

    def _block(self, body: list[ast.stmt]) -> None:
        for statement in body:
            self._statement(statement)

    def _statement(self, node: ast.stmt) -> None:
        if type(node) in _LEAVES:
            if isinstance(node, ast.Return):
                value = node.value or ast.Constant(None)
                self._step(_assign(_RESULT, value, node))
                self._check_result(node.lineno)
            raise _LEAVES[type(node)]
        if isinstance(node, ast.If):
            self._block(node.body if self._test(node.test, node) else node.orelse)
        elif isinstance(node, ast.While):
            self._loop(node, iter(lambda: self._test(node.test, node), False))
        elif isinstance(node, ast.For):
            self._for(node)
        else:
            self._step(node)

    def _loop(self, node: ast.While | ast.For, turns: Iterable[object]) -> None:
        for _ in turns:
            try:
                self._block(node.body)
            except _Broken:
                return
            except _Continued:
                continue
        self._block(node.orelse)

    def _for(self, node: ast.For) -> None:
        eager = list(self._run(node.iter, self._eager))
        traced = None
        if self._may_trace(node.iter):
            try:
                with noted_refusals():
                    traced = list(self._run(node.iter, self._traced))
                if len(traced) != len(eager):
                    raise NeedsRows("the loop goes through something else when planned")
            except BaseException as err:
                traced = None
                self._refused(err, node)
        read = _names_in(node.iter)
        before = self._only_eager

        def turns() -> Iterable[None]:
            for i, item in enumerate(eager):
                self._eager[_ITEM] = item
                if traced is not None:
                    self._traced[_ITEM] = traced[i]
                elif i < _TURNS:
                    self._traced[_ITEM] = self._item(item, read)
                else:
                    self._only_eager = True
                target = ast.Name(_ITEM, ast.Load())
                step = ast.Assign([node.target], target)
                self._step(ast.copy_location(step, node))
                yield

        try:
            self._loop(node, turns())
        finally:
            if self._only_eager and not before:
                self._only_eager = False
                self._take_over(node)

    def _test(self, test: ast.expr, node: ast.stmt) -> bool:
        """What a condition is in eager pandas, which decides."""
        eager = bool(self._run(test, self._eager))
        if self._may_trace(test):
            try:
                with noted_refusals():
                    traced = bool(self._run(test, self._traced))
                if traced is not eager:
                    raise NeedsRows("the condition is another one when it is planned")
            except BaseException as err:
                self._refused(err, node)
                self._take_over(test)
        else:
            self._take_over(test)
        return eager

    def _step(self, node: ast.stmt) -> None:
        self._run(node, self._eager)
        if self._may_trace(node):
            try:
                with noted_refusals():
                    self._run(node, self._traced)
                self._opaque -= _stored_in(node)
                return
            except BaseException as err:
                self._refused(err, node)
        self._take_over(node)

    def _run(self, node: ast.stmt | ast.expr, variables: dict[str, Any]) -> Any:
        tree: ast.Expression | ast.Module
        if isinstance(node, ast.expr):
            mode, tree = "eval", ast.Expression(node)
        else:
            mode, tree = "exec", ast.Module([node], [])
        flags = self._code.co_flags & _FUTURE
        code = compile(
            ast.fix_missing_locations(tree),
            self._code.co_filename,
            mode,
            flags=flags,
            dont_inherit=True,
        )
        if variables is self._traced:
            with contextlib.redirect_stdout(io.StringIO()):  # it is shown once
                return eval(code, variables)
        token, start = UNRUN.set(False), time.perf_counter()
        try:
            return eval(code, variables)
        finally:
            self.seconds += time.perf_counter() - start
            UNRUN.reset(token)

    def _may_trace(self, node: ast.AST) -> bool:
        if self._only_eager:
            return False
        opaque = self._opaque & _names_in(node)
        if opaque and not self._only_eager:
            self.unseen |= opaque
        return not opaque

    def _refused(self, err: BaseException, node: ast.stmt) -> None:
        if isinstance(err, (KeyboardInterrupt, SystemExit)):
            raise err
        self._note(err, node.lineno, isinstance(node, ast.Expr) and _only_shows(node))

    def _note(self, err: BaseException, line: int, shown: bool = False) -> None:
        """``shown``: of a statement that has a value, which nothing uses."""
        problem = _problem_of(err, self._code.co_filename, line)
        if shown:
            problem = replace(problem, fix="leave it out: nothing uses its value")
        if problem not in self.problems:
            self.problems.append(problem)

    def _check_result(self, line: int) -> None:
        self.result = self._eager.get(_RESULT)
        if _RESULT in self._opaque:
            return
        try:
            _queries_of(self._traced.get(_RESULT))
        except (NeedsRows, Unsupported) as err:
            self._note(err, line)

    # --- what eager pandas made, for the traced code ---

    def _take_over(self, node: ast.AST) -> None:
        """The variables that ``node`` writes to, as eager pandas has them."""
        if self._only_eager:
            return
        beside = _names_in(node)
        for target in _targets_in(node):
            name = _base_of(target)
            if name is None or name not in self._eager:
                continue
            if not self._write_column(target, name):
                self._set(name, self._eager[name], beside)

    def _set(self, name: str, value: Any, beside: set[str]) -> None:
        self._opaque.discard(name)
        try:
            self._traced[name] = self._stand_in(name, value, beside)
        except (NeedsRows, Exception):
            self._opaque.add(name)

    def _write_column(self, target: ast.AST, name: str) -> bool:
        """``df["x"] = ...``: the column alone, and ``df`` keeps its rows."""
        frame, eager = self._traced.get(name), self._eager[name]
        if not (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Name)
            and isinstance(target.slice, ast.Constant)
            and isinstance(frame, CaptureFrame)
            and name not in self._opaque
        ):
            return False
        label = target.slice.value
        try:
            rows, columns = frame._plan()
            values = eager[label]
            check_type(values.dtype)
            frame._columns = {**columns, label: rows.attach(str(label), values)}
        except (NeedsRows, Exception):
            return False
        frame._eager = None
        return True

    def _item(self, value: Any, beside: set[str]) -> Any:
        """What a loop goes through: the key of a group is a fixed value."""
        if type(value) is tuple:
            return tuple(self._item(part, beside) for part in value)
        if isinstance(value, (pd.DataFrame, pd.Series)):
            return self._stand_in(_ITEM, value, beside)
        return value

    def _stand_in(self, name: str, value: Any, beside: Iterable[str]) -> Any:
        if isinstance(value, (pd.DataFrame, pd.Series)):
            return self._table(name, value, beside)
        if type(value) in (list, tuple):
            return type(value)(self._item(part, set(beside)) for part in value)
        if type(value) is dict:
            return {k: self._item(part, set(beside)) for k, part in value.items()}
        if value is None or not is_scalar(value):
            if value is None or isinstance(value, _PLAIN):
                return value
            raise NeedsRows("a value that no plan has")
        # a total, which only the rows can tell
        one = self._given._table(name, pd.DataFrame({"value": [value]}))
        return one["value"].max()

    def _table(
        self, name: str, value: pd.DataFrame | pd.Series, beside: Iterable[str]
    ) -> Any:
        frame = value.to_frame("value") if isinstance(value, pd.Series) else value
        labels = frame.index
        for dtype in frame.dtypes:
            check_type(dtype)
        made: CaptureFrame | None = None
        for other in beside:
            there, proxy = self._eager.get(other), self._traced.get(other)
            if (
                isinstance(there, (pd.DataFrame, pd.Series))
                and isinstance(proxy, (CaptureFrame, CaptureSeries))
                and other not in self._opaque
                and there.index.equals(labels)
            ):
                rows = proxy._plan()[0]
                columns = {
                    label: rows.attach(str(label), frame.iloc[:, i])
                    for i, label in enumerate(frame.columns)
                }
                made = CaptureFrame(self._session, rows, columns)
                break
        if made is None:
            # (the names in a table of a query are texts)
            plain = frame.set_axis([str(label) for label in frame.columns], axis=1)
            if row_numbers(labels):
                made = self._given._table(name, plain)
            else:
                levels = [
                    f"level_{i}" if label is None else str(label)
                    for i, label in enumerate(labels.names)
                ]
                plain = plain.rename_axis(levels).reset_index()
                by = levels if len(levels) > 1 else levels[0]
                made = self._given._table(name, plain).set_index(by)
            rows, planned = made._plan()
            columns = dict(zip(frame.columns, planned.values(), strict=True))
            made = CaptureFrame(self._session, rows, columns)
        if isinstance(value, pd.Series):
            label = value.name if isinstance(value.name, str) else None
            return made["value"].rename(label)
        return made


_PLAIN = (type, types.FunctionType, types.ModuleType, np.dtype)
_FEATURES = importlib.import_module("__future__")
# the flags of ``from __future__ import ...`` that a function was compiled with
_FUTURE = sum(
    {getattr(_FEATURES, name).compiler_flag for name in _FEATURES.all_feature_names}
    - {_FEATURES.nested_scopes.compiler_flag}
)


def _statements_of(func: Callable[..., Any]) -> list[ast.stmt]:
    """The statements of a function, with the numbers of their lines in its file."""
    if not isinstance(func, types.FunctionType) or hasattr(func, "__wrapped__"):
        raise _NoSteps("it is no plain function, so capture stopped at the first line")
    try:
        lines, first = inspect.getsourcelines(func)
        tree = ast.parse(textwrap.dedent("".join(lines)))
    except (OSError, TypeError, SyntaxError):
        raise _NoSteps("its source is not at hand, so capture stopped there") from None
    made = tree.body[0]
    if not isinstance(made, ast.FunctionDef):
        raise _NoSteps("it is no plain function, so capture stopped at the first line")
    ast.increment_lineno(made, max(first, 1) - 1)
    for node in ast.walk(made):
        whole = isinstance(node, (ast.Try, ast.TryStar, ast.With, ast.Match))
        if isinstance(node, (ast.Nonlocal, ast.Global, ast.Yield, ast.YieldFrom)) or (
            whole and any(type(part) in _LEAVES for part in ast.walk(node))
        ):
            raise _NoSteps(
                f"line {getattr(node, 'lineno', 0)} cannot run alone, "
                "so capture stopped at the first line"
            )
    return made.body


def _assign(name: str, value: ast.expr, node: ast.stmt) -> ast.stmt:
    return ast.copy_location(ast.Assign([ast.Name(name, ast.Store())], value), node)


def _names_in(node: ast.AST) -> set[str]:
    return {part.id for part in ast.walk(node) if isinstance(part, ast.Name)}


def _stored_in(node: ast.AST) -> set[str]:
    return {
        part.id
        for part in ast.walk(node)
        if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store)
    }


def _targets_in(node: ast.AST) -> list[ast.AST]:
    """What ``node`` writes to: variables, columns, and tables changed in place."""
    out: list[ast.AST] = []
    for part in ast.walk(node):
        if isinstance(getattr(part, "ctx", None), (ast.Store, ast.Del)):
            out.append(part)
        elif isinstance(part, (ast.FunctionDef, ast.ClassDef)):
            out.append(ast.Name(part.name, ast.Store()))
        elif isinstance(part, ast.Expr) and isinstance(part.value, ast.Call):
            method, options = part.value.func, part.value.keywords
            if isinstance(method, ast.Attribute) and (
                method.attr in _CHANGES or any(o.arg == "inplace" for o in options)
            ):
                out.append(method.value)
    return out


def _only_shows(node: ast.Expr) -> bool:
    """``df.describe()`` as in a notebook. What may write a file, or change something,
    is no such statement."""
    calls = [part.func for part in ast.walk(node) if isinstance(part, ast.Call)]
    methods = [c.attr for c in calls if isinstance(c, ast.Attribute)]
    return (
        not _targets_in(node)
        and not any(
            name.startswith(("to_", "write", "save", "sink")) for name in methods
        )
        and not any(isinstance(c, ast.Name) and c.id != "print" for c in calls)
    )


def _base_of(target: ast.AST) -> str | None:
    """The variable of ``df`` in ``df.loc[rows, "x"]``."""
    while isinstance(target, (ast.Subscript, ast.Attribute, ast.Starred)):
        target = target.value
    return target.id if isinstance(target, ast.Name) else None
