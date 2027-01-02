"""Copies of functions, in which ``pd`` and ``np`` are stand-ins."""

from __future__ import annotations

import builtins
import dis
import functools
import sys
import types
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

import pandas as pd
from pandas.lazy.capture import kinds
from pandas.lazy.capture.unrun import (
    NeedsRows,
    length,
)
from pandas.lazy.capture.unrun_numpy import UnrunNumpy
from pandas.lazy.frame import LazyDataFrame

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from pandas.lazy.capture.session import Session

# packages whose functions are called as they are
_LEFT_ALONE = {*sys.stdlib_module_names, "numpy", "pandas", "pyarrow"} - {"__main__"}


class Replacements:
    """What takes the place of functions, modules and lists of them.

    A function is copied, and so is each function that it may call, in whichever
    module: those it reads by their names, those in lists and dicts, and those that
    it has from the function it was made in. Nothing that the caller has changes.
    """

    def __init__(self, session: Session) -> None:
        # by the id of what they replace, with that, so that no other gets its id
        self._known: dict[int, tuple[Any, Any]] = {
            id(pd): (pd, session.pandas),
            id(np): (np, UnrunNumpy()),
        }
        # the variables of each module, by the id of its own ones
        self._variables: dict[int, dict[str, Any]] = {}

    def of(self, value: Any, name: str = "") -> Any:
        """What takes the place of ``value``, or itself. ``name`` is what the code
        calls it, if it is none of the arguments."""
        if id(value) in self._known:
            return self._known[id(value)][1]
        for module in (pd, np):  # as after ``from pandas import concat``
            name_there = getattr(value, "__name__", None)
            if type(name_there) is str and vars(module).get(name_there) is value:
                return self._keep(value, getattr(self.of(module), name_there))
        if isinstance(value, types.FunctionType):
            return value if _is_left_alone(value.__module__) else self._copied(value)
        if isinstance(value, types.MethodType):
            return types.MethodType(self.of(value.__func__), value.__self__)
        if type(value) is functools.partial:
            func = self.of(value.func)
            return functools.partial(func, *value.args, **value.keywords)
        if isinstance(value, types.ModuleType):
            if _is_left_alone(value.__name__):
                return value
            return self._keep(value, _Module(value, self))
        if name and (kinds.is_real_frame(value) or isinstance(value, LazyDataFrame)):
            raise NeedsRows(
                f"the table {name!r} is from outside the function: "
                "pass it as an argument"
            )
        if type(value) in (list, tuple, dict):
            return self._container(value, name)
        return value

    def _keep(self, value: Any, new: Any) -> Any:
        self._known[id(value)] = value, new
        return new

    def _container(self, value: Any, name: str) -> Any:
        self._keep(value, value)  # (it may be in itself)
        new: Any
        if type(value) is dict:
            new = {key: self.of(item, name) for key, item in value.items()}
            same = all(new[key] is value[key] for key in value)
        else:
            new = type(value)(self.of(item, name) for item in value)
            same = all(a is b for a, b in zip(new, value, strict=True))
        return self._keep(value, value if same else new)

    def _copied(self, func: types.FunctionType) -> types.FunctionType:
        old = func.__globals__
        if id(old) not in self._variables:
            own = {**vars(builtins), "__import__": self._imported}
            self._variables[id(old)] = {"len": length, **old, "__builtins__": own}
        variables = self._variables[id(old)]
        cells = [types.CellType() for _ in func.__closure__ or ()]
        out = types.FunctionType(
            func.__code__, variables, func.__name__, None, tuple(cells) or None
        )
        self._keep(func, out)  # before what it reads: it may call itself
        out.__defaults__ = self.of(func.__defaults__)
        out.__kwdefaults__ = self.of(func.__kwdefaults__)
        for name in _names_read(func.__code__):
            if name in old and variables[name] is old[name]:
                variables[name] = self._read_by(func, name, old[name])
        names = func.__code__.co_freevars
        for name, new, cell in zip(names, cells, func.__closure__ or (), strict=True):
            try:
                value = cell.cell_contents
            except ValueError:  # not filled in
                continue
            new.cell_contents = self._read_by(func, name, value)
        return out

    def _imported(self, *args: Any, **kwargs: Any) -> Any:
        """``import pandas as pd`` in the function itself."""
        return self.of(builtins.__import__(*args, **kwargs))

    def _read_by(self, func: types.FunctionType, name: str, value: Any) -> Any:
        try:
            return self.of(value, name)
        except NeedsRows as err:
            err.line = err.line or _line_of(func.__code__, name)
            raise


class _Module:
    """A module of the caller, such as ``helpers``, with the copies of its functions."""

    def __init__(self, module: types.ModuleType, replacements: Replacements) -> None:
        self.__module = module
        self.__replacements = replacements

    def __getattr__(self, name: str) -> Any:
        return self.__replacements.of(getattr(self.__module, name), name)


def _is_left_alone(module: str | None) -> bool:
    module = module or "builtins"
    if module.startswith("pandas.tests."):
        return False
    return module.partition(".")[0] in _LEFT_ALONE


def _reads(code: types.CodeType) -> Iterator[tuple[str, tuple[str, int]]]:
    """The names of variables of the module, and of the function that one was made
    in, which the code and the functions in it read, and the line of each."""
    for step in dis.get_instructions(code):
        if step.opname in ("LOAD_GLOBAL", "LOAD_NAME", "LOAD_DEREF"):
            line = (step.positions and step.positions.lineno) or code.co_firstlineno
            yield step.argval, (code.co_filename, line)
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType):
            yield from _reads(constant)


def _names_read(code: types.CodeType) -> list[str]:
    return [*dict.fromkeys(name for name, _ in _reads(code))]


def _line_of(code: types.CodeType, name: str) -> tuple[str, int]:
    here = code.co_filename, code.co_firstlineno
    return next((line for read, line in _reads(code) if read == name), here)
