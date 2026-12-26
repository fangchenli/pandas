"""
Reading a function of the user before it is called with stand-ins.

Eager pandas calls a function given to a group-by once for each group. A trace
calls it once for each way through its branches, so it may not change anything
that is seen outside of it, nor ask for something that is new each time. It is
copied with the names it uses replaced: ``len`` and ``float`` insist on real
numbers, so they become functions that know the stand-ins, and a list or a dict
from outside can no longer be changed.
"""

from __future__ import annotations

import builtins
import dis
import functools
import types
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np

from pandas import (
    NaT,
    Timedelta,
    Timestamp,
)
from pandas.lazy.capture.unrun import (
    Unknown,
    length,
)
from pandas.lazy.capture.rows import Unsupported

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Mapping,
    )

_BUILTINS = {
    *("abs", "all", "any", "bool", "dict", "enumerate", "getattr", "hasattr"),
    *("list", "max", "min", "range", "reversed", "round", "set", "slice"),
    *("sorted", "str", "sum", "tuple", "type", "zip"),
    *("Exception", "ValueError", "TypeError", "KeyError", "ZeroDivisionError"),
    *("AttributeError", "IndexError"),
}
_REFUSED = {
    *("STORE_GLOBAL", "STORE_ATTR", "STORE_NAME", "STORE_SLICE"),
    *("DELETE_GLOBAL", "DELETE_ATTR", "DELETE_NAME", "DELETE_SUBSCR"),
    *("IMPORT_NAME", "IMPORT_FROM", "LOAD_BUILD_CLASS", "GET_AWAITABLE"),
    *("YIELD_VALUE",),
}
_MODULES = ("numpy", "pandas", "math", "datetime")
# parts of NumPy and pandas that keep a state
_STATEFUL = {"random", "set_option", "option_context", "errstate", "seterr"}


def _is_scalar(value: object) -> bool:
    return (
        value is None
        or value is NaT
        or isinstance(
            value,
            (
                *(bool, int, float, str, np.generic, Timestamp, Timedelta, slice),
                Unknown,
            ),
        )
    )


def _is_from(value: object, modules: tuple[str, ...]) -> bool:
    name = value.__name__ if isinstance(value, types.ModuleType) else None
    name = name or getattr(value, "__module__", None)
    return (
        isinstance(name, str)
        and name.partition(".")[0] in modules
        and not name.startswith(("numpy.random", "pandas.tests"))
    )


def usable(func: Any, instead: Mapping[str, Any]) -> Callable[..., object]:
    """``func``, using ``instead`` of the builtins of those names."""
    return _allowed(func, instead, frozenset(), changes=False)


def _allowed(
    value: Any, instead: Mapping[str, Any], inside: frozenset[Any], *, changes: bool
) -> Any:
    """A value from outside of a function, as the function may use it.

    ``changes``: whether the function sets items of something.
    """
    if _is_scalar(value):
        return value
    if value is length:
        value = len
    if type(value) in (tuple, list):
        return tuple(_allowed(item, instead, inside, changes=changes) for item in value)
    if type(value) in (set, frozenset):
        return frozenset(value)
    if type(value) is dict:
        return types.MappingProxyType(
            {
                key: _allowed(item, instead, inside, changes=changes)
                for key, item in value.items()
            }
        )
    if isinstance(value, types.FunctionType) and not _is_from(value, _MODULES):
        return _rebuilt(value, instead, inside)
    if type(value) is functools.partial:
        return functools.partial(
            _allowed(value.func, instead, inside, changes=changes),
            *_allowed(value.args, instead, inside, changes=changes),
            **_allowed(value.keywords, instead, inside, changes=changes),
        )
    name = getattr(value, "__name__", None)
    if isinstance(name, str) and value is getattr(builtins, name, None):
        if name in instead:
            return instead[name]
        if name in _BUILTINS:
            return value
    elif isinstance(value, np.ndarray) or name in _STATEFUL:
        pass
    elif _is_from(value, _MODULES) or (
        _is_from(type(value), ("numpy", "pandas", "datetime")) and not changes
    ):
        return value
    raise Unsupported("a function that uses something unknown from outside")


def _rebuilt(
    func: types.FunctionType, instead: Mapping[str, Any], inside: frozenset[Any]
) -> types.FunctionType:
    if func in inside:
        raise Unsupported("a function that calls itself")
    inside |= {func}
    changes = _sets_items(func.__code__)

    def allowed(value: Any) -> Any:
        return _allowed(value, instead, inside, changes=changes)

    names: dict[str, Any] = {"__builtins__": {}}
    _read(func.__code__, func.__globals__, names, instead, allowed)
    closure = []
    for cell in func.__closure__ or ():
        try:
            value = cell.cell_contents
        except ValueError as err:
            raise Unsupported("a function that uses a name set later") from err
        closure.append(types.CellType(allowed(value)))
    out = types.FunctionType(
        func.__code__,
        names,
        func.__name__,
        tuple(map(allowed, func.__defaults__ or ())),
        tuple(closure),
    )
    out.__kwdefaults__ = {
        name: allowed(value) for name, value in (func.__kwdefaults__ or {}).items()
    }
    return out


def _sets_items(code: types.CodeType) -> bool:
    return any(
        step.opname == "STORE_SUBSCR" for step in dis.get_instructions(code)
    ) or any(
        _sets_items(part) for part in code.co_consts if isinstance(part, types.CodeType)
    )


def _read(
    code: types.CodeType,
    outside: dict[str, Any],
    names: dict[str, Any],
    instead: Mapping[str, Any],
    allowed: Callable[[Any], Any],
) -> None:
    """Fill ``names`` with the global names that ``code`` uses."""
    for step in dis.get_instructions(code):
        name = step.argval
        if step.opname in _REFUSED or (
            step.opname in ("STORE_DEREF", "DELETE_DEREF") and name in code.co_freevars
        ):
            raise Unsupported("a function that may change something")
        if step.opname in ("LOAD_ATTR", "LOAD_METHOD") and name in _STATEFUL:
            raise Unsupported(f"{name} in a function of a group")
        if step.opname in ("LOAD_GLOBAL", "LOAD_NAME") and name not in names:
            if name in outside:
                names[name] = allowed(outside[name])
            elif name in instead:
                names[name] = instead[name]
            elif name in _BUILTINS:
                names[name] = getattr(builtins, name)
            else:
                raise Unsupported(f"{name} in a function of a group")
    for part in code.co_consts:
        if isinstance(part, types.CodeType):
            _read(part, outside, names, instead, allowed)
