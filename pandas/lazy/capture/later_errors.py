"""Steps of code that is not run which can fail when the query runs.

The error comes after the code has returned. So it names the line that made the step,
and such a step cannot be in a ``try`` that waits for the error.
"""

from __future__ import annotations

from dataclasses import replace
import dis
import functools
import sys
from typing import TYPE_CHECKING

from pandas.lazy.capture.lines import (
    in_pandas,
    shown_line,
)
from pandas.lazy.capture.unrun import NeedsRows
from pandas.lazy.expr import Expr
from pandas.lazy.ir import Cast

if TYPE_CHECKING:
    from types import CodeType

    from pandas._typing import Dtype


def cast_here(expr: Expr, dtype: Dtype, what: str) -> Expr:
    """``expr.cast(dtype)``, made by the line of the caller, where it is ``what``."""
    line = ""
    frame = sys._getframe(1)
    while frame.f_back is not None:
        code = frame.f_code
        if not in_pandas(code.co_filename):
            line = line or shown_line(code.co_filename, frame.f_lineno)
            if any(first <= frame.f_lasti < end for first, end in _tried(code)):
                raise NeedsRows(
                    f"``{what}`` in a ``try``: an error would come when the query "
                    "runs, too late for its ``except``"
                )
        elif code.co_name in ("capture", "_run"):  # (``_run`` is that of ``check``)
            break  # what called this is not the code
        frame = frame.f_back
    made = expr.cast(dtype)._ir
    assert isinstance(made, Cast)
    return Expr(replace(made, line=line))


@functools.cache
def _tried(code: CodeType) -> list[tuple[int, int]]:
    """The instructions of ``code``, from and to, whose errors an ``except`` gets."""
    steps = [*dis.get_instructions(code)]
    at = {step.offset: i for i, step in enumerate(steps)}
    found = []
    for entry in dis.Bytecode(code).exception_entries:  # type: ignore[attr-defined]
        handler = [step.opname for step in steps[at[entry.target] :]]
        if handler[:1] != ["PUSH_EXC_INFO"]:
            continue  # of the handler itself
        if "RERAISE" in handler:
            tests = handler[: handler.index("RERAISE")]
        else:
            tests = handler
        # (``with`` and ``finally`` raise it again; ``except:`` forgets it at once)
        if handler[1:2] == ["POP_TOP"] or {"CHECK_EXC_MATCH", "CHECK_EG_MATCH"} & {
            *tests
        }:
            found.append((entry.start, entry.end))
    return found
