"""Names for the columns the engine adds for its own bookkeeping.

An operator that puts a helper column beside user columns (a row number
to restore group order, a partial sum, a sort key) must not take a name
that is in use: column labels are the user's, and ``"__first_row__"`` is
as valid a label as any. ``fresh_name`` gives a name that is free.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import (
        Container,
        Iterable,
    )


def fresh_name(base: str, taken: Container[str]) -> str:
    """``base``, or ``base`` with a number appended, whichever is first not
    in ``taken``."""
    if base not in taken:
        return base
    i = 1
    while f"{base}{i}" in taken:
        i += 1
    return f"{base}{i}"


def fresh_names(bases: Iterable[str], taken: Iterable[str]) -> list[str]:
    """A free name for each of ``bases``, also distinct from one another."""
    used = set(taken)
    out = []
    for base in bases:
        name = fresh_name(base, used)
        used.add(name)
        out.append(name)
    return out
