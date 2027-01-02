"""Where the rows of a step's output are, and which rows share a worker."""

from __future__ import annotations

from dataclasses import (
    dataclass,
    replace,
)
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pandas.lazy.plan import Join


@dataclass(frozen=True)
class Apart:
    """No value of ``columns``, which are equal in every row, is on two workers, and
    none is missing: a worker has the values from one of ``cuts`` up to the next one.
    Two inputs with the same cuts have equal values on the same worker."""

    columns: frozenset[str]
    cuts: tuple[object, ...]

    def named(self, renames: list[tuple[str, str]]) -> Apart | None:
        """This for renamed columns, None when there are none of them."""
        names = frozenset(name for column, name in renames if column in self.columns)
        return replace(self, columns=names) if names else None


@dataclass(frozen=True)
class Placement:
    """Where the rows of a step's output are.

    Parameters
    ----------
    split : bool
        False when they are all on one worker.
    keys : tuple of frozenset of str
        Columns whose hash decides a row's worker, in the order they were
        hashed; empty when no hash does. The columns of one entry hold equal
        values in every row (both keys of an inner join), so any of them
        names it. Every hash exchange of a query makes the same number of
        partitions and hashes values that compare equal to the same number
        whatever their dtype, so two inputs placed by matching keys are
        placed alike.
    in_order : bool
        True when each partition is a run of consecutive rows.
    apart : Apart, optional
        What is known of partitions of a file in the order of a key
        (``file_parts.py``). No exchange puts other rows there.
    """

    split: bool
    keys: tuple[frozenset[str], ...] = ()
    in_order: bool = True
    apart: Apart | None = None


ONE_WORKER = Placement(split=False)


def placed_within(placement: Placement, columns: Iterable[str]) -> bool:
    """True if rows with equal values in all of ``columns`` share a worker."""
    columns = set(columns)
    if placement.apart is not None and placement.apart.columns & columns:
        return True
    return bool(placement.keys) and all(entry & columns for entry in placement.keys)


def renamed(placement: Placement, renames: list[tuple[str, str]]) -> Placement:
    """``placement`` of an output that has only the renamed input columns.
    Without one of its keys the rows are where they were, but no column says
    where."""
    keys = tuple(
        frozenset(name for column, name in renames if column in entry)
        for entry in placement.keys
    )
    apart = placement.apart and placement.apart.named(renames)
    return replace(placement, keys=keys if all(keys) else (), apart=apart)


def cut_alike(left: Placement, right: Placement, pairs: list[tuple[str, str]]) -> bool:
    """True if both inputs are parts of sorted files, cut at the same values of a pair
    of keys."""
    return (
        left.apart is not None
        and right.apart is not None
        and left.apart.cuts == right.apart.cuts
        and any(a in left.apart.columns and b in right.apart.columns for a, b in pairs)
    )


def placed_alike(
    left: Placement, right: Placement, pairs: list[tuple[str, str]]
) -> bool:
    """True if the rows of both inputs that match are on the same worker."""
    return cut_alike(left, right, pairs) or (
        bool(left.keys)
        and len(left.keys) == len(right.keys)
        and all(
            any(a in left_entry and b in right_entry for a, b in pairs)
            for left_entry, right_entry in zip(left.keys, right.keys, strict=True)
        )
    )


def matching_keys(placed: Placement, pairs: list[tuple[str, str]]) -> list[str]:
    """The other input's keys that put its rows where ``placed`` has the
    matching ones; empty when ``placed`` is not by keys of the join."""
    keys = []
    for entry in placed.keys:
        other = next((theirs for ours, theirs in pairs if ours in entry), None)
        if other is None:
            return []
        keys.append(other)
    return keys


def join_placement(
    node: Join,
    left: Placement,
    right: Placement,
    pairs: list[tuple[str, str]],
) -> Placement:
    """Where a join leaves its rows, by the names of its output. An input
    that is not split was sent to every worker."""
    left_broadcast, right_broadcast = not left.split, not right.split
    stays = right if left_broadcast else left
    # rows come in the left input's order (the right one's for how="right")
    ordered_by = right_broadcast if node.how != "right" else left_broadcast
    in_order = ordered_by and stays.in_order

    left_names, right_names = _output_names(node)
    if cut_alike(left, right, pairs):
        # each worker has a run of the rows of both inputs
        if node.how == "right":
            kept, new = right, {**right_names, **{on: on for on in node.on or ()}}
        elif node.how == "outer":
            return Placement(True, in_order=False)
        else:
            kept, new = left, left_names
        assert kept.apart is not None
        apart = kept.apart.named(list(new.items()))
        return Placement(True, in_order=kept.in_order, apart=apart)
    # the columns that hold a row's key value: not those of an input whose
    # rows can be missing from a result row
    from_left = node.how in ("inner", "left", "semi", "anti", "cross")
    from_right = node.how in ("inner", "right", "cross")
    keys = []
    for i, entry in enumerate(stays.keys):
        names = set()
        ours = set() if left_broadcast else set(entry)
        theirs = set(entry) if left_broadcast else set()
        if not (left_broadcast or right_broadcast):
            theirs |= right.keys[i]
        if node.how == "inner":
            ours |= {a for a, b in pairs if b in theirs}
            theirs |= {b for a, b in pairs if a in ours}
        if from_left:
            names |= {left_names[name] for name in ours if name in left_names}
        if from_right:
            names |= {right_names[name] for name in theirs if name in right_names}
        # the one column of an ``on`` key has the value of whichever input
        # has the row
        merged = set(node.on or ())
        if from_right:
            names |= theirs & merged
        elif node.how == "outer":
            names |= ours & theirs & merged
        keys.append(frozenset(names))
    apart = None
    if stays.apart is not None and (from_right if left_broadcast else from_left):
        kept_names = right_names if left_broadcast else left_names
        apart = stays.apart.named(list(kept_names.items()))
    return Placement(True, tuple(keys) if all(keys) else (), in_order, apart)


def _output_names(node: Join) -> tuple[dict[str, str], dict[str, str]]:
    """Each input's columns to their names in the result."""
    left = node.left.resolve_schema().names
    if node.how in ("semi", "anti"):
        return {name: name for name in left}, {}
    right = node.right.resolve_schema().names
    merged = set(node.on or ())
    overlap = (set(left) & set(right)) - merged
    return (
        {n: n + node.suffix[0] if n in overlap else n for n in left},
        {
            n: n + node.suffix[1] if n in overlap else n
            for n in right
            if n not in merged
        },
    )
