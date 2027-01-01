"""The rows that tasks leave for each other."""

from __future__ import annotations

from dataclasses import (
    dataclass,
    field,
)
from typing import (
    TYPE_CHECKING,
    Protocol,
    TypeAlias,
)

import numpy as np

from pandas.lazy.distributed.positions import (
    Rows,
    first_position,
    position_names,
)
from pandas.lazy.plan import DataFrameSource

if TYPE_CHECKING:
    from pandas import DataFrame
    from pandas.lazy.distributed.packed import Packing
    from pandas.lazy.distributed.plan import Exchange
    from pandas.lazy.distributed.summary import Received

    Value: TypeAlias = "Stored | Cut | Received | np.ndarray"


@dataclass(frozen=True)
class Cut:
    """In place of a partition's rows, when they are stored apart for each
    partition that a hash of ``keys`` sends them to.

    ``numbered`` is True when the row positions were added for it.
    """

    keys: tuple[str, ...]
    with_positions: bool
    numbered: bool

    def serves(self, exchange: Exchange) -> bool:
        return (
            exchange.kind == "hash"
            and self.keys == exchange.keys
            and self.with_positions >= exchange.with_positions
        )


@dataclass(frozen=True)
class Stored:
    """A partition's rows, and the columns that are row positions. Those on
    the way to another partition can be packed (``packed.py``)."""

    frame: DataFrame
    positions: tuple[str, ...] = ()
    packing: Packing = field(default_factory=dict)

    def rows(self) -> Rows:
        assert not self.packing
        return Rows(DataFrameSource(self.frame), self.positions)


class Store(Protocol):
    """Where rows are between tasks, by name."""

    def put(self, name: str, value: Value) -> None: ...

    def get(self, name: str) -> Value: ...

    def drop(self, prefix: str) -> None:
        """Free all whose name starts like that. Nothing reads them any more."""


def cut_as(exchange: Exchange, unnumbered: bool = False) -> Cut:
    positions = exchange.with_positions
    return Cut(exchange.keys, positions, positions and unnumbered)


def numbered(sent: Stored, partition: int) -> Stored:
    """A partition of consecutive rows with a position for each row."""
    if sent.positions:
        return sent
    (name,) = names = position_names(1)
    numbers = first_position(partition) + np.arange(len(sent.frame))
    return Stored(sent.frame.assign(**{name: numbers}), names)
