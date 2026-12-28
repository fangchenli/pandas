"""
A result that the workers write themselves, as the Parquet files of a folder.

Each partition of the last stage is written to a file of its own, by the worker
that computes it and batch by batch, so no machine holds the whole result. The
files go to a folder ``_temporary-...`` in the target first, which scans leave
out. Only when all of them are complete are they moved to their place, and an
empty file ``_SUCCESS`` is written last. A query that fails leaves the target
as it was.

A partition decides alone which types its rows have. One can have floats where
the others have whole numbers (a division by zero), or no values of a column
at all. Partitions whose types differ are written again in types for all.
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    field,
)
from functools import reduce
from typing import TYPE_CHECKING
import uuid

from pandas.lazy import files
from pandas.lazy.threads import LazyPool

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pyarrow as pa

_DONE = "_SUCCESS"


@dataclass(frozen=True)
class Written:
    """What a partition wrote."""

    path: str
    rows: int
    seconds: float
    schema: pa.Schema


@dataclass(frozen=True)
class Output:
    """A folder of Parquet files. ``compression`` and ``row_group_size`` are
    those of ``sink_parquet``."""

    folder: str
    compression: str | None = "snappy"
    row_group_size: int = 1 << 20
    overwrite: bool = False
    # in the names of the files, so that no two results have the same ones
    run: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def begin(self) -> None:
        """Raise if there is a result already, and make the folder."""
        if not self.overwrite and (there := self._there()):
            raise FileExistsError(
                f"{self.folder} has files already, such as {files.name_of(there[0])}. "
                "overwrite=True replaces its Parquet files"
            )
        files.make_folder(self._temporary)

    @property
    def _temporary(self) -> str:
        return files.joined(self.folder, f"_temporary-{self.run}")

    def _there(self) -> list[str]:
        """The files that a scan of the folder reads."""
        return files.files_in(self.folder)

    def path(self, partition: int) -> str:
        """Where a partition is written."""
        return files.joined(self._temporary, f"{partition}.parquet")

    def commit(self, written: Sequence[Written]) -> list[str]:
        """Move the files to their place, in the order of the partitions, those
        without rows left out unless all are. Returns their paths."""
        kept = [part for part in written if part.rows] or written[:1]
        moves = {
            part.path: files.joined(self.folder, f"part-{i:05}-{self.run}.parquet")
            for i, part in enumerate(kept)
        }
        done = files.joined(self.folder, _DONE)
        # (moves take a request or more each, which mostly wait)
        with LazyPool(thread_name_prefix="lazy-output") as pool:
            if self.overwrite:
                files.delete(done)
                old = [
                    path
                    for path in self._there()
                    if files.name_of(path).endswith(".parquet")
                ]
                list(pool.map(files.delete, old))
            list(pool.map(files.move, moves.keys(), moves.values()))
        files.delete_folder(self._temporary)
        files.create(done).close()
        files.look_again()
        return list(moves.values())

    def discard(self) -> None:
        """Remove what was written."""
        files.delete_folder(self._temporary)


def common_types(schemas: Sequence[pa.Schema]) -> pa.Schema:
    """A schema with room for the values of all."""
    from pandas.lazy.parquet_sink import with_room

    return reduce(with_room, schemas)
