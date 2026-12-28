"""
Some row groups of a Parquet source, named one by one.

A scan usually names its data by a path, and every scan of that path reads
all of it. ``ParquetPieces`` names the files and row groups instead, so that
a scan can read a part of a source and several scans can read it between
them. It carries what the whole source decides for each part (the Arrow
schema, which the first file sets) and what a reader needs to open the files.
"""

from __future__ import annotations

from dataclasses import (
    dataclass,
    replace,
)
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from pandas.lazy.files import (
    REQUESTS_AT_ONCE,
    files_at,
    insides,
    is_url,
)
from pandas.lazy.threads import shared_pool

if TYPE_CHECKING:
    from collections.abc import (
        Iterable,
        Iterator,
    )

    import pyarrow.fs as pafs


@dataclass(frozen=True)
class FilePiece:
    """Row groups of one file, and the rows in each of them."""

    file: str
    row_groups: tuple[int, ...]
    rows: tuple[int, ...]


@dataclass(frozen=True)
class ParquetPieces:
    """Row groups to read, in reading order.

    Parameters
    ----------
    files : tuple of FilePiece
        A file appears once, with its row groups in ascending order.
    schema : pyarrow.Schema
        The schema every file is read as: the whole source's.
    filesystem : pyarrow.fs.FileSystem
        Where the files are.
    """

    files: tuple[FilePiece, ...]
    schema: pa.Schema
    filesystem: pafs.FileSystem

    @property
    def num_rows(self) -> int:
        return sum(sum(piece.rows) for piece in self.files)

    def dataset(self) -> ds.Dataset:
        """The row groups as a dataset."""
        parquet = ds.ParquetFileFormat()
        fragments = [
            # not make_fragment(row_groups=...): pyarrow puts those in a set,
            # which can change their order
            parquet.make_fragment(piece.file, self.filesystem).subset(
                row_group_ids=list(piece.row_groups)
            )
            for piece in self.files
        ]
        return ds.FileSystemDataset(
            fragments,
            without_view_types(self.schema),
            parquet,
            filesystem=self.filesystem,
        )

    def metadata(self) -> Iterator[tuple[pq.FileMetaData, tuple[int, ...]]]:
        """Each file's footer, and which of its row groups are read."""
        for piece in self.files:
            with pq.ParquetFile(piece.file, filesystem=self.filesystem) as file:
                yield file.metadata, piece.row_groups

    def split(self, n: int) -> list[ParquetPieces]:
        """``n`` parts of about equally many rows, each a run of consecutive
        row groups. A part is empty when there are too few row groups."""
        total = max(self.num_rows, 1)
        parts: list[list[FilePiece]] = [[] for _ in range(n)]
        before = 0
        for piece in self.files:
            groups: dict[int, list[tuple[int, int]]] = {}
            for group, rows in zip(piece.row_groups, piece.rows, strict=True):
                # the part that the row group's middle row falls in
                part = min((2 * before + rows) * n // (2 * total), n - 1)
                groups.setdefault(part, []).append((group, rows))
                before += rows
            for part, members in groups.items():
                ids, counts = zip(*members, strict=True)
                parts[part].append(FilePiece(piece.file, ids, counts))
        return [replace(self, files=tuple(part)) for part in parts]


def open_dataset(path: str, schema: pa.Schema | None = None) -> ds.Dataset:
    """What is at the file, directory, glob or URL ``path``."""
    paths = files_at(path)
    if is_url(path):
        filesystem, inside = insides(paths)
        dataset = ds.dataset(
            inside, format="parquet", schema=schema, filesystem=filesystem
        )
        _read_footers(dataset)
        return dataset
    # (a directory has to be given by itself)
    source = path if paths == [path] else paths
    return ds.dataset(source, format="parquet", schema=schema)


def _read_footers(dataset: ds.Dataset) -> None:
    """Read the footers of files in a store side by side, as whoever needs them
    asks for one after the other. The dataset keeps them."""
    pool = shared_pool("lazy-requests", workers=REQUESTS_AT_ONCE)
    fragments = list(dataset.get_fragments())
    for done in [pool.submit(f.ensure_complete_metadata) for f in fragments]:
        done.result()


def has_view_types(schema: pa.Schema, names: Iterable[str] | None = None) -> bool:
    """Whether one of the columns ``names`` (all: None) of ``schema`` is a string or
    binary *view* (as tpchgen-cli 4 writes text)."""
    fields = schema if names is None else map(schema.field, names)
    return any(
        pa.types.is_string_view(field.type) or pa.types.is_binary_view(field.type)
        for field in fields
    )


def without_view_types(schema: pa.Schema) -> pa.Schema:
    """``schema`` with its view columns as large strings / binaries.

    Arrow has no take or filter kernel for ``string_view``; a dataset given
    this schema hands the columns back cast, which is also the type the
    eager reader ends at (``str``).
    """
    if not has_view_types(schema):
        return schema
    fields = []
    for field in schema:
        if pa.types.is_string_view(field.type):
            field = field.with_type(pa.large_string())
        elif pa.types.is_binary_view(field.type):
            field = field.with_type(pa.large_binary())
        fields.append(field)
    return pa.schema(fields, metadata=schema.metadata)


def find_pieces(path: str) -> ParquetPieces:
    """Every row group of the Parquet file, directory, glob or URL ``path``,
    in the order a scan of ``path`` reads them."""
    dataset = open_dataset(path)
    files = []
    for fragment in dataset.get_fragments():
        groups = fragment.row_groups
        files.append(
            FilePiece(
                fragment.path,
                tuple(group.id for group in groups),
                tuple(group.num_rows for group in groups),
            )
        )
    return ParquetPieces(tuple(files), dataset.schema, dataset.filesystem)
