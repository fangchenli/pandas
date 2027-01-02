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
    field,
    replace,
)
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.dataset as ds
from pyarrow.fs import LocalFileSystem
import pyarrow.parquet as pq

from pandas.lazy.files import (
    files_at,
    insides,
    is_url,
    on_each,
)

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
    opened : dict of str to pyarrow.dataset.ParquetFileFragment
        The files that this process has read the footers of.
    """

    files: tuple[FilePiece, ...]
    schema: pa.Schema
    filesystem: pafs.FileSystem
    opened: dict[str, ds.ParquetFileFragment] = field(
        default_factory=dict, compare=False, repr=False
    )

    def __getstate__(self) -> dict[str, object]:
        # (Arrow leaves the footers out)
        return {**self.__dict__, "opened": {}}

    @property
    def num_rows(self) -> int:
        return sum(sum(piece.rows) for piece in self.files)

    def dataset(self) -> ds.Dataset:
        """The row groups as a dataset."""
        parquet = ds.ParquetFileFormat()
        if new := [p.file for p in self.files if p.file not in self.opened]:
            fragments = [parquet.make_fragment(file, self.filesystem) for file in new]
            if not isinstance(self.filesystem, LocalFileSystem):
                _read_footers(fragments)
            self.opened.update(zip(new, fragments, strict=True))
        fragments = [
            # not make_fragment(row_groups=...): pyarrow puts those in a set,
            # which can change their order
            self.opened[piece.file].subset(row_group_ids=list(piece.row_groups))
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
        fragments = self.dataset().get_fragments()
        for piece, fragment in zip(self.files, fragments, strict=True):
            yield fragment.metadata, piece.row_groups

    def only(self, files: tuple[FilePiece, ...]) -> ParquetPieces:
        """Some of these row groups."""
        return replace(self, files=files)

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
        _read_footers(list(dataset.get_fragments()))
        return dataset
    # (a directory has to be given by itself)
    source = path if paths == [path] else paths
    return ds.dataset(source, format="parquet", schema=schema)


def check_kinds_agree(dataset: ds.Dataset, path: str) -> dict[str, str]:
    """Raise if a file of ``dataset`` holds a column as another kind of type
    than the first file, whose types are the source's.

    Arrow casts such a file's column when it reads through the dataset, and
    the readers of one file do not, so a number in one file and a text or a
    time in the next gave answers that depended on the kind of query.

    Returns the columns that a later file has under a name that differs from the
    first file's only in its capitals, each with the error for a query that
    reads it: the rows of that file would read as missing.
    """
    whole = dataset.schema
    spelled = {name.lower(): name for name in whole.names}
    twice: dict[str, str] = {}
    first: ds.Fragment | None = None
    for fragment in dataset.get_fragments():
        if first is None:
            first = fragment
            continue
        schema = fragment.physical_schema
        if schema.equals(first.physical_schema):
            continue
        for column in schema:
            at = whole.get_field_index(column.name)
            if at < 0:
                ours = spelled.get(column.name.lower())
                if ours is not None and ours not in schema.names:
                    twice.setdefault(
                        ours,
                        f"The files at {path} spell a column in two ways: {ours!r} "
                        f"in {first.path} and {column.name!r} in {fragment.path}. "
                        "Read the files one by one under one spelling, for "
                        "example concat([scan(file).rename(str.lower) for file in "
                        "files])",
                    )
                continue
            ours, theirs = _kind(whole.field(at).type), _kind(column.type)
            if ours != theirs and "null" not in (ours, theirs):
                raise ValueError(
                    f"The files at {path} hold the column {column.name!r} in types "
                    f"that do not go together: {whole.field(at).type} in "
                    f"{first.path} and {column.type} in {fragment.path}. Read the "
                    "files one by one and cast the column, for example "
                    f"concat([scan(file).cast({{{column.name!r}: ...}}) "
                    "for file in files])"
                )
    return twice


def _kind(kind: pa.DataType) -> str:
    """What sort of values a type holds, whatever their width or encoding."""
    types = pa.types
    if types.is_dictionary(kind):
        return _kind(kind.value_type)
    if types.is_integer(kind):
        return "whole number"
    if types.is_floating(kind):
        return "fraction"
    if (
        types.is_string(kind)
        or types.is_large_string(kind)
        or types.is_string_view(kind)
    ):
        return "text"
    if types.is_timestamp(kind):
        return "time" if kind.tz is None else "time in a zone"
    if types.is_date(kind):
        return "date"
    if types.is_time(kind):
        return "time of day"
    if types.is_duration(kind):
        return "duration"
    if types.is_decimal(kind):
        return "decimal"
    if (
        types.is_binary(kind)
        or types.is_large_binary(kind)
        or types.is_fixed_size_binary(kind)
        or types.is_binary_view(kind)
    ):
        return "binary"
    if types.is_null(kind):
        return "null"
    return str(kind)


def _read_footers(fragments: list[ds.ParquetFileFragment]) -> None:
    """Read the footers of files in a store side by side, as whoever needs them
    asks for one after the other. The fragments keep them."""
    on_each(lambda fragment: fragment.ensure_complete_metadata(), fragments, True)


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
    for column in schema:
        if pa.types.is_string_view(column.type):
            column = column.with_type(pa.large_string())
        elif pa.types.is_binary_view(column.type):
            column = column.with_type(pa.large_binary())
        fields.append(column)
    return pa.schema(fields, metadata=schema.metadata)


def find_pieces(path: str) -> ParquetPieces:
    """Every row group of the Parquet file, directory, glob or URL ``path``,
    in the order a scan of ``path`` reads them. Known until the files change."""
    from pandas.lazy.backends.parquet_files import kept

    return kept("pieces", files_at(path), lambda: _find_pieces(path))


def _find_pieces(path: str) -> ParquetPieces:
    dataset = open_dataset(path)
    files = []
    opened = {}
    for fragment in dataset.get_fragments():
        opened[fragment.path] = fragment
        groups = fragment.row_groups
        files.append(
            FilePiece(
                fragment.path,
                tuple(group.id for group in groups),
                tuple(group.num_rows for group in groups),
            )
        )
    return ParquetPieces(tuple(files), dataset.schema, dataset.filesystem, opened)
