"""Sources of rows that are computed when a plan that reads them runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pandas import DataFrame
from pandas.lazy.frame import LazyDataFrame
from pandas.lazy.plan import DataFrameSource

if TYPE_CHECKING:
    from pandas.lazy.optimize.cardinality import ColumnStats
    from pandas.lazy.types import Schema


class RowsWhenRun:
    """Rows that are computed when they are read, once in each run of a plan."""

    name: str
    _rows: DataFrame | None = None

    def rows(self) -> DataFrame:
        if self._rows is None:
            self._rows = self._run()
        return self._rows

    @property
    def has_run(self) -> bool:
        return self._rows is not None

    def forget(self) -> None:
        self._rows = None

    def _run(self) -> DataFrame:
        raise NotImplementedError


def collected(frame: LazyDataFrame) -> DataFrame:
    # (a plan of its own each time: an optimized one holds for the rows it read)
    rows = LazyDataFrame(frame._plan, frame.schema).collect()
    assert isinstance(rows, DataFrame)
    return rows


class SourceWhenRun(DataFrameSource):
    """Rows that are computed when a plan that reads them runs, such as those of a
    recursive query."""

    def __init__(self, computed: RowsWhenRun, schema: Schema) -> None:
        self.computed = computed
        # (named, so that no pass looks at the rows for them)
        self.columns = tuple(schema.names)
        self._cached_schema = None
        self._stats_cache = {}
        self._frame_schema = [schema]
        self._read_from = schema

    @property
    def df(self) -> DataFrame:  # type: ignore[override]
        return self.computed.rows()

    def frame(self) -> DataFrame:
        rows = super().frame()
        # (the first rows of a table are read without an optimization before)
        self.computed.forget()
        return rows

    def refresh_schema_cache(self, seen: dict[int, bool] | None = None) -> bool:
        # before each optimization: the tables it reads may have changed since
        self.computed.forget()
        self._stats_cache.clear()
        return False

    def invalidate_schema_cache(self) -> None:
        self.refresh_schema_cache()

    def _estimate_row_count_impl(self) -> int | None:
        return len(self.df) if self.computed.has_run else None

    def column_statistics(self, name: str) -> ColumnStats | None:
        return super().column_statistics(name) if self.computed.has_run else None

    def __repr__(self) -> str:
        columns = list(self.columns or ())
        return f"SourceWhenRun({self.computed.name!r}, columns={columns})"
