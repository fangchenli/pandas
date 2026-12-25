"""What ``LazyDataFrame.to_query`` raises for a query it cannot write."""

from __future__ import annotations


class SQLWriteError(NotImplementedError):
    """A lazy query, or a part of one, that has no SQL (yet) with the same answer."""


class UnnamedTable(ValueError):
    """A source of the plan is none of the tables that were given."""
