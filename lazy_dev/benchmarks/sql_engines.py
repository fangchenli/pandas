"""
How the comparisons run the SQL engines, in one place, so that it is fair.

DuckDB
    ``con.execute(text)`` plans a query once. ``con.sql(text)`` makes a
    relation first, which binds and plans the query, and fetching from it
    plans it again. With Parquet views each plan also reads the footers of the
    files, so ``parquet_metadata_cache`` is on: lazy pandas keeps the footers
    of files it has read, and Quixote those of its open scans.
Quixote
    ``pip install quixote-engine`` (MIT; PyPI's ``quixote`` is an unrelated web
    framework). A query may use three quarters of the engine's memory; the
    default is a quarter. All of it is refused while a result is held.
"""

from __future__ import annotations

import re
import warnings

import duckdb

try:
    import quixote

    if not hasattr(quixote, "Runtime"):
        quixote = None  # the web framework
except ImportError:
    quixote = None


def duckdb_connection(threads: int) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"SET threads = {threads}")
    con.execute("SET parquet_metadata_cache = true")
    return con


def run_duckdb(con: duckdb.DuckDBPyConnection, text: str):
    with warnings.catch_warnings():
        # DuckDB copies these rows once more than those of a relation, which
        # costs less than the second plan: the answers here are small
        warnings.filterwarnings("ignore", "Arrow output on a DB-API result")
        return con.execute(text).to_arrow_table()


def quixote_session(threads: int):
    runtime = quixote.Runtime(cpu_threads=threads)
    return quixote.Session(runtime, query_memory_limit=runtime.memory_limit * 3 // 4)


def run_quixote(session, text: str):
    # TPC-DS names some outputs AS 'order count', which Quixote wants in
    # double quotes, as the SQL standard does
    text = re.sub(r"(?i)\bas\s+'([^']*)'", r'AS "\1"', text)
    return session.execute(text).to_arrow()


def copy_options(version: str) -> str:
    """Options of DuckDB's COPY for files with V1 or V2 encodings."""
    return f"FORMAT parquet, PARQUET_VERSION {version}"
