#!/usr/bin/env python3
"""
Queries of public SQL test suites, run by ``pandas.lazy.sql`` and by DuckDB.

Reads files in the format of SQLite's *sqllogictest* (``.test``, ``.slt``), which
DuckDB and DataFusion use too. DuckDB runs every statement of a file; each query
is then also run on the same tables with ``pandas.lazy.sql``, and must give the
same rows. The answers written in the files are not used, since databases differ
in them (``1 / 2``).

The suites are not part of this repository. To get them::

    https://github.com/duckdb/duckdb       test/sql                    (MIT)
    https://github.com/apache/datafusion   datafusion/sqllogictest     (Apache 2.0)
    https://github.com/gregrahn/sqllogictest   test, a copy of SQLite's (public domain)

Usage::

    python lazy_dev/benchmarks/sql_suites.py DIR_OR_FILE... [--each N] [--out FILE]

``--each N`` runs at most N queries of a file, spread over it. ``--out`` gets a
line of JSON for each query that is not equal. A query that DuckDB refuses is
left out.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import (
    ProcessPoolExecutor,
    as_completed,
)
import json
from pathlib import Path
import re
import signal
import tempfile
from threading import Timer
import time
import warnings

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import sqlglot
from sqlglot import exp

import pandas as pd
from pandas.tests.lazy.sql_cases import (
    cell,
    in_any_order,
)

from pandas.lazy import (
    UnsupportedSQLError,
    scan,
    sql,
)

SECONDS = 5
SECONDS_OF_A_FILE = 30
MOST_ROWS = 300_000
STORAGES = ("arrow", "masked", "parquet")
# what a query may read beside its tables, or that is new each time
NOT_COMPARED = re.compile(
    r"\b(random|uuid|gen_random_uuid|now|current_\w+|today|nextval|currval|"
    r"duckdb_\w+|pragma_\w+|sqlite_master|information_schema|pg_\w+|version|"
    r"using\s+sample|tablesample|rowid|setseed|getvariable|txid_current)\b",
    re.IGNORECASE,
)
# settings that change what a query means
OTHER_RULES = re.compile(
    r"\b(default_null_order|default_order|default_collation|integer_division|"
    r"order_by_non_integer_literal|ieee_floating_point_ops|old_implicit_casting)\b",
    re.IGNORECASE,
)


class TooSlow(Exception):
    pass


def _stop(signum, frame):
    raise TooSlow


def blocks(lines, values=()):
    """``(kind, text)`` of the statements of a file; its loops are written out."""
    at = 0
    while at < len(lines):
        words = lines[at].split()
        if not words or words[0].startswith("#"):
            at += 1
        elif words[0] in ("loop", "foreach", "concurrentloop", "concurrentforeach"):
            depth, end = 1, at + 1
            while end < len(lines) and depth:
                first = (lines[end].split() or [""])[0]
                depth += first in ("loop", "foreach")
                depth += first in ("concurrentloop", "concurrentforeach")
                depth -= first == "endloop"
                end += 1
            if words[0].endswith("loop"):
                turns = map(str, range(int(words[2]), int(words[3])))
            else:
                turns = words[2:]
            for turn in list(turns)[:3]:
                name = "${" + words[1] + "}"
                yield from blocks(
                    [line.replace(name, turn) for line in lines[at + 1 : end - 1]]
                )
            at = end
        elif words[0] in ("statement", "query"):
            start = at = at + 1
            while at < len(lines) and lines[at].strip() and lines[at] != "----":
                at += 1
            yield words[0], "\n".join(lines[start:at])
            while at < len(lines) and lines[at].strip():
                at += 1
        elif words[0] == "halt":
            return
        else:
            at += 1


class Tables:
    """The tables of a DuckDB connection as the lazy engine reads them."""

    def __init__(self, con, directory, turn):
        self.con, self.directory, self.turn = con, directory, turn
        self.known = {}

    def forget(self):
        self.known.clear()

    def of(self, tree):
        """Those that a query names."""
        inside = {cte.alias.lower() for cte in tree.find_all(exp.CTE)}
        result = {}
        for node in tree.find_all(exp.Table):
            name = f"{node.db}.{node.name}" if node.db else node.name
            if node.name and name.lower() not in inside and name not in result:
                table = self.get(name)
                if table is not None:
                    result[name] = table
        return result

    def get(self, name):
        if name not in self.known:
            try:
                written = ".".join(f'"{part}"' for part in name.split("."))
                size = self.con.execute(f"SELECT count(*) FROM {written}").fetchone()[0]
                described = self.con.execute(f"DESCRIBE {written}").fetchall()
            except duckdb.Error:
                return None
            if size > MOST_ROWS:
                raise TooSlow
            parts = ", ".join(
                f'"{label}"::DOUBLE AS "{label}"'
                if kind.startswith("DECIMAL") or kind.endswith("HUGEINT")
                else f'"{label}"'
                for label, kind, *_ in described
            )
            data = self.con.execute(f"SELECT {parts} FROM {written}")
            self.known[name] = self.stored(data.to_arrow_table())
        return self.known[name]

    def stored(self, data):
        storage = STORAGES[(self.turn + len(self.known)) % len(STORAGES)]
        if storage == "parquet":
            path = self.directory / f"{len(list(self.directory.iterdir()))}.parquet"
            pq.write_table(data, path)
            return scan(path)
        if storage == "arrow":
            return data.to_pandas(types_mapper=pd.ArrowDtype)
        masked = {
            pa.string(): pd.StringDtype(),
            pa.bool_(): pd.BooleanDtype(),
            pa.float64(): pd.Float64Dtype(),
            pa.float32(): pd.Float32Dtype(),
        }
        for bits in (8, 16, 32, 64):
            masked[getattr(pa, f"int{bits}")()] = getattr(pd, f"Int{bits}Dtype")()
            masked[getattr(pa, f"uint{bits}")()] = getattr(pd, f"UInt{bits}Dtype")()
        return data.to_pandas(types_mapper=masked.get)


def plain(value):
    value = cell(value)
    if value is None or isinstance(value, (bool, float, str)):
        return value
    if isinstance(value, dict):
        return str({k: plain(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)) or hasattr(value, "tolist"):
        return str([plain(item) for item in value])
    return str(value)


def compare(query, con, tables):
    """``(outcome, detail)`` of one query."""
    try:
        expected = [tuple(map(plain, row)) for row in con.execute(query).fetchall()]
    except (duckdb.Error, TooSlow, ValueError, OverflowError):
        return None
    if len(expected) > MOST_ROWS:
        return None
    try:
        tree = sqlglot.parse_one(query, read="duckdb")
    except (sqlglot.errors.SqlglotError, RecursionError):
        return "not read by sqlglot", ""
    given = tables.of(tree)
    try:
        result = sql(query, given).collect()
    except UnsupportedSQLError as err:
        return "not supported", str(err)
    except TooSlow:
        return "too slow", ""
    except Exception as err:
        return "error", f"{type(err).__name__}: {err}"
    columns = [result.iloc[:, i].astype(object) for i in range(result.shape[1])]
    got = [tuple(map(plain, row)) for row in zip(*columns, strict=True)]
    if in_any_order(got) != in_any_order(expected):
        free = tree.args.get("limit") is not None
        return (
            "differs, with LIMIT" if free else "differs",
            f"got {got[:8]} expected {expected[:8]} ({len(got)}, {len(expected)} rows)",
        )
    if got != expected and tree.args.get("order") is not None:
        return "equal, another order", f"got {got[:8]} expected {expected[:8]}"
    return "equal", ""


def run_file(path, each, turn):
    warnings.simplefilter("ignore")
    signal.signal(signal.SIGALRM, _stop)
    lines = path.read_text(errors="replace").replace("\r", "").split("\n")
    try:
        todo = list(blocks(lines))
    except (ValueError, IndexError):
        return path, Counter({"file not read": 1}), []
    is_query = [
        bool(re.match(r"\s*\(*\s*(select|with|from|values)\b", text, re.IGNORECASE))
        for _, text in todo
    ]
    step = max(1, sum(is_query) // each) if each else 1
    counts, found, seen = Counter(), [], 0
    end = time.monotonic() + SECONDS_OF_A_FILE
    with (
        tempfile.TemporaryDirectory() as directory,
        duckdb.connect(config={"memory_limit": "2GB", "threads": 1}) as con,
    ):
        con.execute("SET enable_external_access = false")
        tables = Tables(con, Path(directory), turn)
        for (_, text), asks in zip(todo, is_query, strict=True):
            if asks:
                seen += 1
                if (seen - 1) % step or NOT_COMPARED.search(text):
                    continue
            if time.monotonic() > end:
                counts["file not finished"] += 1
                break
            signal.alarm(SECONDS)
            # (DuckDB does not stop for a signal)
            timer = Timer(SECONDS - 1, con.interrupt)
            timer.start()
            try:
                if asks:
                    outcome = compare(text, con, tables)
                elif OTHER_RULES.search(text):
                    continue
                else:
                    tables.forget()
                    con.execute(text)
                    continue
            except duckdb.Error:
                continue
            except TooSlow:
                outcome = "too slow", ""
            except Exception as err:
                outcome = "runner", f"{type(err).__name__}: {err}"
            finally:
                signal.alarm(0)
                timer.cancel()
            if outcome is None:
                continue
            counts[outcome[0]] += 1
            if outcome[0] != "equal":
                found.append((outcome[0], outcome[1], text))
    return path, counts, found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--each", type=int, default=0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()

    files = []
    for path in args.paths:
        if path.is_dir():
            inside = [p for p in path.rglob("*") if p.suffix in (".test", ".slt")]
            files += sorted(inside)
        else:
            files.append(path)
    total = Counter()
    out = args.out.open("w") if args.out else None
    with ProcessPoolExecutor(args.jobs, max_tasks_per_child=20) as pool:
        futures = [
            pool.submit(run_file, path, args.each, turn)
            for turn, path in enumerate(files)
        ]
        for future in as_completed(futures):
            path, counts, found = future.result()
            total += counts
            for outcome, detail, text in found:
                if out:
                    line = {"file": str(path), "query": text}
                    line |= {"outcome": outcome, "detail": detail}
                    out.write(json.dumps(line) + "\n")
                    out.flush()
    for outcome, count in total.most_common():
        print(f"{count:7} {outcome}")


if __name__ == "__main__":
    main()
