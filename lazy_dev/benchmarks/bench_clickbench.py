#!/usr/bin/env python3
"""
ClickBench: lazy pandas vs Polars (lazy), DuckDB, ClickHouse and Quixote.

The 43 ClickBench queries over the ``hits`` table (one wide table of web
analytics events, 105 columns, many of them text). Unlike TPC-H, nothing in
the lazy engine was written with these queries in mind, which is the point
of having them here.

Every engine runs each query as best-of-N after a warm-up run, with the
result fully materialized:

- lazy pandas: the ``lp_q*`` functions below, physical engine
- Polars: the ``pl_q*`` functions below (``LazyFrame.collect()``)
- DuckDB: ClickBench's ``duckdb/queries.sql``
- ClickHouse: ClickBench's ``clickhouse/queries.sql`` through ``chdb``, the
  embedded ClickHouse (pip install chdb)
- Quixote (Parquet source only): DuckDB's text of the queries, see
  sql_engines.py for this engine and for how DuckDB is run

``--source memory`` (default) gives each engine its own native table, loaded
before the clock starts: a pandas frame, a Polars frame, a DuckDB table and
a ClickHouse MergeTree table with ClickBench's sort key (the sort key is how
ClickHouse is meant to be used, and it is what makes its filtered queries
fast). ``--source parquet`` makes every engine read one Parquet file inside
the timed query instead, with ``--parquet-version V2`` one with the newer
encodings.

Data: the partitioned Parquet files of ClickBench (each about a million
rows; all hundred are the full 100M-row table):

    for i in 0 1 2 3; do curl -O \\
      https://datasets.clickhouse.com/hits_compatible/athena_partitioned/hits_$i.parquet
    done

Those files store text as binary, the event time as integer seconds and the
date as days since 1970. The script rewrites them once into
``hits_norm_<files>.parquet`` with text, timestamp and date types, and
every engine starts from that file.

The SQL is not part of this repository: ClickBench is licensed CC BY-NC-SA
4.0. Fetch it next to the data and pass ``--sql``:

    B=https://raw.githubusercontent.com/ClickHouse/ClickBench/main
    curl -o duckdb.sql $B/duckdb/queries.sql
    curl -o clickhouse.sql $B/clickhouse/queries.sql

    python lazy_dev/benchmarks/bench_clickbench.py --data DIR --sql DIR

Validation is against DuckDB. Most ClickBench queries are "top ten by a
count", where ties make the rows themselves ambiguous, so the check for
those compares the ordering column only (``CHECKS`` below); a query with
``LIMIT`` and no ``ORDER BY`` is checked for its row count.
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import os
from pathlib import Path
import sys
import time


def _threads_from_argv() -> int | None:
    # Polars sizes its pool when it is imported, so the thread count has to
    # be in the environment before the imports below.
    for i, arg in enumerate(sys.argv):
        if arg == "--threads" and i + 1 < len(sys.argv):
            return int(sys.argv[i + 1])
        if arg.startswith("--threads="):
            return int(arg.split("=", 1)[1])
    return None


if _threads_from_argv() is not None:
    os.environ["POLARS_MAX_THREADS"] = str(_threads_from_argv())

import duckdb
import numpy as np
import polars as pl
from sql_engines import (
    copy_options,
    duckdb_connection,
    quixote,
    quixote_session,
    run_duckdb,
    run_quixote,
)

import pandas as pd
from pandas.lazy import (
    col,
    lit,
    scan,
    when,
)

ENGINES = ["lazy pandas", "Polars", "DuckDB", "ClickHouse", "Quixote"]
SORT_KEY = "CounterID, EventDate, UserID, EventTime, WatchID"
REFERER_HOST = r"^https?://(?:www\.)?([^/]+)/.*$"
JULY = (dt.date(2013, 7, 1), dt.date(2013, 7, 31))
MID_JULY = (dt.date(2013, 7, 14), dt.date(2013, 7, 15))

# How a result is compared with DuckDB's: "exact" (same rows, any order),
# ("col", i) (the values of column i, for a top-N that ties make ambiguous)
# or "rows" (the row count only).
CHECKS: dict[int, object] = {
    **dict.fromkeys(range(1, 9), "exact"),
    **dict.fromkeys(range(9, 18), ("col", -1)),
    10: ("col", 2),
    18: "rows",
    19: ("col", -1),
    20: "exact",
    21: "exact",
    22: ("col", -1),
    23: ("col", 3),
    24: ("col", 4),  # EventTime
    25: "rows",
    26: "exact",
    27: "exact",
    28: ("col", 2),
    29: ("col", 2),
    30: "exact",
    31: ("col", 2),
    32: ("col", 2),
    33: ("col", 2),
    34: ("col", -1),
    35: ("col", -1),
    36: ("col", -1),
    **dict.fromkeys(range(37, 43), ("col", -1)),
    43: "exact",
}


# Differences from DuckDB that are the engine's documented behaviour, not a
# mistake in the query: reported, and the query still counts as valid.
KNOWN = {
    ("ClickHouse", 4): "AVG of an Int64 column sums in 64 bits and wraps",
    ("ClickHouse", 29): "its regular expression treats a few referers differently",
}


# ---------------------------------------------------------------------------
# lazy pandas
# ---------------------------------------------------------------------------
def _n(name="WatchID"):
    # COUNT(*): no column of hits has missing values
    return col(name).count()


def _top(frame, by, k=10, offset=0):
    out = frame.sort(by, descending=True)
    if offset:
        return out.slice(offset, k)
    return out.head(k)


def _counter62(first_last):
    first, last = first_last
    return (
        (col("CounterID") == 62)
        & (col("EventDate") >= pd.Timestamp(first))
        & (col("EventDate") <= pd.Timestamp(last))
    )


def lp_q1(h):
    return h.agg(_n().alias("n"))


def lp_q2(h):
    return h.filter(col("AdvEngineID") != 0).agg(_n().alias("n"))


def lp_q3(h):
    return h.agg(
        col("AdvEngineID").sum().alias("s"),
        _n().alias("n"),
        col("ResolutionWidth").mean().alias("a"),
    )


def lp_q4(h):
    return h.agg(col("UserID").mean().alias("a"))


def lp_q5(h):
    return h.agg(col("UserID").n_unique().alias("u"))


def lp_q6(h):
    return h.agg(col("SearchPhrase").n_unique().alias("u"))


def lp_q7(h):
    return h.agg(col("EventDate").min().alias("lo"), col("EventDate").max().alias("hi"))


def lp_q8(h):
    return (
        h.filter(col("AdvEngineID") != 0)
        .group_by("AdvEngineID")
        .agg(_n().alias("c"))
        .sort("c", descending=True)
    )


def lp_q9(h):
    return _top(h.group_by("RegionID").agg(col("UserID").n_unique().alias("u")), "u")


def lp_q10(h):
    return _top(
        h.group_by("RegionID").agg(
            col("AdvEngineID").sum().alias("s"),
            _n().alias("c"),
            col("ResolutionWidth").mean().alias("a"),
            col("UserID").n_unique().alias("u"),
        ),
        "c",
    )


def lp_q11(h):
    return _top(
        h.filter(col("MobilePhoneModel") != "")
        .group_by("MobilePhoneModel")
        .agg(col("UserID").n_unique().alias("u")),
        "u",
    )


def lp_q12(h):
    return _top(
        h.filter(col("MobilePhoneModel") != "")
        .group_by("MobilePhone", "MobilePhoneModel")
        .agg(col("UserID").n_unique().alias("u")),
        "u",
    )


def lp_q13(h):
    return _top(
        h.filter(col("SearchPhrase") != "")
        .group_by("SearchPhrase")
        .agg(_n().alias("c")),
        "c",
    )


def lp_q14(h):
    return _top(
        h.filter(col("SearchPhrase") != "")
        .group_by("SearchPhrase")
        .agg(col("UserID").n_unique().alias("u")),
        "u",
    )


def lp_q15(h):
    return _top(
        h.filter(col("SearchPhrase") != "")
        .group_by("SearchEngineID", "SearchPhrase")
        .agg(_n().alias("c")),
        "c",
    )


def lp_q16(h):
    return _top(h.group_by("UserID").agg(_n().alias("c")), "c")


def lp_q17(h):
    return _top(h.group_by("UserID", "SearchPhrase").agg(_n().alias("c")), "c")


def lp_q18(h):
    return h.group_by("UserID", "SearchPhrase").agg(_n().alias("c")).head(10)


def lp_q19(h):
    return _top(
        h.with_columns(col("EventTime").dt.minute.alias("m"))
        .group_by("UserID", "m", "SearchPhrase")
        .agg(_n().alias("c")),
        "c",
    )


def lp_q20(h):
    return h.filter(col("UserID") == 435090932899640449).select(col("UserID"))


def lp_q21(h):
    return h.filter(col("URL").str.contains("google", regex=False)).agg(_n().alias("n"))


def lp_q22(h):
    return _top(
        h.filter(
            col("URL").str.contains("google", regex=False) & (col("SearchPhrase") != "")
        )
        .group_by("SearchPhrase")
        .agg(col("URL").min().alias("url"), _n().alias("c")),
        "c",
    )


def lp_q23(h):
    return _top(
        h.filter(
            col("Title").str.contains("Google", regex=False)
            & ~col("URL").str.contains(".google.", regex=False)
            & (col("SearchPhrase") != "")
        )
        .group_by("SearchPhrase")
        .agg(
            col("URL").min().alias("url"),
            col("Title").min().alias("title"),
            _n().alias("c"),
            col("UserID").n_unique().alias("u"),
        ),
        "c",
    )


def lp_q24(h):
    return (
        h.filter(col("URL").str.contains("google", regex=False))
        .sort("EventTime")
        .head(10)
    )


def lp_q25(h):
    return (
        h.filter(col("SearchPhrase") != "")
        .sort("EventTime")
        .head(10)
        .select(col("SearchPhrase"))
    )


def lp_q26(h):
    return (
        h.filter(col("SearchPhrase") != "")
        .select(col("SearchPhrase"))
        .sort("SearchPhrase")
        .head(10)
    )


def lp_q27(h):
    return (
        h.filter(col("SearchPhrase") != "")
        .sort("EventTime", "SearchPhrase")
        .head(10)
        .select(col("SearchPhrase"))
    )


def lp_q28(h):
    # the SQL takes the length in bytes; pandas counts characters
    grouped = (
        h.filter(col("URL") != "")
        .group_by("CounterID")
        .agg(col("URL").str.len().mean().alias("l"), _n().alias("c"))
    )
    return _top(grouped.filter(col("c") > 100000), "l", k=25)


def lp_q29(h):
    grouped = (
        h.filter(col("Referer") != "")
        .with_columns(col("Referer").str.replace(REFERER_HOST, r"\1").alias("k"))
        .group_by("k")
        .agg(
            col("Referer").str.len().mean().alias("l"),
            _n().alias("c"),
            col("Referer").min().alias("r"),
        )
    )
    return _top(grouped.filter(col("c") > 100000), "l", k=25)


def lp_q30(h):
    width = col("ResolutionWidth").cast("int64")
    return h.agg(*((width + i).sum().alias(f"s{i}") for i in range(90)))


def lp_q31(h):
    return _top(
        h.filter(col("SearchPhrase") != "")
        .group_by("SearchEngineID", "ClientIP")
        .agg(
            _n().alias("c"),
            col("IsRefresh").sum().alias("r"),
            col("ResolutionWidth").mean().alias("a"),
        ),
        "c",
    )


def lp_q32(h):
    return _top(
        h.filter(col("SearchPhrase") != "")
        .group_by("WatchID", "ClientIP")
        .agg(
            col("UserID").count().alias("c"),
            col("IsRefresh").sum().alias("r"),
            col("ResolutionWidth").mean().alias("a"),
        ),
        "c",
    )


def lp_q33(h):
    return _top(
        h.group_by("WatchID", "ClientIP").agg(
            col("UserID").count().alias("c"),
            col("IsRefresh").sum().alias("r"),
            col("ResolutionWidth").mean().alias("a"),
        ),
        "c",
    )


def lp_q34(h):
    return _top(h.group_by("URL").agg(_n().alias("c")), "c")


def lp_q35(h):
    return _top(
        h.with_columns(lit(1).alias("one")).group_by("one", "URL").agg(_n().alias("c")),
        "c",
    )


def lp_q36(h):
    ip = col("ClientIP")
    return _top(
        h.with_columns(
            (ip - 1).alias("ip1"), (ip - 2).alias("ip2"), (ip - 3).alias("ip3")
        )
        .group_by("ClientIP", "ip1", "ip2", "ip3")
        .agg(_n().alias("c")),
        "c",
    )


def lp_q37(h):
    return _top(
        h.filter(
            _counter62(JULY)
            & (col("DontCountHits") == 0)
            & (col("IsRefresh") == 0)
            & (col("URL") != "")
        )
        .group_by("URL")
        .agg(_n().alias("c")),
        "c",
    )


def lp_q38(h):
    return _top(
        h.filter(
            _counter62(JULY)
            & (col("DontCountHits") == 0)
            & (col("IsRefresh") == 0)
            & (col("Title") != "")
        )
        .group_by("Title")
        .agg(_n().alias("c")),
        "c",
    )


def lp_q39(h):
    return _top(
        h.filter(
            _counter62(JULY)
            & (col("IsRefresh") == 0)
            & (col("IsLink") != 0)
            & (col("IsDownload") == 0)
        )
        .group_by("URL")
        .agg(_n().alias("c")),
        "c",
        offset=1000,
    )


def lp_q40(h):
    src = (
        when((col("SearchEngineID") == 0) & (col("AdvEngineID") == 0))
        .then(col("Referer"))
        .otherwise("")
    )
    return _top(
        h.filter(_counter62(JULY) & (col("IsRefresh") == 0))
        .with_columns(src.alias("Src"), col("URL").alias("Dst"))
        .group_by("TraficSourceID", "SearchEngineID", "AdvEngineID", "Src", "Dst")
        .agg(_n().alias("c")),
        "c",
        offset=1000,
    )


def lp_q41(h):
    return _top(
        h.filter(
            _counter62(JULY)
            & (col("IsRefresh") == 0)
            & col("TraficSourceID").isin([-1, 6])
            & (col("RefererHash") == 3594120000172545465)
        )
        .group_by("URLHash", "EventDate")
        .agg(_n().alias("c")),
        "c",
        offset=100,
    )


def lp_q42(h):
    return _top(
        h.filter(
            _counter62(JULY)
            & (col("IsRefresh") == 0)
            & (col("DontCountHits") == 0)
            & (col("URLHash") == 2868770270353813622)
        )
        .group_by("WindowClientWidth", "WindowClientHeight")
        .agg(_n().alias("c")),
        "c",
        offset=10000,
    )


def lp_q43(h):
    return (
        h.filter(
            _counter62(MID_JULY) & (col("IsRefresh") == 0) & (col("DontCountHits") == 0)
        )
        .with_columns(col("EventTime").dt.floor("min").alias("M"))
        .group_by("M")
        .agg(_n().alias("c"))
        .sort("M")
        .slice(1000, 10)
    )


# ---------------------------------------------------------------------------
# Polars
# ---------------------------------------------------------------------------
def _pl_top(frame, by, k=10, offset=0):
    return frame.sort(by, descending=True).slice(offset, k)


def _pl_counter62(first_last):
    first, last = first_last
    return (
        (pl.col("CounterID") == 62)
        & (pl.col("EventDate") >= first)
        & (pl.col("EventDate") <= last)
    )


def pl_q1(h):
    return h.select(pl.len())


def pl_q2(h):
    return h.filter(pl.col("AdvEngineID") != 0).select(pl.len())


def pl_q3(h):
    return h.select(
        pl.col("AdvEngineID").sum(), pl.len(), pl.col("ResolutionWidth").mean()
    )


def pl_q4(h):
    return h.select(pl.col("UserID").mean())


def pl_q5(h):
    return h.select(pl.col("UserID").n_unique())


def pl_q6(h):
    return h.select(pl.col("SearchPhrase").n_unique())


def pl_q7(h):
    return h.select(
        pl.col("EventDate").min().alias("lo"), pl.col("EventDate").max().alias("hi")
    )


def pl_q8(h):
    return (
        h.filter(pl.col("AdvEngineID") != 0)
        .group_by("AdvEngineID")
        .agg(pl.len().alias("c"))
        .sort("c", descending=True)
    )


def pl_q9(h):
    return _pl_top(
        h.group_by("RegionID").agg(pl.col("UserID").n_unique().alias("u")), "u"
    )


def pl_q10(h):
    return _pl_top(
        h.group_by("RegionID").agg(
            pl.col("AdvEngineID").sum().alias("s"),
            pl.len().alias("c"),
            pl.col("ResolutionWidth").mean().alias("a"),
            pl.col("UserID").n_unique().alias("u"),
        ),
        "c",
    )


def pl_q11(h):
    return _pl_top(
        h.filter(pl.col("MobilePhoneModel") != "")
        .group_by("MobilePhoneModel")
        .agg(pl.col("UserID").n_unique().alias("u")),
        "u",
    )


def pl_q12(h):
    return _pl_top(
        h.filter(pl.col("MobilePhoneModel") != "")
        .group_by("MobilePhone", "MobilePhoneModel")
        .agg(pl.col("UserID").n_unique().alias("u")),
        "u",
    )


def pl_q13(h):
    return _pl_top(
        h.filter(pl.col("SearchPhrase") != "")
        .group_by("SearchPhrase")
        .agg(pl.len().alias("c")),
        "c",
    )


def pl_q14(h):
    return _pl_top(
        h.filter(pl.col("SearchPhrase") != "")
        .group_by("SearchPhrase")
        .agg(pl.col("UserID").n_unique().alias("u")),
        "u",
    )


def pl_q15(h):
    return _pl_top(
        h.filter(pl.col("SearchPhrase") != "")
        .group_by("SearchEngineID", "SearchPhrase")
        .agg(pl.len().alias("c")),
        "c",
    )


def pl_q16(h):
    return _pl_top(h.group_by("UserID").agg(pl.len().alias("c")), "c")


def pl_q17(h):
    return _pl_top(h.group_by("UserID", "SearchPhrase").agg(pl.len().alias("c")), "c")


def pl_q18(h):
    return h.group_by("UserID", "SearchPhrase").agg(pl.len().alias("c")).head(10)


def pl_q19(h):
    return _pl_top(
        h.group_by(
            "UserID", pl.col("EventTime").dt.minute().alias("m"), "SearchPhrase"
        ).agg(pl.len().alias("c")),
        "c",
    )


def pl_q20(h):
    return h.filter(pl.col("UserID") == 435090932899640449).select("UserID")


def pl_q21(h):
    return h.filter(pl.col("URL").str.contains("google", literal=True)).select(pl.len())


def pl_q22(h):
    return _pl_top(
        h.filter(
            pl.col("URL").str.contains("google", literal=True)
            & (pl.col("SearchPhrase") != "")
        )
        .group_by("SearchPhrase")
        .agg(pl.col("URL").min().alias("url"), pl.len().alias("c")),
        "c",
    )


def pl_q23(h):
    return _pl_top(
        h.filter(
            pl.col("Title").str.contains("Google", literal=True)
            & ~pl.col("URL").str.contains(".google.", literal=True)
            & (pl.col("SearchPhrase") != "")
        )
        .group_by("SearchPhrase")
        .agg(
            pl.col("URL").min().alias("url"),
            pl.col("Title").min().alias("title"),
            pl.len().alias("c"),
            pl.col("UserID").n_unique().alias("u"),
        ),
        "c",
    )


def pl_q24(h):
    return (
        h.filter(pl.col("URL").str.contains("google", literal=True))
        .sort("EventTime")
        .head(10)
    )


def pl_q25(h):
    return (
        h.filter(pl.col("SearchPhrase") != "")
        .sort("EventTime")
        .head(10)
        .select("SearchPhrase")
    )


def pl_q26(h):
    return (
        h.filter(pl.col("SearchPhrase") != "")
        .select("SearchPhrase")
        .sort("SearchPhrase")
        .head(10)
    )


def pl_q27(h):
    return (
        h.filter(pl.col("SearchPhrase") != "")
        .sort("EventTime", "SearchPhrase")
        .head(10)
        .select("SearchPhrase")
    )


def pl_q28(h):
    grouped = (
        h.filter(pl.col("URL") != "")
        .group_by("CounterID")
        .agg(pl.col("URL").str.len_bytes().mean().alias("l"), pl.len().alias("c"))
    )
    return _pl_top(grouped.filter(pl.col("c") > 100000), "l", k=25)


def pl_q29(h):
    grouped = (
        h.filter(pl.col("Referer") != "")
        .group_by(pl.col("Referer").str.replace(REFERER_HOST, "${1}").alias("k"))
        .agg(
            pl.col("Referer").str.len_bytes().mean().alias("l"),
            pl.len().alias("c"),
            pl.col("Referer").min().alias("r"),
        )
    )
    return _pl_top(grouped.filter(pl.col("c") > 100000), "l", k=25)


def pl_q30(h):
    width = pl.col("ResolutionWidth").cast(pl.Int64)
    return h.select(*((width + i).sum().alias(f"s{i}") for i in range(90)))


def pl_q31(h):
    return _pl_top(
        h.filter(pl.col("SearchPhrase") != "")
        .group_by("SearchEngineID", "ClientIP")
        .agg(
            pl.len().alias("c"),
            pl.col("IsRefresh").sum().alias("r"),
            pl.col("ResolutionWidth").mean().alias("a"),
        ),
        "c",
    )


def pl_q32(h):
    return _pl_top(
        h.filter(pl.col("SearchPhrase") != "")
        .group_by("WatchID", "ClientIP")
        .agg(
            pl.len().alias("c"),
            pl.col("IsRefresh").sum().alias("r"),
            pl.col("ResolutionWidth").mean().alias("a"),
        ),
        "c",
    )


def pl_q33(h):
    return _pl_top(
        h.group_by("WatchID", "ClientIP").agg(
            pl.len().alias("c"),
            pl.col("IsRefresh").sum().alias("r"),
            pl.col("ResolutionWidth").mean().alias("a"),
        ),
        "c",
    )


def pl_q34(h):
    return _pl_top(h.group_by("URL").agg(pl.len().alias("c")), "c")


def pl_q35(h):
    return _pl_top(
        h.group_by(pl.lit(1).alias("one"), "URL").agg(pl.len().alias("c")), "c"
    )


def pl_q36(h):
    ip = pl.col("ClientIP")
    return _pl_top(
        h.group_by(
            "ClientIP",
            (ip - 1).alias("ip1"),
            (ip - 2).alias("ip2"),
            (ip - 3).alias("ip3"),
        ).agg(pl.len().alias("c")),
        "c",
    )


def pl_q37(h):
    return _pl_top(
        h.filter(
            _pl_counter62(JULY)
            & (pl.col("DontCountHits") == 0)
            & (pl.col("IsRefresh") == 0)
            & (pl.col("URL") != "")
        )
        .group_by("URL")
        .agg(pl.len().alias("c")),
        "c",
    )


def pl_q38(h):
    return _pl_top(
        h.filter(
            _pl_counter62(JULY)
            & (pl.col("DontCountHits") == 0)
            & (pl.col("IsRefresh") == 0)
            & (pl.col("Title") != "")
        )
        .group_by("Title")
        .agg(pl.len().alias("c")),
        "c",
    )


def pl_q39(h):
    return _pl_top(
        h.filter(
            _pl_counter62(JULY)
            & (pl.col("IsRefresh") == 0)
            & (pl.col("IsLink") != 0)
            & (pl.col("IsDownload") == 0)
        )
        .group_by("URL")
        .agg(pl.len().alias("c")),
        "c",
        offset=1000,
    )


def pl_q40(h):
    src = (
        pl.when((pl.col("SearchEngineID") == 0) & (pl.col("AdvEngineID") == 0))
        .then(pl.col("Referer"))
        .otherwise(pl.lit(""))
    )
    return _pl_top(
        h.filter(_pl_counter62(JULY) & (pl.col("IsRefresh") == 0))
        .group_by(
            "TraficSourceID",
            "SearchEngineID",
            "AdvEngineID",
            src.alias("Src"),
            pl.col("URL").alias("Dst"),
        )
        .agg(pl.len().alias("c")),
        "c",
        offset=1000,
    )


def pl_q41(h):
    return _pl_top(
        h.filter(
            _pl_counter62(JULY)
            & (pl.col("IsRefresh") == 0)
            & pl.col("TraficSourceID").is_in([-1, 6])
            & (pl.col("RefererHash") == 3594120000172545465)
        )
        .group_by("URLHash", "EventDate")
        .agg(pl.len().alias("c")),
        "c",
        offset=100,
    )


def pl_q42(h):
    return _pl_top(
        h.filter(
            _pl_counter62(JULY)
            & (pl.col("IsRefresh") == 0)
            & (pl.col("DontCountHits") == 0)
            & (pl.col("URLHash") == 2868770270353813622)
        )
        .group_by("WindowClientWidth", "WindowClientHeight")
        .agg(pl.len().alias("c")),
        "c",
        offset=10000,
    )


def pl_q43(h):
    return (
        h.filter(
            _pl_counter62(MID_JULY)
            & (pl.col("IsRefresh") == 0)
            & (pl.col("DontCountHits") == 0)
        )
        .group_by(pl.col("EventTime").dt.truncate("1m").alias("M"))
        .agg(pl.len().alias("c"))
        .sort("M")
        .slice(1000, 10)
    )


LAZY_PANDAS = {n: globals()[f"lp_q{n}"] for n in range(1, 44)}
POLARS = {n: globals()[f"pl_q{n}"] for n in range(1, 44)}


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def normalized_parquet(data: Path, files: int, version: str = "V1") -> Path:
    """One Parquet file with text, date and timestamp types, written once."""
    suffix = "" if version == "V1" else "_v2"
    out = data / f"hits_norm_{files}{suffix}.parquet"
    if out.exists():
        return out
    parts = [str(data / f"hits_{i}.parquet") for i in range(files)]
    missing = [p for p in parts if not Path(p).exists()]
    if missing:
        raise SystemExit(f"missing {missing[0]}: see the docstring for the download")
    con = duckdb.connect()
    con.execute(
        f"""
        COPY (
            SELECT * REPLACE (
                make_date(EventDate) AS EventDate,
                epoch_ms(EventTime * 1000) AS EventTime
            )
            FROM read_parquet({parts!r}, binary_as_string=True)
        ) TO '{out}' ({copy_options(version)}, ROW_GROUP_SIZE 500000)
        """
    )
    con.close()
    return out


def _queries(path: Path) -> dict[int, str]:
    lines = [ln.strip().rstrip(";") for ln in path.read_text().splitlines()]
    lines = [ln for ln in lines if ln]
    if len(lines) != 43:
        raise SystemExit(f"{path}: expected 43 queries, found {len(lines)}")
    return dict(enumerate(lines, start=1))


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------
def _values(frame: pd.DataFrame, i: int) -> list:
    column = frame.iloc[:, i]
    if column.dtype == object and len(column) and isinstance(column.iloc[0], dt.date):
        column = pd.to_datetime(column)
    if isinstance(column.dtype, pd.DatetimeTZDtype):
        column = column.dt.tz_convert("UTC").dt.tz_localize(None)
    if column.dtype.kind == "M":
        column = column.astype("datetime64[us]").astype("int64")
    try:
        return sorted(column.astype("float64").tolist())
    except (TypeError, ValueError):
        return sorted(column.astype(str).tolist())


def _same(a: list, b: list) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b, strict=True):
        if isinstance(x, float) and isinstance(y, float):
            if not math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-6):
                return False
        elif x != y:
            return False
    return True


def matches(check: object, result: pd.DataFrame, expected: pd.DataFrame) -> bool:
    if len(result) != len(expected):
        return False
    if check == "rows":
        return True
    if check == "exact":
        if result.shape[1] != expected.shape[1]:
            return False
        return all(
            _same(_values(result, i), _values(expected, i))
            for i in range(expected.shape[1])
        )
    _, i = check  # type: ignore[misc]
    return _same(_values(result, i), _values(expected, i))


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--data", required=True, help="dir of hits_<i>.parquet")
    ap.add_argument("--sql", required=True, help="dir of duckdb.sql, clickhouse.sql")
    ap.add_argument("--files", type=int, default=1, help="partition files to use")
    ap.add_argument("--source", choices=["memory", "parquet"], default="memory")
    ap.add_argument("--parquet-version", choices=["V1", "V2"], default="V1")
    ap.add_argument("--queries", default=None, help="comma list, e.g. 1,6")
    ap.add_argument("--engines", default=None, help="comma list of engines")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--report", default=None, help="write markdown report here")
    args = ap.parse_args()

    from chdb import session as chdb_session

    data = Path(args.data)
    which = (
        [int(q) for q in args.queries.split(",")]
        if args.queries
        else list(range(1, 44))
    )
    engines = (
        [e for e in ENGINES if e in args.engines.split(",")]
        if args.engines
        else list(ENGINES)
    )
    if "Quixote" in engines and (quixote is None or args.source == "memory"):
        engines.remove("Quixote")
    path = normalized_parquet(data, args.files, args.parquet_version)
    duck_sql = _queries(Path(args.sql) / "duckdb.sql")
    click_sql = _queries(Path(args.sql) / "clickhouse.sql")

    pd.set_option("compute.lazy.threads", args.threads)
    con = duckdb_connection(args.threads)
    # the official queries wrap the integer event time; here it is a timestamp
    con.execute("CREATE MACRO toDateTime(t) AS t")
    click = chdb_session.Session()
    click.query(f"SET max_threads = {args.threads}")
    click.query("SET session_timezone = 'UTC'")

    if args.source == "memory":
        con.execute(f"CREATE TABLE hits AS SELECT * FROM read_parquet('{path}')")
        frame = con.execute("SELECT * FROM hits").df()
        lazy_hits = frame.lazy()
        polars_hits = pl.from_arrow(
            con.sql("SELECT * FROM hits").to_arrow_table()
        ).lazy()
        click.query("CREATE DATABASE IF NOT EXISTS bench")
        click.query(
            f"""
            CREATE TABLE bench.hits ENGINE = MergeTree ORDER BY ({SORT_KEY})
            AS SELECT * FROM file('{path}', Parquet)
            SETTINGS schema_inference_make_columns_nullable = 0
            """
        )
        click.query("OPTIMIZE TABLE bench.hits FINAL")
        click.query("USE bench")
        n_rows = len(frame)
    else:
        con.execute(f"CREATE VIEW hits AS SELECT * FROM read_parquet('{path}')")
        lazy_hits = scan(str(path))
        polars_hits = pl.scan_parquet(path)
        if "Quixote" in engines:
            session = quixote_session(args.threads)
            session.register("hits", session.scan_parquet(path))
        click.query(
            f"""
            CREATE VIEW hits AS SELECT * FROM file('{path}', Parquet)
            SETTINGS schema_inference_make_columns_nullable = 0
            """
        )
        n_rows = con.execute("SELECT count(*) FROM hits").fetchall()[0][0]

    runners = {
        "lazy pandas": lambda n: LAZY_PANDAS[n](lazy_hits).collect(
            use_physical_planner=True
        ),
        "Polars": lambda n: POLARS[n](polars_hits).collect(),
        "DuckDB": lambda n: run_duckdb(con, duck_sql[n]),
        "ClickHouse": lambda n: click.query(click_sql[n], "ArrowTable"),
        "Quixote": lambda n: run_quixote(session, duck_sql[n]),
    }
    as_pandas = {
        "lazy pandas": lambda r: r,
        "Polars": lambda r: r.to_pandas(),
        "DuckDB": lambda r: r.to_pandas(),
        "ClickHouse": lambda r: r.to_pandas(),
        "Quixote": lambda r: r.to_pandas(),
    }

    print(
        f"ClickBench, hits={n_rows:,} rows, source={args.source}, "
        f"threads={args.threads}, best of {args.runs}, times in ms"
    )
    print(f"{'query':>6} " + " ".join(f"{e:>12}" for e in engines))
    rows = []
    for n in which:
        expected = as_pandas["DuckDB"](runners["DuckDB"](n))
        times, flags = {}, {}
        for engine in engines:
            run = runners[engine]
            try:
                result = run(n)  # warm-up, and the result that is validated
            except Exception as err:
                times[engine] = float("nan")
                flags[engine] = f"{type(err).__name__}: {str(err)[:200]}"
                continue
            flags[engine] = (
                ""
                if matches(CHECKS[n], as_pandas[engine](result), expected)
                else "result differs"
            )
            best = float("inf")
            for _ in range(args.runs):
                t0 = time.perf_counter()
                run(n)
                best = min(best, time.perf_counter() - t0)
            times[engine] = best * 1e3
        rows.append((n, times, flags))
        print(
            f"{'q' + str(n):>6} "
            + " ".join(f"{times[e]:>11.1f}{'*' if flags[e] else ' '}" for e in engines)
        )
        for e in engines:
            if flags[e]:
                flags[e] += f" ({KNOWN[e, n]})" if (e, n) in KNOWN else ""
                print(f"       * {e}: {flags[e]}")

    clean = [
        r
        for r in rows
        if not any(flag and (e, r[0]) not in KNOWN for e, flag in r[2].items())
    ]
    summary = {}
    for e in engines:
        ts = [r[1][e] for r in clean]
        summary[e] = (
            sum(ts),
            float(np.exp(np.mean(np.log(np.maximum(ts, 0.01)))))
            if ts
            else float("nan"),
        )
    print(f"\nValid on every engine: {len(clean)}/{len(rows)}")
    for e in engines:
        print(f"{e:>12}: total {summary[e][0]:>9.1f} ms, geomean {summary[e][1]:>7.1f}")

    if args.report:
        _write_report(args, engines, rows, clean, summary, n_rows)


def _write_report(args, engines, rows, clean, summary, n_rows) -> None:
    import platform

    import chdb

    lines = [
        "# ClickBench: lazy pandas vs Polars, DuckDB and ClickHouse",
        "",
        f"Generated by `lazy_dev/benchmarks/bench_clickbench.py` on "
        f"{time.strftime('%Y-%m-%d')}: hits {n_rows:,} rows, source "
        f"`{args.source}`, {args.threads} threads ({platform.machine()}, "
        f"{os.cpu_count()} CPUs), best of {args.runs} after a warm-up run. "
        f"Results are validated against DuckDB.",
        "",
        f"Versions: pandas {pd.__version__}, polars {pl.__version__}, "
        f"duckdb {duckdb.__version__}, chdb {chdb.__version__}.",
        "",
        "| query | " + " | ".join(f"{e} (ms)" for e in engines) + " |",
        "|---:|" + "---:|" * len(engines),
    ]
    notes = []
    for n, times, flags in rows:
        cells = []
        for e in engines:
            if math.isnan(times[e]):
                cells.append("failed")
            else:
                cells.append(f"{times[e]:.1f}" + (" \\*" if flags[e] else ""))
            if flags[e]:
                notes.append(f"- q{n}, {e}: {flags[e]}")
        lines.append(f"| q{n} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Queries valid on every engine: {len(clean)}/{len(rows)}. "
        "Totals and geometric means are over those queries.",
        "",
        "| engine | total (ms) | geomean (ms) |",
        "|---|---:|---:|",
    ]
    lines += [f"| {e} | {summary[e][0]:.1f} | {summary[e][1]:.1f} |" for e in engines]
    if notes:
        lines += ["", "Failures and differences:", "", *notes]
    Path(args.report).write_text("\n".join(lines) + "\n")
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
