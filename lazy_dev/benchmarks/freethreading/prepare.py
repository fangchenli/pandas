"""usage: prepare.py PARQUET_DIR OUT_DIR  (regular build, needs DuckDB)

Write the TPC-H tables as pandas pickles, as bench_tpch.load_tables makes
them, and DuckDB's answers to check results against."""

from pathlib import Path
import sys

import common  # noqa: F401  (sets the path)

import bench_tpch
from bench_tpch_engines import (
    SQL_DIR,
    _decimals_to_float,
)
import duckdb

data, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(exist_ok=True)
con = duckdb.connect()
for name in bench_tpch.TABLES:
    con.execute(
        f"CREATE TABLE {name} AS SELECT * FROM "
        f"read_parquet('{data / (name + '.parquet')}')"
    )
for name, df in bench_tpch.load_tables(con).items():
    df.to_pickle(out / f"{name}.pkl")
for n in sorted(bench_tpch.QUERIES):
    ref = con.execute((SQL_DIR / f"q{n:02d}.sql").read_text()).df()
    _decimals_to_float(ref).to_pickle(out / f"ref{n}.pkl")
