"""
The job of ``pipeline.py`` and the queries of ``queries.py`` with other engines, to
compare with: DuckDB and Polars on one machine, Daft on the Ray cluster or on one.

Each does the same steps on the same files, written as its users would, with its own
reader and writer. They replace the tables of an earlier run in their own way, so a run
that fails may leave files that are not complete.
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import (
    TYPE_CHECKING,
    Any,
)

import make_raw

from pandas.lazy import files

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd

SQL = Path(__file__).resolve().parents[1] / "benchmarks" / "tpch_sql"
TABLES = [*make_raw.CSV_TABLES, *make_raw.PARQUET_TABLES]


def account_of(url: str) -> str | None:
    """The storage account of a URL of Azure."""
    if not url.startswith("abfs"):
        return None
    return url.split("@")[1].split(".", maxsplit=1)[0]


def files_of(folder: str, name: str) -> str:
    ending = "csv" if name in make_raw.CSV_TABLES else "parquet"
    return files.joined(folder.removeprefix("file://"), f"{name}/*.{ending}")


def sql_of(number: int) -> str:
    return (SQL / f"q{number:02d}.sql").read_text()


class DuckDB:
    def __init__(self, url: str) -> None:
        import duckdb

        self.connection = duckdb.connect()
        run = self.connection.execute
        # (by default the working folder, which pods cannot write to)
        run(f"SET temp_directory = '{tempfile.gettempdir()}/duckdb'")
        run("SET parquet_metadata_cache = true")  # as the engine keeps footers
        if account := account_of(url):
            run("LOAD azure")
            run(
                "CREATE SECRET (TYPE azure, PROVIDER credential_chain, "
                f"CHAIN 'workload_identity', ACCOUNT_NAME '{account}')"
            )

    def query(self, number: int, data: str) -> Callable[[], pd.DataFrame]:
        for name in TABLES:
            pattern = files.joined(data.removeprefix("file://"), f"{name}/*.parquet")
            self.connection.execute(
                f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{pattern}')"
            )
        return lambda: self.connection.execute(sql_of(number)).df()

    def steps(self, raw: str, curated: str, rows: int) -> dict[str, Callable[[], Any]]:
        # (orders are not ordered in the tables, so nothing is kept in order)
        self.connection.execute("SET preserve_insertion_order = false")
        for name in TABLES:
            self.connection.execute(
                f"CREATE VIEW {name} AS SELECT * FROM '{files_of(raw, name)}'"
            )
        local = curated.removeprefix("file://")

        def write(name: str, query: str) -> None:
            files.make_folder(files.joined(curated, name))
            path = files.joined(local, f"{name}/part.parquet")
            self.connection.execute(
                f"COPY ({query}) TO '{path}' (FORMAT parquet, ROW_GROUP_SIZE {rows})"
            )

        def total(query: str, source: str) -> pd.DataFrame:
            return self.connection.execute(f"SELECT {query} FROM {source}").df()

        written = {
            name: f"read_parquet('{files.joined(local, name)}/*.parquet')"
            for name in ("order_lines", "daily_revenue")
        }
        daily = f"""
            SELECT day, region, brand, sum(revenue) AS revenue,
                sum(quantity) AS quantity, count(line) AS lines
            FROM {written["order_lines"]} GROUP BY ALL ORDER BY day, region, brand
        """
        return {
            "order_lines": lambda: write("order_lines", ORDER_LINES),
            "daily_revenue": lambda: write("daily_revenue", daily),
            "check raw": lambda: total(
                "count(*) AS lines",
                "(SELECT DISTINCT l_orderkey, l_linenumber FROM lineitem "
                "WHERE l_quantity > 0)",
            ),
            "check order_lines": lambda: total(
                "count(line) AS lines, sum(revenue) AS revenue", written["order_lines"]
            ),
            "check daily_revenue": lambda: total(
                "sum(lines) AS lines, sum(revenue) AS revenue", written["daily_revenue"]
            ),
        }


ORDER_LINES = """
    WITH lines AS (
        SELECT DISTINCT ON (l_orderkey, l_linenumber) *
        FROM (
            SELECT l_orderkey, l_linenumber, l_partkey, l_suppkey, l_quantity,
                l_extendedprice, l_discount, l_shipdate, l_shipmode
            FROM lineitem WHERE l_quantity > 0
        )
    ),
    places AS (
        SELECT n_nationkey, n_name, r_name
        FROM nation JOIN region ON n_regionkey = r_regionkey
    )
    SELECT CAST(o_orderdate AS TIMESTAMP) AS day, l_orderkey AS "order",
        l_linenumber AS line, home.r_name AS region, home.n_name AS nation,
        c_mktsegment AS segment, o_custkey AS customer, l_partkey AS part,
        p_brand AS brand, p_type AS type, away.n_name AS supplier_nation,
        o_orderpriority AS priority, CAST(l_shipdate AS TIMESTAMP) AS shipped,
        l_shipmode AS ship_mode, l_quantity AS quantity,
        l_extendedprice * (1 - l_discount) AS revenue
    FROM lines
    JOIN orders ON l_orderkey = o_orderkey
    JOIN customer ON o_custkey = c_custkey
    JOIN places home ON c_nationkey = home.n_nationkey
    JOIN part ON l_partkey = p_partkey
    JOIN supplier ON l_suppkey = s_suppkey
    JOIN places away ON s_nationkey = away.n_nationkey
    WHERE o_orderdate IS NOT NULL
"""


class Polars:
    """With its streaming engine, which also takes data larger than memory."""

    def __init__(self, url: str) -> None:
        import polars as pl

        pl.Config.set_engine_affinity("streaming")
        self.options = {"account_name": account} if (account := account_of(url)) else {}

    def _scan(self, folder: str, name: str, parquet: bool = False):
        import polars as pl

        if parquet or name not in make_raw.CSV_TABLES:
            pattern = files.joined(folder.removeprefix("file://"), f"{name}/*.parquet")
            return pl.scan_parquet(pattern, storage_options=self.options)
        return pl.scan_csv(
            files_of(folder, name), storage_options=self.options, try_parse_dates=True
        )

    def query(self, number: int, data: str) -> Callable[[], pd.DataFrame]:
        import bench_tpch

        def run() -> pd.DataFrame:
            tables = {name: self._scan(data, name, parquet=True) for name in TABLES}
            found = bench_tpch.QUERIES[number][1](tables)
            found = found.collect() if hasattr(found, "collect") else found
            return found.to_pandas()

        return run

    def steps(self, raw: str, curated: str, rows: int) -> dict[str, Callable[[], Any]]:
        import polars as pl

        col = pl.col
        product = col("l_extendedprice") * (1 - col("l_discount"))

        def write(query, name: str) -> None:
            files.make_folder(files.joined(curated, name))
            path = files.joined(curated.removeprefix("file://"), f"{name}/part.parquet")
            query.sink_parquet(path, row_group_size=rows, storage_options=self.options)

        def order_lines():
            orders = self._scan(raw, "orders").select(
                "o_orderkey",
                "o_custkey",
                col("o_orderdate").cast(pl.Datetime("ms")).alias("day"),
                "o_orderpriority",
            )
            lines = (
                self._scan(raw, "lineitem")
                .filter(col("l_quantity") > 0)
                .select(
                    "l_orderkey",
                    "l_linenumber",
                    "l_partkey",
                    "l_suppkey",
                    "l_quantity",
                    "l_extendedprice",
                    "l_discount",
                    col("l_shipdate").cast(pl.Datetime("ms")).alias("shipped"),
                    "l_shipmode",
                )
                .unique(["l_orderkey", "l_linenumber"])
            )
            places = self._scan(raw, "nation").join(
                self._scan(raw, "region"), left_on="n_regionkey", right_on="r_regionkey"
            )
            customers = (
                self._scan(raw, "customer")
                .join(places, left_on="c_nationkey", right_on="n_nationkey")
                .select(
                    "c_custkey",
                    "c_mktsegment",
                    nation="n_name",
                    region="r_name",
                )
            )
            suppliers = (
                self._scan(raw, "supplier")
                .join(places, left_on="s_nationkey", right_on="n_nationkey")
                .select("s_suppkey", supplier_nation="n_name")
            )
            parts = self._scan(raw, "part").select("p_partkey", "p_brand", "p_type")
            return (
                lines.join(
                    orders.filter(col("day").is_not_null()),
                    left_on="l_orderkey",
                    right_on="o_orderkey",
                )
                .join(customers, left_on="o_custkey", right_on="c_custkey")
                .join(parts, left_on="l_partkey", right_on="p_partkey")
                .join(suppliers, left_on="l_suppkey", right_on="s_suppkey")
                .select(*(col(old).alias(new) for new, old in COLUMNS), revenue=product)
            )

        def daily_revenue():
            return (
                self._scan(curated, "order_lines")
                .group_by("day", "region", "brand")
                .agg(
                    col("revenue").sum(),
                    col("quantity").sum(),
                    col("line").count().alias("lines"),
                )
                .sort("day", "region", "brand")
            )

        def total(query) -> pd.DataFrame:
            return query.collect().to_pandas()

        revenue = col("revenue").sum()
        return {
            "order_lines": lambda: write(order_lines(), "order_lines"),
            "daily_revenue": lambda: write(daily_revenue(), "daily_revenue"),
            "check raw": lambda: total(
                self._scan(raw, "lineitem")
                .filter(col("l_quantity") > 0)
                .select("l_orderkey", "l_linenumber")
                .unique()
                .select(lines=pl.len())
            ),
            "check order_lines": lambda: total(
                self._scan(curated, "order_lines").select(revenue, lines=pl.len())
            ),
            "check daily_revenue": lambda: total(
                self._scan(curated, "daily_revenue").select(revenue, col("lines").sum())
            ),
        }


# the columns of order_lines but the revenue, and what they are in the raw files
COLUMNS = [
    ("day", "day"),
    ("order", "l_orderkey"),
    ("line", "l_linenumber"),
    ("region", "region"),
    ("nation", "nation"),
    ("segment", "c_mktsegment"),
    ("customer", "o_custkey"),
    ("part", "l_partkey"),
    ("brand", "p_brand"),
    ("type", "p_type"),
    ("supplier_nation", "supplier_nation"),
    ("priority", "o_orderpriority"),
    ("shipped", "shipped"),
    ("ship_mode", "l_shipmode"),
    ("quantity", "l_quantity"),
]


class Daft:
    """On the Ray cluster that this process is connected to, or on this machine."""

    def __init__(self, url: str, cluster: bool) -> None:
        import daft

        (daft.set_runner_ray if cluster else daft.set_runner_native)()
        # Daft's advice for more than 10 GB between machines, with the local disks
        daft.set_execution_config(
            shuffle_algorithm="flight_shuffle" if cluster else None,
            flight_shuffle_dirs=[tempfile.gettempdir()],
        )
        self.config = None
        if account := account_of(url):
            azure = daft.io.AzureConfig(storage_account=account)
            self.config = daft.io.IOConfig(azure=azure)

    def _scan(self, folder: str, name: str, parquet: bool = False):
        import daft

        # (its own search for files needs a real folder, which a URL may not have)
        if parquet or name not in make_raw.CSV_TABLES:
            paths = files.files_at(files.joined(folder, f"{name}/*.parquet"))
            return daft.read_parquet(paths, io_config=self.config)
        paths = files.files_at(files.joined(folder, f"{name}/*.csv"))
        return daft.read_csv(paths, io_config=self.config)

    def query(self, number: int, data: str) -> Callable[[], pd.DataFrame]:
        import daft

        text = DAFT_SQL.get(number) or sql_of(number)

        def run() -> pd.DataFrame:
            tables = {name: self._scan(data, name, parquet=True) for name in TABLES}
            return daft.sql(text, **tables).to_pandas()

        return run

    def steps(self, raw: str, curated: str, rows: int) -> dict[str, Callable[[], Any]]:
        from daft import (
            DataType,
            col,
        )

        time = DataType.timestamp("ms")

        def write(query, name: str) -> None:
            folder = files.joined(curated, name)
            files.make_folder(folder)
            query.write_parquet(
                folder.removeprefix("file://"),
                write_mode="overwrite",
                io_config=self.config,
            )

        def order_lines():
            orders = (
                self._scan(raw, "orders")
                .select(
                    "o_orderkey",
                    "o_custkey",
                    col("o_orderdate").cast(time).alias("day"),
                    "o_orderpriority",
                )
                .where(col("day").not_null())
            )
            lines = (
                self._scan(raw, "lineitem")
                .where(col("l_quantity") > 0)
                .select(
                    "l_orderkey",
                    "l_linenumber",
                    "l_partkey",
                    "l_suppkey",
                    "l_quantity",
                    "l_extendedprice",
                    "l_discount",
                    col("l_shipdate").cast(time).alias("shipped"),
                    "l_shipmode",
                )
                .distinct("l_orderkey", "l_linenumber")
            )
            places = self._scan(raw, "nation").join(
                self._scan(raw, "region"), left_on="n_regionkey", right_on="r_regionkey"
            )
            customers = (
                self._scan(raw, "customer")
                .join(places, left_on="c_nationkey", right_on="n_nationkey")
                .select(
                    "c_custkey",
                    "c_mktsegment",
                    col("n_name").alias("nation"),
                    col("r_name").alias("region"),
                )
            )
            suppliers = (
                self._scan(raw, "supplier")
                .join(places, left_on="s_nationkey", right_on="n_nationkey")
                .select("s_suppkey", col("n_name").alias("supplier_nation"))
            )
            parts = self._scan(raw, "part").select("p_partkey", "p_brand", "p_type")
            revenue = col("l_extendedprice") * (1 - col("l_discount"))
            return (
                lines.join(orders, left_on="l_orderkey", right_on="o_orderkey")
                .join(customers, left_on="o_custkey", right_on="c_custkey")
                .join(parts, left_on="l_partkey", right_on="p_partkey")
                .join(suppliers, left_on="l_suppkey", right_on="s_suppkey")
                .select(
                    *(col(old).alias(new) for new, old in COLUMNS),
                    revenue.alias("revenue"),
                )
            )

        def daily_revenue():
            return (
                self._scan(curated, "order_lines")
                .groupby("day", "region", "brand")
                .agg(
                    col("revenue").sum(),
                    col("quantity").sum(),
                    col("line").count().alias("lines"),
                )
                .sort(["day", "region", "brand"])
            )

        return {
            "order_lines": lambda: write(order_lines(), "order_lines"),
            "daily_revenue": lambda: write(daily_revenue(), "daily_revenue"),
            "check raw": lambda: (
                self._scan(raw, "lineitem")
                .where(col("l_quantity") > 0)
                .select("l_orderkey", "l_linenumber")
                .distinct()
                .agg(col("l_linenumber").count().alias("lines"))
                .to_pandas()
            ),
            "check order_lines": lambda: (
                self._scan(curated, "order_lines")
                .agg(col("line").count().alias("lines"), col("revenue").sum())
                .to_pandas()
            ),
            "check daily_revenue": lambda: (
                self._scan(curated, "daily_revenue")
                .agg(col("lines").sum(), col("revenue").sum())
                .to_pandas()
            ),
        }


# What Daft does not run as it is in tpch_sql/, written in another way
DAFT_SQL = {
    # (it adds up the revenues twice, in another order each time)
    15: sql_of(15).replace(
        "total_revenue = (SELECT MAX(total_revenue)",
        "total_revenue >= (SELECT MAX(total_revenue) * 0.999999999999",
    ),
    # an order has another supplier if its first and last ones differ
    21: """
        WITH late AS (
            SELECT l_orderkey, l_suppkey FROM lineitem
            WHERE l_receiptdate > l_commitdate
        ),
        every AS (
            SELECT l_orderkey AS every_key FROM lineitem
            GROUP BY l_orderkey HAVING MIN(l_suppkey) <> MAX(l_suppkey)
        ),
        alone AS (
            SELECT l_orderkey AS alone_key FROM late
            GROUP BY l_orderkey HAVING MIN(l_suppkey) = MAX(l_suppkey)
        )
        SELECT s_name, COUNT(*) AS numwait
        FROM late
        JOIN supplier ON s_suppkey = l_suppkey
        JOIN nation ON s_nationkey = n_nationkey
        JOIN orders ON o_orderkey = l_orderkey
        JOIN every ON every_key = l_orderkey
        JOIN alone ON alone_key = l_orderkey
        WHERE n_name = 'SAUDI ARABIA' AND o_orderstatus = 'F'
        GROUP BY s_name ORDER BY numwait DESC, s_name LIMIT 100
    """,
    22: sql_of(22)
    .replace("SUBSTRING(c_phone FROM 1 FOR 2)", "LEFT(c_phone, 2)")
    .replace("SUBSTRING(peer.c_phone FROM 1 FOR 2)", "LEFT(peer.c_phone, 2)"),
}


def engine(name: str, url: str, cluster: bool = False) -> DuckDB | Polars | Daft:
    """``url`` is a folder that it reads, for the storage account."""
    os.environ.setdefault("DO_NOT_TRACK", "1")
    if name == "daft":
        return Daft(url, cluster)
    return {"duckdb": DuckDB, "polars": Polars}[name](url)
