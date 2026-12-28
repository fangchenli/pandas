"""
Writes the raw files of the pipeline: TPC-H, as a shop would deliver it.

``orders`` and ``lineitem`` come as CSV files and the smaller tables as Parquet. About
one order line in 500 is delivered twice, and one in 1,000 has no
quantity. The rows are made on the machines of a Ray cluster, or here with ``--here``,
and written to a folder or a URL. Files that exist are kept, so this can run again after
a failure.

    python make_raw.py --scale 100 --raw abfss://raw@ACCOUNT.dfs.core.windows.net/tpch-100

``--clean`` writes the tables for ``queries.py``: all as Parquet, with every row once.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import pyarrow as pa
import pyarrow.parquet as pq

from pandas.lazy import files

# files at scale 1, of 100 to 200 MB each
CSV_TABLES = {"lineitem": 6, "orders": 1.5}
PARQUET_TABLES = {
    "partsupp": 1,
    "part": 0.2,
    "customer": 0.2,
    "supplier": 0.02,
    "nation": 0,
    "region": 0,
}
TWICE, NO_QUANTITY = 500, 1_000


def make_file(
    raw: str, scale: float, table: str, part: int, parts: int, clean: bool = False
) -> tuple[int, bool]:
    """Write one file. Returns its size and whether it was made now."""
    ending = "csv" if table in CSV_TABLES and not clean else "parquet"
    folder = files.joined(raw, table)
    out = files.joined(folder, f"{part:05d}.{ending}")
    if files.is_file(out):
        return files.file_size(out), False
    files.make_folder(folder)
    with tempfile.TemporaryDirectory() as made:
        # beside this Python, which need not be on the path of a Ray worker
        command = [str(Path(sys.executable).parent / "tpchgen-cli")]
        command += [ending, "-q", "-n", "1", "-s", f"{scale:g}", "-T", table]
        command += ["-o", made]
        if parts > 1:
            command += ["--parts", str(parts), "--part", str(part)]
        subprocess.run(command, check=True)
        (path,) = Path(made).rglob(f"*.{ending}")
        if ending == "parquet":
            path = _plain(path)
        elif table == "lineitem":
            path = _as_delivered(path)
        with open(path, "rb") as source, files.create(out) as target:
            while chunk := source.read(1 << 23):
                target.write(chunk)
        return path.stat().st_size, True


def _as_delivered(path: Path) -> Path:
    """Order lines with rows that are there twice, and some without a quantity."""
    out = path.with_suffix(".delivered")
    again = []
    with open(path, "rb") as source, open(out, "wb") as target:
        target.write(source.readline())
        for i, line in enumerate(source):
            if i % TWICE == 7:
                again.append(line)
            if i % NO_QUANTITY == 11:
                fields = line.split(b",", 5)
                fields[4] = b""
                line = b",".join(fields)
            target.write(line)
        target.writelines(again)
    return out


def _plain(path: Path) -> Path:
    """Decimals as floats, dates as times, and text as strings."""
    table = pq.read_table(path)
    fields = []
    for field in table.schema:
        if pa.types.is_decimal(field.type):
            field = field.with_type(pa.float64())
        elif pa.types.is_date(field.type):
            field = field.with_type(pa.timestamp("ms"))
        elif pa.types.is_string_view(field.type):
            field = field.with_type(pa.string())
        fields.append(field)
    out = path.with_suffix(".plain")
    pq.write_table(table.cast(pa.schema(fields)), out)
    return out


def jobs(raw: str, scale: float, clean: bool) -> list[tuple]:
    found = []
    for table, n in {**CSV_TABLES, **PARQUET_TABLES}.items():
        parts = max(1, round(n * scale))
        found += [(raw, scale, table, i + 1, parts, clean) for i in range(parts)]
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--raw", required=True, help="a folder or a URL")
    parser.add_argument("--clean", action="store_true", help="for the queries")
    parser.add_argument("--here", action="store_true", help="without a Ray cluster")
    parser.add_argument("--machines", type=int, default=3, help="to wait for")
    args = parser.parse_args()

    start = time.perf_counter()
    todo = jobs(args.raw, args.scale, args.clean)
    if args.here:
        with ThreadPoolExecutor(4) as pool:
            made = [f.result() for f in [pool.submit(make_file, *job) for job in todo]]
    else:
        import on_machines
        import ray

        ray.init(address="auto", log_to_driver=False)
        on_machines.machines(args.machines)
        task = ray.remote(num_cpus=1)(make_file)
        made = ray.get([task.remote(*job) for job in todo])
    print(
        f"{args.raw}: {len(made)} files, {sum(size for size, _ in made) / 1e9:.1f} GB, "
        f"{sum(new for _, new in made)} made now, {time.perf_counter() - start:.0f} s"
    )


if __name__ == "__main__":
    main()
