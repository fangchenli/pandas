"""
Writes the TPC-H tables on every machine of the cluster.

``tpchgen-cli`` makes the same rows everywhere, so nothing is copied and every
machine has all files under the same path. Decimals are stored as float64,
dates as timestamps and text as strings. Files that exist are kept, so this
can run again after a failure.

    python make_data.py --scale 100 --out /data --machines 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import on_machines
import pyarrow as pa
import pyarrow.parquet as pq
import ray

ROWS_PER_GROUP = 1 << 20
# rows at scale 1
TABLES = {
    "lineitem": 6_000_000,
    "orders": 1_500_000,
    "partsupp": 800_000,
    "part": 200_000,
    "customer": 150_000,
    "supplier": 10_000,
    "nation": 0,
    "region": 0,
}


def _plain_type(dtype: pa.DataType) -> pa.DataType:
    if pa.types.is_decimal(dtype):
        return pa.float64()
    if pa.types.is_date(dtype):
        return pa.timestamp("ns")
    if pa.types.is_string_view(dtype):
        return pa.string()
    return dtype


def make_part(target: Path, scale: float, name: str, part: int, parts: int) -> None:
    out = target / name / f"{part:04d}.parquet"
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target) as made:
        # beside this Python, which need not be on the path of a Ray worker
        command = [str(Path(sys.executable).parent / "tpchgen-cli")]
        command += ["parquet", "-q", "-n", "1", "-s", f"{scale:g}"]
        command += ["-T", name, "-o", made]
        if parts > 1:
            command += ["--parts", str(parts), "--part", str(part)]
        subprocess.run(command, check=True)
        (raw,) = Path(made).rglob("*.parquet")
        source = pq.ParquetFile(raw)
        schema = pa.schema([(f.name, _plain_type(f.type)) for f in source.schema_arrow])
        whole = Path(made) / "whole"
        with pq.ParquetWriter(whole, schema) as writer:
            rows: list[pa.Table] = []
            for batch in source.iter_batches(1 << 17):
                rows.append(pa.Table.from_batches([batch]).cast(schema))
                if sum(map(len, rows)) >= ROWS_PER_GROUP:
                    writer.write_table(pa.concat_tables(rows))
                    rows = []
            if rows:
                writer.write_table(pa.concat_tables(rows))
        # a file that is there is complete
        whole.rename(out)


def make(target: Path, scale: float, threads: int) -> tuple[float, str]:
    """Write all tables. Returns the bytes in GB and a digest of the files."""
    jobs = []
    for name, rows in TABLES.items():
        # a few row groups in each file
        parts = max(1, round(rows * scale / (4 * ROWS_PER_GROUP)))
        jobs += [(target, scale, name, i + 1, parts) for i in range(parts)]
    with ThreadPoolExecutor(threads) as pool:
        for done in [pool.submit(make_part, *job) for job in jobs]:
            done.result()
    digest = hashlib.sha256()
    size = 0
    for file in sorted(target.glob("*/[0-9]*.parquet")):
        size += file.stat().st_size
        # with the place, size and range of every column
        footer = pq.read_metadata(file).to_dict()
        digest.update(f"{file.relative_to(target)} {footer}".encode())
    return size / 1e9, digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", type=float, default=100)
    parser.add_argument("--out", type=Path, default=Path("/data"))
    parser.add_argument("--machines", type=int, default=4)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()

    ray.init(address="auto", log_to_driver=False)
    nodes = on_machines.machines(args.machines)
    start = time.perf_counter()
    target = args.out / f"tpch-{args.scale:g}"
    made = on_machines.on_each(nodes, make, target, args.scale, args.threads)
    if len({digest for _, digest in made}) != 1:
        raise SystemExit(f"the machines have different files in {target}")
    print(
        f"{target}: {made[0][0]:.1f} GB, the same on {len(nodes)} machines, "
        f"after {time.perf_counter() - start:.0f} s"
    )


if __name__ == "__main__":
    main()
