"""
How the 22 TPC-H queries cut into stages for several workers.

Plans every query with ``pandas.lazy.distributed`` for a target scale factor
and counts the exchanges, twice: with the planner's own row estimates, and
with measured row counts. Nothing runs distributed. Row counts are measured
by running every node of each plan on one machine at two small scales; a
node's growth between them gives its size at the target scale.

Data: ``tpchgen-cli parquet -s 0.1 --output-dir DIR/0.1`` and the same for 1.
Decimals are read as float64, dates as datetime64 and strings as str.

    python count_exchanges.py DIR --target 100
    python count_exchanges.py DIR --target 100 --show 21
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import bench_tpch
import pyarrow as pa
import pyarrow.parquet as pq

from pandas.lazy import scan
from pandas.lazy.distributed import plan_distributed
from pandas.lazy.frame import LazyDataFrame

if TYPE_CHECKING:
    from pandas.lazy.plan import LogicalPlan

SCALES = (0.1, 1.0)
KINDS = ("hash", "range", "broadcast", "gather", "summary")


class ScanTable:
    """A scan where the query functions expect a table."""

    def __init__(self, frame):
        self._frame = frame

    def select(self, *exprs):
        return self._frame.select(*exprs) if exprs else self._frame

    def __getattr__(self, name):
        return getattr(self._frame, name)


def _plain_type(dtype: pa.DataType) -> pa.DataType:
    if pa.types.is_decimal(dtype):
        return pa.float64()
    if pa.types.is_date(dtype):
        return pa.timestamp("ns")
    if pa.types.is_string_view(dtype):
        return pa.string()
    return dtype


def prepare(data: Path, scale: float) -> Path:
    """The tables of one scale with pandas' usual types."""
    source, target = data / f"{scale:g}", data / f"{scale:g}-plain"
    target.mkdir(exist_ok=True)
    for name in bench_tpch.TABLES:
        out = target / f"{name}.parquet"
        if out.exists():
            continue
        table = pq.read_table(source / f"{name}.parquet")
        schema = pa.schema([(f.name, _plain_type(f.type)) for f in table.schema])
        pq.write_table(table.cast(schema), out)
    return target


def optimized_plan(query: int, tables: Path) -> LogicalPlan:
    frames = {
        name: ScanTable(scan(str(tables / f"{name}.parquet")))
        for name in bench_tpch.TABLES
    }
    return bench_tpch.QUERIES[query][0](frames)._get_optimized_plan()


def nodes(plan: LogicalPlan) -> list[LogicalPlan]:
    """Every node once, inputs in order."""
    found: dict[int, LogicalPlan] = {}

    def visit(node):
        if id(node) not in found:
            found[id(node)] = node
            for child in node.children():
                visit(child)

    visit(plan)
    return list(found.values())


def row_count(node: LogicalPlan) -> int:
    frame = LazyDataFrame(node, node.resolve_schema())
    # as planned: no optimizer, so the count is of this very node
    return len(frame.collect(use_physical_planner=True, optimize=False))


def set_rows(plan: LogicalPlan, rows: list[int | None]) -> None:
    """Make the planner see ``rows`` as the estimates of the plan's nodes."""
    for node, n in zip(nodes(plan), rows, strict=True):
        node.estimate_row_count = lambda n=n: n


def at_scale(small: int, large: int, target: float) -> int:
    """A count extrapolated from its growth between the two scales."""
    step = SCALES[1] / SCALES[0]
    growth = min(step, max(1.0, large / max(small, 1)))
    power = 1.0
    remaining = target / SCALES[1]
    while remaining >= step * 0.999:
        power *= growth
        remaining /= step
    return int(large * power)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--target", type=float, default=100, help="1, 10, 100, ...")
    parser.add_argument("--show", type=int, nargs="*", default=[])
    args = parser.parse_args()

    bench_tpch._lp = lambda t: t._frame if isinstance(t, ScanTable) else t.lazy()
    small, large = (prepare(args.data, scale) for scale in SCALES)
    print("| Query | Stages | " + " | ".join(KINDS) + " | not split | positions |")
    print("|---" * (len(KINDS) + 4) + "|")
    totals = {"estimated": Counter(), "measured": Counter()}
    errors = []
    for query in sorted(bench_tpch.QUERIES):
        plan = optimized_plan(query, large)
        counted = [
            [row_count(node) for node in nodes(p)]
            for p in (optimized_plan(query, small), plan)
        ]
        if len(counted[0]) != len(counted[1]):
            # the optimizer chose another shape at the small scale: take
            # every node to grow with the data
            counted[0] = [n // 10 for n in counted[1]]
        estimates = [node.estimate_row_count() for node in nodes(plan)]
        errors += [
            (query, repr(node)[:60], est, real)
            for node, est, real in zip(nodes(plan), estimates, counted[1], strict=True)
        ]
        # an estimate grows with the tables it is made from
        by_source = {"estimated": [], "measured": []}
        for est, a, b in zip(estimates, *counted, strict=True):
            real = at_scale(a, b, args.target)
            by_source["measured"].append(real)
            by_source["estimated"].append(
                None if est is None else int(est * real / max(b, 1))
            )
        for source, rows in by_source.items():
            set_rows(plan, rows)
            staged = plan_distributed(plan)
            counts = [staged.count(kind) for kind in KINDS]
            moved = [e for e in staged.exchanges if e.kind != "summary"]
            positions = sum(e.with_positions for e in moved)
            cells = [len(staged.stages), *counts, len(staged.fallbacks), positions]
            print(f"| q{query} {source} | " + " | ".join(map(str, cells)) + " |")
            totals[source].update(dict(zip(KINDS, counts, strict=True)))
            totals[source]["queries with positions"] += positions > 0
            totals[source]["queries with a hash or range"] += counts[0] + counts[1] > 0
            totals[source]["not split"] += len(staged.fallbacks)
            if query in args.show:
                print(f"\n{staged.to_text()}\n")
    for source, total in totals.items():
        print(source, dict(total))
    print("\nLargest estimation errors at scale 1 (rows estimated, measured):")
    errors.sort(key=lambda e: -_ratio(e[2], e[3]))
    for query, node, est, real in errors[:12]:
        print(f"q{query} {node}: {est:,} vs {real:,} ({_ratio(est, real):.0f}x)")


def _ratio(a: int | None, b: int) -> float:
    a, b = max(a or 1, 1), max(b, 1)
    return max(a / b, b / a)


if __name__ == "__main__":
    main()
