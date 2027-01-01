"""
What the machines of the cluster were worth: the reports of ``queries.py`` or
``pipeline.py`` side by side, as a Markdown table.

    python compare.py one=engine-....json duckdb=duckdb-....json \\
        1=cluster1-....json 3=cluster3-....json

A name that is a number is a cluster of so many machines. ``one`` is the engine alone.
Speedups are over ``one``, and efficiency is the speedup for each machine: 100% means
that a query costs the same on the cluster and finishes that much earlier.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

# dollars an hour of a worker, and of the machine with Ray's head (December 2026)
WORKER, HEAD = 1.162, 0.344


def read(path: str) -> dict[str, dict]:
    report = json.loads(Path(path).read_text())
    return report.get("queries") or report["steps"]


def seconds(run: dict | None) -> float | None:
    if run is None or "error" in run:
        return None
    took = run["seconds"]
    return min(took) if isinstance(took, list) else took


def main() -> None:
    reports = dict(arg.split("=", 1) for arg in sys.argv[1:])
    runs = {name: read(path) for name, path in reports.items()}
    clusters = [name for name in runs if name.isdigit()]
    names = list(next(iter(runs.values())))
    head = ["", *(f"{n} machine(s)" if n in clusters else n for n in runs)]
    head += [f"speedup {n}" for n in clusters] + [f"efficiency {n}" for n in clusters]
    head += [f"cpu {n}" for n in runs] + [f"slots {n}" for n in clusters]
    head += [f"uneven {n}" for n in clusters]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    # only what every one of them finished counts in the totals
    whole = [name for name in names if all(seconds(r.get(name)) for r in runs.values())]
    total = {n: sum(seconds(r[name]) for name in whole) for n, r in runs.items()}
    for name in names:
        ran = {n: seconds(r.get(name)) for n, r in runs.items()}
        cells = [name, *("failed" if t is None else f"{t:.2f}" for t in ran.values())]
        faster = {
            n: ran["one"] / ran[n] if ran.get("one") and ran[n] else None
            for n in clusters
        }
        cells += ["" if f is None else f"{f:.2f}x" for f in faster.values()]
        cells += ["" if f is None else f"{f / int(n):.0%}" for n, f in faster.items()]
        for field, of in (("cpu", runs), ("slots", clusters), ("uneven", clusters)):
            for n in of:
                run = runs[n].get(name) or {}
                value = run.get("usage", {}).get(field, run.get(field))
                if value is None:
                    cells.append("")
                else:
                    cells.append(
                        f"{value:.2f}" if field == "uneven" else f"{value:.0%}"
                    )
        print("| " + " | ".join(cells) + " |")

    print(f"\n{len(whole)} of {len(names)} finished everywhere:")
    for n, all_seconds in total.items():
        machines = int(n) if n in clusters else 1
        price = (machines * WORKER + (HEAD if n in clusters else 0)) / 3600
        used = [
            runs[n][name]["usage"]["cpu"] * seconds(runs[n][name]) for name in whole
        ]
        text = f"- {n}: {all_seconds:.1f} s, ${all_seconds * price:.3f}"
        text += f", cpu {sum(used) / all_seconds:.0%}"
        if n in clusters and "one" in total:
            faster = total["one"] / all_seconds
            text += f", {faster:.2f}x, efficiency {faster / machines:.0%}"
        print(text)


if __name__ == "__main__":
    main()
