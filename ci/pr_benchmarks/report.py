"""
Turn the results of a benchmark run into a pull request comment.

The results come from a machine that ran pull request code, so nothing in them
is trusted: names are cleaned, and anything that is not a number is dropped.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
from statistics import median

MAX_BYTES = 20_000_000
MAX_ROWS = 30
FACTOR = 1.1
SCALES = {
    "seconds": ((1, "s"), (1e-3, "ms"), (1e-6, "μs"), (1e-9, "ns")),
    "bytes": ((2**30, "GiB"), (2**20, "MiB"), (2**10, "KiB"), (1, "B")),
}


def numbers(value: object) -> list[float]:
    if not isinstance(value, list):
        return []
    return [
        float(v)
        for v in value[:10]
        if isinstance(v, (int, float))
        and not isinstance(v, bool)
        and math.isfinite(v)
        and v > 0
    ]


def count(value: object) -> int:
    return value if isinstance(value, int) and 0 <= value < 10**6 else 0


def clean(name: object) -> str:
    """Text that is safe inside a code span in a table."""
    text = re.sub(r"[^\w .,:;'\"()\[\]{}<>=+*/%-]", "?", str(name)[:300])
    return text if len(text) <= 140 else f"{text[:137]}..."


def show(value: float, unit: object) -> str:
    for size, label in SCALES.get(unit, ()) if isinstance(unit, str) else ():
        if value >= size:
            return f"{value / size:.3g} {label}"
    return f"{value:.3g}"


def compare(timings: object) -> dict[str, list]:
    """
    Sort the timings into slower, faster, same and failed.

    A difference counts only if the middle values are 10% apart and every run of
    one version was slower than every run of the other. In a test of one build
    against itself, that removed all the false alarms.
    """
    groups: dict[str, list] = {"slower": [], "faster": [], "same": [], "failed": []}
    for timing in timings if isinstance(timings, list) else ():
        if not isinstance(timing, dict):
            continue
        base, head = numbers(timing.get("base")), numbers(timing.get("head"))
        name = clean(timing.get("name"))
        if not base or not head:
            # A benchmark that is new or that the old version cannot run.
            groups["failed"].append((name, bool(base), bool(head)))
            continue
        ratio = median(head) / median(base)
        row = (ratio, name, median(base), median(head), timing.get("unit"))
        if ratio > FACTOR and min(head) > max(base):
            groups["slower"].append(row)
        elif ratio < 1 / FACTOR and max(head) < min(base):
            groups["faster"].append(row)
        else:
            groups["same"].append(row)
    groups["slower"].sort(key=lambda row: -row[0])
    groups["faster"].sort(key=lambda row: row[0])
    return groups


def table(title: str, rows: list) -> list[str]:
    if not rows:
        return []
    lines = [f"### {title}", "", "| Before | After | Ratio | Benchmark |"]
    lines.append("| ---: | ---: | ---: | --- |")
    for ratio, name, before, after, unit in rows[:MAX_ROWS]:
        lines.append(
            f"| {show(before, unit)} | {show(after, unit)} | {ratio:.2f} | `{name}` |"
        )
    if len(rows) > MAX_ROWS:
        lines.append(f"\n{len(rows) - MAX_ROWS} more are in the full results.")
    return [*lines, ""]


def write_comment(results: dict, base: str, head: str, url: str, pattern: str) -> str:
    groups = compare(results.get("timings"))
    total = sum(len(rows) for rows in groups.values())
    link = f"[Full results and log]({url})"
    commits = f"`{head[:9]}` against `{base[:9]}`"
    rounds = count(results.get("rounds"))
    if "timings" not in results or (total and not rounds):
        return f"The benchmark run for {commits} did not finish. {link}\n"
    related = count(results.get("related"))
    if not total:
        what = f"match `{clean(pattern)}`" if pattern else "run the code that changed"
        return f"No benchmarks {what} in {commits}. {link}\n"

    slower, faster = len(groups["slower"]), len(groups["faster"])
    if slower or faster:
        summary = f"**{slower} slower, {faster} faster**, {len(groups['same'])} same"
    else:
        summary = "**No change in speed**"
    chosen = f"{total} timings"
    if related > total:
        chosen += f" out of {related} that "
        chosen += "match" if pattern else "run the changed code"
    elif not pattern:
        chosen += " that run the changed code"
    lines = [f"{summary} in {chosen}: {commits}.", ""]
    lines += table("Slower", groups["slower"])
    lines += table("Faster", groups["faster"])
    if groups["failed"]:
        only_head = sum(head and not base for _, base, head in groups["failed"])
        only_base = sum(base and not head for _, base, head in groups["failed"])
        neither = len(groups["failed"]) - only_head - only_base
        parts = [
            f"{n} {text}"
            for n, text in (
                (only_base, "worked only before the change"),
                (only_head, "worked only after the change"),
                (neither, "did not work in either version"),
            )
            if n
        ]
        lines += [f"Not compared: {', '.join(parts)}.", ""]
    machine = clean(results.get("machine") or "unknown machine")
    lines.append(
        f"<sub>Both versions took turns on one `{machine}`, {rounds} runs each. "
        f"Changes under 10%, or within the noise, count as the same. {link}</sub>"
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results")
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--pattern", default="")
    args = parser.parse_args()

    path = Path(args.results)
    results = {}
    if path.exists() and path.stat().st_size <= MAX_BYTES:
        try:
            results = json.loads(path.read_text())
        except ValueError:
            pass
    if not isinstance(results, dict):
        results = {}
    print(write_comment(results, args.base, args.head, args.url, args.pattern))


if __name__ == "__main__":
    main()
