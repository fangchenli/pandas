"""Which code leaves cores idle, from a profile of all threads by chronon.

    pip install chronon-profiler
    chronon run -r 1k -f gecko -o q.json -- python loop_of_a_query.py
    python lazy_dev/benchmarks/idle_cores.py q.json --threads 16

The Firefox format (``gecko``) tells for each thread when it was on a core, and has a
stack for each millisecond. While fewer threads run than there could, the idle cores
are blamed on what runs. ``alone`` is the share of the time in which that code was the
only one to run.

With ``--under NAME`` only the time counts in which some thread is inside a function of
that name (a loop, without the start of the program).
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
import gzip
import json
from pathlib import Path
from typing import (
    Any,
    NamedTuple,
)

STEP = 0.25  # ms from one look at the threads to the next
RECENT = 2.0  # ms: a thread without a sample since then rests
# Files that only hand on work
PASSING = ("threads.py", "threading.py", "thread.py")


class Thread(NamedTuple):
    times: list[float]
    labels: list[str]
    inside: list[bool]
    on_core: list[tuple[float, float]]


def stack(thread: dict[str, Any], strings: list[str], i: int | None) -> list[Any]:
    """The (function, file, line) of a sample, the innermost first."""
    stacks, frames, functions = (
        thread[name] for name in ("stackTable", "frameTable", "funcTable")
    )
    out = []
    while i is not None and i >= 0:
        frame = stacks["frame"][i]
        function = frames["func"][frame]
        file = (functions.get("fileName") or {function: None})[function]
        out.append(
            (
                strings[functions["name"][function]],
                "" if file is None else strings[file],
                frames["line"][frame],
            )
        )
        i = stacks["prefix"][i]
    return out


def label(found: list[Any], depth: int) -> str | None:
    """The innermost functions of the engine; None for a worker that waits for work."""
    own = [
        f"{name.replace('.<locals>', '')}:{line}"
        for name, file, line in found
        # (some files come without their folder)
        if ("/lazy/" in file or "/" not in file) and not file.endswith(PASSING)
    ]
    if own:
        return " < ".join(own[:depth])
    if found and found[0][0].endswith("_worker"):
        return None
    return "(other) " + " < ".join(f"{name}:{line}" for name, _, line in found[:depth])


def read(path: Path, depth: int, under: str) -> list[Thread]:
    data = path.read_bytes()
    profile = json.loads(gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data)
    shared = profile["shared"]
    strings = shared.get("stringArray") or shared["stringTable"]
    out = []
    for thread in profile["threads"]:
        samples, now = thread["samples"], 0.0
        times = samples.get("time") or []
        for delta in () if times else samples["timeDeltas"]:
            now += delta
            times.append(now)
        known: dict[int | None, tuple[str, bool]] = {}
        for i in set(samples["stack"]):
            found = stack(thread, strings, i)
            inside = any(name.split(".")[-1] == under for name, *_ in found)
            known[i] = label(found, depth) or "", inside
        markers = thread["markers"]
        on_core = [
            (markers["startTime"][i], markers["endTime"][i])
            for i in range(markers["length"])
            if (markers["data"][i] or {}).get("type") == "OnCPU"
        ]
        each = [known[i] for i in samples["stack"]]
        out.append(Thread(times, [a for a, _ in each], [b for _, b in each], on_core))
    return out


def running(thread: Thread, at: float) -> str:
    """What ``thread`` runs on a core at this time; empty if nothing."""
    span = bisect_right(thread.on_core, (at, float("inf"))) - 1
    sample = bisect_right(thread.times, at + STEP) - 1
    if span < 0 or thread.on_core[span][1] < at or sample < 0:
        return ""
    return thread.labels[sample] if at - thread.times[sample] < RECENT else ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("profile", type=Path)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--depth", type=int, default=3, help="functions of a line")
    parser.add_argument("--under", default="", help="only the time inside this one")
    args = parser.parse_args()

    threads = read(args.profile, args.depth, args.under)
    inside = [
        time
        for thread in threads
        for time, counts in zip(thread.times, thread.inside, strict=True)
        if counts or not args.under
    ]
    if not inside:
        raise SystemExit(f"no sample inside of {args.under}")
    at, end, looks = min(inside), max(inside), 0
    busy: Counter[int] = Counter()
    idle: Counter[str] = Counter()
    alone: Counter[str] = Counter()
    while at < end:
        now = [what for thread in threads if (what := running(thread, at))]
        looks += 1
        busy[min(len(now), args.threads)] += 1
        for what in now if len(now) < args.threads else ():
            idle[what] += (args.threads - len(now)) / len(now)
        if len(now) == 1:
            alone[now[0]] += 1
        at += STEP
    shares = " ".join(f"{n}:{busy[n] / looks:.0%}" for n in sorted(busy))
    print(f"{end - min(inside):.0f} ms, share of it with so many threads on a core:")
    print(f"  {shares}")
    print("idle cores, share of all, and what ran meanwhile:")
    for what, cores in idle.most_common(args.top):
        share = cores / looks / args.threads
        print(f"  {share:6.1%}  alone {alone[what] / looks:6.1%}  {what}")


if __name__ == "__main__":
    main()
