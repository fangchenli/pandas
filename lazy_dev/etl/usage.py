"""
How busy the machines are, for each step of a job.

A thread on every machine reads the counters of its kernel once a second. They are those
of the whole machine, also in a pod, and each machine runs one pod. ``Usage.of`` gives
the averages and the highest values between two times:

- ``cpu``: the share of all cores that worked. ``waits``: the share that was idle with a
  request to a disk open.
- ``memory_gb``: what programs and Ray's store hold, without the system's file cache.
- ``received_gb``, ``sent_gb``: over the network. Between workers, a byte is sent once
  and received once; what comes from or goes to Blob storage is only in one of the two.
- ``disk_read_gb``, ``disk_written_gb``: temporary files and Ray's spilled values.
- ``uneven``: the busiest machine's work over the average one's. 1 is perfect.
- ``slots``: the share of the time that Ray's places for tasks had one (cluster only).
"""

from __future__ import annotations

import os
from pathlib import Path
import threading
import time

EVERY = 1.0
TICK = os.sysconf("SC_CLK_TCK")
SUMS = ("received_gb", "sent_gb", "disk_read_gb", "disk_written_gb")


def _counters() -> dict[str, float]:
    cpu = [int(x) for x in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:]]
    memory = {
        name: int(rest.split()[0]) * 1024 / 1e9
        for name, rest in (
            line.split(":", 1)
            for line in Path("/proc/meminfo").read_text().splitlines()
        )
    }
    received = sent = read = written = 0
    for line in Path("/proc/net/dev").read_text().splitlines()[2:]:
        name, rest = line.split(":", 1)
        # (not the links of a Kubernetes node to its pods, which count bytes again)
        if name.strip().startswith(("eth", "en")):
            fields = rest.split()
            received += int(fields[0])
            sent += int(fields[8])
    disks = {d.name for d in Path("/sys/block").iterdir()}
    for line in Path("/proc/diskstats").read_text().splitlines():
        fields = line.split()
        if fields[2] in disks and not fields[2].startswith(("loop", "ram", "dm-")):
            read += int(fields[5]) * 512
            written += int(fields[9]) * 512
    return {
        "at": time.time(),
        # user, nice, system, interrupts (guests are in user already)
        "busy": (sum(cpu[:3]) + sum(cpu[5:7])) / TICK,
        "waiting": cpu[4] / TICK,
        "memory_gb": memory["MemTotal"] - memory["MemAvailable"],
        "received_gb": received / 1e9,
        "sent_gb": sent / 1e9,
        "disk_read_gb": read / 1e9,
        "disk_written_gb": written / 1e9,
    }


class Sampler:
    """The counters of this machine since it was made."""

    def __init__(self) -> None:
        self.cores = os.cpu_count() or 1
        self._samples = [_counters()]
        threading.Thread(target=self._sample, daemon=True).start()

    def _sample(self) -> None:
        while True:
            time.sleep(EVERY)
            self._samples.append(_counters())

    def samples(self) -> tuple[int, list[dict[str, float]]]:
        return self.cores, [*self._samples, _counters()]


def _between(
    samples: list[dict[str, float]], start: float, end: float
) -> list[dict[str, float]]:
    """The samples in between, and the counters at both ends, in proportion to the time
    between the samples around them."""

    def at(when: float) -> dict[str, float]:
        after = next((s for s in samples if s["at"] >= when), samples[-1])
        before = next((s for s in reversed(samples) if s["at"] <= when), samples[0])
        span = after["at"] - before["at"]
        part = (when - before["at"]) / span if span > 0 else 0.0
        return {k: before[k] + part * (after[k] - before[k]) for k in before}

    inside = [s for s in samples if start < s["at"] < end]
    return [at(start), *inside, at(end)]


class Usage:
    """The machines of the Ray cluster, or without ``nodes`` this one."""

    def __init__(self, nodes: list[dict] | None = None) -> None:
        self._nodes = nodes
        if nodes is None:
            self._here = Sampler()
            return
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        actor = ray.remote(num_cpus=0)(Sampler)
        self._samplers = [
            actor.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(n["NodeID"], False)
            ).remote()
            for n in nodes
        ]
        self._last: dict[int, tuple[int, list]] = {}
        self.machines()

    def machines(self) -> list[tuple[int, list[dict[str, float]]]]:
        """The cores and the samples of each. Of one that is gone, its last ones."""
        if self._nodes is None:
            return [self._here.samples()]
        import ray

        for i, sampler in enumerate(self._samplers):
            try:
                self._last[i] = ray.get(sampler.samples.remote(), timeout=30)
            except ray.exceptions.RayError:
                print(f"no measurements from machine {i} any more", flush=True)
        return [self._last[i] for i in sorted(self._last)]

    def of(self, start: float, end: float) -> dict[str, object]:
        """What the machines did between two times of ``time.time()``."""
        each = []
        for cores, samples in self.machines():
            inside = _between(samples, start, end)
            first, last = inside[0], inside[-1]
            seconds = max(end - start, 1e-9)
            each.append(
                {
                    "cpu": (last["busy"] - first["busy"]) / cores / seconds,
                    "waits": (last["waiting"] - first["waiting"]) / cores / seconds,
                    "memory_gb": max(s["memory_gb"] for s in inside),
                    **{name: last[name] - first[name] for name in SUMS},
                }
            )
        cpu = [machine["cpu"] for machine in each]
        mean = sum(cpu) / len(cpu)
        return {
            "cpu": round(mean, 3),
            "waits": round(sum(m["waits"] for m in each) / len(each), 3),
            "uneven": round(max(cpu) / mean, 2) if mean else 1.0,
            "most_memory_gb": round(max(m["memory_gb"] for m in each), 1),
            **{name: round(sum(m[name] for m in each), 3) for name in SUMS},
            "machines": [{k: round(v, 3) for k, v in m.items()} for m in each],
        }


def slots(
    windows: dict[str, tuple[float, float]], places: int
) -> dict[str, dict[str, float]]:
    """For each window, the share of the time that the ``places`` for tasks of the Ray
    cluster ran one, and the seconds of its tasks by kind."""
    import ray

    # (Ray's processes report what they ran every second or so)
    time.sleep(3)
    try:
        events = ray.timeline()
    except Exception as error:
        print(f"no record of the tasks: {type(error).__name__}: {error}", flush=True)
        return {}
    ran = [
        (event["ts"] / 1e6, event["dur"] / 1e6)
        for event in events
        if event.get("cat") == "task:execute"
    ]
    found = {}
    for name, (start, end) in windows.items():
        inside = [max(0.0, min(at + took, end) - max(at, start)) for at, took in ran]
        inside = [seconds for seconds in inside if seconds]
        found[name] = {
            "slots": round(sum(inside) / places / max(end - start, 1e-9), 3),
            "tasks": len(inside),
            "task_seconds": round(sum(inside), 1),
        }
    return found


def line(used: dict) -> str:
    """The main numbers in one line."""
    return (
        f"cpu {used['cpu']:4.0%}, uneven {used['uneven']:.2f}, "
        f"memory {used['most_memory_gb']:.0f} GB, "
        f"network in {used['received_gb']:.1f} out {used['sent_gb']:.1f} GB, "
        f"disk in {used['disk_read_gb']:.1f} out {used['disk_written_gb']:.1f} GB"
    )
