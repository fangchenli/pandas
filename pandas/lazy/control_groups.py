"""The control groups of Linux, by which containers get a part of a machine."""

from __future__ import annotations

from pathlib import Path

_ROOT = Path("/sys/fs/cgroup")


def control_groups(kind: str) -> list[Path]:
    """The folders of the groups that this process is in and that may limit ``kind``
    (``memory`` or ``cpu``), the innermost first."""
    try:
        own = Path("/proc/self/cgroup").read_text(encoding="ascii")
    except (OSError, ValueError):
        return []
    found = []
    for line in own.splitlines():
        _, names, path = line.split(":", 2)
        if names and kind not in names.split(","):
            continue
        root = _ROOT / kind if names else _ROOT
        group = root / path.strip("/")
        for at in (group, *group.parents):
            found.append(at)
            if at == root:
                break
    return found
