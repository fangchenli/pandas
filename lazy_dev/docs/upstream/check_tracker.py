#!/usr/bin/env python
"""Look up the upstream issues and pull requests that TRACKER.md names.

Prints each one whose state on GitHub is not the state in the table, and each
one that has had activity since the date of the last check. Needs ``gh``; only
its search is used, which reads any public repository. Takes about two seconds
for each number (the search allows 30 requests a minute).

    python lazy_dev/docs/upstream/check_tracker.py
"""

import json
from pathlib import Path
import re
import subprocess
import time

TRACKER = Path(__file__).with_name("TRACKER.md")
REPOS = {
    "arrow": "apache/arrow",
    "duckdb": "duckdb/duckdb",
    "datafusion": "apache/datafusion",
    "datafusion-python": "apache/datafusion-python",
    "numpy": "numpy/numpy",
    "pandas": "pandas-dev/pandas",
    "sqlglot": "tobymao/sqlglot",
}


def look_up(repo: str, number: int) -> dict | None:
    for kind in ("issue", "pull-request"):
        query = f"q=repo:{repo} is:{kind} {number}"
        command = ["gh", "api", "-X", "GET", "search/issues", "-f", query]
        command += ["-f", "per_page=100"]
        done = subprocess.run(command, capture_output=True, text=True, check=True)
        time.sleep(2.1)
        for item in json.loads(done.stdout)["items"]:
            if item["number"] == number:
                return item
    return None


def state_of(item: dict) -> str:
    if item.get("pull_request", {}).get("merged_at"):
        return "merged"
    if item["state"] == "open" and item.get("draft"):
        return "draft"
    return item["state"]


def main() -> None:
    text = TRACKER.read_text()
    checked = re.search(r"Last check: (\d{4}-\d\d-\d\d)", text).group(1)
    # Written as "arrow #25822 (open)"
    named = re.findall(r"\b([a-z-]+) #(\d+) \((open|draft|closed|merged)\)", text)
    named = sorted(set(named))
    changed = 0
    for project, number, state in named:
        item = look_up(REPOS[project], int(number))
        if item is None:
            print(f"{project} #{number}: not found")
            continue
        now, updated = state_of(item), item["updated_at"][:10]
        if now != state or updated > checked:
            changed += 1
            print(f"{project} #{number}: {state} -> {now}, last activity {updated}")
            print(f"    {item['title']}")
    print(f"{len(named)} looked up, {changed} with news since {checked}")


if __name__ == "__main__":
    main()
