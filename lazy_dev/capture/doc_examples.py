"""
Run the examples of pandas' user guide through capture.

    cd /tmp && python <repo>/lazy_dev/capture/doc_examples.py [--jobs 4] [PAGE ...]

Every ``.. ipython:: python`` block of a page runs statement by statement with
pandas and with capture, and the results are compared (``two_ways.py``).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import pathlib
import re
import textwrap

from two_ways import (
    TwoWays,
    report,
    statements,
)

DOCS = pathlib.Path(__file__).resolve().parents[2] / "doc" / "source"
PAGES = [
    *("10min", "advanced", "basics", "boolean", "categorical", "cookbook"),
    *("dsintro", "duplicates", "gotchas", "groupby", "indexing", "integer_na"),
    *("merging", "missing_data", "pyarrow", "reshaping", "text"),
    *("timedeltas", "timeseries", "user_defined_functions", "window"),
]
# "scale" makes frames of millions of rows: four minutes, so only by name
STARTED = "getting_started"
MORE = [
    *(f"{STARTED}/intro_tutorials/03_subset_data", f"{STARTED}/comparison/*sql"),
    *(f"{STARTED}/intro_tutorials/0[5-9]*", f"{STARTED}/intro_tutorials/10*"),
    *(f"{STARTED}/comparison/*with_r", f"{STARTED}/comparison/*stata"),
    *(f"{STARTED}/comparison/*sas", f"{STARTED}/comparison/*spreadsheets"),
]


def blocks(text):
    """The source of each ipython block, without its options."""
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        match = re.match(r"( *)\.\. ipython:: python", lines[i])
        i += 1
        if not match:
            continue
        indent = len(match[1])
        body = []
        while i < len(lines) and (
            not lines[i].strip() or len(lines[i]) - len(lines[i].lstrip()) > indent
        ):
            body.append(lines[i])
            i += 1
        source = textwrap.dedent("\n".join(body)).split("\n")
        yield "\n".join(
            line for line in source if not re.match(r":\w+:|@savefig|@suppress", line)
        )


def run_page(path):
    both = TwoWays()
    for source in blocks(path.read_text()):
        for node in statements(source):
            both.statement(node)
    return both.out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pages", nargs="*")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--save", default="/tmp/doc_examples.json")
    args = parser.parse_args()
    paths = [DOCS / "user_guide" / f"{page}.rst" for page in args.pages or PAGES]
    if not args.pages:
        paths += [path for more in MORE for path in sorted(DOCS.glob(f"{more}.rst"))]

    # forked, so that pandas is imported once: an editable install rebuilds then
    context = multiprocessing.get_context("fork")
    with context.Pool(args.jobs, maxtasksperchild=1) as pool:
        found = pool.map(run_page, paths, chunksize=1)
    results = dict(zip([path.stem for path in paths], found, strict=True))
    pathlib.Path(args.save).write_text(json.dumps(results, indent=1))
    report(results)


if __name__ == "__main__":
    main()
