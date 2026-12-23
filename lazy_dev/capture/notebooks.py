"""
Run Jupyter notebooks through capture.

    cd /tmp && unshare -n python <repo>/lazy_dev/capture/notebooks.py \
        [--jobs 4] [--lib DIR] [--map URL=PATH ...] FOLDER_OR_NOTEBOOK ...

Every code cell runs statement by statement with pandas and with capture, and
the results are compared (``two_ways.py``). A notebook runs in two copies of
its own folder. ``--map`` gives a local path for the start of an address, as
the notebooks should run without a network. ``--lib`` is a folder with other
packages, such as matplotlib, and ``--data`` one with files that the notebooks
would download. Notebooks are the work of others: read their
code before running it, and do not copy them here.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import pathlib
import re
import shutil
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from two_ways import (
    TwoWays,
    report,
    statements,
)

# seconds for a notebook: some fit models for minutes
LIMIT = 60
SKIPPED = shutil.ignore_patterns(
    "*.ipynb", ".git", ".ipynb_checkpoints", "*.png", "*.jpg", "*.gif", "*.pdf"
)
# what current pandas and Python call the same thing
RENAMED = [
    (r"^(\s*)print (?!\()(.+?),?$", r"\1print(\2)"),
    (r"^(\s*)print (\(.+)$", r"\1print(\2)"),
    (r"\.order\(", ".sort_values("),
    (r"(\w|\])\.sort\((?=['\"\[]|columns=)", r"\1.sort_values("),
    (r"\.ix\[", ".loc["),
    (r"\.applymap\(", ".map("),
    (r"\.fillna\(method=['\"]([fb])[a-z]*['\"](?:, )?", r".\1fill("),
    (r"\bpd\.(rolling|expanding)_(\w+)\((\w+), (\w+)\)", r"\3.\1(\4).\2()"),
    (r"\bpd\.scatter_matrix", "pd.plotting.scatter_matrix"),
    (r"\bpd\.TimeGrouper\(", "pd.Grouper(freq="),
    (r"\bpd\.io\.json\.json_normalize", "pd.json_normalize"),
    (r"\bpd\.datetime\b", "pd.Timestamp"),
    (r"\bpd\.value_counts\((\w+)\.values, ", r"pd.Series(\1.values).value_counts("),
    (r"\.view\(int\)", ".astype('int64')"),
    (r"(resample\(|date_range\(.*|freq=)(['\"])M\2", r"\1\2ME\2"),
    (r"(resample\(|date_range\(.*|freq=)(['\"])(BM|BQ|BA|Q|A)\2", r"\1\2\3E\2"),
    (r"(resample\(|date_range\(.*|freq=)(['\"])(\d*)H\2", r"\1\2\3h\2"),
    (r"(['\"])(\d*)A(S?)(-[A-Z]{3})?\1(?=\))", r"\1\2Y\3\4\1"),
    (r"\bsns\.plt\b", "plt"),
    (r"\bsns\.factorplot\(", "sns.catplot(kind='point', "),
    (r"(['\"])seaborn-(\w+)\1", r"\1seaborn-v0_8-\2\1"),
    (r"sklearn\.(cross_validation|grid_search)", "sklearn.model_selection"),
    (r"sklearn\.datasets\.samples_generator", "sklearn.datasets"),
]


def cells(path):
    """The source of each code cell, without the magics of IPython."""
    book = json.loads(path.read_text())
    found = book.get("cells") or [
        cell for sheet in book.get("worksheets", []) for cell in sheet["cells"]
    ]
    for cell in found:
        if cell["cell_type"] != "code":
            continue
        lines = "".join(cell.get("source", cell.get("input", ""))).split("\n")
        if re.match(r"%%(?!time)", lines[0]):
            continue
        kept = []
        for line in lines:
            line = re.sub(r"^(\s*)%+time(it)?( -\w+ ?\d*)*\s*", r"\1", line)
            line = re.sub(r"\?+$", "", line)
            if re.match(r"\s*[%!]|.*=\s*[%!]", line):
                continue
            for old, new in RENAMED:
                line = re.sub(old, new, line)
            kept.append(line)
        yield "\n".join(kept)


def pieces(source):
    """The statements of a cell; one that does not parse line by line."""
    found = statements(source)
    if not found:
        for line in source.split("\n"):
            if line[:1] not in ("", " ", "\t", "#"):
                found += statements(line)
    return found


def run_notebook(job):
    path, maps, data = job
    # a real one would open windows and wait
    import matplotlib.pyplot as plt

    top = pathlib.Path(tempfile.mkdtemp(prefix="notebook"))
    folders = [top / one / path.parent.name for one in ("eager", "ours")]
    for folder in folders:
        shutil.copytree(path.parent, folder, ignore=SKIPPED)
        beside = path.parent.parent / "data"
        if beside.is_dir() and path.parent.name != "data":
            shutil.copytree(beside, folder.parent / "data", ignore=SKIPPED)
        if data:
            shutil.copytree(data, folder, dirs_exist_ok=True)
    both = TwoWays(folders, timed=True)
    end = time.monotonic() + LIMIT
    try:
        for source in cells(path):
            for old, new in maps:
                source = source.replace(old, new)
            for node in pieces(source):
                if time.monotonic() > end:
                    print(f"stopped after {LIMIT} s: {path}", flush=True)
                    return both.out
                both.statement(node)
            plt.close("all")
    finally:
        os.chdir("/")
        shutil.rmtree(top)
    return both.out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=pathlib.Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--lib")
    parser.add_argument("--data", type=pathlib.Path)
    parser.add_argument("--map", action="append", default=[])
    parser.add_argument("--save", default="/tmp/notebooks.json")
    args = parser.parse_args()
    if args.lib:
        sys.path.append(args.lib)
    os.environ["MPLBACKEND"] = "Agg"
    maps = [tuple(one.split("=", 1)) for one in args.map]
    paths = []
    for path in args.paths:
        found = [path] if path.is_file() else sorted(path.rglob("*.ipynb"))
        paths += [
            one.resolve()
            for one in found
            if ".ipynb_checkpoints" not in one.parts and "pandas" in one.read_text()
        ]
    context = multiprocessing.get_context("fork")
    with context.Pool(args.jobs, maxtasksperchild=1) as pool:
        jobs = [(path, maps, args.data) for path in paths]
        found = list(pool.imap(run_notebook, jobs, chunksize=1))
    results = {str(path): out for path, out in zip(paths, found, strict=True)}
    pathlib.Path(args.save).write_text(json.dumps(results, indent=1))
    report(results)
    times = [one for out in results.values() for one in out["times"]]
    print(
        f"{sum(one[0] for one in times):.1f} s in eager pandas, "
        f"{sum(one[1] for one in times):.1f} s through capture"
    )
    for eager, ours, line in sorted(times, key=lambda one: one[0] - one[1])[:25]:
        print(f"{eager * 1e3:8.0f} {ours * 1e3:8.0f} ms  {line[:110]}")


if __name__ == "__main__":
    main()
