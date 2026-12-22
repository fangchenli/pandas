"""
Run the examples of pandas' user guide through capture.

    cd /tmp && python <repo>/lazy_dev/capture/doc_examples.py [--jobs 4] [PAGE ...]

Every ``.. ipython:: python`` block of a page runs statement by statement in
two namespaces, one with pandas and one with ``Capture().pandas``. After each
statement its value, and the frames it names, are compared. A statement that
fails through capture alone is counted, and its results are taken from eager
pandas so that the page goes on. Calls that capture hands to eager pandas are
counted by the statements that make them.
"""

from __future__ import annotations

import argparse
import ast
import collections
import contextlib
import copy
import io
import json
import multiprocessing
import os
import pathlib
import random
import re
import tempfile
import textwrap
import warnings

import numpy as np

import pandas as pd
import pandas._testing as tm
from pandas.lazy.capture import Capture
from pandas.lazy.capture.base import unwrap
from pandas.lazy.capture.series import CaptureSeries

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


def statements(source):
    try:
        return ast.parse(source).body
    except SyntaxError:
        return []


def run(node, names):
    """Run one statement; its value if it is an expression, or what it raised."""
    module = ast.Module([node], [])
    np.random.seed(123456)
    random.seed(123456)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if isinstance(node, ast.Expr):
                code = compile(ast.Expression(node.value), "<doc>", "eval")
                return eval(code, names), None
            exec(compile(module, "<doc>", "exec"), names)
        except Exception as err:
            return None, err
    return None, None


def difference(got, expected):
    """None if equal, else a kind of difference and a note."""
    got = unwrap(got)
    if isinstance(expected, (pd.DataFrame, pd.Series)):
        if type(got) is not type(expected):
            return "wrong", f"{type(got).__name__} for {type(expected).__name__}"
        frame = isinstance(expected, pd.DataFrame)
        check = tm.assert_frame_equal if frame else tm.assert_series_equal
        loose = {"check_dtype": False, "check_index_type": False, "check_freq": False}
        if frame:
            loose["check_column_type"] = False
        for kind, options in (("wrong", loose), ("other type", {"check_freq": False})):
            try:
                check(got, expected, **options)
            except AssertionError as err:
                return kind, " ".join(str(err).split())[:300]
        return None
    if isinstance(expected, pd.Index):
        if not isinstance(got, pd.Index) or not got.equals(expected):
            return "wrong", "Index"
        return None
    if pd.api.types.is_scalar(expected):
        try:
            tm.assert_almost_equal(got, expected, check_dtype=False)
        except AssertionError as err:
            return "wrong", " ".join(str(err).split())[:300]
    return None


def run_page(path):
    text = path.read_text()
    session = Capture()
    eager = {"np": np, "pd": pd, "__name__": "doc"}
    ours = {"np": np, "pd": session.pandas, "__name__": "doc"}
    out = {"statements": 0, "clean": 0, "direct": 0, "events": []}
    os.chdir(tempfile.mkdtemp())
    for source in blocks(text):
        for node in statements(source):
            line = " ".join(ast.unparse(node).split())[:200]
            expected, failed = run(node, eager)
            before = collections.Counter(session.events)
            got, failed_too = run(node, ours)
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if ours.get("pd") is pd:
                    ours["pd"] = session.pandas
                continue
            new = session.events - before
            out["statements"] += 1
            out["direct"] += any(kind == "direct" for kind, *_ in new) and not any(
                kind == "fallback" for kind, *_ in new
            )
            events = [
                ("fallback", what, why)
                for (kind, what, why) in new
                if kind == "fallback"
            ]
            if failed is not None:
                if failed_too is None:
                    # a plan raises when it runs
                    with contextlib.suppress(Exception):
                        unwrap(got)
                        events.append(
                            ("raises only in eager", type(failed).__name__, "")
                        )
            elif failed_too is not None:
                note = f"{type(failed_too).__name__}: {failed_too}"[:200]
                events.append(("raises", note, ""))
            used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            pairs = [(None, got, expected)] if isinstance(node, ast.Expr) else []
            pairs += [(n, ours.get(n), eager[n]) for n in sorted(used & eager.keys())]
            for name, a, b in pairs:
                if not isinstance(b, (pd.DataFrame, pd.Series, pd.Index)) and not (
                    pd.api.types.is_scalar(b) and name is None
                ):
                    continue
                if failed is None and failed_too is None:
                    try:
                        found = difference(a, b)
                    except Exception as err:
                        found = ("raises", f"{type(err).__name__}: {err}"[:200])
                    if found is not None:
                        events.append((found[0], name or "value", found[1]))
                        repair = found[0] != "other type"
                    else:
                        repair = False
                else:
                    repair = True
                if repair and name is not None:
                    b = copy.copy(b)
                    ours[name] = (
                        session.frame(b)
                        if type(b) is pd.DataFrame
                        else CaptureSeries(session, b.name, eager=b)
                        if type(b) is pd.Series
                        else b
                    )
            for name in used & eager.keys():
                if name not in ours:
                    ours[name] = eager[name]
            if not events:
                out["clean"] += 1
            out["events"] += [(*event, line) for event in events]
    return out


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
    calls, pages, kinds = {}, {}, collections.Counter()
    for page, result in results.items():
        print(
            f"{page:28} {result['clean']:4} of {result['statements']:4} planned whole"
        )
        for kind, what, why, line in result["events"]:
            kinds[kind] += 1
            if kind == "fallback":
                calls.setdefault((what, why), []).append(line)
                pages.setdefault((what, why), set()).add(page)
    total = collections.Counter()
    for result in results.values():
        total.update({key: result[key] for key in ("statements", "clean", "direct")})
    print(dict(total), dict(kinds))
    for key, lines in sorted(calls.items(), key=lambda item: -len(item[1]))[:70]:
        print(f"{len(lines):4} {len(pages[key]):3} pages  {key[0]}: {key[1][:70]}")


if __name__ == "__main__":
    main()
