"""
Run statements in two namespaces, one with pandas and one with capture.

``TwoWays`` keeps the namespaces. After each statement its value, and the
frames it names, are compared. A statement that fails through capture alone is
counted, and its results are taken from eager pandas so that the script goes
on. Calls that capture hands to eager pandas are counted by the statements that
make them. Used by ``doc_examples.py`` and ``notebooks.py``.
"""

from __future__ import annotations

import ast
import collections
import contextlib
import copy
import io
import os
import random
import tempfile
import time
import types
import warnings

import numpy as np

import pandas as pd
import pandas._testing as tm
from pandas.lazy.capture import Session
from pandas.lazy.capture.base import unwrap
from pandas.lazy.capture.series import CaptureSeries


def statements(source):
    try:
        return ast.parse(source).body
    except SyntaxError:
        return []


def run(node, names):
    """Run one statement; its value if it is an expression, or what it raised."""
    module = ast.Module([node], [])
    np.random.seed(123456)  # noqa: NPY002
    random.seed(123456)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if isinstance(node, ast.Expr):
                code = compile(ast.Expression(node.value), "<doc>", "eval")
                return eval(code, names), None
            exec(compile(module, "<doc>", "exec"), names)  # noqa: S102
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
                note = " ".join(str(err).split())[:300]
                if kind == "wrong" and expected.index.is_unique:
                    with contextlib.suppress(AssertionError, TypeError):
                        check(got.sort_index(), expected.sort_index(), **loose)
                        return "other order", note
                return kind, note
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
    if isinstance(expected, np.ndarray):
        kinds = {type(one) for one in expected.flat} if expected.dtype == object else ()
        if any(kind.__module__.startswith("matplotlib") for kind in kinds):
            return None
        try:
            tm.assert_almost_equal(np.asarray(got), expected, check_dtype=False)
        except AssertionError as err:
            return "wrong", " ".join(str(err).split())[:300]
        return None
    if type(expected) in (list, tuple) and type(got) is type(expected):
        if len(got) != len(expected):
            return "wrong", f"{len(got)} items for {len(expected)}"
        found = (difference(a, b) for a, b in zip(got, expected, strict=True))
        return next(filter(None, found), None)
    if type(expected) is dict and type(got) is dict:
        if list(got) != list(expected):
            return "wrong", "keys"
        found = (difference(got[key], expected[key]) for key in expected)
        return next(filter(None, found), None)
    return None


COUNTS = ("statements", "clean", "direct", "failed")
COMPARED = (pd.DataFrame, pd.Series, pd.Index, np.ndarray, list, tuple, dict)


class TwoWays:
    """
    The two namespaces, and what was found in them.

    ``folders`` are the working directories, one each, so that a script that
    writes a file or removes one does so twice. ``timed`` keeps the seconds of
    each statement, with the plans it leaves run.
    """

    def __init__(self, folders=None, timed=False):
        self.session = Session()
        self.eager = {"np": np, "pd": pd, "__name__": "doc"}
        self.ours = {"np": np, "pd": self.session.pandas, "__name__": "doc"}
        self.folders = folders or [tempfile.mkdtemp(), tempfile.mkdtemp()]
        self.timed = timed
        self.out = {
            "statements": 0,
            "clean": 0,
            "direct": 0,
            "failed": 0,
            "events": [],
            "times": [],
            "failures": [],
        }

    def _names_of_pandas(self):
        """An import gave the script pandas itself: give it the stand-in."""
        for name, value in self.ours.items():
            if value is pd:
                self.ours[name] = self.session.pandas
            elif value in (pd.DataFrame, pd.Series) if callable(value) else False:
                self.ours[name] = getattr(self.session.pandas, value.__name__)

    def _captured(self, value):
        if type(value) is pd.DataFrame:
            return self.session.frame(value.copy(deep=False))
        if type(value) is pd.Series:
            value = value.copy(deep=False)
            return CaptureSeries(self.session, value.name, eager=value)
        if isinstance(value, (list, dict, np.ndarray)):
            return copy.copy(value)
        return value

    def _run(self, node, names, folder):
        os.chdir(folder)
        start = time.perf_counter()
        value, failed = run(node, names)
        if self.timed and failed is None:
            used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            for one in [value, *(names.get(name) for name in used)]:
                with contextlib.suppress(Exception):
                    unwrap(one)
        return value, failed, time.perf_counter() - start

    def statement(self, node):
        eager, ours, session, out = self.eager, self.ours, self.session, self.out
        line = " ".join(ast.unparse(node).split())[:200]
        expected, failed, seconds = self._run(node, eager, self.folders[0])
        before = collections.Counter(session.events)
        got, failed_too, seconds_too = self._run(node, ours, self.folders[1])
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            self._names_of_pandas()
            if failed is not None:
                out["failures"].append((f"{type(failed).__name__}: {failed}", line))
            return
        new = session.events - before
        out["statements"] += 1
        out["failed"] += failed is not None
        if failed is not None:
            out["failures"].append((f"{type(failed).__name__}: {failed}"[:200], line))
        out["times"].append((seconds, seconds_too, line))
        out["direct"] += any(kind == "direct" for kind, *_ in new) and not any(
            kind == "fallback" for kind, *_ in new
        )
        events = [
            ("fallback", what, why) for (kind, what, why) in new if kind == "fallback"
        ]
        if failed is not None:
            if failed_too is None:
                # a plan raises when it runs
                with contextlib.suppress(Exception):
                    unwrap(got)
                    events.append(("raises only in eager", type(failed).__name__, ""))
        elif failed_too is not None:
            note = f"{type(failed_too).__name__}: {failed_too}"[:200]
            events.append(("raises", note, ""))
        used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        pairs = [(None, got, expected)] if isinstance(node, ast.Expr) else []
        pairs += [(n, ours.get(n), eager[n]) for n in sorted(used & eager.keys())]
        for name, a, b in pairs:
            if not isinstance(b, COMPARED) and not (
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
                ours[name] = self._captured(b)
        for name in used & eager.keys():
            if name not in ours or (
                # (a module stays, and so does what stands for pandas)
                failed_too is not None and not isinstance(eager[name], types.ModuleType)
            ):
                ours[name] = self._captured(eager[name])
        if not events:
            out["clean"] += 1
        out["events"] += [(*event, line) for event in events]


def report(results):
    calls, pages, kinds = {}, {}, collections.Counter()
    for page, result in results.items():
        print(
            f"{page[-40:]:40} {result['clean']:4} of {result['statements']:4} "
            f"planned whole, {result['failed']:3} fail in eager pandas"
        )
        for kind, what, why, line in result["events"]:
            kinds[kind] += 1
            if kind == "fallback":
                calls.setdefault((what, why), []).append(line)
                pages.setdefault((what, why), set()).add(page)
    total = collections.Counter()
    for result in results.values():
        total.update({key: result[key] for key in COUNTS})
    print(dict(total), dict(kinds))
    for key, lines in sorted(calls.items(), key=lambda item: -len(item[1]))[:70]:
        print(f"{len(lines):4} {len(pages[key]):3} pages  {key[0]}: {key[1][:70]}")
