"""
pytest plugin: repeat the pandas calls that tests make on captured frames.

    cd /tmp && PYTHONPATH=<repo>/lazy_dev/capture SHADOW_OUT=/tmp/shadow \\
        python -m pytest -p shadow -n 4 <repo>/pandas/tests/groupby
    python <repo>/lazy_dev/capture/shadow.py /tmp/shadow

A test sees only eager pandas: each call to a DataFrame, Series or group-by
method made by test code runs as always, then once more through capture, and
the two results are compared. A call that capture would hand to eager pandas
is counted with the reason instead of being run.

Small tables go to eager pandas too, which must not show in the types or the order.
So each call is a plan first, then left to capture as users get it, and "depends on
the size" counts the calls whose two results differ.
"""

from __future__ import annotations

import collections
import functools
import json
import os
import pathlib
import sys
import types
import uuid

import pandas as pd
import pandas._testing as tm
from pandas.core.groupby import (
    DataFrameGroupBy,
    SeriesGroupBy,
)
from pandas.core.resample import Resampler
from pandas.lazy.capture import (
    Session,
    small,
)
from pandas.lazy.capture.base import unwrap
from pandas.lazy.capture.frame import CaptureFrame
from pandas.lazy.capture.series import CaptureSeries

GROUPED = (DataFrameGroupBy, SeriesGroupBy, Resampler)
OUT = pathlib.Path(os.environ.get("SHADOW_OUT", "/tmp/shadow"))
counts: collections.Counter = collections.Counter()
examples: dict = {}
depth = 0
current_test = ""
SMALL_ROWS, small.SMALL_ROWS = small.SMALL_ROWS, 0


class Fallback(BaseException):
    """Capture would run eager pandas here. Not an Exception: not caught."""


class ShadowCapture(Session):
    def _record(self, kind, what, why):
        if kind == "fallback":
            raise Fallback(why)


def note(method, outcome, detail=""):
    key = (method, outcome, detail[:160])
    counts[key] += 1
    examples.setdefault(key, current_test)


def compare(got, expected):
    got = unwrap(got)
    if type(got) is not type(expected) and isinstance(
        expected, (pd.DataFrame, pd.Series)
    ):
        return "wrong", f"{type(got).__name__} for {type(expected).__name__}"
    if isinstance(expected, pd.DataFrame):
        check = tm.assert_frame_equal
        loose = {"check_dtype": False, "check_index_type": False}
        loose |= {"check_column_type": False, "check_freq": False}
    elif isinstance(expected, pd.Series):
        check = tm.assert_series_equal
        loose = {"check_dtype": False, "check_index_type": False, "check_freq": False}
    else:
        same = (got is expected) or bool(
            pd.isna(got) and pd.isna(expected)
            if pd.api.types.is_scalar(expected)
            else False
        )
        if not same:
            try:
                tm.assert_almost_equal(got, expected, check_dtype=False)
            except AssertionError as err:
                return "wrong", str(err)
        return "same", ""
    try:
        check(got, expected, **loose)
    except AssertionError as err:
        return "wrong", " ".join(str(err).split())
    try:
        check(got, expected, check_freq=False)
    except AssertionError as err:
        return "other type", " ".join(str(err).split())
    return "same", ""


def shadow_of(obj):
    if isinstance(obj, GROUPED):
        raise Fallback("groupby itself is not captured")
    session = ShadowCapture()
    if isinstance(obj, pd.DataFrame):
        return session.frame(obj)
    return CaptureSeries(session, obj.name, eager=obj)


def captured_args(value):
    if isinstance(value, pd.DataFrame):
        return shadow_of(value)
    if type(value) is list:
        return [captured_args(item) for item in value]
    return value


def as_planned(self, name, args, kwargs, planned):
    """Whether a call on small tables gives what its plan gave, to the type; and what
    it gave, if that is groups."""
    small.SMALL_ROWS = SMALL_ROWS
    try:
        source = getattr(self, "_small", None)
        if source is None:
            source = shadow_of(self)
        args = [captured_args(arg) for arg in args]
        kwargs = {k: captured_args(v) for k, v in kwargs.items()}
        got = getattr(source, name)(*args, **kwargs)
        if isinstance(planned, (pd.DataFrame, pd.Series)):
            return compare(got, planned), None
        return ("same", ""), got
    except Fallback:
        return ("same", ""), None
    except Exception as err:
        return ("error", f"{type(err).__name__}: {err}"), None
    finally:
        small.SMALL_ROWS = 0


def patch(cls, name, label):
    original = cls.__dict__.get(name) or getattr(cls, name)
    if not isinstance(original, types.FunctionType):
        return

    @functools.wraps(original)
    def method(self, *args, **kwargs):
        global depth
        caller = sys._getframe(1).f_code.co_filename
        if depth or "/pandas/tests/" not in caller:
            return original(self, *args, **kwargs)
        depth += 1
        try:
            shadow = failure = None
            try:
                source = getattr(self, "_shadow", None)
                if source is None:
                    source = shadow_of(self)
                shadow_args = [captured_args(arg) for arg in args]
                shadow_kwargs = {k: captured_args(v) for k, v in kwargs.items()}
                shadow = getattr(source, name)(*shadow_args, **shadow_kwargs)
                if isinstance(shadow, (CaptureFrame, CaptureSeries)):
                    # before the eager call, which may change its input
                    shadow = shadow.to_pandas()
                sizes, groups = as_planned(self, name, args, kwargs, shadow)
                if sizes[0] != "same":
                    note(label, "depends on the size", ": ".join(sizes))
            except Fallback as err:
                failure = ("fallback", str(err))
            except Exception as err:
                failure = ("error", f"{type(err).__name__}: {err}")
            try:
                result = original(self, *args, **kwargs)
            except Exception as err:
                if failure is None:
                    note(label, "eager raises", f"{type(err).__name__}: {err}")
                raise
            if failure is not None:
                note(label, *failure)
            elif isinstance(result, GROUPED):
                object.__setattr__(result, "_shadow", shadow)
                object.__setattr__(result, "_small", groups)
            else:
                outcome = compare(shadow, result)
                if outcome[0] == "wrong" and name in ("sort_values", "sort_index"):
                    # captured sorts are stable, eager's default is not
                    stable = original(self, *args, **{**kwargs, "kind": "stable"})
                    if compare(shadow, stable)[0] != "wrong":
                        outcome = "tie order", ""
                note(label, *outcome)
            return result
        finally:
            depth -= 1

    setattr(cls, name, method)


def methods(proxy):
    names = {n for c in proxy.__mro__ for n in vars(c) if c is not object}
    return sorted(names - {"to_pandas", "copy", "__init__", "__repr__", "__setitem__"})


FRAME = """agg all any apply astype clip corr count cumsum describe diff drop
drop_duplicates dropna duplicated eval explode fillna filter groupby head
idxmax idxmin isin isna join mask max mean median melt merge min nlargest
notna nsmallest nunique pivot pivot_table quantile query rank reindex rename
replace resample reset_index rolling round sample select_dtypes set_index shift
sort_index sort_values stack std sum tail transform transpose unstack
value_counts var where assign __getitem__ __add__ __sub__ __mul__ __truediv__
__eq__ __gt__ __lt__""".split()
SERIES = """abs agg all any apply astype between clip count cummax cummin
cumprod cumsum diff drop_duplicates dropna duplicated explode fillna groupby
head idxmax idxmin isin isna map mask max mean median min mode nlargest notna
nsmallest nunique pct_change quantile rank reindex rename replace resample
reset_index round shift sort_index sort_values std sum tail to_frame unique unstack
value_counts var where __getitem__ __add__ __sub__ __mul__ __truediv__
__floordiv__ __mod__ __pow__ __eq__ __ne__ __gt__ __lt__ __ge__ __le__
__invert__ __neg__""".split()
GROUPBY = """agg aggregate all any apply bfill count cumcount cummax cummin
cumsum cumprod describe diff ffill filter first head idxmax idxmin last max
mean median min ngroup nlargest nsmallest nth nunique pct_change prod quantile
rank resample sem shift size skew std sum tail transform value_counts var
__getitem__""".split()

BINS = """agg aggregate apply asfreq bfill count ffill first last max mean median
min nearest nunique ohlc prod quantile sem size std sum transform var
__getitem__""".split()


def pytest_configure(config):
    for cls, names, label in (
        (pd.DataFrame, FRAME, "DataFrame"),
        (pd.Series, SERIES, "Series"),
        (DataFrameGroupBy, GROUPBY, "GroupBy"),
        (SeriesGroupBy, GROUPBY, "GroupBy"),
        (Resampler, BINS, "Bins"),
    ):
        for name in names:
            if hasattr(cls, name):
                patch(cls, name, f"{label}.{name}")
    for cls in GROUPED:
        cls._shadow = cls._small = None


def pytest_runtest_setup(item):
    global current_test
    current_test = item.nodeid


def pytest_sessionfinish(session):
    if counts:
        OUT.mkdir(parents=True, exist_ok=True)
        rows = [[*key, n, examples[key]] for key, n in counts.items()]
        (OUT / f"{uuid.uuid4().hex}.json").write_text(json.dumps(rows))


def report(folder):
    rows = [
        r
        for p in pathlib.Path(folder).glob("*.json")
        for r in json.loads(p.read_text())
    ]
    pd.set_option("display.max_columns", 20)
    df = pd.DataFrame(rows, columns=["method", "outcome", "detail", "calls", "test"])
    totals = df.pivot_table(
        index="method", columns="outcome", values="calls", aggfunc="sum", fill_value=0
    )
    pd.set_option("display.width", 200, "display.max_rows", 500)
    pd.set_option("display.max_colwidth", 110)
    print(totals.assign(all=totals.sum(axis=1)).sort_values("all", ascending=False))
    print("\n", df.groupby("outcome")["calls"].sum())
    fallback = df[df["outcome"] == "fallback"]
    print("\nfallbacks by method and reason")
    print(
        fallback.groupby(["method", "detail"])["calls"].sum().nlargest(70).to_string()
    )
    for outcome in (
        "depends on the size",
        "wrong",
        "error",
        "eager raises",
        "other type",
    ):
        part = df[df["outcome"] == outcome]
        print(f"\n{outcome}")
        firsts = part.groupby(["method", "detail"]).agg(
            {"calls": "sum", "test": "first"}
        )
        print(firsts.nlargest(60, "calls").reset_index().to_string())


if __name__ == "__main__":
    report(sys.argv[1])
