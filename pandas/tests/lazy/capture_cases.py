"""What several tests of captured code use."""

import numpy as np

import pandas as pd
import pandas._testing as tm
from pandas.lazy.capture import (
    Session,
    capture,
)


def example(kind):
    n = 0 if kind == "empty" else 60
    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        {
            "k": rng.integers(0, 6, n),
            "g": rng.choice(["x", "y", "z"], n).astype(object),
            "v": rng.normal(size=n).round(3),
            "w": rng.integers(-50, 50, n),
            "t": pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(n), unit="D"),
        }
    ).astype({"g": "str"})
    if kind == "missing":
        df.loc[::7, "v"] = np.nan
        df.loc[::9, "g"] = np.nan
        df.loc[::11, "t"] = pd.NaT
    if kind in ("masked", "arrow"):
        df.loc[::7, "v"] = np.nan
        backend = "numpy_nullable" if kind == "masked" else "pyarrow"
        df = df.convert_dtypes(dtype_backend=backend)
    if kind == "labels":
        df.index = pd.Index(rng.permutation(n) + 100, name="id")
    if kind == "duplicate labels":
        df.index = np.arange(n) % 7
    return df


KINDS = [
    "plain",
    "missing",
    "masked",
    "arrow",
    "labels",
    "duplicate labels",
    "empty",
]


def capture_concat(objs, **kwargs):
    """``pd.concat``, or the captured one if the frames are captured."""
    items = list(objs.values()) if isinstance(objs, dict) else objs
    session = getattr(items[0], "_session", None)
    return (pd if session is None else session.pandas).concat(objs, **kwargs)


def assert_same(got, expected):
    if isinstance(expected, (list, dict)):
        assert len(got) == len(expected)
        for key in expected if isinstance(expected, dict) else range(len(expected)):
            assert_same(got[key], expected[key])
        return
    if expected is None:
        assert got is None
        return
    if not isinstance(expected, (pd.DataFrame, pd.Series)):
        tm.assert_almost_equal(got, expected)
        return
    assert type(got) is type(expected)
    if isinstance(expected, pd.DataFrame):
        tm.assert_frame_equal(got, expected)
    else:
        tm.assert_series_equal(got, expected)


def left_the_plan(session):
    return not {"fallback", "direct"}.isdisjoint(kind for kind, *_ in session.events)


def run_captured(program, df, other):
    session = Session()
    return session.run(program, df, other), session


def sql_of(func, *args, dialect="duckdb", not_null=None, row_order=None, **kwargs):
    """What ``to_query`` writes for a captured function, or for each of its results."""
    queries = capture(func, *args, **kwargs)

    def text(query):
        return query.to_query(dialect=dialect, not_null=not_null, row_order=row_order)

    if isinstance(queries, (list, tuple)):
        return [text(query) for query in queries]
    if isinstance(queries, dict):
        return {name: text(query) for name, query in queries.items()}
    return text(queries)


def captured_frame(df):
    session = Session()
    return session, session.frame(df)


def timed(kind):
    n = 200
    rng = np.random.default_rng(1)
    seconds = rng.integers(0, 6 * 86400, n) * (rng.random(n) < 0.5)
    df = pd.DataFrame(
        {
            "t": pd.Timestamp("2024-01-01 03:17") + pd.to_timedelta(seconds, unit="s"),
            "k": rng.integers(0, 4, n),
            "g": rng.choice(list("abc"), n),
            "v": rng.normal(size=n),
            "n": rng.integers(0, 99, n),
        }
    )
    if kind == "missing":
        df.loc[::9, "t"] = pd.NaT
        df.loc[rng.random(n) < 0.6, "v"] = np.nan
        df.loc[::7, "g"] = np.nan
    return df.convert_dtypes() if kind == "masked" else df


def count_queries(monkeypatch):
    from pandas.lazy.capture import running

    queries = []
    original = running.collect

    def spy(query, *args):
        queries.append(query)
        return original(query, *args)

    monkeypatch.setattr(running, "collect", spy)
    return queries


def example_frames(kind):
    """The example of that kind and a small table to join with it."""
    other = pd.DataFrame({"k": [0, 1, 2, 3, 3], "name": list("abcde")})
    if kind in ("masked", "arrow"):
        backend = "numpy_nullable" if kind == "masked" else "pyarrow"
        other = other.convert_dtypes(dtype_backend=backend)
    return example(kind), other
