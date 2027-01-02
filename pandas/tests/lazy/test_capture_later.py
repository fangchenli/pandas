"""Rows are kept for the lines that come next, as the calling code tells."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy.capture import (
    Session,
    capture,
)
from pandas.lazy.capture.later import (
    _read_after,
    used_later,
)
from pandas.tests.lazy.capture_cases import count_queries


def _frame():
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "a": rng.integers(0, 50, 2000),
            "b": rng.integers(0, 9, 2000),
            "x": rng.random(2000),
            "y": rng.random(2000),
        }
    )


def _run(monkeypatch, program, *frames):
    """The result, checked against eager's, and the plans that ran."""
    queries = count_queries(monkeypatch)
    got = Session().run(program, *frames)
    tm.assert_equal(got, program(*frames), check_dtype=False)
    return [query.explain(optimized=False) for query in queries]


def test_groups_with_their_keys(monkeypatch):
    def program(df):
        totals = df.groupby("a", as_index=False)["x"].sum()
        return totals[totals["x"] == totals["x"].max()]

    plans = _run(monkeypatch, program, _frame())
    assert sum("Aggregate(group_by=['" in plan for plan in plans) == 1


def test_joined_rows_that_another_plan_reads(monkeypatch):
    names = pd.DataFrame({"b": np.arange(9), "name": list("abcdefghi")})

    def program(df, names):
        both = df.merge(names, on="b")
        by_name = both.groupby("name")["x"].sum()
        return by_name[by_name > both["x"].sum() / 9]

    plans = _run(monkeypatch, program, _frame(), names)
    assert sum("Join(" in plan for plan in plans) == 1


def test_filtered_rows_with_the_columns_named_later(monkeypatch):
    def program(df):
        some = df[df["b"] > 3]
        mean = some["x"].mean()
        return some[some["x"] > mean].groupby("a")["y"].sum()

    plans = _run(monkeypatch, program, _frame())
    (whole,) = [plan for plan in plans if "FieldRef('b')" in plan]
    assert "Output columns: ['a', 'x', 'y']" in whole


def test_rows_of_one_total_are_not_kept(monkeypatch):
    def program(df):
        some = df[df["b"] > 3]
        return (some["x"] * some["y"] + abs(some["x"])).sum()

    queries = count_queries(monkeypatch)
    df = _frame()
    assert Session().run(program, df) == pytest.approx(program(df))
    assert len(queries) == 1


def test_rows_that_nothing_reads_again_are_not_kept(monkeypatch):
    def program(df):
        totals = df.groupby("a", as_index=False)["x"].sum()
        top = totals[totals["x"] > 3]
        return top["a"].max()

    queries = count_queries(monkeypatch)
    df = _frame()
    assert Session().run(program, df) == program(df)
    assert len(queries) == 1


def test_a_loop_reads_the_lines_above_again(monkeypatch):
    def program(df):
        found = []
        some = df[df["b"] > 3]
        for i in range(3):
            found.append(some["x"].sum() + i)
            found.append(some[some["a"] > i]["x"].sum())
        return pd.Series(found)

    plans = _run(monkeypatch, program, _frame())
    assert sum("FieldRef('b')" in plan for plan in plans) == 1


def _straight(a, b, c):
    here()  # noqa: F821
    b = a.one
    return b["two"], b[["three", "four"]]


def _loop(a, b, c):
    b()
    for _ in range(3):
        here()  # noqa: F821
        a["one"]
        c = 1  # noqa: F841
    return a


def _branch(a, b, c):
    here()  # noqa: F821
    if a:
        b = 1
    return b


def _closure(a, b, c):
    here()  # noqa: F821
    b = 1
    return lambda: b


@pytest.mark.parametrize(
    "func, names, words",
    [
        (_straight, {"a"}, {"one", "two", "three", "four"}),
        (_loop, {"a"}, {"one"}),
        (_branch, {"a", "b"}, set()),
        (_closure, {"b"}, set()),
    ],
)
def test_variables_read_after_a_call(func, names, words):
    seen = []
    scope = {"here": lambda: seen.append(_at(func)), "range": range}
    given = dict.fromkeys("abc", _Anything())
    type(func)(func.__code__, scope)(**given)
    found = _read_after(func.__code__, seen[0])
    assert found.names & {*"abc"} == names
    assert words <= found.words


def _in_a_statement(a, b, c):
    a["one"]
    return c[a["one"]] + c[c["two"] > here(b["three"] + b["three"])]  # noqa: F821


def test_variables_read_before_the_call_in_its_statement():
    func, seen = _in_a_statement, []
    scope = {"here": lambda _: seen.append(_at(func)) or 0}
    numbers = np.arange(3)
    given = {"a": {"one": "two"}, "b": {"three": 1}}
    given["c"] = pd.DataFrame({"two": numbers, "four": numbers})
    type(func)(func.__code__, scope)(**given)
    found = _read_after(func.__code__, seen[0])
    assert found.begun == {"a", "c"}
    assert found.names == set()
    assert found.words == {"one", "two", "three"}


class _Anything:
    def __getattr__(self, name):
        return self

    def __getitem__(self, name):
        return self

    def __call__(self):
        return self


def _at(func):
    import sys

    frame = sys._getframe()
    while frame.f_code is not func.__code__:
        frame = frame.f_back
    return frame.f_lasti


def test_variables_of_all_callers():
    cap = Session()
    known = []

    def inner(rows):
        known.append(used_later())
        return 1

    def program(df):
        first = df[df["a"] > 1]
        second = df[df["a"] > 2]
        known.extend([first, second])
        print(second, inner(1))
        return first["later"]

    df = _frame().assign(later=1)
    Session().run(program, df)
    first, second, state = known
    assert [id(p) for p in state.live] == [id(first), id(second)]
    assert len(state.done) == 1  # the argument
    assert "later" in state.words
    assert cap.fallbacks == []
