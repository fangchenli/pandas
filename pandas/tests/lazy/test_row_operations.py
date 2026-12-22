"""Rows chosen or reordered by position: slice, reverse, gather_every,
top_k, bottom_k. Every mode gives what eager ``iloc`` / a stable sort
gives, on every storage and for frames shorter than the request."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col

pytest.importorskip("pyarrow")

MODES = {
    "default": {"use_physical_planner": False},
    "default unoptimized": {"use_physical_planner": False, "optimize": False},
    "physical": {"use_physical_planner": True},
    "physical unoptimized": {"use_physical_planner": True, "optimize": False},
}
STORAGES = {
    "numpy": {},
    "masked": {"a": "Int64", "b": "Float64", "s": "string"},
    "arrow": {"a": "int64[pyarrow]", "b": "double[pyarrow]", "s": "string[pyarrow]"},
}


def _frame(rows, storage):
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        {
            "a": rng.integers(0, 8, rows),
            "b": rng.normal(size=rows),
            "s": rng.choice(list("xyz"), rows),
        }
    ).astype(STORAGES[storage])
    if rows > 3:
        missing = rng.random(rows) < 0.2
        frame.loc[missing, "b"] = np.nan if storage == "numpy" else pd.NA
    return frame


def _check(lazy_frame, expected):
    expected = expected.reset_index(drop=True)
    for mode, kwargs in MODES.items():
        got = lazy_frame.collect(**kwargs).reset_index(drop=True)
        tm.assert_frame_equal(got, expected, obj=mode)


@pytest.fixture(params=list(STORAGES))
def storage(request):
    return request.param


@pytest.fixture(params=[0, 1, 7, 1000])
def frame(request, storage):
    return _frame(request.param, storage)


@pytest.mark.parametrize("offset", [0, 1, 3, 10, 2000, -1, -3, -2000])
@pytest.mark.parametrize("length", [None, 0, 1, 4, 5000])
def test_slice(frame, offset, length):
    stop = None if length is None else offset + length
    if offset < 0 and length is not None and offset + length >= 0:
        stop = None
    _check(frame.lazy().slice(offset, length), frame.iloc[offset:stop])


def test_reverse(frame):
    _check(frame.lazy().reverse(), frame.iloc[::-1])
    _check(
        frame.lazy().filter(col("a") > 2).reverse().head(3),
        frame[frame["a"] > 2].iloc[::-1].head(3),
    )


@pytest.mark.parametrize("n", [1, 2, 3, 50])
@pytest.mark.parametrize("offset", [0, 1, 7])
def test_gather_every(frame, n, offset):
    _check(frame.lazy().gather_every(n, offset), frame.iloc[offset::n])


@pytest.mark.parametrize("k", [0, 1, 5, 2000])
def test_top_k_and_bottom_k(frame, k):
    lazy_frame = frame.lazy()
    _check(
        lazy_frame.bottom_k(k, by="b"),
        frame.sort_values("b", kind="stable").head(k),
    )
    _check(
        lazy_frame.top_k(k, by="b"),
        frame.sort_values("b", ascending=False, kind="stable").head(k),
    )
    _check(
        lazy_frame.top_k(k, by=["a", "b"], descending=[True, False]),
        frame.sort_values(["a", "b"], ascending=[True, False], kind="stable").head(k),
    )
    _check(
        lazy_frame.bottom_k(k, by=["s", col("a") * 2], descending=[False, True]),
        frame.assign(t=frame["a"] * 2)
        .sort_values(["s", "t"], ascending=[True, False], kind="stable")
        .drop(columns="t")
        .head(k),
    )


def test_invalid_arguments():
    lazy_frame = _frame(5, "numpy").lazy()
    with pytest.raises(ValueError, match="length must be non-negative"):
        lazy_frame.slice(0, -1)
    with pytest.raises(ValueError, match="n must be at least 1"):
        lazy_frame.gather_every(0)
    with pytest.raises(ValueError, match="offset must be non-negative"):
        lazy_frame.gather_every(2, offset=-1)
    reserved = pd.DataFrame({"__position__": [1, 2]}).lazy()
    with pytest.raises(ValueError, match="reserved"):
        reserved.reverse()


def test_schema_is_unchanged():
    frame = _frame(5, "arrow")
    lazy_frame = frame.lazy()
    for result in (
        lazy_frame.slice(1, 2),
        lazy_frame.reverse(),
        lazy_frame.gather_every(2),
        lazy_frame.top_k(2, by="a"),
    ):
        assert result.columns == list(frame.columns)
