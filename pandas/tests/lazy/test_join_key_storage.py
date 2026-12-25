"""Joins on booleans and times that the two tables hold differently: in NumPy, masked
or in Arrow, and in different units."""

import collections
import itertools

import pytest

import pandas as pd
from pandas.lazy import col

pytest.importorskip("pyarrow")

LEFT = ["2020-01-01", "2021-01-01", None, "2020-01-01"]
RIGHT = ["2020-01-01", None, "2022-01-01"]


def _times(values):
    return pd.Series(pd.to_datetime(values))


def _flags(values):
    return [None if v is None else v == "2020-01-01" for v in values]


KEYS = {
    "times": [
        lambda v: _times(v).dt.as_unit("us"),
        lambda v: _times(v).dt.as_unit("ns"),
        lambda v: _times(v).astype("timestamp[us][pyarrow]"),
        lambda v: _times(v).astype("timestamp[s][pyarrow]"),
    ],
    "zoned times": [
        lambda v: _times(v).dt.tz_localize("UTC"),
        lambda v: (
            _times(v).dt.tz_localize("UTC").astype("timestamp[us, tz=UTC][pyarrow]")
        ),
    ],
    "durations": [
        lambda v: _times(v) - pd.Timestamp("2020"),
        lambda v: (_times(v) - pd.Timestamp("2020")).astype("duration[us][pyarrow]"),
    ],
    "flags": [
        lambda v: pd.Series([bool(f) for f in _flags(v)]),
        lambda v: pd.Series(_flags(v), dtype="boolean"),
        lambda v: pd.Series(_flags(v), dtype="bool[pyarrow]"),
    ],
}


def _expected(left, right, how):
    """The pairs of row numbers; ``left`` and ``right`` are lists of keys."""
    pairs = [(i, j) for i, a in enumerate(left) for j, b in enumerate(right) if a == b]
    matched, found = {i for i, _ in pairs}, {j for _, j in pairs}
    if how in ("semi", "anti"):
        return [
            (i, None) for i in range(len(left)) if (i in matched) == (how == "semi")
        ]
    if how in ("left", "outer"):
        pairs += [(i, None) for i in range(len(left)) if i not in matched]
    if how in ("right", "outer"):
        pairs += [(None, j) for j in range(len(right)) if j not in found]
    return pairs


@pytest.mark.parametrize("empty", ["", "left", "right", "both"])
@pytest.mark.parametrize("how", ["inner", "left", "right", "outer", "semi", "anti"])
@pytest.mark.parametrize("kind", KEYS)
def test_keys_in_different_storage(kind, how, empty):
    for make_left, make_right in itertools.product(KEYS[kind], repeat=2):
        left = pd.DataFrame({"k": make_left(LEFT), "x": range(len(LEFT))})
        right = pd.DataFrame({"j": make_right(RIGHT), "y": range(len(RIGHT))})
        if empty in ("left", "both"):
            left = left[:0]
        if empty in ("right", "both"):
            right = right[:0]
        keys = [[None if pd.isna(v) else v for v in k] for k in (left["k"], right["j"])]
        # (a second key that is always equal, on the general path of the keys)
        for on in (["k"], ["k", "one"]):
            joined = (
                left.assign(one="a")
                .lazy()
                .join(
                    right.assign(uno="a").lazy(),
                    left_on=on,
                    right_on=["j", "uno"][: len(on)],
                    how=how,
                )
                .collect()
            )
            rows = zip(
                joined["x"],
                joined["y"] if "y" in joined else [None] * len(joined),
                strict=True,
            )
            found = [tuple(None if pd.isna(v) else int(v) for v in r) for r in rows]
            assert collections.Counter(found) == collections.Counter(
                _expected(*keys, how)
            ), (left["k"].dtype, right["j"].dtype, on)


def test_key_cast_to_a_numpy_time():
    # the engine keeps the cast column in Arrow
    left = pd.DataFrame({"d": _times(LEFT).astype("timestamp[us][pyarrow]")}).lazy()
    right = pd.DataFrame({"e": _times(RIGHT).dt.as_unit("us")}).lazy()
    joined = left.with_columns(col("d").cast("datetime64[us]").alias("k")).join(
        right, left_on="k", right_on="e"
    )
    result = joined.collect()
    assert len(result) == 3
    assert result["k"].dtype == "datetime64[us]"


def test_outer_join_of_empty_arrow_frames_on_two_keys():
    frame = pd.DataFrame({"k": [1], "u": ["a"]}).convert_dtypes(dtype_backend="pyarrow")
    left = frame[:0].lazy()
    right = left.select(col("k").alias("k2"), col("u").alias("u2"))
    result = left.join(
        right, left_on=["k", "u"], right_on=["k2", "u2"], how="outer"
    ).collect()
    assert result.shape == (0, 4)
