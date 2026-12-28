"""Joins on several numbers of a short table and a long one (``rows_for_few``)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy.physical.join import (
    hash_join,
    members,
)


@pytest.fixture
def used(monkeypatch):
    """How often only the rows that may match were joined."""
    monkeypatch.setattr(members, "_BITS_MIN_ROWS", 1)
    calls = []
    rows_for_few = hash_join.rows_for_few

    def counted(few, many):
        found = rows_for_few(few, many)
        calls.append(found is not None)
        return found

    monkeypatch.setattr(hash_join, "rows_for_few", counted)
    return calls


@pytest.mark.parametrize("how", ["left", "inner"])
@pytest.mark.parametrize(
    "dtypes, among",
    [
        (("int64", "int64"), True),
        (("float64", "int64"), True),
        (("int64", "int64[pyarrow]"), True),
        (("fractions", "int64"), False),
        (("int64", "str"), False),
    ],
)
def test_same_rows_as_merge(used, how, dtypes, among):
    rng = np.random.default_rng(1)

    def table(n, names):
        out = {}
        for name, dtype in zip(names, dtypes, strict=True):
            keys = pd.Series(rng.integers(-5, 40, n))
            if dtype == "float64":
                out[name] = keys.astype(dtype).mask(rng.random(n) < 0.1)
            elif dtype == "fractions":
                out[name] = keys / 2
            else:
                out[name] = keys.astype(dtype)
        return pd.DataFrame(out).assign(**{f"row {names[0]}": range(n)})

    few, many = table(30, ["a", "b"]), table(3000, ["c", "d"])
    on = {"left_on": ["a", "b"], "right_on": ["c", "d"]}
    result = few.lazy().join(many.lazy(), how=how, **on).collect()
    assert any(used) is among
    tm.assert_frame_equal(result, few.merge(many, how=how, **on), check_dtype=False)


def test_no_rows(used):
    few = pd.DataFrame({"a": [1, 2], "b": [1, 2]})
    many = pd.DataFrame({"a": range(5, 105), "b": 7, "c": 1.5})
    result = few.lazy().join(many.lazy(), on=["a", "b"], how="left").collect()
    assert any(used)
    tm.assert_frame_equal(result, few.merge(many, on=["a", "b"], how="left"))
    result = few.iloc[:0].lazy().join(many.lazy(), on=["a", "b"], how="left").collect()
    assert len(result) == 0
