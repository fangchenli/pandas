"""Object columns stay object columns, whatever their values are."""

import datetime

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col

PHYSICAL = {}
REFERENCE = {"optimize": False, "use_physical_planner": False}

VALUES = {
    "datetimes": [
        datetime.datetime(2020, 1, 1),
        pd.Timestamp("2021-02-03"),
        datetime.datetime(2022, 5, 6),
    ],
    "timedeltas": [datetime.timedelta(1), pd.Timedelta(5), datetime.timedelta(2)],
    "texts": ["a", "b", "c"],
    "mixed": ["a", 1, datetime.date(2020, 1, 1)],
}


@pytest.fixture(params=VALUES)
def held(request):
    values = pd.Series(VALUES[request.param], dtype=object)
    return pd.DataFrame({"id": [1, 2, 3], "v": values})


@pytest.fixture(params=[PHYSICAL, REFERENCE], ids=["physical", "reference"])
def evaluator(request):
    return request.param


def _check(result, expected):
    tm.assert_frame_equal(result, expected)
    assert result["v"].dtype == object
    assert list(map(type, result["v"])) == list(map(type, expected["v"]))


@pytest.mark.parametrize("how", ["left", "inner", "right", "outer"])
@pytest.mark.parametrize("ids", [[1, 2, 3], [3, 1, 9]], ids=["all", "some"])
def test_join(held, evaluator, how, ids):
    other = pd.DataFrame({"id": ids, "n": [1.5, 2.5, 3.5]})
    result = other.lazy().join(held.lazy(), on="id", how=how).collect(**evaluator)
    _check(result, other.merge(held, on="id", how=how))


@pytest.mark.parametrize("func", ["first", "last"])
def test_group_by(held, evaluator, func):
    frame = pd.concat([held, held.iloc[::-1]], ignore_index=True)
    out = frame.lazy().group_by("id").agg(getattr(col("v"), func)().alias("v"))
    result = out.collect(**evaluator).sort_values("id", ignore_index=True)
    _check(result, frame.groupby("id", as_index=False)["v"].agg(func))


def test_rows_of_groups(held, evaluator):
    frame = pd.concat([held, held], ignore_index=True)
    frame["id"] = np.repeat([1, 2], 3)
    result = frame.lazy().group_by("id").head(2).collect(**evaluator)
    expected = frame.groupby("id").head(2)
    _check(result.reset_index(drop=True), expected.reset_index(drop=True))
