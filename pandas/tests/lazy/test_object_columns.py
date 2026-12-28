"""Object columns stay object columns, whatever their values are."""

import datetime
import operator

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.core.ops.array_ops import comparison_op
from pandas.lazy import col
from pandas.lazy.backends.numpy import objects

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


class TestRepeatedObjects:
    """Many rows that hold few objects."""

    @pytest.fixture(autouse=True)
    def low_gate(self, monkeypatch):
        monkeypatch.setattr(objects, "REPEATED_MIN_ROWS", 1)
        monkeypatch.setattr(objects, "_SHARED_MIN_ROWS", 1)

    @staticmethod
    def _column(seed, days=6, rows=400, missing=(None, float("nan"), pd.NaT)):
        rng = np.random.default_rng(seed)
        held = np.empty(days + len(missing), dtype=object)
        held[:days] = [datetime.date(2020, 1, 1 + i) for i in range(days)][::-1]
        held[days:] = missing
        return held[rng.integers(0, len(held), rows)]

    @pytest.mark.parametrize("sort", [False, True])
    def test_factorized(self, sort):
        column = self._column(0)
        assert objects.codes_of_objects(column) is not None
        codes, values = objects.factorized(column, sort=sort)
        expected, expected_values = pd.factorize(column, sort=sort)
        tm.assert_numpy_array_equal(codes, expected.astype(np.int64))
        tm.assert_numpy_array_equal(values, expected_values)

    def test_objects_of_one_row(self):
        assert objects.codes_of_objects(np.array(list(range(300, 900)), object)) is None

    @pytest.mark.parametrize("of", ["both", "left", "right"])
    def test_shared_codes(self, of):
        few, many = self._column(1), self._column(2, days=30, rows=20)
        a, b = {"both": (few, self._column(3)), "left": (few, many)}.get(
            of, (many, few)
        )
        left, right = objects.shared_codes(a, b)
        none_left, none_right = pd.isna(a), pd.isna(b)
        for i in range(0, len(a), 7):
            equal = none_right if none_left[i] else (b == a[i]) & ~none_right
            tm.assert_numpy_array_equal(right == left[i], equal.astype(bool))
        there = ~none_left
        order = np.argsort(left[there], kind="stable")
        assert list(a[there][order]) == sorted(a[there])
        if none_left.any():
            assert left[none_left].min() > left[there].max()

    def test_no_order(self):
        a = np.array([1, datetime.date(2020, 1, 1)] * 100, dtype=object)
        assert objects.shared_codes(a, a) is None

    @pytest.mark.parametrize("how", ["left", "inner", "right", "outer"])
    @pytest.mark.parametrize("missing", [(), (None,)])
    def test_join(self, how, missing):
        left = pd.DataFrame({"d": self._column(4, 5, 60, missing), "a": np.arange(60)})
        right = pd.DataFrame({"d": self._column(5, 9, 50, missing), "b": np.arange(50)})
        right["held"] = self._column(6, 9, 50, missing)
        got = left.lazy().join(right.lazy(), on="d", how=how).collect()
        expected = left.merge(right, on="d", how=how)
        by = ["a", "b"]
        got = got.sort_values(by, ignore_index=True)
        expected = expected.sort_values(by, ignore_index=True)
        # (the numbers of a table that can miss rows are planned as floats)
        tm.assert_frame_equal(got, expected, check_dtype=False)

    def test_sort_and_group_by(self):
        frame = pd.DataFrame({"d": self._column(7), "a": np.arange(400) % 7})
        frame["n"] = np.arange(400)
        got = frame.lazy().sort("d", "a", descending=[True, False]).collect()
        expected = frame.sort_values(["d", "a"], ascending=[False, True], kind="stable")
        tm.assert_frame_equal(got, expected.reset_index(drop=True))
        got = frame.lazy().group_by("d", "a").agg(col("n").sum().alias("n")).collect()
        expected = frame.groupby(["d", "a"], as_index=False, sort=False)["n"].sum()
        tm.assert_frame_equal(got.dropna(ignore_index=True), expected)


class TestDatesAsNumbers:
    """Columns of ``datetime.date`` objects, compared as numbers."""

    @staticmethod
    def _dates(seed, missing=(None, np.nan), n=300):
        rng = np.random.default_rng(seed)
        days = [
            datetime.date(1, 1, 1),
            datetime.date(9999, 12, 31),
            *(datetime.date(2020, m, d) for m in (1, 2, 12) for d in (1, 28)),
            *missing,
        ]
        out = np.empty(n, dtype=object)
        out[:] = [days[i] for i in rng.integers(0, len(days), n)]
        return out

    @pytest.mark.parametrize("name", ["eq", "ne", "lt", "le", "gt", "ge"])
    @pytest.mark.parametrize("missing", [(), (None,), (None, np.nan)])
    def test_comparisons(self, name, missing):
        op = getattr(operator, name)
        a, b = self._dates(0, missing), self._dates(1, missing)
        for other in (datetime.date(2020, 2, 1), datetime.date(1, 1, 1), b):
            got = objects.compared_dates(op, a, other)
            tm.assert_numpy_array_equal(got, comparison_op(a, other, op))
        frame = pd.DataFrame({"a": a, "b": b})
        for expr in (
            op(col("a"), datetime.date(2020, 2, 28)),
            op(datetime.date(2020, 2, 28), col("a")),
            op(col("a"), col("b")),
        ):
            query = frame.lazy().filter(expr)
            expected = query.collect(use_physical_planner=False)
            tm.assert_frame_equal(query.collect(), expected)

    def test_left_to_eager(self):
        dates = self._dates(0)
        times = np.append(dates, [datetime.datetime(2020, 1, 1, 5)])
        for a, b in (
            (times, datetime.date(2020, 1, 1)),
            (np.append(dates, [pd.NaT]), datetime.date(2020, 1, 1)),
            (dates, pd.Timestamp("2020-01-01")),
            (dates, "2020-01-01"),
            (dates, np.arange(len(dates))),
            (np.array(["a", None], dtype=object), "a"),
        ):
            assert objects.compared_dates(operator.eq, a, b) is None
        assert objects.date_numbers(np.arange(3)) is None

    @pytest.mark.parametrize("sort", [False, True])
    @pytest.mark.parametrize("missing", [(), (None, np.nan)])
    def test_factorized(self, sort, missing):
        dates = self._dates(3, missing)
        codes, values = objects.factorized(dates, sort=sort)
        expected, expected_values = pd.factorize(dates, sort=sort)
        tm.assert_numpy_array_equal(codes, expected.astype(np.int64))
        tm.assert_numpy_array_equal(values, expected_values)

    def test_strided(self):
        dates = self._dates(4)
        got = objects.date_numbers(dates[::-3])
        tm.assert_numpy_array_equal(got, objects.date_numbers(dates[::-3].copy()))
        numbers = got[got != 0].tolist()
        there = [d for d in dates[::-3] if not pd.isna(d)]
        assert list(map(objects.date_of_number, numbers)) == there

    @pytest.mark.parametrize("how", ["inner", "left", "outer", "semi", "anti"])
    def test_joins_of_few_rows(self, how):
        left = pd.DataFrame({"d": self._dates(5, (None,), 40), "a": range(40)})
        right = pd.DataFrame({"d": self._dates(6, (None,), 15), "b": range(15)})
        query = left.lazy().join(right.lazy(), on="d", how=how)
        expected = query.collect(use_physical_planner=False)
        tm.assert_frame_equal(query.collect(), expected)
