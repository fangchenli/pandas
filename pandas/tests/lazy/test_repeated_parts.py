"""Parts that the expressions of a projection have more than once are computed once."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    lit,
    when,
)
from pandas.lazy.backends.array_eval import ArrayEvaluator
from pandas.lazy.backends.numpy import slices
from pandas.lazy.engine.morsel.project import reduce_sums
from pandas.lazy.repeated_parts import repeated_parts

N = 10_000


@pytest.fixture
def frame():
    rng = np.random.default_rng(2)
    frame = pd.DataFrame(
        {"a": rng.integers(0, 200, N) / 2, "b": rng.integers(0, 90, N), "k": 1}
    )
    frame.loc[::9, "a"] = np.nan
    return frame


class TestParts:
    def test_found(self):
        exprs = [
            ((col("a") - col("b")) * 2).alias("x"),
            when(col("a") - col("b") > 5).then(1).otherwise(0).alias("y"),
        ]
        merged, repeated = repeated_parts(exprs)
        (part,) = repeated.values()
        assert part.function in ("sub", "subtract")
        assert merged[0]._ir.arg.args[0] is part

    @pytest.mark.parametrize(
        "one, two",
        [
            (col("a") + 1, col("a") + 1.0),
            (col("a") + 1, col("a") + True),
            (col("a") * 0.0, col("a") * -0.0),
            (col("a").cast("int64"), col("a").cast("float64")),
            (col("a").shift(1), col("a").shift(1)),
            (col("a").round(1), col("a").round(2)),
            (col("a") - col("b"), col("b") - col("a")),
        ],
    )
    def test_not_the_same(self, one, two):
        exprs = (one.alias("x"), two.alias("y"))
        assert repeated_parts(exprs) == (exprs, {})

    def test_computed_once(self, frame, monkeypatch):
        done = []
        run = ArrayEvaluator._try_ufunc

        def noted(self, func, args, nodes):
            done.append(func)
            return run(self, func, args, nodes)

        monkeypatch.setattr(ArrayEvaluator, "_try_ufunc", noted)
        off = col("a") - col("b")
        query = frame.lazy().select(
            (off * 2).alias("c2"), (off * 3).alias("c3"), (off + 1).alias("d")
        )
        result = query.collect()
        assert sum("sub" in func for func in done) == 1
        off = frame["a"] - frame["b"]
        expected = pd.DataFrame({"c2": off * 2, "c3": off * 3, "d": off + 1})
        tm.assert_frame_equal(result, expected)


@pytest.mark.parametrize("over", ["columns", "join"])
def test_a_repeated_part_is_not_overwritten(frame, over):
    # the values of a part are read again after calls that write into their input
    # where they can, and calls that return it as it is
    def query(t):
        off = col("a") - col("b")
        filled = (col("b") + col("k")).fill_null(0)
        return t.select(
            (off + 1).alias("p"),
            (off * 2).alias("q"),
            filled.alias("r"),
            (filled + 1).alias("s"),
            ((filled + 1) * 3).alias("t"),
            when((off > 5) & (off <= 30)).then(off).otherwise(0.0).alias("u"),
            when((off > 5) & (off <= 30)).then(lit(1)).otherwise(0).alias("v"),
            off.alias("w"),
        )

    t = frame.lazy()
    if over == "join":
        t = t.join(pd.DataFrame({"k": [1], "j": [2]}).lazy(), on="k")
    off, both = frame["a"] - frame["b"], frame["b"] + 1
    between = (off > 5) & (off <= 30)
    expected = pd.DataFrame(
        {
            "p": off + 1,
            "q": off * 2,
            "r": both,
            "s": both + 1,
            "t": (both + 1) * 3,
            "u": off.where(between, 0.0),
            "v": between.astype("int64"),
            "w": off,
        }
    )
    before = frame.copy(deep=True)
    tm.assert_frame_equal(query(t).collect(), expected)
    tm.assert_frame_equal(frame, before)


@pytest.mark.parametrize("dtype", ["float64", "int64", "M8[ns]", "m8[s]", "uint64"])
@pytest.mark.parametrize("sides", ["both", "value", "other", "none", "steps"])
@pytest.mark.parametrize("n", [0, 1, 1_000])
def test_where(dtype, sides, n):
    rng = np.random.default_rng(n)
    condition = rng.random(n) < 0.4
    one, two = (rng.integers(0, 9, n).astype(dtype) for _ in range(2))
    scalars = np.array([3, 4]).astype(dtype)
    if sides in ("none", "other"):
        one = scalars[0]
    if sides in ("none", "value"):
        two = scalars[1]
    if sides == "steps":
        one = np.repeat(one, 2)[::2]
    result = slices.where(condition, one, two)
    expected = np.where(condition, one, two)
    tm.assert_numpy_array_equal(result, expected)


def test_partial_sums_of_whole_numbers_and_booleans():
    import pyarrow as pa

    n = 1_000
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "k": rng.integers(0, 5, n),
            "b": rng.random(n) < 0.5,
            "i": rng.integers(-9, 9, n) + 2**60,
            "f": rng.integers(0, 9, n) / 4,
        }
    )
    keys, sums, first = reduce_sums(
        [frame["k"].to_numpy(), pa.array(frame["b"])],
        [frame["i"].to_numpy(), frame["f"].to_numpy(), frame["i"].to_numpy()[:]],
        n,
        np.arange(n),
    )
    assert keys[1].type == pa.bool_()
    grouped = frame.groupby(["k", "b"])
    expected = grouped.agg(i=("i", "sum"), f=("f", "sum")).reset_index()
    result = pd.DataFrame(
        {"k": keys[0], "b": keys[1].to_numpy(False), "i": sums[0], "f": sums[1]}
    )
    tm.assert_frame_equal(result, expected)
    tm.assert_numpy_array_equal(sums[0], sums[2])
    firsts = [rows[0] for rows in grouped.indices.values()]
    assert sorted(first) == sorted(firsts)
