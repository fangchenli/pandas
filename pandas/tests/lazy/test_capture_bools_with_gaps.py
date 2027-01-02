"""True, False and NaN in captured code.

A NumPy bool column that a left merge or a shift gives gaps is a column of
objects in eager pandas, in which a missing value equals nothing. A plan holds a
masked boolean, and capture gives eager's answers with it.
"""
# ruff: noqa: E712
# (``flag != True`` is what the code in question writes)

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    concat,
    when,
)
from pandas.lazy.capture import Session
from pandas.lazy.capture.base import unwrap

LEFT = pd.DataFrame(
    {
        "m": [0, 1, 2, 3, 4, 5],
        "k": [0, 0, 1, 1, 2, 2],
        "y": [True, False, True, False, True, False],
    }
)
RIGHT = pd.DataFrame(
    {
        "m": [0, 1, 2, 3],
        "flag": [True, False, True, False],
        "other": [True, True, False, False],
    }
)


def merged(left, right):
    return left.merge(right, on="m", how="left")


def shifted(left, right):
    return left.assign(flag=left["y"].shift(), other=left.groupby("k")["y"].shift())


def chosen(left, right):
    return left.assign(
        flag=left["y"].where(left["m"] > 1), other=left["y"].mask(left["m"] > 3)
    )


MADE = {"merge": merged, "shift": shifted, "where": chosen}

# steps that have eager's values and, unless marked, its type
STEPS = {
    "== True": lambda r: r["flag"] == True,
    "!= True": lambda r: r["flag"] != True,
    "== False": lambda r: r["flag"] == False,
    "!= False": lambda r: r["flag"] != False,
    "== a column": lambda r: r["flag"] == r["y"],
    "!= a column": lambda r: r["flag"] != r["y"],
    "a column !=": lambda r: r["y"] != r["flag"],
    "== another with gaps": lambda r: r["flag"] == r["other"],
    "!= another with gaps": lambda r: r["flag"] != r["other"],
    "ne": lambda r: r["flag"].ne(r["y"]),
    "eq": lambda r: r["flag"].eq(True),
    ">": lambda r: r["flag"] > r["y"],
    "&": lambda r: r["flag"] & r["y"],
    "a column &": lambda r: r["y"] & r["flag"],
    "|": lambda r: r["flag"] | r["y"],
    "& another with gaps": lambda r: r["flag"] & r["other"],
    "| another with gaps": lambda r: r["flag"] | r["other"],
    "& True": lambda r: r["flag"] & True,
    "| False": lambda r: r["flag"] | False,
    "fillna & a column": lambda r: r["flag"].fillna(False) & r["y"],
    "fillna == True": lambda r: r["flag"].fillna(False) == True,
    "rows of fillna": lambda r: r[r["flag"].fillna(False)]["m"],
    "rows of fillna as bool": lambda r: r[r["flag"].fillna(True).astype(bool)]["m"],
    "~ of fillna as bool": lambda r: ~r["flag"].fillna(False).astype(bool),
    "astype(bool)": lambda r: r["flag"].astype(bool),
    "astype(float)": lambda r: r["flag"].astype(float),
    "astype(boolean)": lambda r: r["flag"].astype("boolean"),
    "astype(boolean) != True": lambda r: r["flag"].astype("boolean") != True,
    "isna": lambda r: r["flag"].isna(),
    "notna": lambda r: r["flag"].notna(),
    "sum": lambda r: r["flag"].sum(),
    "mean": lambda r: r["flag"].mean(),
    "any": lambda r: r["flag"].any(),
    "all": lambda r: r["flag"].all(),
    "count": lambda r: r["flag"].count(),
    "nunique": lambda r: r["flag"].nunique(),
    "max": lambda r: r["flag"].max(),
    "value_counts": lambda r: r["flag"].value_counts().sort_index(),
    "rows where ==": lambda r: r[r["flag"] == True]["m"],
    "rows where !=": lambda r: r[r["flag"] != True]["m"],
    "rows where not ==": lambda r: r[~(r["flag"] == True)]["m"],
    "rows where both": lambda r: r[(r["flag"] != True) & r["y"]]["m"],
    "np.where": lambda r: np.where(r["flag"] == True, 1, 0),
    "np.where of the column": lambda r: np.where(r["flag"], 1, 0),
    "where": lambda r: r["m"].where(r["flag"] == True, -1),
    "mask": lambda r: r["m"].mask(r["flag"] != True, -1),
    "map": lambda r: r["flag"].map({True: "t", False: "f"}),
    "apply of rows": lambda r: r.apply(
        lambda row: 1 if row["flag"] == True else 0,
        axis=1,
    ),
    "apply": lambda r: r["flag"].apply(lambda value: value is True),
    "group key": lambda r: r.groupby("flag").size(),
    "sum of groups": lambda r: r.groupby("k")["flag"].sum(),
    "any of groups": lambda r: r.groupby("k")["flag"].any(),
    "count of groups": lambda r: r.groupby("k")["flag"].count(),
    "changes in groups": lambda r: (r["flag"] != r["y"]).groupby(r["k"]).sum(),
    "running count": lambda r: (r["flag"] != r["y"]).cumsum(),
    "sort": lambda r: r.sort_values(["flag", "m"])["m"],
    "drop_duplicates": lambda r: r.drop_duplicates("flag")["m"],
    "isin": lambda r: r["flag"].isin([True]),
    "+ 1": lambda r: r["flag"] + 1,
    "shift": lambda r: r["flag"].shift(),
    "shift !=": lambda r: r["flag"].shift() != r["flag"],
    "diff": lambda r: r["flag"].diff(),
    "dropna": lambda r: r.dropna(subset=["flag"])["m"],
    "the frame": lambda r: r,
    "the column": lambda r: r["flag"],
    "to_numpy": lambda r: r["flag"].to_numpy(),
    "tolist": lambda r: r["flag"].tolist(),
    "dtype": lambda r: str(r["flag"].dtype),
    "dtypes": lambda r: r.dtypes.astype(str).tolist(),
    "concat": lambda r: pd.concat([r, r])["flag"] != True,
    "merge again": lambda r: (
        r.merge(r[["m", "flag"]].rename(columns={"flag": "again"}), on="m")["again"]
        != True
    ),
    "query": lambda r: r.query("flag != True")["m"],
    "assign": lambda r: r.assign(same=r["flag"] == r["y"])["same"],
    "fillna with a column": lambda r: r["flag"].fillna(r["y"]),
    "bfill ==": lambda r: r["flag"].bfill() == True,
    "between": lambda r: r["flag"].between(False, True),
    "replace": lambda r: r["flag"].replace({True: 1, False: 0}),
    "pivot_table": lambda r: r.pivot_table(index="k", values="flag", aggfunc="sum"),
}

# the values are eager's; the type is lazy's, or bool where eager keeps objects
# that hold no missing value any more
OTHER_TYPE = {
    "nunique",
    "sum",
    "count of groups",
    "rows of fillna",
    "the frame",
    "dropna",
}


def _values(result):
    """``result`` as lists in which every missing value is None."""
    if isinstance(result, pd.DataFrame):
        return {str(name): _values(result[name]) for name in result.columns}
    if isinstance(result, pd.Series):
        return _values(result.tolist()), _values(result.index.tolist())
    if isinstance(result, np.ndarray):
        return _values(result.tolist())
    if isinstance(result, (list, tuple)):
        return [_values(value) for value in result]
    if result is None or result is pd.NA or (result != result) is True:
        return None
    if isinstance(result, (bool, np.bool_)):
        return bool(result)
    if isinstance(result, (int, float, np.number)):
        return float(result)
    return result


def _captured(make, step):
    session = Session()
    frame = make(session.frame(LEFT), session.frame(RIGHT))
    return session, unwrap(step(frame))


@pytest.mark.filterwarnings("ignore::DeprecationWarning", "ignore::FutureWarning")
@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("made", MADE)
def test_as_eager(made, step):
    make, func = MADE[made], STEPS[step]
    expected = func(make(LEFT, RIGHT))
    _, got = _captured(make, func)
    assert _values(got) == _values(expected)
    if step not in OTHER_TYPE and isinstance(expected, pd.Series):
        kept_objects = expected.dtype == object and not expected.isna().any()
        if not kept_objects:
            assert got.dtype == expected.dtype


@pytest.mark.parametrize(
    "step",
    [
        "!= True",
        "== a column",
        "!= another with gaps",
        "&",
        "a column &",
        "| another with gaps",
        "astype(bool)",
        "rows where !=",
        "rows where both",
        "rows of fillna",
        "~ of fillna as bool",
        "sum",
        "mean",
        "np.where",
        "changes in groups",
        "merge again",
    ],
)
@pytest.mark.parametrize("made", ["merge", "shift"])
def test_planned(made, step):
    session, _ = _captured(MADE[made], STEPS[step])
    assert session.fallbacks == []


def test_every_row_has_a_partner():
    # eager has a bool column then, and so ``~`` and a mask of it mean something
    right = pd.DataFrame({"m": LEFT["m"], "flag": LEFT["m"] % 2 == 0})
    expected = merged(LEFT, right)
    session = Session()
    frame = merged(session.frame(LEFT), session.frame(right))
    assert frame["flag"].dtype == bool
    assert list(frame.dtypes) == list(expected.dtypes)
    tm.assert_series_equal(unwrap(~frame["flag"]), ~expected["flag"])
    tm.assert_frame_equal(unwrap(frame[frame["flag"]]), expected[expected["flag"]])
    tm.assert_frame_equal(unwrap(frame[~frame["flag"]]), expected[~expected["flag"]])
    tm.assert_frame_equal(unwrap(frame), expected)
    assert session.fallbacks == []
    asked = {why for kind, _, why in session.events if kind == "run"}
    assert "missing values in it?" in asked


@pytest.mark.parametrize(
    "step, error",
    [
        (lambda r: ~r["flag"], TypeError),
        (lambda r: r[r["flag"]], ValueError),
        (lambda r: r["m"][r["flag"]], ValueError),
    ],
)
def test_errors_with_gaps_are_eagers(step, error):
    with pytest.raises(error):
        step(merged(LEFT, RIGHT))
    with pytest.raises(error):
        _captured(merged, step)


def test_a_result_with_gaps_is_of_objects():
    _, got = _captured(merged, lambda r: r)
    expected = merged(LEFT, RIGHT)
    tm.assert_frame_equal(got, expected)
    assert got["flag"].dtype == object
    assert got["flag"].iloc[0] is True and np.isnan(got["flag"].iloc[-1])


def test_a_masked_column_stays_masked():
    right = RIGHT.astype({"flag": "boolean"})
    expected = merged(LEFT, right)
    session = Session()
    frame = merged(session.frame(LEFT), session.frame(right))
    assert frame["flag"].dtype == "boolean"
    tm.assert_series_equal(
        unwrap(frame["flag"] != True),
        expected["flag"] != True,
    )
    tm.assert_frame_equal(unwrap(frame), expected)


def test_a_lazy_query_keeps_its_masked_booleans():
    # only capture promises eager's values
    query = LEFT.lazy().join(RIGHT.lazy(), on="m", how="left")
    assert query.schema["flag"].object_in_eager
    out = query.with_columns((col("flag") != True).alias("not")).collect()
    assert out["flag"].dtype == "boolean"
    assert out["not"].tolist() == [False, True, False, True, pd.NA, pd.NA]
    assert len(query.filter(col("flag") != True).collect()) == 2


def _lineage():
    a = LEFT.assign(masked=pd.array([True, None, False, True, None, False], "boolean"))
    b = RIGHT.assign(masked=pd.array([True, None, True, False], "boolean"))
    b = b.rename(columns={"masked": "theirs"})
    lazy_a, lazy_b = a.lazy(), b.lazy()
    joined, eager = lazy_a.join(lazy_b, on="m", how="left"), a.merge(b, how="left")
    part, eager_part = joined.select("m", "flag"), eager[["m", "flag"]]
    filled = eager_part.assign(flag=eager_part["flag"].fillna(False)).head(3)
    return {
        "left join": (joined, eager["flag"]),
        "left join of a masked column": (joined.select("theirs"), eager["theirs"]),
        "the side that keeps its rows": (joined.select("y"), eager["y"]),
        "right join": (
            lazy_b.join(lazy_a, on="m", how="right"),
            b.merge(a, on="m", how="right")["flag"],
        ),
        "outer join": (
            lazy_a.join(lazy_b, on="m", how="outer"),
            a.merge(b, on="m", how="outer")["flag"],
        ),
        "inner join": (lazy_a.join(lazy_b, on="m"), a.merge(b, on="m")["flag"]),
        "filter": (joined.filter(col("m") > 0), eager[eager["m"] > 0]["flag"]),
        "sort": (joined.sort("m", descending=True), eager["flag"]),
        "another name": (
            joined.select(col("flag").alias("renamed")),
            eager["flag"].rename("renamed"),
        ),
        "head": (joined.head(5), eager.head(5)["flag"]),
        "joined again": (lazy_a.join(part, on="m", how="left"), eager["flag"]),
        "filled": (
            joined.select(col("flag").fill_null(False).alias("flag")),
            eager["flag"].fillna(False),
        ),
        "filled, then joined": (
            lazy_a.join(
                part.select("m", col("flag").fill_null(False).alias("flag")).head(3),
                on="m",
                how="left",
            ),
            a.merge(filled, on="m", how="left")["flag"],
        ),
        "concat": (concat([part, part]), pd.concat([eager_part] * 2)["flag"]),
        "concat with bools": (
            concat([lazy_a.select(col("y").alias("flag")), joined.select("flag")]),
            pd.concat([a["y"], eager["flag"]]).rename("flag"),
        ),
        "concat with a masked column": (
            concat([lazy_a.select(col("masked").alias("flag")), part.select("flag")]),
            pd.concat([a["masked"], eager["flag"]]).rename("flag"),
        ),
        "concat of masked columns": (
            concat([lazy_a.select("masked")] * 2),
            pd.concat([a["masked"]] * 2),
        ),
        "shift": (lazy_a.select(col("y").shift(1).alias("y")), a["y"].shift()),
        "shift of a masked column": (
            lazy_a.select(col("masked").shift(1).alias("masked")),
            a["masked"].shift(),
        ),
        "shift in groups": (
            lazy_a.select(col("y").shift(1).over("k").alias("y")),
            a.groupby("k")["y"].shift(),
        ),
        "a test of a masked column": (
            lazy_a.select((col("masked") == True).alias("masked")),
            a["masked"] == True,
        ),
        "first of each group": (
            joined.group_by("k").agg(col("flag").first().alias("flag")),
            eager.groupby("k")["flag"].first(),
        ),
        "first of bools": (
            lazy_a.group_by("k").agg(col("y").first().alias("y")),
            a.groupby("k")["y"].first(),
        ),
        "when": (
            lazy_a.select(when(col("m") > 1).then(col("y")).otherwise(None).alias("y")),
            a["y"].where(a["m"] > 1),
        ),
    }


@pytest.mark.parametrize("case", _lineage())
def test_the_plan_knows_what_eager_holds_as_objects(case):
    query, eager = _lineage()[case]
    dtype = query.schema[eager.name]
    assert dtype.object_in_eager == (eager.dtype == object)
    # and the engine has a masked boolean for it, as before
    stored = query.collect()[eager.name].dtype
    assert stored == ("boolean" if eager.dtype == object else eager.dtype)
