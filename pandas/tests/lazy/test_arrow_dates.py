"""Date columns of files held as Arrow dates inside the engine (optimize/arrow_dates)
and given as ``datetime.date`` objects, as eager pandas reads them."""

import datetime

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    coalesce,
    col,
    concat,
    lit,
    scan,
    when,
)
from pandas.lazy.backends.convert import date_objects
from pandas.lazy.optimize.arrow_dates import with_arrow_dates
from pandas.lazy.physical.sort import order

DAY = datetime.date(1970, 2, 1)


@pytest.fixture(params=["csv", "parquet"])
def files(request, tmp_path):
    """Two files with two date columns, and their rows."""
    paths, frames = [], []
    for seed in (0, 1):
        rng = np.random.default_rng(seed)
        n = 500
        table = pa.table(
            {
                "d": pa.array(rng.integers(0, 60, n), mask=rng.random(n) < 0.1)
                .cast(pa.int32())
                .cast(pa.date32()),
                "e": pa.array(rng.integers(0, 60, n).astype("i4")).cast(pa.date32()),
                "k": rng.integers(0, 5, n),
                "x": np.arange(n) / 4,
            }
        )
        frame = table.to_pandas()
        path = tmp_path / f"{seed}.{request.param}"
        if request.param == "csv":
            frame.to_csv(path, index=False)
        else:
            pq.write_table(table, path)
        paths.append(str(path))
        frames.append(frame)
    return paths, frames


def _held(lazy):
    """The date columns that the scans of a query leave in Arrow."""
    plan, _ = with_arrow_dates(lazy._get_optimized_plan())
    held = []

    def visit(node):
        if not node.children():
            held.extend(
                name
                for name, dtype in node.resolve_schema().fields.items()
                if dtype.arrow_type == pa.date32()
            )
        for child in node.children():
            visit(child)

    visit(plan)
    return sorted(held)


QUERIES = {
    "all": (lambda f, g: f, ["d", "e"]),
    "filter": (lambda f, g: f.filter(col("d") >= DAY), ["d", "e"]),
    "filter_or": (
        lambda f, g: f.filter((col("d") < DAY) | (col("x") > 100)),
        ["d", "e"],
    ),
    "filter_two_columns": (lambda f, g: f.filter(col("d") < col("e")), ["d", "e"]),
    "isin": (lambda f, g: f.filter(col("d").isin([DAY])), ["d", "e"]),
    "between": (lambda f, g: f.filter(col("e").between(DAY, DAY)), ["d", "e"]),
    "is_null": (lambda f, g: f.filter(col("d").is_null()), ["d", "e"]),
    # a missing date is unequal to any
    "not_equal": (lambda f, g: f.filter(col("d") != DAY), ["d", "e"]),
    "not_equal_columns": (lambda f, g: f.filter(col("d") != col("e")), ["d", "e"]),
    "not": (lambda f, g: f.filter(~(col("d") > DAY)), ["d", "e"]),
    "not_between": (lambda f, g: f.filter(~col("d").between(DAY, DAY)), ["d", "e"]),
    "isin_missing": (lambda f, g: f.filter(~col("d").isin([DAY, None])), ["d", "e"]),
    "not_equal_to_the_last": (
        lambda f, g: f.filter(col("d") != col("d").max().over("k")),
        ["d", "e"],
    ),
    "group": (
        lambda f, g: f.group_by("d").agg(
            col("x").sum().alias("s"),
            col("e").min().alias("lo"),
            col("e").n_unique().alias("n"),
        ),
        ["d", "e"],
    ),
    "group_by_number": (
        lambda f, g: f.group_by("k").agg(
            col("d").first().alias("a"),
            col("d").count().alias("n"),
            col("e").max().alias("b"),
        ),
        ["d", "e"],
    ),
    "whole": (
        lambda f, g: f.agg(col("d").max().alias("a"), col("e").min().alias("b")),
        ["d", "e"],
    ),
    "sort": (lambda f, g: f.sort("d", "k", descending=[True, False]), ["d", "e"]),
    "top": (lambda f, g: f.sort("e", "x").head(7), ["d", "e"]),
    "distinct": (lambda f, g: f.select("d", "k").distinct(), ["d"]),
    "rename": (lambda f, g: f.select(col("d").alias("day"), "x"), ["d"]),
    "window": (
        lambda f, g: f.with_columns(col("x").sum().over("e").alias("w")),
        ["d", "e"],
    ),
    "shift": (lambda f, g: f.with_columns(col("e").shift(1).alias("w")), ["d", "e"]),
    "flag": (lambda f, g: f.with_columns((col("d") > DAY).alias("w")), ["d", "e"]),
    "flags": (
        lambda f, g: f.with_columns(
            (col("d") != col("d").shift(1)).alias("changed"),
            (~(col("d") <= col("e")) & (col("x") > 5)).alias("both"),
            col("d").isin([DAY]).alias("in"),
        ),
        ["d", "e"],
    ),
    "values": (
        lambda f, g: f.select(
            col("d").fill_null(DAY).alias("a"),
            col("d").fill_null(col("e")).alias("b"),
            coalesce(col("d"), lit(DAY)).alias("c"),
            when(col("d") > DAY).then(col("d")).otherwise(col("e")).alias("f"),
            when(col("d") > DAY).then(lit(DAY)).otherwise(col("d")).alias("g"),
            col("d").shift(-2, fill_value=DAY).alias("h"),
            col("d").cum_max().alias("i"),
            col("d").first().over("k").alias("j"),
        ),
        ["d", "e"],
    ),
    "numbers": (
        lambda f, g: f.select(
            when(col("d") > DAY).then(1).otherwise(0).alias("a"),
            col("d").rank().alias("b"),
            col("e").rank(descending=True).over("k").alias("c"),
            (col("d") != DAY).sum().alias("f"),
            col("d").count().over("k").alias("g"),
            col("d").n_unique().alias("h"),
            col("d").cast("datetime64[s]").dt.month.alias("i"),
            col("d").cast(str).alias("j"),
            col("d").cast(str).str.slice(0, 7).alias("l"),
        ),
        ["d", "e"],
    ),
    "sum_of_flags": (
        lambda f, g: f.group_by("k").agg(
            (col("d") != DAY).sum().alias("s"),
            col("d").fill_null(DAY).max().alias("m"),
        ),
        ["d"],
    ),
    "group_by_flag": (
        lambda f, g: (
            f.group_by((col("d") > DAY).alias("late"))
            .agg(col("x").sum().alias("s"))
            .sort("late")
        ),
        ["d"],
    ),
    # (differences are timedelta objects)
    "difference": (
        lambda f, g: f.with_columns((col("e") - col("d")).alias("w")),
        [],
    ),
    "text": (lambda f, g: f.select((col("d") == "1970-02-01").alias("w"), "e"), ["e"]),
    "join": (
        lambda f, g: f.join(
            g.distinct("e").select("e", col("x").alias("y")), on="e", how="inner"
        ),
        ["d", "e", "e"],
    ),
    "join_names": (
        lambda f, g: f.join(
            g.distinct("d").select(col("d").alias("other"), col("x").alias("y")),
            left_on="d",
            right_on="other",
            how="inner",
        ),
        ["d", "d", "e"],
    ),
    # a column that is compared with objects is one of objects
    "join_objects": (
        lambda f, g: f.join(
            pd.DataFrame({"e": [DAY]}, dtype=object).lazy(), on="e", how="inner"
        ),
        ["d"],
    ),
    "semi": (lambda f, g: f.join(g.head(20).select("d"), on="d", how="semi"), None),
    "concat": (lambda f, g: concat([f, g]), ["d", "d", "e", "e"]),
    "concat_objects": (
        lambda f, g: concat(
            [f.select("d", "e"), pd.DataFrame({"e": [DAY], "d": [DAY]}).lazy()]
        ),
        [],
    ),
}


@pytest.mark.parametrize("name", QUERIES)
def test_same_as_objects(files, name):
    paths, frames = files
    query, held = QUERIES[name]
    lazy = query(*map(scan, paths))
    if held is not None:
        assert _held(lazy) == held
    result = lazy.collect()
    expected = query(*(frame.lazy() for frame in frames)).collect()
    if name == "values":
        # (a running maximum of objects is NaN where one is missing)
        expected["i"] = expected["i"].where(expected["i"].notna(), None)
    tm.assert_frame_equal(result, expected)
    if name != "difference":
        for column in result.columns[result.dtypes == object]:
            kinds = {type(v) for v in result[column]}
            assert kinds <= {datetime.date, type(None)}


def test_extremes_from_footers_of_unlike_columns(tmp_path):
    # one column with a missing value and one without
    path = tmp_path / "a.parquet"
    table = pa.table({"a": [3, None, 1], "b": [5, 4, 6], "c": pa.nulls(3, pa.int64())})
    pq.write_table(table, path)
    query = scan(str(path)).agg(col("a").max().alias("a"), col("b").min().alias("b"))
    tm.assert_frame_equal(query.collect(), pd.DataFrame({"a": [3.0], "b": [4]}))


def test_streamed_and_with_an_index(files):
    paths, (frame, _) = files
    batches = list(scan(paths[0]).collect(streaming=True))
    tm.assert_frame_equal(pd.concat(batches, ignore_index=True), frame)
    query = scan(paths[0]).set_index("e")
    assert _held(query) == []
    tm.assert_frame_equal(query.collect(), frame.set_index("e"))


@pytest.mark.parametrize("computed", [False, True])
def test_sink(files, tmp_path, computed):
    paths, (frame, _) = files
    query = scan(paths[0])
    if computed:
        # ("e" is a column of objects beside the Arrow dates of "d")
        query = query.with_columns(col("e").shift(1).alias("w"))
        frame["w"] = frame["e"].shift(1)
    target = tmp_path / "out"
    query.sink_parquet(target)
    tm.assert_frame_equal(pd.read_parquet(target), frame)
    expected = pa.Schema.from_pandas(frame, preserve_index=False)
    assert pq.read_schema(target).equals(expected, check_metadata=True)


def test_sink_in_row_groups_and_without_rows(files, tmp_path):
    paths, (frame, _) = files
    target = tmp_path / "out"
    scan(paths[0]).select("d").sink_parquet(target, row_group_size=100)
    tm.assert_frame_equal(pd.read_parquet(target), frame[["d"]])
    scan(paths[0]).filter(col("k") > 100).sink_parquet(target)
    assert pq.read_schema(target).field("d").type == pa.date32()


def test_later_rows_that_are_no_dates(tmp_path):
    path = tmp_path / "a.csv"
    days = pd.date_range("2020-01-01", periods=200_000).strftime("%Y-%m-%d").tolist()
    path.write_text("d,x\n" + "".join(f"{day[:10]},1\n" for day in days) + "no,2\n")
    result = scan(str(path)).group_by("d").agg(col("x").sum().alias("s")).collect()
    assert result["d"].dtype == "str"
    assert result["d"].iloc[-1] == "no"


def test_files_of_which_one_has_no_dates(tmp_path):
    dates = pa.table({"d": pa.array([0, 1], pa.int32()).cast(pa.date32())})
    pq.write_table(dates, tmp_path / "0.parquet")
    pq.write_table(pa.table({"d": pa.nulls(2)}), tmp_path / "1.parquet")
    assert _held(scan(str(tmp_path / "*.parquet"))) == []
    assert _held(scan(str(tmp_path / "0.parquet"))) == ["d"]
    assert _held(scan(str(tmp_path / "0.parquet"), dtype_backend="pyarrow")) == ["d"]


@pytest.mark.parametrize(
    "values",
    [
        [],
        [None, None],
        [DAY, None, datetime.date(1969, 12, 31), DAY],
        # (too far apart for a table of the days between)
        [datetime.date.min, None, datetime.date.max],
    ],
)
def test_date_objects(values):
    array = pa.array([DAY, *values], pa.date32()).slice(1)
    chunks = pa.chunked_array([array, array[:0], array], pa.date32())
    result = date_objects(chunks)
    assert result.dtype == object
    assert result.tolist() == values * 2


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize(
    "kind",
    [
        pa.int8(),
        pa.uint8(),
        pa.int64(),
        pa.uint64(),
        pa.date32(),
        pa.date64(),
        pa.time32("s"),
        pa.time64("us"),
        pa.timestamp("ns", "UTC"),
        pa.duration("ms"),
    ],
    ids=str,
)
def test_sort_of_arrow_numbers(monkeypatch, kind, descending, missing):
    values = np.random.default_rng(0).integers(1, 100, 300)
    if pa.types.is_integer(kind):
        info = np.iinfo(kind.to_pandas_dtype())
        array = pa.array(values.astype(info.dtype))
        # the values where a missing one could go
        ends = pa.array([info.max if descending else info.min] * 2, kind)
        array = pa.concat_arrays([array, ends])
    elif kind == pa.date64():
        array = pa.array(values * 86_400_000).view(kind)
    else:
        width = pa.int32() if kind.bit_width == 32 else pa.int64()
        array = pa.array(values).cast(width).view(kind)
    if missing:
        array = pa.compute.if_else(pa.array(np.arange(len(array)) % 7 > 0), array, None)
    df = pd.DataFrame(
        {
            "a": pd.array(array, dtype=pd.ArrowDtype(kind)),
            "b": pd.array(np.arange(len(array)) % 3, dtype="int64[pyarrow]"),
            "row": np.arange(len(array)),
        }
    )
    queries = [
        df.lazy().sort("a", descending=descending),
        df.lazy().sort("a", "b", descending=[descending, True]),
        df.lazy().sort("b", "a", descending=[False, descending]),
    ]
    expected = [query.collect() for query in queries]
    monkeypatch.setattr(order, "RADIX_MIN_ROWS", 0)
    keys = order._whole_numbers(array, descending)
    assert keys is not None
    for query, want in zip(queries, expected, strict=True):
        tm.assert_frame_equal(query.collect(), want)


def test_sort_key_without_room_for_missing_values():
    largest = np.iinfo(np.int64).max
    array = pa.array([largest, None, 0])
    assert order._whole_numbers(array, False) is None
    assert order._whole_numbers(pa.array([largest, 0]), False) is not None


def test_flags_on_a_missing_key(files):
    # the rows of a missing key are in no partition
    paths, frames = files
    query = [
        col("e").count().over("d").alias("a"),
        (col("e") > DAY).sum().over("d").alias("b"),
        col("e").rank().over("d").alias("c"),
        col("e").n_unique().over("d").alias("f"),
        col("e").max().over("d").alias("g"),
    ]
    lazy = scan(paths[0]).select(*query)
    assert _held(lazy) == ["d", "e"]
    result = lazy.collect()
    expected = frames[0].lazy().select(*query).collect()
    expected["g"] = expected["g"].where(expected["g"].notna(), None)
    tm.assert_frame_equal(result, expected)


@pytest.mark.parametrize("target", ["str", "string", "datetime64[ns]"])
def test_dates_as_other_types(target):
    dates = pa.array([-719162, None, 0, 2932896], pa.int32()).cast(pa.date32())
    if target == "datetime64[ns]":
        dates = dates[1:3]
    column = pd.Series(pd.array(dates, dtype=pd.ArrowDtype(dates.type)), name="d")
    result = column.to_frame().lazy().select(col("d").cast(target).alias("d"))
    tm.assert_series_equal(result.collect()["d"], column.astype(target))


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_dates_as_times_beside_text(files, unit):
    # (as pd.to_datetime of the dates: the text is read as a time)
    paths, frames = files
    tests = {
        ">=": (lambda t: t >= "1970-02-01", 0),
        "==": (lambda t: t == "1970-02-01", 0),
        "!=": (lambda t: t != "1970-02-01", 0),
        "isin": (lambda t: t.isin(["1970-02-01", "1970-01-05"]), 0),
        "no time": (lambda t: t > "x", TypeError),
    }
    eager = pd.concat(frames, ignore_index=True)
    eager["t"] = eager["d"].astype(f"datetime64[{unit}]")
    both = concat([scan(path) for path in paths])
    lazy = both.with_columns(col("d").cast(f"datetime64[{unit}]").alias("t"))
    for test, raises in tests.values():
        query = lazy.filter(test(col("t"))).select("x")
        for mode in ({}, {"use_physical_planner": False}, {"optimize": False}):
            if raises:
                with pytest.raises(raises):
                    query.collect(**mode)
                continue
            expected = eager.loc[test(eager["t"]), "x"].tolist()
            assert query.collect(**mode)["x"].tolist() == expected


PARTS = [
    *("year", "month", "day", "hour", "minute", "second", "weekday", "dayofyear"),
    *("quarter", "days_in_month", "is_month_start", "is_month_end"),
    *("is_year_start", "is_year_end", "time"),
]
TIMES = {
    **{name: lambda t, name=name: getattr(t.dt, name) for name in PARTS},
    "floor": lambda t: t.dt.floor("D"),
    "ceil": lambda t: t.dt.ceil("h"),
    "round": lambda t: t.dt.round("D"),
    "normalize": lambda t: t.dt.normalize(),
    "text": lambda t: t.dt.strftime("%Y-%m"),
    "names": lambda t: t.dt.strftime("%A %j, %H:%M"),
}


@pytest.mark.parametrize("where", ["memory", "reference", "file"])
@pytest.mark.parametrize("column", ["d", "e"])
@pytest.mark.parametrize("name", TIMES)
def test_parts_of_a_date(files, name, column, where):
    # as for the timestamp at midnight (``d`` has missing values)
    paths, frames = files
    query = TIMES[name](col(column)).alias("r")
    times = frames[0][column].astype("datetime64[s]")
    name = {"weekday": "day_of_week", "dayofyear": "day_of_year"}.get(name, name)
    expected = TIMES[name](times) if name in TIMES else getattr(times.dt, name)
    if where == "file":
        lazy = scan(paths[0]).select(query)
        assert _held(lazy) == [column]
        result = lazy.collect()
    else:
        ways = {"optimize": False, "use_physical_planner": False}
        lazy = frames[0].lazy().select(query)
        result = lazy.collect(**(ways if where == "reference" else {}))
    if name == "time":  # (a missing time of day is None from a file, else NaT)
        assert result["r"].isna().equals(expected.isna())
        result, expected = result.dropna(), expected.dropna()
    tm.assert_series_equal(result["r"], expected, check_names=False)


def test_date_of_a_date(files):
    paths, frames = files
    for lazy in (scan(paths[0]), frames[0].lazy()):
        result = lazy.select(col("d").dt.date.alias("d")).collect()
        tm.assert_frame_equal(result, frames[0][["d"]])


@pytest.mark.parametrize("name", ["year", "is_month_end", "text"])
def test_groups_by_a_part_of_a_date(files, name, monkeypatch):
    # (a few groups by a computed key are put together while reading)
    monkeypatch.setattr("pandas.lazy.engine.group_batches._COMPUTED_GROUPS_MIN_ROWS", 0)
    paths, frames = files
    key = TIMES[name](col("d")).alias("r")
    query = [col("x").sum().alias("s"), col("e").dt.month.max().alias("m")]
    result, expected = (
        lazy.group_by(key).agg(*query).sort("r").collect()
        for lazy in (scan(paths[0]), frames[0].lazy())
    )
    tm.assert_frame_equal(result, expected)


def test_no_parts_of_other_objects():
    frame = pd.DataFrame({"d": [DAY, "text"], "n": [None, None]}, dtype=object)
    with pytest.raises(AttributeError, match="dt accessor"):
        frame.lazy().select(col("d").dt.year.alias("r")).collect()
    result = frame.lazy().select(col("n").dt.year.alias("r")).collect()
    assert result["r"].isna().all()


@pytest.mark.parametrize("unit", ["s", "ns"])
def test_text_of_times_not_at_midnight(unit):
    times = pd.Series(pd.to_datetime(["2020-01-31 00:00", None, "2020-02-29 12:30"]))
    frame = times.astype(f"datetime64[{unit}]").to_frame("t")
    query = [col("t").dt.strftime("%m %H:%M").alias("a")]
    for rows in (frame, frame[:2], frame[1:2]):
        result = rows.lazy().select(*query).collect()["a"]
        expected = rows["t"].dt.strftime("%m %H:%M").reset_index(drop=True)
        tm.assert_series_equal(result, expected, check_names=False, check_dtype=False)


@pytest.mark.parametrize("in_file", [False, True])
def test_a_missing_time_has_no_year(in_file, tmp_path):
    # planned as an integer, and so ``r == r`` counted as true in every row
    frame = pd.DataFrame({"t": pd.to_datetime(["2000-01-31", None])})
    lazy = frame.lazy()
    if in_file:
        frame.to_parquet(tmp_path / "a.parquet")
        lazy = scan(tmp_path / "a.parquet")
    for year in (col("t").dt.year, col("t").cast("datetime64[s]").dt.year):
        query = lazy.select(year.alias("r")).filter(col("r") == col("r"))
        assert query.collect()["r"].tolist() == [2000]
    flags = pd.DataFrame({"t": frame["t"].astype("timestamp[s][pyarrow]")}).lazy()
    ends = flags.select(col("t").cast("datetime64[s]").dt.is_month_end.alias("r"))
    assert ends.collect()["r"].tolist() == [True, False]
