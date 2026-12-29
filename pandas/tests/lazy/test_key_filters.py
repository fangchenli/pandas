"""Parquet files that a join reads last, only at the rows whose keys the other tables
have, and files that several aggregates read once under different filters."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.backends.types import n_rows
from pandas.lazy.engine import key_filters
from pandas.lazy.physical.scan.key_filter import KeyFilter
from pandas.lazy.physical.scan.parquet import PhysicalParquetScan
from pandas.lazy.planning.planner import PhysicalPlanner

ROWS = 5_000


@pytest.fixture(params=["Int64", "float64"])
def files(tmp_path, monkeypatch, request):
    """Of the sales, a key with missing values is read as ``request.param``."""
    monkeypatch.setattr(key_filters, "_MIN_ROWS", 100)
    rng = np.random.default_rng(0)
    day = np.sort(rng.integers(1_000, 1_365, ROWS)).astype("float64")
    day[rng.random(ROWS) < 0.02] = np.nan
    sales = pd.DataFrame(
        {
            "day": pd.array(day, "Int64"),
            "item": rng.integers(1, 400, ROWS),
            "small": rng.integers(1, 400, ROWS).astype("int32"),
            "amount": rng.normal(size=ROWS),
            "note": rng.choice(["a", "b", "cc"], ROWS),
        }
    )
    days = pd.DataFrame({"d": np.arange(1_000, 1_365), "month": np.arange(365) // 30})
    items = pd.DataFrame(
        {"i": np.arange(1, 400), "brand": np.arange(399) % 50, "maker": 1.0}
    )
    paths = {}
    for name, frame in {"sales": sales, "days": days, "items": items}.items():
        paths[name] = tmp_path / f"{name}.parquet"
        table = pa.Table.from_pandas(frame, preserve_index=False)
        if request.param == "float64":
            table = table.replace_schema_metadata(None)
        pq.write_table(table, paths[name], row_group_size=500)
    return paths


@pytest.fixture
def reads(monkeypatch):
    """The rows each scan of the sales gives, and the columns whose keys leave out rows
    or whole row groups."""
    seen = []
    read = PhysicalParquetScan._read_whole

    def noted(self, context):
        arrays = read(self, context)
        if "sales" in self.path:
            used = [key.column for key in (*self.key_filters, *self.group_filters)]
            seen.append((n_rows(arrays), list(dict.fromkeys(used))))
        return arrays

    monkeypatch.setattr(PhysicalParquetScan, "_read_whole", noted)
    return seen


def both(query, paths):
    """``query`` of the files, compared with that of the frames in memory."""
    tables = {name: scan(path) for name, path in paths.items()}
    frames = {name: pd.read_parquet(path).lazy() for name, path in paths.items()}
    result = query(**tables).collect()
    tm.assert_frame_equal(result, query(**frames).collect())
    return result


def test_rows_without_a_match_are_not_kept(files, reads):
    def query(sales, days, items):
        few = days.filter(col("month") == 3)
        joined = sales.join(few, left_on="day", right_on="d")
        some = items.filter(col("brand") == 7)
        return joined.join(some, left_on="item", right_on="i")

    result = both(query, files)
    assert reads == [(len(result), ["item", "day"])]


def test_keys_cut_by_texts(files, reads):
    # (TPC-DS q54, the counties of customers and stores)
    items = pd.read_parquet(files["items"])
    items["town"] = np.where(items["brand"] == 7, "here", "t" + items["i"].astype(str))
    items.loc[items["brand"] == 8, "town"] = None
    items.to_parquet(files["items"])
    shops = pd.DataFrame({"place": ["here", "nowhere", None], "shop": [1, 2, 3]})

    def query(sales, days, items):
        joined = sales.join(items, left_on="item", right_on="i")
        return joined.join(shops.lazy(), left_on="town", right_on="place")

    result = both(query, files)
    assert reads == [(len(result), ["item"])]


def test_with_a_filter_of_its_own(files, reads):
    def query(sales, days, items):
        few = days.filter(col("month") == 3)
        kept = sales.filter((col("amount") > 0) & (col("note") != "a"))
        return kept.join(few, left_on="day", right_on="d")

    result = both(query, files)
    ((rows, columns),) = reads
    assert columns == ["day"]
    # (30 days of 365 are in 2 of 10 row groups)
    assert len(result) <= rows < ROWS / 10


def test_filters_where_the_keys_leave_few_rows(files):
    def query(sales, days, items):
        few = items.filter(col("brand") == 7)
        either = (col("amount") > 0.5) | col("day").is_null() | (col("small") < 30)
        kept = sales.filter(either & col("note").str.contains("a|c"))
        return kept.join(few, left_on="item", right_on="i").select("amount", "brand")

    assert 0 < len(both(query, files)) < 100


def test_row_groups_left_out_where_the_rows_are_not_looked_up(files, monkeypatch):
    used = []
    read = PhysicalParquetScan._read_whole

    def noted(self, context):
        if "sales" in self.path:
            used.append([*map(len, (self.key_filters, self.group_filters))])
        return read(self, context)

    monkeypatch.setattr(PhysicalParquetScan, "_read_whole", noted)

    def query(sales, days, items):
        few = days.filter(col("month") < 7)
        return sales.join(few, left_on="day", right_on="d")

    both(query, files)
    assert used == [[0, 1]]


@pytest.mark.parametrize(
    "months, rows_read",
    [
        # each reads the few row groups of its days, ...
        ([1, 2], [500, 1000]),
        # ... one reads all for the two others, or both read all at once
        ([1, 11, 12], [500, ROWS]),
        ([11, 12], [ROWS]),
    ],
)
def test_a_file_named_twice(files, monkeypatch, months, rows_read):
    # (TPC-DS q32)
    read, seen = PhysicalParquetScan._read_whole, []

    def noted(self, context):
        arrays = read(self, context)
        if "sales" in self.path:
            groups = self.group_filters
            seen.append(ROWS if not groups else sum(_groups_read(self)))
        return arrays

    monkeypatch.setattr(PhysicalParquetScan, "_read_whole", noted)

    def query(sales, days, items):
        parts = [
            sales.join(days.filter(col("month") < m), left_on="day", right_on="d")
            .group_by("item")
            .agg(col("amount").sum().alias(f"sum{i}"))
            for i, m in enumerate(months)
        ]
        joined = parts[0]
        for part in parts[1:]:
            joined = joined.join(part, on="item")
        return joined.sort("item")

    both(query, files)
    assert sorted(seen) == rows_read


def _groups_read(scan):
    """The rows of the row groups that the group filters of ``scan`` leave."""
    for rows, chunk in scan._number_chunks("day"):
        if not any(test.rules_out(chunk) for test in scan.group_filters):
            yield rows


@pytest.mark.parametrize("budget", ["100KB", "1GB"])
def test_a_file_read_in_batches(files, monkeypatch, budget):
    batches = []
    read = PhysicalParquetScan._row_group_batches

    def noted(self, *args, **kwargs):
        if "sales" in self.path:
            used = (*self.key_filters, *self.group_filters)
            batches.append({key.column for key in used})
        return read(self, *args, **kwargs)

    monkeypatch.setattr(PhysicalParquetScan, "_row_group_batches", noted)

    def query(sales, days, items):
        few = days.filter(col("month") == 3)
        some = items.filter(col("brand") < 20)
        joined = sales.join(few, left_on="day", right_on="d")
        joined = joined.join(some, left_on="item", right_on="i")
        return (
            joined.group_by("brand")
            .agg(col("amount").sum().alias("total"))
            .sort("brand")
        )

    frames = {name: pd.read_parquet(path).lazy() for name, path in files.items()}
    tables = {name: scan(path) for name, path in files.items()}
    result = query(**tables).collect(memory_budget=budget)
    tm.assert_frame_equal(result, query(**frames).collect())
    assert batches == [{"day", "item"}]


@pytest.mark.filterwarnings("ignore:lazy. a join will hold")
@pytest.mark.parametrize("budget", ["50KB", "200KB"])
@pytest.mark.parametrize("how", ["inner", "chain", "ordered", "semi", "left"])
def test_read_whole_where_few_row_groups_are_left(files, reads, how, budget):
    def query(sales, days, items):
        few = days.filter(col("month") == 3)
        if how == "semi":
            joined = sales.join(few, left_on="day", right_on="d", how="semi")
            return (
                joined.group_by("item")
                .agg(col("amount").count().alias("n"))
                .sort("item")
            )
        joined = sales.join(few, left_on="day", right_on="d")
        if how == "left":
            joined = joined.join(items, left_on="item", right_on="i", how="left")
        elif how != "inner":
            joined = joined.join(items, left_on="item", right_on="i")
        if how == "ordered":
            return joined
        return (
            joined.group_by("item").agg(col("amount").sum().alias("total")).sort("item")
        )

    frames = {name: pd.read_parquet(path).lazy() for name, path in files.items()}
    tables = {name: scan(path) for name, path in files.items()}
    result = query(**tables).collect(memory_budget=budget)
    tm.assert_frame_equal(result, query(**frames).collect())
    if budget == "200KB":
        # the file is too big for this budget, two of its ten row groups are not
        assert reads == [(1_000, ["day"])]


@pytest.mark.parametrize("how", ["left", "inner"])
@pytest.mark.parametrize("key", ["item", "small"])
def test_right_table(files, reads, how, key):
    def query(sales, days, items):
        some = items.filter(col("brand") == 7)
        return some.join(sales, left_on="i", right_on=key, how=how)

    both(query, files)
    ((rows, columns),) = reads
    assert columns == [key]
    assert rows < ROWS / 10


@pytest.mark.parametrize("how", ["left", "outer", "right"])
def test_rows_without_a_match_that_the_result_has(files, reads, how):
    def query(sales, days, items):
        few = days.filter(col("month") == 3)
        if how == "right":
            return few.join(sales, left_on="d", right_on="day", how=how)
        return sales.join(few, left_on="day", right_on="d", how=how)

    assert len(both(query, files)) >= ROWS
    assert reads == [(ROWS, [])]


def test_missing_keys_match(files, reads, tmp_path):
    keys = pd.DataFrame({"d": [1_100.0, np.nan, 1_101.0], "x": [1, 2, 3]})
    files["days"] = tmp_path / "keys.parquet"
    keys.to_parquet(files["days"], index=False, row_group_size=2)

    result = both(
        lambda sales, days, items: sales.join(days, left_on="day", right_on="d"),
        files,
    )
    assert (result["x"] == 2).sum() > 50
    assert reads == [(len(result), ["day"])]


def test_no_key_at_all(files, reads):
    def query(sales, days, items):
        none = days.filter(col("month") == -1)
        return sales.join(none, left_on="day", right_on="d")

    assert not len(both(query, files))
    assert reads == [(0, ["day"])]


def test_row_labels(files):
    # eager numbers the rows of the file, kept or not
    few = scan(files["days"]).filter(col("month") == 3)
    joined = scan(files["sales"]).join(few, left_on="day", right_on="d", how="left")
    result = joined.filter(col("month") == 3).collect(preserve_index=True)
    frames = pd.read_parquet(files["sales"]).lazy()
    joined = frames.join(few, left_on="day", right_on="d", how="left")
    expected = joined.filter(col("month") == 3).collect(preserve_index=True)
    tm.assert_frame_equal(result, expected)


@pytest.mark.parametrize("kind", [pa.int64(), pa.int32(), pa.float64()])
@pytest.mark.parametrize("missing", [False, True])
def test_mask(kind, missing):
    keys = np.array([3.0, 7.0, np.nan] if missing else [3.0, 7.0])
    found = KeyFilter.of("x", keys)
    column = pa.chunked_array(
        [pa.array([7, None, 3, 1], kind)[1:], pa.array([], kind), pa.array([7], kind)]
    )
    assert found.mask(column).tolist() == [missing, True, False, True]


@pytest.mark.parametrize(
    "keys", [np.array([0.5, 1.0]), np.array([0, 1 << 40]), np.array(["a"], object)]
)
def test_keys_that_cannot_be_looked_up(keys):
    assert KeyFilter.of("x", keys) is None


def test_mask_of_floats():
    found = KeyFilter.of("x", np.array([3, 7]))
    column = pa.chunked_array([[3.0, np.nan, 1e300, np.inf, -np.inf, None, 7.0]])
    assert found.mask(column).tolist() == [True, *[False] * 5, True]
    found = KeyFilter.of("x", np.array([3, np.nan]))
    assert found.mask(column).tolist() == [True, True, *[False] * 3, True, False]


@pytest.mark.parametrize("kind", ["Int64", "float64"])
def test_row_groups_ruled_out(tmp_path, kind):
    path = tmp_path / "x.parquet"
    values = [1, 2, 10, 20, 30, None]
    pd.DataFrame({"x": pd.array(values, kind)}).to_parquet(path, row_group_size=2)
    metadata = pq.ParquetFile(path).metadata

    def ruled_out(keys):
        found = KeyFilter.of("x", np.array(keys))
        return [found.rules_out(metadata.row_group(i).column(0)) for i in range(3)]

    assert ruled_out([2, 40]) == [False, True, True]
    assert ruled_out([12, 13]) == [True, False, True]
    if kind == "Int64":
        assert ruled_out([2.0, np.nan]) == [False, True, False]
    else:
        # (the statistics of floats do not count the NaNs)
        assert ruled_out([2.0, np.nan]) == [False, False, False]


def test_comparisons_and_missing_values(tmp_path):
    # (Arrow before 27 reads each row group with a missing value)
    path = tmp_path / "x.parquet"
    x = [1, None, 10, 20, None, None, 30, 40]
    times = [pd.Timestamp(2024, 1, d) if d else None for d in [1, None, 5, 6, 9, 9]]
    frame = pd.DataFrame(
        {"x": pd.array(x, "Int64"), "t": [*times, None, None], "f": x, "y": range(8)}
    )
    frame.to_parquet(path, row_group_size=2)

    def groups(condition):
        query = scan(path).filter(condition)
        node = PhysicalPlanner().plan(query._get_optimized_plan())
        while not isinstance(node, PhysicalParquetScan):
            node = node.children()[0]
        kept = pd.read_parquet(path)
        expected = kept.lazy().filter(condition).collect()
        tm.assert_frame_equal(query.collect(), expected)
        return [group for _, group, _ in node.matching_groups()]

    x, t, f = col("x"), col("t"), col("f")
    assert groups(x >= 20) == [1, 3]
    assert groups(x > 20) == [3]
    assert groups(x < 10) == [0]
    assert groups(x <= 10) == [0, 1]
    assert groups(x == 15) == [1]
    assert groups(x == 25) == []
    assert groups((x > 5) & (f < 25.5)) == [1]
    assert {0, 3} <= set(groups((x > 35) | (x < 5)))
    assert groups(t > pd.Timestamp(2024, 1, 6)) == [2]
    assert groups(t <= pd.Timestamp(2024, 1, 5)) == [0, 1]


def test_categories_of_all_rows(files, reads, tmp_path):
    sales = pd.read_parquet(files["sales"])
    sales["note"] = pd.Categorical(np.where(np.arange(ROWS) < 500, "early", "late"))
    files["sales"] = tmp_path / "coded_sales.parquet"
    sales.to_parquet(files["sales"], index=False, row_group_size=500)

    def query(sales, days, items):
        few = days.filter(col("month") == 5)
        return sales.join(few, left_on="day", right_on="d")

    result = both(query, files)
    assert reads[0][1] == ["day"]
    assert result["note"].cat.categories.tolist() == ["early", "late"]


class TestOneRead:
    @staticmethod
    def query(sales, days=None, items=None):
        parts = [
            sales.filter(col("item").between(low, low + 50)).agg(
                col("item").count().alias(f"n{low}"),
                col("amount").mean().alias(f"m{low}"),
            )
            for low in range(0, 250, 50)
        ]
        out = parts[0]
        for part in parts[1:]:
            out = out.join(part, how="cross")
        return out

    def test_read_once(self, files, reads):
        both(self.query, files)
        assert reads == [(ROWS, [])]

    def test_text_and_missing(self, files, reads):
        def query(sales, days, items):
            out = None
            for note in ("a", "b", "cc"):
                for low in (1_000, 1_100):
                    kept = sales.filter((col("day") > low) & (col("note") == note))
                    name = f"{note}{low}"
                    part = kept.group_by("note").agg(col("day").sum().alias(name))
                    part = part.select(col("note").alias(f"of_{name}"), name)
                    out = part if out is None else out.join(part, how="cross")
            return out

        both(query, files)
        assert reads == [(ROWS, [])]

    def test_not_what_the_budget_cannot_hold(self, files, reads):
        result = self.query(scan(files["sales"])).collect(memory_budget="20KB")
        expected = self.query(pd.read_parquet(files["sales"]).lazy()).collect()
        tm.assert_frame_equal(result, expected)
        assert reads == []

    def test_not_where_filters_rule_out_most(self, files, reads):
        # (the file is in the order of the days)
        def query(sales, days, items):
            out = None
            for low in range(1_000, 1_300, 50):
                kept = sales.filter(col("day").between(low, low + 2))
                part = kept.agg(col("day").count().alias(f"n{low}"))
                out = part if out is None else out.join(part, how="cross")
            return out

        both(query, files)
        assert (ROWS, []) not in reads

    @pytest.mark.parametrize(
        "how, empty", [("inner", "items"), ("inner", "days"), ("semi", "items")]
    )
    def test_no_read_if_another_table_has_no_rows(
        self, files, reads, how, empty, monkeypatch
    ):
        # (TPC-DS q61: no store in that time zone)
        monkeypatch.setattr(key_filters, "_MIN_ROWS", 1_000)
        monkeypatch.setattr(key_filters, "_may_read_alone", lambda *args: False)

        def query(sales, days, items):
            if empty == "items":
                items = items.filter(col("brand") > 99)
            else:
                days = days.filter(col("month") > 99)
            joined = sales.join(items, left_on="item", right_on="i", how=how)
            joined = joined.join(days, left_on="day", right_on="d", how=how)
            totals = joined.agg(col("amount").count().alias("n"))
            some = sales.join(items, left_on="item", right_on="i", how=how)
            some = some.join(days, left_on="day", right_on="d", how=how)
            days_sold = some.agg(col("day").n_unique().alias("days"))
            return totals.join(days_sold, how="cross")

        both(query, files)
        assert reads and all(rows == 0 for rows, _ in reads)
