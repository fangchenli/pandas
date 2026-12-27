"""Left, semi and anti joins whose tables come batch by batch
(pandas/lazy/physical/join/side.py), and joins that stream their first table
because their row order is seen (pandas/lazy/physical/join/stream.py)."""

import warnings

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.backends.budget import (
    MemoryBudget,
    MemoryBudgetWarning,
)
from pandas.lazy.backends.numpy.join import KeyMembers
from pandas.lazy.engine.morsel.key_lookup import KeyLookup
from pandas.lazy.physical.join import (
    side as join_side,
    stream as join_stream,
)
from pandas.lazy.physical.join.split import split_runs

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

N = 120_000
SMALL = "300KB"


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    rng = np.random.default_rng(11)
    left = pd.DataFrame(
        {
            "k": rng.integers(0, 3_000, N),
            "j": rng.integers(0, 4, N).astype("int32"),
            "v": rng.standard_normal(N),
            "g": rng.integers(0, 7, N),
            "s": pd.array(rng.choice(["a", "bb", None], N), dtype="str"),
        }
    )
    keys = rng.permutation(4_000)[:2_000]
    right = pd.DataFrame(
        {
            "k": keys,
            "n": np.arange(2_000),
            "f": rng.standard_normal(2_000),
            "t": pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(2_000), "h"),
            "w": pd.array([f"w{i % 40}" for i in range(2_000)], dtype="str"),
        }
    )
    frames = {
        "left": left,
        "right": right,
        # each key several times, in no order
        "many": pd.concat([right, right.iloc[::-3]], ignore_index=True),
        "two": pd.DataFrame(
            {
                "a": np.repeat(keys, 2),
                "b": np.tile([1, 3], 2_000),
                "n": np.arange(4_000),
            }
        ),
        # keys far apart: hashed, not a byte per value
        "wide": right.assign(k=np.where(keys % 2, keys, keys * 10**12)),
    }
    folder = tmp_path_factory.mktemp("sides")
    paths = {}
    for name, frame in frames.items():
        paths[name] = str(folder / f"{name}.parquet")
        frame.to_parquet(paths[name], index=False, row_group_size=10_000)
    return frames, paths


@pytest.fixture
def batches(monkeypatch):
    """The rows of each left batch a held right table was joined to."""
    seen = []
    orig = join_side.HeldSide.joined_to

    def joined_to(self, left):
        seen.append(len(next(iter(left.values()))))
        return orig(self, left)

    monkeypatch.setattr(join_side.HeldSide, "joined_to", joined_to)
    return seen


@pytest.fixture
def marked(monkeypatch):
    """The key ranges of the right tables that were only marked."""
    seen = []
    orig = join_side._marked

    def record(join, right, context):
        seen.append(right.key_range)
        return orig(join, right, context)

    monkeypatch.setattr(join_side, "_marked", record)
    return seen


def check(tables, query, names, budget=SMALL, **kwargs):
    frames, paths = tables
    expected = query(*[frames[n].lazy() for n in names]).collect(**kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MemoryBudgetWarning)
        got = query(*[scan(paths[n]) for n in names]).collect(
            memory_budget=budget, **kwargs
        )
    tm.assert_frame_equal(got, expected)
    return got


class TestLeftStreams:
    @pytest.mark.parametrize("how", ["left", "semi", "anti"])
    @pytest.mark.parametrize("right", ["right", "many", "wide"])
    def test_rows_in_order(self, tables, batches, how, right):
        got = check(tables, lambda a, b: a.join(b, on="k", how=how), ["left", right])
        assert len(got)
        assert len(batches) > 1

    @pytest.mark.parametrize("how", ["left", "semi", "anti"])
    def test_two_keys(self, tables, batches, how):
        def query(a, b):
            return a.join(b, left_on=["k", "j"], right_on=["a", "b"], how=how)

        assert len(check(tables, query, ["left", "two"]))
        assert len(batches) > 1

    @pytest.mark.parametrize("how", ["left", "semi", "anti"])
    def test_into_a_group_by(self, tables, batches, how):
        def query(a, b):
            joined = a.join(b, on="k", how=how).filter(col("g") > 1)
            return joined.group_by("s").agg(col("v").count().alias("n")).sort("s")

        check(tables, query, ["left", "right"])
        assert len(batches) > 1

    def test_join_after_join(self, tables, batches):
        # the second join takes the first one's batches
        def query(a, b, c):
            return a.join(b, on="k", how="left").join(
                c, left_on="g", right_on="b", how="anti"
            )

        check(tables, query, ["left", "right", "two"])
        assert len(batches) > 2
        assert len(batches) % 2 == 0

    def test_columns_of_both_sides_named_alike(self, tables, batches):
        def query(a, b):
            return a.join(b, left_on="k", right_on="a", how="left")

        frames, paths = tables
        alike = frames["right"].rename(columns={"n": "v", "k": "a"})
        path = paths["right"].replace("right", "alike")
        alike.to_parquet(path, index=False)
        frames, paths = {**frames, "alike": alike}, {**paths, "alike": path}
        got = check((frames, paths), query, ["left", "alike"])
        assert {"v_x", "v_y"} <= set(got.columns)
        assert len(batches) > 1

    def test_chosen_columns(self, tables, batches):
        # a projection between the scan and the join does not keep it whole
        def query(a, b):
            return a.select("v", "k").join(b.select("w", "k"), on="k", how="left")

        check(tables, query, ["left", "right"])
        assert len(batches) > 1

    @pytest.mark.parametrize("how", ["left", "semi", "anti"])
    @pytest.mark.parametrize("empty", ["left", "right"])
    def test_no_rows_on_a_side(self, tables, how, empty):
        def query(a, b):
            if empty == "left":
                a = a.filter(col("k") < 0)
            else:
                b = b.filter(col("k") < 0)
            return a.join(b, on="k", how=how)

        check(tables, query, ["left", "right"])

    def test_no_row_kept(self, tables, batches):
        def query(a, b):
            # (a condition on the key alone would leave out the left rows too)
            return a.join(b.filter(col("k") + 1 > 3_501), on="k", how="semi")

        assert check(tables, query, ["left", "right"]).empty
        assert len(batches) > 1

    def test_right_column_without_a_missing_value(self, tables, batches):
        # bool has none: the join runs whole, as pd.merge gives it
        frames, paths = tables
        flags = frames["right"][["k"]].assign(ok=True)
        path = paths["right"].replace("right", "flags")
        flags.to_parquet(path, index=False)

        def query(a, b):
            return a.join(b, on="k", how="left")

        check(
            ({**frames, "flags": flags}, {**paths, "flags": path}),
            query,
            ["left", "flags"],
        )
        assert not batches

    def test_fits_the_budget(self, tables, batches):
        def query(a, b):
            return a.join(b, on="k", how="left")

        check(tables, query, ["left", "right"], budget="1GB")
        assert not batches

    def test_kept_index_reads_whole(self, tables, batches):
        def query(a, b):
            return a.join(b, on="k", how="semi")

        check(tables, query, ["left", "right"], preserve_index=True)
        assert not batches

    def test_window_above(self, tables, batches):
        # not run batch by batch: a partition's rows are in many of them
        def query(a, b):
            joined = a.join(b, on="k", how="semi")
            summed = joined.with_columns(col("k").sum().over("g").alias("all"))
            return summed.group_by("g").agg(col("all").max().alias("m")).sort("g")

        check(tables, query, ["left", "right"])
        assert len(batches) > 1

    def test_head_above(self, tables, batches):
        def query(a, b):
            joined = a.join(b, on="k", how="anti").head(50)
            return joined.group_by("g").agg(col("k").sum().alias("m")).sort("g")

        check(tables, query, ["left", "right"])


class TestRightMarked:
    @pytest.mark.parametrize("how", ["semi", "anti"])
    @pytest.mark.parametrize("left", ["right", "left"])
    def test_only_its_keys(self, tables, marked, batches, how, left):
        def query(a, b):
            return a.join(b.filter(col("v") > 0), on="k", how=how)

        frames, _ = tables
        check(tables, query, [left, "left"], budget="1MB")
        keys = frames["left"]["k"]
        assert marked == [(keys.min(), keys.max())]
        # a left table that fits is one batch
        assert (len(batches) > 1) == (left == "left")

    def test_key_of_another_name(self, tables, marked):
        def query(a, b):
            return a.join(b.select("v", "k"), left_on="n", right_on="k", how="semi")

        check(tables, query, ["right", "left"])
        assert len(marked) == 1

    def test_wide_range_is_held(self, tables, marked):
        # the range of the keys takes more than the budget gives
        def query(a, b):
            return a.join(b, on="k", how="semi")

        check(tables, query, ["left", "wide"], budget="50KB")
        assert not marked

    def test_warning_counts_no_streamed_table(self, tables):
        _, paths = tables
        left, right = scan(paths["left"]), scan(paths["left"])
        with tm.assert_produces_warning(None):
            left.join(right, on="k", how="semi").collect(memory_budget="1MB")


class TestLargeRight:
    """A right table too large to hold, the row order not seen."""

    @pytest.fixture
    def routes(self, monkeypatch):
        """How each join took its right table."""
        seen = []
        orig = join_side._through_left

        def through(*args):
            seen.append("through the left")
            return orig(*args)

        def runs(*args, **kwargs):
            n = 0
            for run in split_runs(*args, **kwargs):
                n += 1
                yield run
            seen.append("split" if n > 1 else "held")

        monkeypatch.setattr(join_side, "_through_left", through)
        monkeypatch.setattr(join_side, "split_runs", runs)
        return seen

    @staticmethod
    def _grouped(joined, by="g"):
        names = [n for n in joined.columns if n not in (by, "s", "w", "t")]
        counts = [col(n).count().alias(f"n_{n}") for n in joined.columns if n != by]
        most = [col(n).max().alias(f"max_{n}") for n in names]
        return joined.group_by(by).agg(*counts, *most).sort(by)

    @pytest.mark.parametrize("how", ["left", "outer", "semi", "anti"])
    @pytest.mark.parametrize("small", ["right", "many"])
    def test_small_left_table(self, tables, routes, how, small):
        # keys far apart: a semi or anti join cannot mark them
        def query(a, b):
            return self._grouped(a.join(b, left_on="n", right_on="j", how=how), "w")

        frames, paths = tables
        far = frames["left"].assign(j=frames["left"]["k"] * 10**10)
        far = far.assign(j=far["j"].where(far["k"] % 3 == 0, far["k"]))
        path = paths["left"].replace("left", f"far_{small}_{how}")
        far.to_parquet(path, index=False, row_group_size=10_000)
        frames, paths = {**frames, "far": far}, {**paths, "far": path}
        check((frames, paths), query, [small, "far"], budget="1MB")
        assert routes == ["through the left"]

    def test_result_too_large_to_hold(self, tables, routes):
        # the right table's columns alone would fit
        def query(a, b):
            b = b.select("k", "v")
            return self._grouped(a.join(b, on="k", how="left"), "w")

        rows = len(tables[0]["left"])
        check(tables, query, ["right", "left"], budget=str(16 * rows * 6))
        assert routes == ["through the left"]
        check(tables, query, ["right", "left"], budget=str(16 * rows * 20))
        assert len(routes) == 1

    @pytest.mark.parametrize("how", ["left", "outer"])
    def test_small_left_table_without_a_match(self, tables, routes, how):
        def query(a, b):
            joined = a.join(b.filter(col("k") < 0), on="k", how=how)
            return self._grouped(joined, "w")

        check(tables, query, ["right", "left"], budget="1MB")
        assert routes == ["through the left"]

    @pytest.mark.parametrize("how", ["left", "semi", "anti"])
    def test_both_large(self, tables, routes, how):
        def query(a, b):
            b = b.select("k", "v", "s").distinct("k") if how == "left" else b
            keys = ["k", "j"] if how != "left" else ["k"]
            return self._grouped(a.join(b, on=keys, how=how))

        check(tables, query, ["left", "left"])
        assert routes == ([] if how == "left" else ["split"])

    @pytest.mark.parametrize("right", ["many", "wide"])
    @pytest.mark.parametrize("budget", ["100KB", "300KB"])
    @pytest.mark.parametrize("how", ["left", "outer"])
    def test_split(self, tables, routes, right, budget, how):
        def query(a, b):
            return self._grouped(a.join(b, on="k", how=how))

        check(tables, query, ["left", right], budget=budget)
        assert routes == ["split"] or budget == "300KB"

    def test_text_of_the_right_table(self, tables, routes):
        def query(a, b):
            joined = a.join(b, on="k", how="left").filter(col("v") > 0)
            return joined.group_by("w").agg(col("v").count().alias("n")).sort("w")

        check(tables, query, ["left", "many"], budget="40KB")
        assert routes == ["split"]

    def test_order_seen_holds_the_right_table(self, tables, routes, batches):
        check(tables, lambda a, b: a.join(b, on="k", how="left"), ["left", "many"])
        check(tables, lambda a, b: a.join(b, on="k", how="left"), ["right", "left"])
        assert not routes
        assert len(batches) > 1

    @pytest.mark.parametrize("names", [["left", "many"], ["right", "left"]])
    @pytest.mark.parametrize("ties", [False, True])
    @pytest.mark.parametrize("how", ["left", "outer"])
    def test_order_seen_through_a_sort(self, tables, routes, names, ties, how):
        # tied rows show the join's order: the query runs again to keep it
        def query(a, b):
            joined = a.join(b, on="k", how=how).filter(col("k") < 90)
            by = ["k"] if ties else ["k", *(c for c in joined.columns if c != "k")]
            return joined.sort(*by)

        check(tables, query, names, budget="100KB")
        assert len(routes) == 1

    @pytest.mark.parametrize("how", ["left", "outer"])
    def test_files_are_removed(self, tables, routes, how):
        frames, paths = tables
        budget = MemoryBudget(100_000)
        left, right = scan(paths["left"]), scan(paths["many"])
        query = self._grouped(left.join(right, on="k", how=how))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", MemoryBudgetWarning)
            query.collect(memory_budget=budget)
        assert routes == ["split"]
        assert budget.spilled_bytes > 0
        assert list(budget.spill_dir().iterdir()) == []
        budget.close()


def _eager(frames, names, how, **keys):
    left, right = (frames[n] for n in names)
    return left.merge(right, how=how, **keys)


class TestRightAndOuter:
    """Right joins, planned as left joins with the tables swapped, and outer
    joins, whose rows ``pd.merge`` puts in the order of their keys."""

    @pytest.mark.parametrize("how", ["right", "outer"])
    @pytest.mark.parametrize(
        "names", [["left", "right"], ["left", "many"], ["many", "left"]]
    )
    @pytest.mark.parametrize("budget", [None, SMALL])
    def test_rows_in_order(self, tables, how, names, budget):
        frames, paths = tables
        left, right = (scan(paths[n]) for n in names)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", MemoryBudgetWarning)
            got = left.join(right, on="k", how=how).collect(memory_budget=budget)
        expected = _eager(frames, names, how, on="k")
        tm.assert_frame_equal(got, expected, check_dtype=False)

    @pytest.mark.parametrize("how", ["right", "outer"])
    def test_without_pd_merge(self, tables, how, monkeypatch):
        def merge(*args, **kwargs):
            raise AssertionError("pd.merge")

        frames = tables[0]
        expected = _eager(frames, ["left", "many"], how, on="k")
        monkeypatch.setattr(pd, "merge", merge)
        monkeypatch.setattr(pd.DataFrame, "merge", merge)
        left, right = frames["left"].lazy(), frames["many"].lazy()
        got = left.join(right, on="k", how=how).collect()
        tm.assert_frame_equal(got, expected, check_dtype=False)

    @pytest.mark.parametrize("how", ["right", "outer"])
    def test_two_keys_of_other_names(self, tables, how):
        frames = tables[0]
        keys = {"left_on": ["k", "j"], "right_on": ["a", "b"]}
        got = frames["left"].lazy().join(frames["two"].lazy(), how=how, **keys)
        expected = _eager(frames, ["left", "two"], how, **keys)
        tm.assert_frame_equal(got.collect(), expected, check_dtype=False)

    @pytest.mark.parametrize("how", ["right", "outer"])
    @pytest.mark.parametrize("budget", [None, "100KB"])
    def test_columns_named_alike(self, tables, how, budget):
        # each side keeps its suffix, also in a join with the tables swapped
        frames, paths = tables
        got = scan(paths["right"]).join(
            scan(paths["many"]), on="k", how=how, suffix=("_l", "_r")
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", MemoryBudgetWarning)
            got = got.collect(memory_budget=budget)
        expected = _eager(frames, ["right", "many"], how, on="k", suffixes=("_l", "_r"))
        tm.assert_frame_equal(got, expected, check_dtype=False)
        assert {"n_l", "n_r"} <= set(got.columns)

    @pytest.mark.parametrize("how", ["right", "outer"])
    @pytest.mark.parametrize("empty", [0, 1])
    def test_no_rows_on_a_side(self, tables, how, empty):
        def query(a, b):
            sides = [a, b]
            sides[empty] = sides[empty].filter(col("k") < 0)
            return sides[0].join(sides[1], on="k", how=how)

        frames = tables[0]
        sides = [frames["left"], frames["many"]]
        sides[empty] = sides[empty].iloc[:0]
        got = check(tables, query, ["left", "many"])
        expected = sides[0].merge(sides[1], on="k", how=how)
        tm.assert_frame_equal(got, expected, check_dtype=False)

    @pytest.mark.parametrize("how", ["right", "outer"])
    def test_index_kept(self, how):
        left = pd.DataFrame({"k": [3, 1, 1], "x": [0, 1, 2]}, index=[7, 8, 9])
        right = pd.DataFrame({"k": [1, 5, 3], "y": [0, 1, 2]}, index=[4, 5, 6])
        query = left.lazy().join(right.lazy(), on="k", how=how)
        got = query.collect(preserve_index=True)
        expected = query.collect(preserve_index=True, use_physical_planner=False)
        tm.assert_frame_equal(got, expected)

    @pytest.mark.parametrize("how", ["right", "outer"])
    def test_index_set_before(self, how):
        left = pd.DataFrame({"k": [3, 1, 1], "x": [0, 1, 2], "i": [7, 8, 9]})
        right = pd.DataFrame({"k": [1, 5, 3], "y": [0, 1, 2]})
        query = left.lazy().set_index("i").join(right.lazy(), on="k", how=how)
        got = query.collect(preserve_index=True)
        expected = query.collect(preserve_index=True, use_physical_planner=False)
        tm.assert_frame_equal(got, expected)


@pytest.mark.parametrize("budget", [None, SMALL])
def test_group_by_over_a_join_without_rows(tables, budget):
    # every batch is empty: the group-by still knows its columns
    def query(a, b):
        a, b = a.filter(col("k") < 0), b.filter(col("k") < 0)
        joined = a.join(b, on="k", how="outer")
        return joined.group_by("g").agg(col("n").sum().alias("n")).sort("g")

    assert len(check(tables, query, ["left", "many"], budget=budget)) == 0


@pytest.mark.parametrize("how", ["left", "semi", "anti", "inner", "right", "outer"])
@pytest.mark.parametrize("missing", [False, True])
def test_nullable_keys(tables, batches, marked, how, missing):
    # a masked column is held in Arrow, the plain ones in NumPy: a key they
    # share is of one type for semi and anti joins only
    frames, paths = tables
    key = pd.array(frames["left"]["k"], dtype="Int64")
    if missing:
        key[::50] = pd.NA
    masked = frames["left"].assign(k=key)
    path = paths["left"].replace("left", f"masked_{missing}")
    masked.to_parquet(path, index=False, row_group_size=10_000)
    frames, paths = {**frames, "masked": masked}, {**paths, "masked": path}

    def query(a, b):
        return a.join(b.select("k"), on="k", how=how)

    names = ["masked", "right"]
    check((frames, paths), query, names)
    if how in ("semi", "anti"):
        check((frames, paths), query, ["masked", "masked"], budget="1MB")
        check((frames, paths), query, ["right", "masked"], budget="1MB")
        assert batches
        assert marked
    else:
        assert not batches


def test_marked_keys_for_a_batch_of_another_type():
    # the marked keys answer a left column that is not the integers planned
    held = join_side.HeldSide.__new__(join_side.HeldSide)
    held.right_keys, held.arrays = ["k"], {}
    held.members = KeyMembers(3, 5)
    held.members.mark(np.array([7, 3, 7]))
    tm.assert_numpy_array_equal(held._right_arrays()["k"], np.array([3, 7]))


class TestInnerOrderSeen:
    @pytest.fixture
    def ordered(self, monkeypatch):
        """Per chain that streamed with its order seen, its batches."""
        counts = []
        orig = join_stream.chain_batches

        def record(chain, *args):
            n = 0
            for part in orig(chain, *args):
                n += 1
                yield part
            if not chain.order_free:
                counts.append(n)

        monkeypatch.setattr(join_stream, "chain_batches", record)
        return counts

    @pytest.mark.parametrize("right", ["right", "many", "wide"])
    def test_two_tables(self, tables, ordered, right):
        check(tables, lambda a, b: a.join(b, on="k"), ["left", right])
        assert ordered[0] > 1

    def test_three_tables(self, tables, ordered):
        def query(a, b, c):
            return a.join(b, on="k").join(c, left_on=["k", "j"], right_on=["a", "b"])

        check(tables, query, ["left", "many", "two"])
        assert ordered[0] > 1

    def test_filtered_first_join(self, tables, ordered):
        def query(a, b, c):
            joined = a.join(b.filter(col("f") > 1), on="k")
            return joined.join(c.select("a", "b"), left_on="k", right_on="a")

        check(tables, query, ["left", "many", "two"])
        assert ordered[0] > 1

    def test_large_table_second(self, tables, ordered):
        # its batches would come in the wrong order
        check(tables, lambda a, b: a.join(b, on="k"), ["right", "left"], budget="1MB")
        assert not ordered


def test_window_over_a_streamed_chain(tables):
    # its sums were each batch's own
    def query(a, b):
        joined = a.join(b, on="k")
        summed = joined.with_columns(col("k").sum().over("g").alias("all"))
        return summed.group_by("g").agg(col("all").max().alias("m")).sort("g")

    check(tables, query, ["left", "right"])


@pytest.mark.parametrize("how", ["inner", "left"])
def test_new_column_over_a_join_of_a_file_with_an_index(tmp_path, how):
    # the unnamed index was a column of the plan but not of the join
    left = pd.DataFrame({"k": [1, 2, 9], "v": [1.0, 2.0, 3.0]})
    right = pd.DataFrame({"k": [1, 9], "y": [5, 7]}, index=[4, 2])
    left.to_parquet(tmp_path / "left.parquet")
    right.to_parquet(tmp_path / "right.parquet")

    lazy = scan(tmp_path / "right.parquet")
    assert lazy.columns == ["k", "y"]
    joined = scan(tmp_path / "left.parquet").join(lazy, on="k", how=how)
    got = joined.with_columns(col("v").cum_sum().alias("c")).collect()
    expected = left.merge(right, on="k", how=how)
    tm.assert_frame_equal(got, expected.assign(c=expected["v"].cumsum()))


class TestLookups:
    def test_marked_in_pieces(self):
        rng = np.random.default_rng(0)
        keys = rng.integers(-500, 2_000, 5_000)
        members = KeyMembers(-500, 2_500)
        members.mark(keys[:3_000])
        members.mark(keys[3_000:].astype("int16"))
        probe = np.arange(-3_000, 4_000)
        tm.assert_numpy_array_equal(members.mask(probe), np.isin(probe, keys))
        tm.assert_numpy_array_equal(members.keys(), np.unique(keys))

    @pytest.mark.parametrize("n", [40, 200_000])
    @pytest.mark.parametrize("repeats", [False, True])
    def test_matches_in_order(self, n, repeats):
        rng = np.random.default_rng(n)
        build = np.arange(300)
        if repeats:
            build = np.append(build, build[::-2])
        rng.shuffle(build)
        probe = rng.integers(-50, 400, n)
        lookup = KeyLookup([build])
        assert lookup.unique is not repeats
        rows, at = lookup.matches([probe])
        lookup.release()
        expected = pd.DataFrame({"k": probe, "l": np.arange(n)}).merge(
            pd.DataFrame({"k": build, "r": np.arange(len(build))}), on="k"
        )
        tm.assert_numpy_array_equal(rows, expected["l"].to_numpy(), check_dtype=False)
        tm.assert_numpy_array_equal(at, expected["r"].to_numpy(), check_dtype=False)

    def test_rows_that_miss_a_key_with_many_rows(self):
        # buffers are not cut for that key's rows times the rows that ask
        n = 200_000
        lookup = KeyLookup([np.zeros(n, dtype=np.int64)])
        rows, places = lookup.matches([np.ones(n, dtype=np.int64)])
        assert len(rows) == len(places) == 0
        rows, places = lookup.matches([np.array([1, 0, 1])])
        assert (rows == 1).all()
        assert (np.sort(places) == np.arange(n)).all()

    def test_two_keys_past_an_int64(self):
        wide = np.array([-(2**62), 2**62])
        with pytest.raises(OverflowError, match="two keys"):
            KeyLookup([wide, wide])
