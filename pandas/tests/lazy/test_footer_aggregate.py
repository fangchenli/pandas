"""Whole-file count / min / max of a Parquet scan: answered from the
footers where they hold the statistics, with the ordinary plan's result."""

import datetime

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import pandas._testing as tm
from pandas.lazy import (
    col,
    scan,
)
from pandas.lazy.physical.scan import footer_agg
from pandas.lazy.physical.scan.footer_agg import PhysicalFooterAggregate
from pandas.lazy.planning.planner import PhysicalPlanner

MODES = [
    {"use_physical_planner": False},
    {"use_physical_planner": False, "optimize": False},
    {"use_physical_planner": True},
    {"use_physical_planner": True, "optimize": False},
]


@pytest.fixture(params=MODES, ids=["default", "plain", "physical", "physical-plain"])
def mode(request):
    return request.param


def _table(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    start = datetime.date(2020, 1, 1)
    return pa.table(
        {
            "id": pa.array(rng.permutation(n).astype(np.int64) - 100),
            "small": pa.array(rng.integers(-50, 50, n).astype(np.int16)),
            "holes": pa.array(
                [None if i % 4 == 0 else int(i) for i in range(n)], type=pa.int32()
            ),
            "late_holes": pa.array(
                [None if i > n - 50 else int(i) - 7 for i in range(n)], type=pa.int64()
            ),
            "nothing": pa.array([None] * n, type=pa.int64()),
            "day": pa.array(
                [
                    start + datetime.timedelta(days=int(d))
                    for d in rng.integers(0, 900, n)
                ]
            ),
            "when": pa.array(
                rng.integers(0, 10**9, n)
                .astype("datetime64[s]")
                .astype("datetime64[us]")
            ),
            "flag": pa.array(rng.integers(0, 2, n).astype(bool)),
            "value": pa.array(rng.normal(size=n)),
            "text": pa.array(rng.choice(["a", "bb", "", "zzz"], n)),
            "unsigned": pa.array(rng.integers(0, 2**63, n).astype(np.uint64) * 2),
        }
    )


@pytest.fixture(scope="module")
def table():
    return _table()


@pytest.fixture(scope="module")
def one_file(table, tmp_path_factory):
    path = tmp_path_factory.mktemp("footer") / "one.parquet"
    pq.write_table(table, path, row_group_size=500)
    return str(path)


@pytest.fixture(scope="module")
def many_files(table, tmp_path_factory):
    folder = tmp_path_factory.mktemp("footer_many")
    for i, start in enumerate(range(0, table.num_rows, 800)):
        pq.write_table(
            table.slice(start, 800), folder / f"part-{i}.parquet", row_group_size=300
        )
    return str(folder / "part-*.parquet")


@pytest.fixture(scope="module")
def no_statistics(table, tmp_path_factory):
    path = tmp_path_factory.mktemp("footer_bare") / "bare.parquet"
    pq.write_table(table, path, row_group_size=500, write_statistics=False)
    return str(path)


@pytest.fixture(params=["one_file", "many_files", "no_statistics"])
def path(request):
    return request.getfixturevalue(request.param)


def _answered(monkeypatch):
    """Record whether the footers answered."""
    calls = []
    original = PhysicalFooterAggregate._from_footers

    def spy(self, context):
        out = original(self, context)
        calls.append(out is not None)
        return out

    monkeypatch.setattr(PhysicalFooterAggregate, "_from_footers", spy)
    return calls


def _ordinary(query, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(footer_agg, "footer_specs", lambda exprs: None)
        patch.setattr("pandas.lazy.planning.planner.footer_specs", lambda exprs: None)
        return query.collect(use_physical_planner=True)


AGGS = {
    "count": lambda: [col("id").count().alias("n")],
    "min_max": lambda: [col("id").min().alias("lo"), col("id").max().alias("hi")],
    "narrow": lambda: [col("small").min().alias("lo"), col("small").max().alias("hi")],
    "date": lambda: [col("day").min().alias("lo"), col("day").max().alias("hi")],
    "holes": lambda: [
        col("holes").min().alias("lo"),
        col("holes").max().alias("hi"),
        col("holes").count().alias("n"),
    ],
    "late_holes": lambda: [
        col("late_holes").max().alias("hi"),
        col("late_holes").count().alias("n"),
    ],
    "counts": lambda: [
        col("flag").count().alias("flags"),
        col("when").count().alias("times"),
        col("day").count().alias("days"),
        col("nothing").count().alias("none"),
    ],
    "mixed": lambda: [
        col("id").count().alias("n"),
        col("day").max().alias("last"),
        col("small").min().alias("least"),
        col("id").count().alias("again"),
    ],
}


@pytest.mark.parametrize("name", list(AGGS))
def test_matches_the_ordinary_plan(name, path, mode, monkeypatch):
    query = scan(path).agg(*AGGS[name]())
    calls = _answered(monkeypatch)
    result = query.collect(**mode)
    expected = _ordinary(query, monkeypatch)
    tm.assert_frame_equal(result, expected)
    if mode.get("use_physical_planner"):
        assert calls == [not path.endswith("bare.parquet")]


def test_values(one_file, table):
    frame = table.to_pandas()
    result = (
        scan(one_file)
        .agg(
            col("id").count().alias("n"),
            col("id").min().alias("lo"),
            col("day").max().alias("last"),
            col("holes").count().alias("present"),
        )
        .collect(use_physical_planner=True)
    )
    assert result.iloc[0].tolist() == [
        len(frame),
        frame["id"].min(),
        frame["day"].max(),
        frame["holes"].count(),
    ]


# what the footers do not settle is read from the file
NOT_ANSWERED = {
    "float_min": lambda: [col("value").min().alias("lo")],
    "float_count": lambda: [col("value").count().alias("n")],
    "text_min": lambda: [col("text").min().alias("lo")],
    "text_count": lambda: [col("text").count().alias("n")],
    "time_max": lambda: [col("when").max().alias("hi")],
    "unsigned_max": lambda: [col("unsigned").max().alias("hi")],
    "all_missing": lambda: [col("nothing").min().alias("lo")],
}


@pytest.mark.parametrize("name", list(NOT_ANSWERED))
def test_read_from_the_file(name, one_file, mode, monkeypatch):
    query = scan(one_file).agg(*NOT_ANSWERED[name]())
    calls = _answered(monkeypatch)
    result = query.collect(**mode)
    assert calls in ([], [False])
    tm.assert_frame_equal(result, _ordinary(query, monkeypatch))


def _node(query):
    return PhysicalPlanner().plan(query._get_optimized_plan())


class TestPlanning:
    def test_a_whole_file_aggregate(self, one_file):
        node = _node(scan(one_file).agg(col("id").count().alias("n")))
        assert isinstance(node, PhysicalFooterAggregate)
        assert "count(id)" in repr(node)

    @pytest.mark.parametrize(
        "build",
        [
            lambda h: h.filter(col("small") > 0).agg(col("id").count().alias("n")),
            lambda h: h.head(10).agg(col("id").count().alias("n")),
            lambda h: h.agg(col("id").sum().alias("s")),
            lambda h: h.agg(col("id").count().alias("n"), col("id").mean().alias("m")),
            lambda h: h.agg((col("id") + 1).max().alias("m")),
            lambda h: h.group_by("small").agg(col("id").count().alias("n")),
        ],
        ids=["filter", "limit", "sum", "mean-beside", "expression", "grouped"],
    )
    def test_everything_else_is_the_ordinary_plan(self, build, one_file):
        found = []

        def walk(node):
            found.append(type(node).__name__)
            for child in node.children():
                walk(child)

        walk(_node(build(scan(one_file))))
        assert "PhysicalFooterAggregate" not in found

    def test_arrow_backed_scan(self, one_file):
        query = scan(one_file, dtype_backend="pyarrow").agg(
            col("id").count().alias("n")
        )
        assert not isinstance(_node(query), PhysicalFooterAggregate)


def test_files_of_different_types(tmp_path, mode, monkeypatch):
    pq.write_table(
        pa.table({"a": pa.array([1, 2, 3], type=pa.int32())}), tmp_path / "p-0.parquet"
    )
    pq.write_table(
        pa.table({"a": pa.array([9, 8], type=pa.int64())}), tmp_path / "p-1.parquet"
    )
    query = scan(str(tmp_path / "p-*.parquet")).agg(
        col("a").max().alias("hi"), col("a").count().alias("n")
    )
    calls = _answered(monkeypatch)
    try:
        expected = _ordinary(query, monkeypatch)
    except Exception as err:
        with pytest.raises(type(err)):
            query.collect(**mode)
        return
    tm.assert_frame_equal(query.collect(**mode), expected)
    assert calls in ([], [False])


def test_empty_file(tmp_path, mode, monkeypatch):
    path = str(tmp_path / "empty.parquet")
    pq.write_table(pa.table({"a": pa.array([], type=pa.int64())}), path)
    query = scan(path).agg(col("a").count().alias("n"), col("a").max().alias("hi"))
    tm.assert_frame_equal(query.collect(**mode), _ordinary(query, monkeypatch))
