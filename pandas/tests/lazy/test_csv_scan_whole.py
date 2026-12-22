"""A CSV scan reads its files in one piece (``PhysicalCSVScan.reads_whole``,
parsed on all cores) and parses only the columns the plan reads; the
schema comes from the first file the scan reads, and an integer column
with a missing value in the first block is planned float64, as read_csv
reads it."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.physical import scans
from pandas.lazy.scan import scan

MODES = [
    {"use_physical_planner": False},
    {"use_physical_planner": False, "optimize": False},
    {"use_physical_planner": True},
    {"use_physical_planner": True, "optimize": False},
]


@pytest.fixture(params=MODES, ids=["default", "plain", "physical", "physical-plain"])
def mode(request):
    return request.param


@pytest.fixture(params=[True, False], ids=["whole", "batches"])
def whole(request, monkeypatch):
    if not request.param:
        monkeypatch.setattr(scans, "_whole_read_budget", lambda: 0)
    return request.param


@pytest.fixture
def files(tmp_path):
    rng = np.random.default_rng(1)
    n = 5_000
    frames = []
    for i in range(3):
        df = pd.DataFrame(
            {
                "k": rng.integers(0, 50, n),
                "x": rng.random(n),
                "s": rng.choice(["a", "bb", "ccc"], n),
                "i": rng.integers(0, 10**6, n),
            }
        )
        df.to_csv(tmp_path / f"part{i}.csv", index=False)
        frames.append(df)
    return tmp_path, frames


def _queries(path):
    src = scan(str(path))
    return {
        "group": src.group_by("k").agg(col("x").sum().alias("s")).sort("k"),
        "select": src.select("s", "k"),
        "filter": src.filter(col("i") > 500_000).select("x", "i"),
        "all": src,
        "head": src.head(7),
    }


@pytest.mark.parametrize("name", ["group", "select", "filter", "all", "head"])
def test_one_file_as_eager(tmp_path, mode, whole, name):
    df = pd.DataFrame(
        {
            "k": [3, 1, 2, 1] * 500,
            "x": np.arange(2000.0),
            "s": ["p", "q"] * 1000,
            "i": np.arange(2000),
        }
    )
    path = tmp_path / "one.csv"
    df.to_csv(path, index=False)
    query = _queries(path)[name]
    expected = query.collect(**mode)
    src = pd.read_csv(path)
    if name == "all":
        tm.assert_frame_equal(expected, src)
    elif name == "select":
        tm.assert_frame_equal(expected, src[["s", "k"]])
    elif name == "head":
        tm.assert_frame_equal(expected, src.head(7))


@pytest.mark.parametrize("name", ["group", "select", "filter", "all", "head"])
def test_glob_same_whole_or_batches(files, mode, name, monkeypatch):
    path, frames = files
    query = _queries(path / "*.csv")[name]
    whole_result = query.collect(**mode)
    with monkeypatch.context() as m:
        m.setattr(scans, "_whole_read_budget", lambda: 0)
        batch_result = query.collect(**mode)
    tm.assert_frame_equal(whole_result, batch_result)
    if name == "all":
        tm.assert_frame_equal(
            whole_result, pd.concat(frames, ignore_index=True), check_dtype=False
        )


def test_reads_only_planned_columns(files, monkeypatch):
    path, _ = files
    seen = []
    real = scans.PhysicalCSVScan._convert_options

    def spy(self):
        options = real(self)
        seen.append(list(options.include_columns))
        return options

    monkeypatch.setattr(scans.PhysicalCSVScan, "_convert_options", spy)
    scan(str(path / "*.csv")).select("k").collect(use_physical_planner=True)
    assert seen and all(cols == ["k"] for cols in seen)


def test_schema_from_first_sorted_file(tmp_path, mode):
    pd.DataFrame({"a": [1.5, 2.5]}).to_csv(tmp_path / "1.csv", index=False)
    pd.DataFrame({"a": [1, 2]}).to_csv(tmp_path / "2.csv", index=False)
    query = scan(str(tmp_path / "*.csv"))
    assert query.schema["a"].numpy_dtype == np.dtype("float64")
    assert query.collect(**mode)["a"].tolist() == [1.5, 2.5, 1.0, 2.0]


def test_integer_with_missing_planned_float(tmp_path, mode, whole):
    path = tmp_path / "n.csv"
    pd.DataFrame({"a": [1, 2, None], "b": [1, 2, 3]}).to_csv(path, index=False)
    query = scan(str(path))
    assert query.schema["a"].numpy_dtype == np.dtype("float64")
    result = query.collect(**mode)
    assert result["a"].dtype == np.dtype("float64")
    assert result["b"].dtype == np.dtype("int64")
