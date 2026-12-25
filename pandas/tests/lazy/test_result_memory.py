"""Writing to a result changes neither the frames of the query nor another column."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import scan

pytest.importorskip("pyarrow")

QUERIES = {
    "left join": lambda f: f.join(f.select("k"), on="k", how="left"),
    "inner join": lambda f: f.join(f.select("k"), on="k"),
    "semi join": lambda f: f.join(f.select("k"), on="k", how="semi"),
    "sort": lambda f: f.sort("k"),
    "distinct": lambda f: f.distinct(),
    "top k": lambda f: f.top_k(1000, by="k"),
    "columns": lambda f: f.select("k", "v"),
}


@pytest.mark.parametrize("query", QUERIES.values(), ids=QUERIES)
@pytest.mark.parametrize(
    "dtype",
    [
        "int64",
        "Int64",
        "str",
        "object",
        "category",
        "datetime64[ns]",
        "datetime64[ns, UTC]",
        "int64[pyarrow]",
    ],
)
def test_source_is_kept(query, dtype):
    n = 1000
    values = pd.Series(np.arange(n))
    if dtype == "object":
        values = values.astype("str")
    frame = pd.DataFrame({"k": np.arange(n), "v": values.astype(dtype)})
    before = frame.copy(deep=True)
    result = query(frame.lazy()).collect()
    result.iloc[:5, 0] = -1
    result.iloc[:5, 1] = result.iloc[100, 1]
    tm.assert_frame_equal(frame, before)


@pytest.mark.parametrize("in_file", [False, True])
def test_columns_are_apart(tmp_path, in_file):
    frame = pd.DataFrame({"k": np.arange(1000), "v": np.arange(1000.0)})
    path = str(tmp_path / "data.parquet")
    frame.to_parquet(path)

    def table():
        return scan(path) if in_file else frame.lazy()

    result = table().join(table(), on="k", how="left").collect()
    result.loc[:, "v_x"] = -1.0
    tm.assert_series_equal(result["v_y"], frame["v"], check_names=False)
