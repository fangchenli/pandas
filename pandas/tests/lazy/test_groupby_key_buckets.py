"""Group-bys of Arrow columns by buckets of the key (physical/groupby/acero.py)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.physical.groupby import (
    acero,
    gates,
)

pytest.importorskip("pyarrow")


@pytest.mark.parametrize("missing", [0, 0.1])
@pytest.mark.parametrize(
    "keys", [["whole"], ["whole", "truth"], ["truth", "whole", "day"], ["zero"]]
)
def test_keys_with_missing_values_and_bools(monkeypatch, missing, keys):
    # a missing key goes into the bucket of 0, but is another group
    monkeypatch.setattr(gates, "PARALLEL_GROUPBY_MIN_ROWS", 10)
    monkeypatch.setattr(gates, "PARALLEL_GROUPBY_MIN_RATIO", 0)
    used = []
    whole = acero._group_buckets
    monkeypatch.setattr(acero, "_group_buckets", lambda *a: used.append(1) or whole(*a))
    rng = np.random.default_rng(0)
    n = 5000
    frame = pd.DataFrame(
        {
            "whole": rng.integers(-1, 900, n),
            "truth": rng.random(n) < 0.5,
            "day": pd.Timestamp("2024-01-01")
            + pd.to_timedelta(rng.integers(0, 3, n), "D"),
            "zero": rng.integers(0, 2, n),
            "value": rng.integers(0, 100, n),
        }
    ).convert_dtypes(dtype_backend="pyarrow")
    frame[keys] = frame[keys].mask(rng.random((n, len(keys))) < missing)
    # (the first value of Arrow columns is still found by Arrow if one is missing)
    frame.loc[0, "value"] = pd.NA
    query = (
        frame.lazy()
        .group_by(*keys)
        .agg(col("value").first().alias("first"), col("value").count().alias("count"))
    )
    result = query.collect()
    expected = query.collect(optimize=False, use_physical_planner=False)
    tm.assert_frame_equal(result, expected)
    assert used
