"""The types a join returns are the types it plans, whether or not a row
went unmatched: on the side that can come up empty a NumPy integer column
is float64 and a NumPy bool column a masked boolean (eager widens them only
when a row is actually missing)."""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.tests.lazy.test_evaluators_agree import room_for_missing

pytest.importorskip("pyarrow")

MODES = {
    "default": {"use_physical_planner": False},
    "default unoptimized": {"use_physical_planner": False, "optimize": False},
    "physical": {"use_physical_planner": True},
    "physical unoptimized": {"use_physical_planner": True, "optimize": False},
}
STORAGES = {
    "numpy": {},
    "masked": {
        "k": "Int64",
        "i": "Int64",
        "f": "Float64",
        "b": "boolean",
        "s": "string",
        "u": "UInt8",
    },
    "arrow": {
        "k": "int64[pyarrow]",
        "i": "int64[pyarrow]",
        "f": "double[pyarrow]",
        "b": "bool[pyarrow]",
        "s": "string[pyarrow]",
        "u": "uint8[pyarrow]",
        "d": "timestamp[ns][pyarrow]",
    },
}
KEYS = {
    "every row matched": ([1, 2, 3, 3], [1, 2, 3]),
    "some matched": ([1, 2, 5], [2, 3, 7]),
    "none matched": ([1, 2], [8, 9]),
    "empty right": ([1, 2], []),
}


def _frame(keys, storage, suffix):
    rows = len(keys)
    rng = np.random.default_rng(rows + len(suffix))
    frame = pd.DataFrame(
        {
            "k": np.array(keys, dtype="int64"),
            "i": rng.integers(0, 9, rows),
            "f": rng.normal(size=rows),
            "b": rng.random(rows) > 0.5,
            "s": rng.choice(list("xy"), rows),
            "u": rng.integers(0, 9, rows).astype("uint8"),
            "d": pd.Timestamp("2024-01-01")
            + pd.to_timedelta(rng.integers(0, 9, rows), unit="D"),
        }
    ).astype(STORAGES[storage])
    return frame.rename(columns={c: c + suffix for c in frame.columns if c != "k"})


@pytest.mark.parametrize("storage", STORAGES)
@pytest.mark.parametrize("keys", KEYS)
@pytest.mark.parametrize("how", ["inner", "left", "right", "outer"])
@pytest.mark.parametrize("named", ["same", "different"])
def test_result_types_are_the_planned_types(storage, keys, how, named):
    left_keys, right_keys = KEYS[keys]
    left = _frame(left_keys, storage, "_l")
    right = _frame(right_keys, storage, "_r")
    if named == "same":
        on = {"on": "k"}
    else:
        right = right.rename(columns={"k": "k2"})
        on = {"left_on": "k", "right_on": "k2"}
    query = left.lazy().join(right.lazy(), how=how, **on)
    planned = {
        name: str(field.to_pandas_dtype())
        for name, field in query.schema.fields.items()
    }

    eager = left.merge(right, how=how, **on)
    emptied = []
    if how in ("left", "outer"):
        emptied += [c for c in eager.columns if c.endswith("_r") or c == "k2"]
    if how in ("right", "outer"):
        emptied += [c for c in eager.columns if c.endswith("_l")]
        if named == "different":
            emptied.append("k")
    expected = room_for_missing(eager, emptied)
    assert planned == {name: str(dtype) for name, dtype in expected.dtypes.items()}

    by = list(expected.columns)
    expected = expected.sort_values(by, ignore_index=True)
    for mode, kwargs in MODES.items():
        got = query.collect(**kwargs).sort_values(by, ignore_index=True)
        tm.assert_frame_equal(got, expected, obj=mode)


def test_types_do_not_depend_on_matches():
    left = pd.DataFrame({"k": [1, 2, 3]})
    right = pd.DataFrame(
        {"k": [1, 2, 3], "n": [10, 20, 30], "flag": [True, False, True]}
    )
    eager = left.merge(right, on="k", how="left")
    assert eager["n"].dtype == "int64" and eager["flag"].dtype == "bool"
    for kwargs in MODES.values():
        got = left.lazy().join(right.lazy(), on="k", how="left").collect(**kwargs)
        assert got["k"].dtype == "int64"
        assert got["n"].dtype == "float64"
        assert got["flag"].dtype == "boolean"
