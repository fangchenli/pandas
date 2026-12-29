"""
Which expressions work row by row (``pandas.lazy.expr_props``), and queries where a
wrong answer to that would show: windows beside texts, and group-bys above a filter
whose rows are left out late.
"""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.expr_props import (
    ORDER_SENSITIVE_FUNCTIONS,
    is_order_transparent,
    is_row_wise,
)
from pandas.lazy.ir import (
    Alias,
    Call,
    Cast,
    FieldRef,
    IRNode,
    Literal,
)

pytest.importorskip("pyarrow")

N_ROWS = 1000


def _frame():
    rng = np.random.default_rng(2)
    return pd.DataFrame(
        {
            "x": rng.integers(1, 100, N_ROWS).astype("float64"),
            "s": pd.array([f"v{i % 7}" for i in range(N_ROWS)]),
        }
    )


# ---------------------------------------------------------------------------
# the rule itself
# ---------------------------------------------------------------------------

x = FieldRef("x")


@pytest.mark.parametrize("fn", sorted(ORDER_SENSITIVE_FUNCTIONS))
def test_order_sensitive_functions_are_not_row_wise(fn):
    node = Call(fn, (x,))
    assert not is_row_wise(node)
    assert not is_row_wise(Alias(Cast(node, "float64"), "a"))
    assert not is_row_wise(Call("add", (Literal(1), node)))


def test_unknown_function_fails_closed():
    node = Call("some_future_function", (x,))
    assert not is_row_wise(node)
    assert not is_order_transparent(node)


def test_unknown_node_type_fails_closed():
    class Mystery(IRNode):
        pass

    assert not is_row_wise(Mystery())
    assert not is_order_transparent(Mystery())
    assert not is_row_wise(Call("add", (x, Mystery())))


def test_row_wise_through_cast_alias_and_arithmetic():
    node = Alias(
        Cast(Call("multiply", (Call("str_len", (FieldRef("s"),)), x)), "float64"),
        "a",
    )
    assert is_row_wise(node)
    assert is_order_transparent(node)


def test_cast_of_shift_and_of_aggregate():
    assert not is_row_wise(Cast(Call("shift", (x,)), "float64"))
    agg = Cast(Call("sum", (x,), is_aggregate=True), "float64")
    assert not is_row_wise(agg)
    # an order-free aggregate does not observe row order
    assert is_order_transparent(agg)
    assert not is_order_transparent(Call("first", (x,), is_aggregate=True))


def test_kwargs_ir_nodes_are_walked():
    shifted = Call("shift", (x,))
    case = Call(
        "case_when",
        (),
        {"cases": ((Call("greater", (x, Literal(0))), shifted),), "otherwise": x},
    )
    assert not is_row_wise(case)
    assert not is_order_transparent(case)
    safe = Call(
        "case_when",
        (),
        {"cases": ((Call("greater", (x, Literal(0))), x),), "otherwise": Literal(0)},
    )
    assert is_row_wise(safe)
    window = Call(
        "window",
        (Call("sum", (x,), is_aggregate=True),),
        {"partition_by": (Call("shift", (FieldRef("g"),)),)},
    )
    assert not is_row_wise(window)
    assert not is_order_transparent(window)


# ---------------------------------------------------------------------------
# expressions that are not row-wise beside a text function
# ---------------------------------------------------------------------------

UNSAFE = [
    ("diff", lambda: col("x").diff(), lambda s: s.diff()),
    ("pct_change", lambda: col("x").pct_change(), lambda s: s.pct_change()),
    ("cum_mean", lambda: col("x").cum_mean(), lambda s: s.expanding().mean()),
    ("cum_sum", lambda: col("x").cum_sum(), lambda s: s.cumsum()),
    ("rolling_mean", lambda: col("x").rolling_mean(3), lambda s: s.rolling(3).mean()),
    ("rolling_sum", lambda: col("x").rolling_sum(4), lambda s: s.rolling(4).sum()),
    ("shift_cast", lambda: col("x").shift().cast("float64"), lambda s: s.shift()),
    (
        "nested_arith_shift",
        lambda: ((col("x").shift(2) + 1) * 2).cast("float64"),
        lambda s: (s.shift(2) + 1) * 2,
    ),
    (
        "sum_cast",
        lambda: col("x").sum().cast("float64"),
        lambda s: pd.Series(s.sum(), index=s.index, dtype="float64"),
    ),
    (
        "broadcast_mean",
        lambda: col("x") - col("x").mean(),
        lambda s: s - s.mean(),
    ),
]


@pytest.mark.parametrize("name,make,ref", UNSAFE, ids=[u[0] for u in UNSAFE])
def test_unsafe_expression_with_string_op(name, make, ref):
    df = _frame()
    result = (
        df.lazy()
        .with_columns(col("s").str.upper().alias("S"), make().alias("d"))
        .collect(use_physical_planner=True)
    )
    expected = ref(df["x"]).to_numpy(dtype="float64")
    got = result["d"].to_numpy(dtype="float64", na_value=np.nan)
    tm.assert_numpy_array_equal(np.isnan(got), np.isnan(expected))
    tm.assert_almost_equal(got, expected, rtol=1e-12)
    assert result["S"].iloc[-1] == df["s"].iloc[-1].upper()


# ---------------------------------------------------------------------------
# rows of a filter left out late, below a group-by
# ---------------------------------------------------------------------------


def _arrow_frame(n=4000, n_groups=10):
    i = np.arange(n)
    return pd.DataFrame(
        {
            "g": pd.array(i % n_groups, dtype="int64[pyarrow]"),
            "v": pd.array(np.ones(n, dtype=np.int64), dtype="int64[pyarrow]"),
            "s": pd.array(np.where(i % 4 == 0, "b", "a"), dtype="string[pyarrow]"),
        }
    )


def test_filter_below_group_by():
    df = _arrow_frame()
    result = (
        df.lazy()
        .filter(col("s").str.upper() == "A")
        .group_by("g")
        .agg(col("v").sum().alias("total"))
        .collect(use_physical_planner=True)
    )
    assert result["total"].sum() == 3000
    expected = df[df["s"] == "a"].groupby("g")["v"].sum()
    tm.assert_numpy_array_equal(
        result.sort_values("g")["total"].to_numpy(dtype="int64"),
        expected.to_numpy(dtype="int64"),
    )


def test_sum_of_missing_values_is_zero():
    df = _arrow_frame()
    df["v"] = df["v"].astype("float64[pyarrow]").mask(df["g"] == 3)
    df["v"] = df["v"].mask((df["g"] == 4) & (df.index < 2000))
    inf = df["g"] == 5
    df.loc[inf & (df.index < 2000), "v"] = np.inf
    df.loc[inf & (df.index >= 2000), "v"] = -np.inf
    result = (
        df.lazy()
        .filter(col("s").str.upper() != "Z")
        .group_by("g")
        .agg(col("v").sum().alias("total"), col("v").count().alias("n"))
        .collect(use_physical_planner=True)
        .set_index("g")
    )
    assert result.loc[3, "total"] == 0
    assert result.loc[3, "n"] == 0
    assert result.loc[4, "total"] == 200
    assert pd.isna(result.loc[5, "total"])


def test_group_by_of_no_rows():
    result = (
        _arrow_frame()
        .lazy()
        .filter(col("s").str.upper() == "Z")
        .group_by("g")
        .agg(col("v").sum().alias("total"), col("v").mean().alias("m"))
        .collect(use_physical_planner=True)
    )
    assert list(result.columns) == ["g", "total", "m"]
    assert len(result) == 0


def test_filter_below_group_by_of_many_groups():
    df = _arrow_frame(n_groups=4000)
    result = (
        df.lazy()
        .filter(col("s").str.upper() == "A")
        .group_by("g")
        .agg(col("v").sum().alias("total"), col("v").mean().alias("m"))
        .collect(use_physical_planner=True)
    )
    assert len(result) == 3000
    assert result["total"].sum() == 3000


@pytest.mark.parametrize(
    "make,ref",
    [
        (lambda: col("v").shift(), lambda s: s.shift()),
        (lambda: col("v") - col("v").mean(), lambda s: s - s.mean()),
    ],
    ids=["shift", "broadcast_mean"],
)
def test_no_deferral_past_non_row_wise_projection(make, ref):
    rng = np.random.default_rng(0)
    n = 4000
    df = pd.DataFrame(
        {
            "g": np.arange(n) % 10,
            "v": rng.integers(0, 100, n).astype("float64"),
            "s": np.where(np.arange(n) % 4 == 0, "b", "a"),
        }
    )
    result = (
        df.lazy()
        .filter(col("s") == "a")
        .with_columns(make().alias("w"))
        .group_by("g")
        .agg(col("w").sum().alias("w"))
        .collect(use_physical_planner=True)
        .sort_values("g")
    )
    kept = df[df["s"] == "a"]
    expected = kept.assign(w=ref(kept["v"])).groupby("g")["w"].sum()
    tm.assert_almost_equal(
        result["w"].to_numpy(dtype="float64"),
        expected.to_numpy(dtype="float64"),
        rtol=1e-9,
    )


def test_deferral_still_applies_to_row_wise_projection():
    from pandas.lazy.planning.kept_rows import _can_defer_selection

    class Op:
        def __init__(self, op_type, exprs=(), predicate=None):
            self.op_type = op_type
            self.exprs = exprs
            self.predicate = predicate

    class Fused:
        class input:
            output_schema = pd.DataFrame({"x": [1.0]}).lazy().schema

        def __init__(self, ops):
            self.operations = ops

    pred = col("x") > 1
    assert _can_defer_selection(
        Fused([Op("filter", predicate=pred), Op("project", [col("x") * 2])])
    )
    assert not _can_defer_selection(
        Fused([Op("filter", predicate=pred), Op("project", [col("x").shift()])])
    )
    # a window projection before the filter sees every row either way
    assert _can_defer_selection(
        Fused([Op("project", [col("x").shift()]), Op("filter", predicate=pred)])
    )
    assert not _can_defer_selection(Fused([Op("project", [col("x") * 2])]))
