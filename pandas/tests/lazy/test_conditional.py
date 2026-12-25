"""
Tests for pandas.lazy conditional expressions (when/then/otherwise).
"""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    col,
    lit,
    when,
)
from pandas.lazy.expr import (
    Then,
    When,
)
from pandas.lazy.ir import Call


class TestWhenThenOtherwiseAPI:
    """Tests for the when/then/otherwise expression API."""

    def test_when_returns_when_object(self):
        result = when(col("a") > 0)
        assert isinstance(result, When)

    def test_when_then_returns_then_object(self):
        result = when(col("a") > 0).then(1)
        assert isinstance(result, Then)

    def test_when_then_otherwise_returns_expr(self):
        from pandas.lazy.expr import Expr

        result = when(col("a") > 0).then(1).otherwise(0)
        assert isinstance(result, Expr)

    def test_when_requires_expr(self):
        with pytest.raises(TypeError, match="condition must be an Expr"):
            when("a > 0")

    def test_chained_when_requires_expr(self):
        with pytest.raises(TypeError, match="condition must be an Expr"):
            when(col("a") > 0).then(1).when("b > 0")

    def test_ir_structure_simple(self):
        expr = when(col("a") > 0).then(1).otherwise(0)
        ir = expr._ir
        assert isinstance(ir, Call)
        assert ir.function == "case_when"
        assert "cases" in ir.kwargs
        assert "otherwise" in ir.kwargs

    def test_ir_structure_multiple_conditions(self):
        expr = (
            when(col("a") > 100)
            .then("high")
            .when(col("a") > 50)
            .then("medium")
            .otherwise("low")
        )
        ir = expr._ir
        assert isinstance(ir, Call)
        assert ir.function == "case_when"
        assert len(ir.kwargs["cases"]) == 2


class TestWhenThenOtherwiseEvaluation:
    """Tests for evaluating when/then/otherwise expressions."""

    @pytest.fixture
    def sample_df(self):
        return pd.DataFrame(
            {
                "a": [1, -2, 3, -4, 0],
                "b": [10, 20, 30, 40, 50],
                "category": ["x", "y", "x", "y", "x"],
            }
        )

    def test_simple_positive_negative(self, sample_df):
        result = (
            sample_df.lazy()
            .with_columns(
                when(col("a") > 0)
                .then("positive")
                .otherwise("non-positive")
                .alias("sign")
            )
            .collect(use_physical_planner=False)
        )
        expected = sample_df.copy()
        expected["sign"] = [
            "positive",
            "non-positive",
            "positive",
            "non-positive",
            "non-positive",
        ]
        tm.assert_frame_equal(result, expected)

    def test_numeric_result(self, sample_df):
        result = (
            sample_df.lazy()
            .with_columns(when(col("a") > 0).then(1).otherwise(-1).alias("sign"))
            .collect(use_physical_planner=False)
        )
        expected = sample_df.copy()
        expected["sign"] = [1, -1, 1, -1, -1]
        tm.assert_frame_equal(result, expected)

    def test_column_reference_in_then(self, sample_df):
        result = (
            sample_df.lazy()
            .with_columns(
                when(col("a") > 0).then(col("b")).otherwise(0).alias("result")
            )
            .collect(use_physical_planner=False)
        )
        expected = sample_df.copy()
        expected["result"] = [10, 0, 30, 0, 0]
        tm.assert_frame_equal(result, expected)

    def test_column_reference_in_otherwise(self, sample_df):
        result = (
            sample_df.lazy()
            .with_columns(
                when(col("a") > 0).then(100).otherwise(col("b")).alias("result")
            )
            .collect(use_physical_planner=False)
        )
        expected = sample_df.copy()
        expected["result"] = [100, 20, 100, 40, 50]
        tm.assert_frame_equal(result, expected)

    def test_multiple_conditions(self, sample_df):
        result = (
            sample_df.lazy()
            .with_columns(
                when(col("a") > 0)
                .then("positive")
                .when(col("a") < 0)
                .then("negative")
                .otherwise("zero")
                .alias("sign")
            )
            .collect(use_physical_planner=False)
        )
        expected = sample_df.copy()
        expected["sign"] = ["positive", "negative", "positive", "negative", "zero"]
        tm.assert_frame_equal(result, expected)

    def test_three_conditions(self):
        df = pd.DataFrame({"score": [95, 75, 55, 35, 85]})
        result = (
            df.lazy()
            .with_columns(
                when(col("score") >= 90)
                .then("A")
                .when(col("score") >= 70)
                .then("B")
                .when(col("score") >= 50)
                .then("C")
                .otherwise("F")
                .alias("grade")
            )
            .collect(use_physical_planner=False)
        )
        expected = df.copy()
        expected["grade"] = ["A", "B", "C", "F", "B"]
        tm.assert_frame_equal(result, expected)

    def test_with_arithmetic(self, sample_df):
        result = (
            sample_df.lazy()
            .with_columns(
                when(col("a") > 0)
                .then(col("a") * 2)
                .otherwise(col("a"))
                .alias("doubled_positive")
            )
            .collect(use_physical_planner=False)
        )
        expected = sample_df.copy()
        expected["doubled_positive"] = [2, -2, 6, -4, 0]
        tm.assert_frame_equal(result, expected)

    def test_in_filter_context(self, sample_df):
        # Use conditional in filter (compare result to a value)
        result = (
            sample_df.lazy()
            .with_columns(when(col("a") > 0).then(1).otherwise(0).alias("flag"))
            .filter(col("flag") == 1)
            .collect(use_physical_planner=False)
        )
        expected = sample_df[sample_df["a"] > 0].copy().reset_index(drop=True)
        expected["flag"] = 1
        tm.assert_frame_equal(result, expected)


class TestWhenThenOtherwiseTypeInference:
    """Tests for type inference of conditional expressions."""

    def test_numeric_type_inference(self):
        from pandas.lazy.type_inference import infer_expr_dtype
        from pandas.lazy.types import (
            LazyDtype,
            Schema,
        )

        schema = Schema({"a": LazyDtype("numeric", None, None, False)})
        expr = when(col("a") > 0).then(1).otherwise(0)
        dtype = infer_expr_dtype(expr._ir, schema)
        assert dtype.category == "numeric"

    def test_string_type_inference(self):
        from pandas.lazy.type_inference import infer_expr_dtype
        from pandas.lazy.types import (
            LazyDtype,
            Schema,
        )

        schema = Schema({"a": LazyDtype("numeric", None, None, False)})
        expr = when(col("a") > 0).then("yes").otherwise("no")
        dtype = infer_expr_dtype(expr._ir, schema)
        assert dtype.category == "string"

    def test_nullable_output(self):
        from pandas.lazy.type_inference import infer_expr_dtype
        from pandas.lazy.types import (
            LazyDtype,
            Schema,
        )

        schema = Schema({"a": LazyDtype("numeric", None, None, False)})
        # a value for every row: not nullable (the physical engine made a
        # nullable int64 plan masked Int64 where eager gives int64)
        expr = when(col("a") > 0).then(1).otherwise(0)
        assert infer_expr_dtype(expr._ir, schema).nullable is False
        # no otherwise, or a missing value taken: nullable
        expr = when(col("a") > 0).then(1).otherwise(None)
        assert infer_expr_dtype(expr._ir, schema).nullable is True


class TestWhenThenOtherwiseEdgeCases:
    """Tests for edge cases in conditional expressions."""

    def test_empty_dataframe(self):
        df = pd.DataFrame({"a": pd.Series([], dtype="int64")})
        result = (
            df.lazy()
            .with_columns(when(col("a") > 0).then(1).otherwise(0).alias("flag"))
            .collect(use_physical_planner=False)
        )
        # For empty DataFrames, verify structure is correct
        # (dtype may vary for empty series depending on pandas version)
        assert len(result) == 0
        assert "flag" in result.columns
        assert "a" in result.columns

    def test_all_true_condition(self):
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5]})
        result = (
            df.lazy()
            .with_columns(
                when(col("a") > 0).then("positive").otherwise("negative").alias("sign")
            )
            .collect(use_physical_planner=False)
        )
        expected = df.copy()
        expected["sign"] = ["positive"] * 5
        tm.assert_frame_equal(result, expected)

    def test_all_false_condition(self):
        df = pd.DataFrame({"a": [-1, -2, -3, -4, -5]})
        result = (
            df.lazy()
            .with_columns(
                when(col("a") > 0).then("positive").otherwise("negative").alias("sign")
            )
            .collect(use_physical_planner=False)
        )
        expected = df.copy()
        expected["sign"] = ["negative"] * 5
        tm.assert_frame_equal(result, expected)

    def test_with_null_values(self):
        df = pd.DataFrame({"a": [1, None, 3, None, 5]})
        result = (
            df.lazy()
            .with_columns(
                when(col("a").is_not_null())
                .then(col("a"))
                .otherwise(-1)
                .alias("filled")
            )
            .collect(use_physical_planner=False)
        )
        expected = df.copy()
        expected["filled"] = [1.0, -1.0, 3.0, -1.0, 5.0]
        tm.assert_frame_equal(result, expected)

    def test_boolean_result(self):
        df = pd.DataFrame({"a": [1, -2, 3, -4, 0]})
        result = (
            df.lazy()
            .with_columns(
                when(col("a") > 0).then(True).otherwise(False).alias("is_positive")
            )
            .collect(use_physical_planner=False)
        )
        expected = df.copy()
        expected["is_positive"] = [True, False, True, False, False]
        tm.assert_frame_equal(result, expected)


class TestDirectEvaluatorConditional:
    """Tests for conditional operations directly in the evaluator."""

    @pytest.fixture
    def sample_df(self):
        return pd.DataFrame(
            {
                "a": [1, -2, 3, -4, 0],
                "b": [10, 20, 30, 40, 50],
            }
        )

    def test_evaluator_case_when_simple(self, sample_df):
        from pandas.lazy.eval import Evaluator
        from pandas.lazy.ir import (
            Call,
            FieldRef,
            Literal,
        )

        evaluator = Evaluator(sample_df)

        # Build the IR manually
        condition = Call("greater", (FieldRef("a"), Literal(0)))
        then_value = Literal(1)
        otherwise_value = Literal(0)

        node = Call(
            "case_when",
            (),
            {"cases": ((condition, then_value),), "otherwise": otherwise_value},
        )

        result = evaluator.evaluate(node)
        expected = pd.Series([1, 0, 1, 0, 0], index=sample_df.index)
        tm.assert_series_equal(result, expected)

    def test_evaluator_case_when_with_column(self, sample_df):
        from pandas.lazy.eval import Evaluator
        from pandas.lazy.ir import (
            Call,
            FieldRef,
            Literal,
        )

        evaluator = Evaluator(sample_df)

        condition = Call("greater", (FieldRef("a"), Literal(0)))
        then_value = FieldRef("b")
        otherwise_value = Literal(-1)

        node = Call(
            "case_when",
            (),
            {"cases": ((condition, then_value),), "otherwise": otherwise_value},
        )

        result = evaluator.evaluate(node)
        expected = pd.Series([10, -1, 30, -1, -1], index=sample_df.index)
        tm.assert_series_equal(result, expected)

    def test_evaluator_case_when_multiple_conditions(self, sample_df):
        from pandas.lazy.eval import Evaluator
        from pandas.lazy.ir import (
            Call,
            FieldRef,
            Literal,
        )

        evaluator = Evaluator(sample_df)

        # when a > 0 then "positive"
        # when a < 0 then "negative"
        # otherwise "zero"
        cond1 = Call("greater", (FieldRef("a"), Literal(0)))
        cond2 = Call("less", (FieldRef("a"), Literal(0)))

        node = Call(
            "case_when",
            (),
            {
                "cases": (
                    (cond1, Literal("positive")),
                    (cond2, Literal("negative")),
                ),
                "otherwise": Literal("zero"),
            },
        )

        result = evaluator.evaluate(node)
        expected = pd.Series(
            ["positive", "negative", "positive", "negative", "zero"],
            index=sample_df.index,
        )
        tm.assert_series_equal(result, expected)


class TestWhenNullCondition:
    """Regression: a null in the when() condition falls through to otherwise
    (NA treated as False), consistent across engines and with pandas."""

    def test_nullable_bool_na_takes_otherwise(self):
        cond = pd.array([True, False, pd.NA], dtype="boolean")
        df = pd.DataFrame({"c": cond})
        q = df.lazy(when(col("c")).then(1).otherwise(0).alias("r"))
        assert q.collect(use_physical_planner=False)["r"].tolist() == [1, 0, 0]
        # Physical path must not raise "boolean value of NA is ambiguous" and
        # must agree (null condition -> otherwise branch).
        assert q.collect(use_physical_planner=True)["r"].tolist() == [1, 0, 0]


OF_EACH_KIND = {
    "int64": "Int64",
    "int8": "Int8",
    "bool": "boolean",
    "float32": "float32",
    "str": "str",
    "category": "category",
    "datetime64[us]": "datetime64[us]",
    "datetime64[us, UTC]": "datetime64[us, UTC]",
    "timedelta64[s]": "timedelta64[s]",
    "Int64": "Int64",
    "int64[pyarrow]": "int64[pyarrow]",
    "object": "object",
}


@pytest.mark.parametrize("physical", [False, True])
@pytest.mark.parametrize("dtype", OF_EACH_KIND)
@pytest.mark.parametrize("none_first", [False, True])
def test_none_beside_a_column_is_missing_in_its_type(dtype, none_first, physical):
    # NumPy integers and booleans became Python objects, which are slow and have no
    # sum or mean over the whole frame; a None that came first gave the type object
    text = ["1", "0", "1"] if dtype in ("str", "category") else [1, 0, 1]
    df = pd.DataFrame({"v": pd.Series(text).astype(dtype), "n": [1, 2, 3]})
    if none_first:
        value = when(col("n") == 2).then(None).otherwise(col("v"))
    else:
        value = when(col("n") != 2).then(col("v")).otherwise(None)
    query = df.lazy().select(value.alias("r"))
    result = query.collect(use_physical_planner=physical)["r"]
    assert query.schema["r"].to_pandas_dtype() == result.dtype == OF_EACH_KIND[dtype]
    assert result.isna().tolist() == [False, True, False]
    assert result.dropna().tolist() == df["v"][[0, 2]].tolist()
    if df["v"].dtype.kind in "iufb":
        totals = [getattr(col("r"), f)().alias(f) for f in ("sum", "mean", "count")]
        row = query.agg(*totals).collect(use_physical_planner=physical).iloc[0]
        assert row.tolist() == [2, 1.0, 2]


@pytest.mark.parametrize("physical", [False, True])
def test_none_beside_constants(physical):
    df = pd.DataFrame({"n": [1, 2, 3], "x": [0.5, 1.5, 2.5], "big": [2**60 + 1] * 3})
    second = when(col("n") == 2)
    values = {
        "integer": second.then(None).otherwise(1),
        "float": second.then(None).otherwise(0.5),
        "bool": second.then(None).otherwise(True),
        "text": second.then(None).otherwise("a"),
        "mixed": when(col("n") == 1)
        .then(col("n"))
        .when(col("n") == 2)
        .then(None)
        # an integer beside a float
        .otherwise(col("x")),
        "exact": second.then(None).otherwise(col("big")),
        "none": second.then(None).otherwise(None),
        "all": when(col("n") > 5).then(None).otherwise(col("n")),
    }
    query = df.lazy().select(*(e.alias(name) for name, e in values.items()))
    result = query.collect(use_physical_planner=physical)
    expected = pd.DataFrame(
        {
            "integer": pd.array([1, None, 1], "Int64"),
            "float": [0.5, np.nan, 0.5],
            "bool": pd.array([True, None, True], "boolean"),
            "text": pd.array(["a", None, "a"], "str"),
            "mixed": [1.0, np.nan, 2.5],
            "exact": pd.array([2**60 + 1, None, 2**60 + 1], "Int64"),
            "none": pd.Series([None] * 3, dtype=object),
            "all": pd.array([1, 2, 3], "Int64"),
        }
    )
    tm.assert_frame_equal(result, expected)


@pytest.mark.parametrize("backend", [None, "numpy_nullable", "pyarrow"])
@pytest.mark.parametrize("condition", [True, False, None])
def test_constant_condition(backend, condition):
    frame = pd.DataFrame({"i": [1, 2]})
    if backend is not None:
        frame = frame.convert_dtypes(dtype_backend=backend)
    value = when(lit(condition)).then(col("i")).otherwise(col("i") * 10)
    query = frame.lazy().select(value.alias("x"))
    expected = [1, 2] if condition else [10, 20]
    assert query.collect()["x"].tolist() == expected
    assert query.collect(optimize=False)["x"].tolist() == expected
