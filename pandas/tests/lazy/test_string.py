"""
Tests for pandas.lazy string operations.
"""

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import col
from pandas.lazy.eval import Evaluator
from pandas.lazy.ir import (
    Call,
    FieldRef,
)


class TestExprStringAccessor:
    """Tests for Expr.str accessor methods."""

    def test_str_accessor_returns_accessor(self):
        from pandas.lazy.expr import ExprStringAccessor

        expr = col("s")
        assert isinstance(expr.str, ExprStringAccessor)

    def test_str_lower_ir(self):
        expr = col("s").str.lower()
        assert isinstance(expr._ir, Call)
        assert expr._ir.function == "str_lower"

    def test_str_upper_ir(self):
        expr = col("s").str.upper()
        assert isinstance(expr._ir, Call)
        assert expr._ir.function == "str_upper"

    def test_str_len_ir(self):
        expr = col("s").str.len()
        assert isinstance(expr._ir, Call)
        assert expr._ir.function == "str_len"

    def test_str_strip_ir(self):
        expr = col("s").str.strip()
        assert isinstance(expr._ir, Call)
        assert expr._ir.function == "str_strip"

    def test_str_contains_ir(self):
        expr = col("s").str.contains("pattern")
        assert isinstance(expr._ir, Call)
        assert expr._ir.function == "str_contains"
        assert expr._ir.kwargs == {"regex": True}

    def test_str_contains_no_regex_ir(self):
        expr = col("s").str.contains("pattern", regex=False)
        assert isinstance(expr._ir, Call)
        assert expr._ir.kwargs == {"regex": False}

    def test_str_startswith_ir(self):
        expr = col("s").str.startswith("Dr.")
        assert isinstance(expr._ir, Call)
        assert expr._ir.function == "str_startswith"

    def test_str_endswith_ir(self):
        expr = col("s").str.endswith(".txt")
        assert isinstance(expr._ir, Call)
        assert expr._ir.function == "str_endswith"

    def test_str_replace_ir(self):
        expr = col("s").str.replace("old", "new")
        assert isinstance(expr._ir, Call)
        assert expr._ir.function == "str_replace"
        assert expr._ir.kwargs == {"regex": True}

    def test_str_slice_ir(self):
        expr = col("s").str.slice(0, 3)
        assert isinstance(expr._ir, Call)
        assert expr._ir.function == "str_slice"
        assert expr._ir.kwargs == {"start": 0, "stop": 3}


class TestEvaluatorStringOps:
    """Tests for string operations in the evaluator."""

    @pytest.fixture
    def sample_df(self):
        return pd.DataFrame(
            {
                "name": ["Alice", "Bob", "Charlie", "David", "Eve"],
                "text": ["hello world", "foo bar", "test test", "abc", "xyz"],
                "spaced": ["  trim  ", "  left", "right  ", " both ", "none"],
            }
        )

    def test_str_lower(self, sample_df):
        evaluator = Evaluator(sample_df)
        node = Call("str_lower", (FieldRef("name"),))
        result = evaluator.evaluate(node)
        expected = sample_df["name"].str.lower()
        tm.assert_series_equal(result, expected)

    def test_str_upper(self, sample_df):
        evaluator = Evaluator(sample_df)
        node = Call("str_upper", (FieldRef("name"),))
        result = evaluator.evaluate(node)
        expected = sample_df["name"].str.upper()
        tm.assert_series_equal(result, expected)

    def test_str_len(self, sample_df):
        evaluator = Evaluator(sample_df)
        node = Call("str_len", (FieldRef("name"),))
        result = evaluator.evaluate(node)
        expected = sample_df["name"].str.len()
        tm.assert_series_equal(result, expected)

    def test_str_strip(self, sample_df):
        evaluator = Evaluator(sample_df)
        node = Call("str_strip", (FieldRef("spaced"),))
        result = evaluator.evaluate(node)
        expected = sample_df["spaced"].str.strip()
        tm.assert_series_equal(result, expected)

    def test_str_lstrip(self, sample_df):
        evaluator = Evaluator(sample_df)
        node = Call("str_lstrip", (FieldRef("spaced"),))
        result = evaluator.evaluate(node)
        expected = sample_df["spaced"].str.lstrip()
        tm.assert_series_equal(result, expected)

    def test_str_rstrip(self, sample_df):
        evaluator = Evaluator(sample_df)
        node = Call("str_rstrip", (FieldRef("spaced"),))
        result = evaluator.evaluate(node)
        expected = sample_df["spaced"].str.rstrip()
        tm.assert_series_equal(result, expected)

    def test_str_contains_regex(self, sample_df):
        from pandas.lazy.ir import Literal

        evaluator = Evaluator(sample_df)
        node = Call("str_contains", (FieldRef("text"), Literal("o+")), {"regex": True})
        result = evaluator.evaluate(node)
        expected = sample_df["text"].str.contains("o+", regex=True)
        tm.assert_series_equal(result, expected)

    def test_str_contains_literal(self, sample_df):
        from pandas.lazy.ir import Literal

        evaluator = Evaluator(sample_df)
        node = Call(
            "str_contains", (FieldRef("text"), Literal("foo")), {"regex": False}
        )
        result = evaluator.evaluate(node)
        expected = sample_df["text"].str.contains("foo", regex=False)
        tm.assert_series_equal(result, expected)

    def test_str_startswith(self, sample_df):
        from pandas.lazy.ir import Literal

        evaluator = Evaluator(sample_df)
        node = Call("str_startswith", (FieldRef("name"), Literal("A")))
        result = evaluator.evaluate(node)
        expected = sample_df["name"].str.startswith("A")
        tm.assert_series_equal(result, expected)

    def test_str_endswith(self, sample_df):
        from pandas.lazy.ir import Literal

        evaluator = Evaluator(sample_df)
        node = Call("str_endswith", (FieldRef("name"), Literal("e")))
        result = evaluator.evaluate(node)
        expected = sample_df["name"].str.endswith("e")
        tm.assert_series_equal(result, expected)

    def test_str_replace_regex(self, sample_df):
        from pandas.lazy.ir import Literal

        evaluator = Evaluator(sample_df)
        node = Call(
            "str_replace",
            (FieldRef("text"), Literal("o+"), Literal("O")),
            {"regex": True},
        )
        result = evaluator.evaluate(node)
        expected = sample_df["text"].str.replace("o+", "O", regex=True)
        tm.assert_series_equal(result, expected)

    def test_str_replace_literal(self, sample_df):
        from pandas.lazy.ir import Literal

        evaluator = Evaluator(sample_df)
        node = Call(
            "str_replace",
            (FieldRef("text"), Literal("test"), Literal("TEST")),
            {"regex": False},
        )
        result = evaluator.evaluate(node)
        expected = sample_df["text"].str.replace("test", "TEST", regex=False)
        tm.assert_series_equal(result, expected)

    def test_str_slice(self, sample_df):
        evaluator = Evaluator(sample_df)
        node = Call("str_slice", (FieldRef("name"),), {"start": 0, "stop": 2})
        result = evaluator.evaluate(node)
        expected = sample_df["name"].str.slice(start=0, stop=2)
        tm.assert_series_equal(result, expected)

    def test_str_slice_start_only(self, sample_df):
        evaluator = Evaluator(sample_df)
        node = Call("str_slice", (FieldRef("name"),), {"start": 2, "stop": None})
        result = evaluator.evaluate(node)
        expected = sample_df["name"].str.slice(start=2, stop=None)
        tm.assert_series_equal(result, expected)


class TestLazyFrameStringOps:
    """Tests for string operations in LazyDataFrame workflows."""

    @pytest.fixture
    def sample_df(self):
        return pd.DataFrame(
            {
                "name": ["Alice", "Bob", "Charlie"],
                "email": ["alice@test.com", "bob@example.com", "charlie@test.com"],
                "notes": ["  hello  ", "world", "  foo  "],
            }
        )

    def test_filter_with_str_contains(self, sample_df):
        result = (
            sample_df.lazy()
            .filter(col("email").str.contains("test"))
            .collect(use_physical_planner=False)
        )
        expected = sample_df[sample_df["email"].str.contains("test")].reset_index(
            drop=True
        )
        tm.assert_frame_equal(result, expected)

    def test_filter_with_str_startswith(self, sample_df):
        result = (
            sample_df.lazy()
            .filter(col("name").str.startswith("A"))
            .collect(use_physical_planner=False)
        )
        expected = sample_df[sample_df["name"].str.startswith("A")].reset_index(
            drop=True
        )
        tm.assert_frame_equal(result, expected)

    def test_with_columns_str_lower(self, sample_df):
        result = (
            sample_df.lazy()
            .with_columns(col("name").str.lower().alias("name_lower"))
            .collect(use_physical_planner=False)
        )
        expected = sample_df.copy()
        expected["name_lower"] = sample_df["name"].str.lower()
        tm.assert_frame_equal(result, expected)

    def test_with_columns_str_upper(self, sample_df):
        result = (
            sample_df.lazy()
            .with_columns(col("name").str.upper().alias("name_upper"))
            .collect(use_physical_planner=False)
        )
        expected = sample_df.copy()
        expected["name_upper"] = sample_df["name"].str.upper()
        tm.assert_frame_equal(result, expected)

    def test_with_columns_str_len(self, sample_df):
        result = (
            sample_df.lazy()
            .with_columns(col("name").str.len().alias("name_len"))
            .collect(use_physical_planner=False)
        )
        expected = sample_df.copy()
        expected["name_len"] = sample_df["name"].str.len()
        tm.assert_frame_equal(result, expected)

    def test_with_columns_str_strip(self, sample_df):
        result = (
            sample_df.lazy()
            .with_columns(col("notes").str.strip().alias("notes_stripped"))
            .collect(use_physical_planner=False)
        )
        expected = sample_df.copy()
        expected["notes_stripped"] = sample_df["notes"].str.strip()
        tm.assert_frame_equal(result, expected)

    def test_with_columns_str_replace(self, sample_df):
        result = (
            sample_df.lazy()
            .with_columns(
                col("email").str.replace("@.*", "@company.com").alias("new_email")
            )
            .collect(use_physical_planner=False)
        )
        expected = sample_df.copy()
        expected["new_email"] = sample_df["email"].str.replace(
            "@.*", "@company.com", regex=True
        )
        tm.assert_frame_equal(result, expected)

    def test_with_columns_str_slice(self, sample_df):
        result = (
            sample_df.lazy()
            .with_columns(col("name").str.slice(0, 3).alias("initials"))
            .collect(use_physical_planner=False)
        )
        expected = sample_df.copy()
        expected["initials"] = sample_df["name"].str.slice(start=0, stop=3)
        tm.assert_frame_equal(result, expected)

    def test_chained_string_ops(self, sample_df):
        """Test chaining multiple string operations."""
        result = (
            sample_df.lazy()
            .with_columns(col("notes").str.strip().str.upper().alias("clean_notes"))
            .collect(use_physical_planner=False)
        )
        expected = sample_df.copy()
        expected["clean_notes"] = sample_df["notes"].str.strip().str.upper()
        tm.assert_frame_equal(result, expected)

    def test_filter_and_transform_strings(self, sample_df):
        """Test filtering and transforming strings together."""
        result = (
            sample_df.lazy()
            .filter(col("email").str.endswith(".com"))
            .with_columns(col("name").str.lower().alias("name_lower"))
            .select("name", "email", "name_lower")
            .collect(use_physical_planner=False)
        )
        filtered = sample_df[sample_df["email"].str.endswith(".com")].reset_index(
            drop=True
        )
        expected = filtered.copy()
        expected["name_lower"] = filtered["name"].str.lower()
        expected = expected[["name", "email", "name_lower"]]
        tm.assert_frame_equal(result, expected)


class TestNullMethods:
    """Tests for is_null and is_not_null methods on Expr."""

    def test_is_null_ir(self):
        expr = col("a").is_null()
        assert isinstance(expr._ir, Call)
        assert expr._ir.function == "is_null"

    def test_is_not_null_ir(self):
        expr = col("a").is_not_null()
        assert isinstance(expr._ir, Call)
        assert expr._ir.function == "is_not_null"

    def test_filter_is_null(self):
        df = pd.DataFrame({"a": [1.0, None, 3.0, None, 5.0]})
        result = (
            df.lazy().filter(col("a").is_null()).collect(use_physical_planner=False)
        )
        expected = df[df["a"].isna()].reset_index(drop=True)
        tm.assert_frame_equal(result, expected)

    def test_filter_is_not_null(self):
        df = pd.DataFrame({"a": [1.0, None, 3.0, None, 5.0]})
        result = (
            df.lazy().filter(col("a").is_not_null()).collect(use_physical_planner=False)
        )
        expected = df[df["a"].notna()].reset_index(drop=True)
        tm.assert_frame_equal(result, expected)


class TestStringSplitMethods:
    """Tests for str.split and str.rsplit methods."""

    def test_str_split_ir(self):
        expr = col("s").str.split("_")
        assert isinstance(expr._ir, Call)
        assert expr._ir.function == "str_split"

    def test_str_rsplit_ir(self):
        expr = col("s").str.rsplit("_")
        assert isinstance(expr._ir, Call)
        assert expr._ir.function == "str_rsplit"

    def test_str_split_no_limit(self):
        """Test split without limit."""
        df = pd.DataFrame({"text": ["a_b_c_d", "e_f_g", "x"]})
        result = (
            df.lazy()
            .with_columns(col("text").str.split("_").alias("parts"))
            .collect(use_physical_planner=False)
        )
        expected = df.copy()
        expected["parts"] = df["text"].str.split("_")
        tm.assert_frame_equal(result, expected)

    def test_str_split_with_limit(self):
        """Test split with limit n=1."""
        df = pd.DataFrame({"text": ["a_b_c_d", "e_f_g", "x"]})
        result = (
            df.lazy()
            .with_columns(col("text").str.split("_", n=1).alias("parts"))
            .collect(use_physical_planner=False)
        )
        expected = df.copy()
        expected["parts"] = df["text"].str.split("_", n=1)
        tm.assert_frame_equal(result, expected)

    def test_str_rsplit_no_limit(self):
        """Test rsplit without limit (same as split)."""
        df = pd.DataFrame({"text": ["a_b_c_d", "e_f_g", "x"]})
        result = (
            df.lazy()
            .with_columns(col("text").str.rsplit("_").alias("parts"))
            .collect(use_physical_planner=False)
        )
        expected = df.copy()
        expected["parts"] = df["text"].str.rsplit("_")
        tm.assert_frame_equal(result, expected)

    def test_str_rsplit_with_limit(self):
        """Test rsplit with limit n=1 - splits from right."""
        df = pd.DataFrame({"text": ["a_b_c_d", "e_f_g", "x"]})
        result = (
            df.lazy()
            .with_columns(col("text").str.rsplit("_", n=1).alias("parts"))
            .collect(use_physical_planner=False)
        )
        expected = df.copy()
        expected["parts"] = df["text"].str.rsplit("_", n=1)
        # Verify rsplit behavior: "a_b_c_d" -> ["a_b_c", "d"] (split from right)
        assert result["parts"].iloc[0] == ["a_b_c", "d"]
        tm.assert_frame_equal(result, expected)

    @pytest.mark.parametrize("planned", [True, False])
    def test_str_rsplit_of_chunks(self, planned):
        """The rows of a column stored in two pieces, from the right too."""
        pa = pytest.importorskip("pyarrow")
        chunks = pa.chunked_array([["a_b_c", None], ["d_e_f_g", "x"]], pa.string())
        df = pd.DataFrame({"text": pd.arrays.ArrowExtensionArray(chunks)})
        result = (
            df.lazy()
            .select(col("text").str.rsplit("_", n=1).alias("parts"))
            .collect(use_physical_planner=planned)
        )
        parts = [p if p is pd.NA else list(p) for p in result["parts"]]
        assert parts == [["a_b", "c"], pd.NA, ["d_e_f", "g"], ["x"]]

    def test_str_rsplit_with_limit_n2(self):
        """Test rsplit with limit n=2."""
        df = pd.DataFrame({"text": ["a_b_c_d", "e_f_g", "x"]})
        result = (
            df.lazy()
            .with_columns(col("text").str.rsplit("_", n=2).alias("parts"))
            .collect(use_physical_planner=False)
        )
        expected = df.copy()
        expected["parts"] = df["text"].str.rsplit("_", n=2)
        # Verify rsplit behavior: "a_b_c_d" -> ["a_b", "c", "d"] (2 splits from right)
        assert result["parts"].iloc[0] == ["a_b", "c", "d"]
        tm.assert_frame_equal(result, expected)

    def test_str_rsplit_with_nulls(self):
        """Test rsplit handles null values correctly."""
        df = pd.DataFrame({"text": ["a_b_c", None, "x_y"]})
        result = (
            df.lazy()
            .with_columns(col("text").str.rsplit("_", n=1).alias("parts"))
            .collect(use_physical_planner=False)
        )
        expected = df.copy()
        expected["parts"] = df["text"].str.rsplit("_", n=1)
        # Check that null is preserved
        assert result["parts"].iloc[0] == ["a_b", "c"]
        assert pd.isna(result["parts"].iloc[1])
        assert result["parts"].iloc[2] == ["x", "y"]
        tm.assert_frame_equal(result, expected)

    def test_str_rsplit_multichar_pattern(self):
        """Test rsplit with multi-character pattern."""
        df = pd.DataFrame({"text": ["a::b::c::d", "e::f"]})
        result = (
            df.lazy()
            .with_columns(col("text").str.rsplit("::", n=1).alias("parts"))
            .collect(use_physical_planner=False)
        )
        expected = df.copy()
        expected["parts"] = df["text"].str.rsplit("::", n=1)
        # Verify: "a::b::c::d" -> ["a::b::c", "d"]
        assert result["parts"].iloc[0] == ["a::b::c", "d"]
        tm.assert_frame_equal(result, expected)


class TestStringKernelPandasParity:
    """Physical string kernels must match eager pandas across both the NumPy
    (object) and Arrow (string[pyarrow]) backends. Regressions for str_slice,
    str_get, str_match anchoring, and str_split n-handling."""

    DATA = ["hello", "hi", "abcde", "x"]

    @pytest.mark.parametrize("dtype", ["object", "string[pyarrow]"])
    @pytest.mark.parametrize(
        "exprfn,pdfn,label",
        [
            (lambda c: c.str.slice(2, 5), lambda s: s.str.slice(2, 5), "slice"),
            (lambda c: c.str.get(2), lambda s: s.str.get(2), "get_pos"),
            (lambda c: c.str.get(-1), lambda s: s.str.get(-1), "get_neg"),
            (lambda c: c.str.get(10), lambda s: s.str.get(10), "get_oob"),
            (lambda c: c.str.split("l"), lambda s: s.str.split("l"), "split_default"),
            (
                lambda c: c.str.split("l", n=1),
                lambda s: s.str.split("l", n=1),
                "split_n1",
            ),
            (lambda c: c.str.match("i"), lambda s: s.str.match("i"), "match_mid"),
            (lambda c: c.str.match("h"), lambda s: s.str.match("h"), "match_start"),
        ],
    )
    def test_physical_matches_pandas(self, dtype, exprfn, pdfn, label):
        df = pd.DataFrame({"s": pd.array(self.DATA, dtype=dtype)})
        phys = (
            df.lazy(exprfn(col("s")).alias("r"))
            .collect(use_physical_planner=True)["r"]
            .tolist()
        )
        want = pdfn(pd.Series(self.DATA, dtype=dtype)).tolist()
        assert str(phys) == str(want)

    @pytest.mark.parametrize("dtype", ["object", "string[pyarrow]"])
    def test_match_anchored_not_search(self, dtype):
        # The discriminating case: a pattern that appears mid-string only.
        data = ["abc", "bcd", "xab"]
        df = pd.DataFrame({"s": pd.array(data, dtype=dtype)})
        phys = (
            df.lazy(col("s").str.match("b").alias("r"))
            .collect(use_physical_planner=True)["r"]
            .tolist()
        )
        want = pd.Series(data).str.match("b").tolist()
        assert list(phys) == list(want) == [False, True, False]


class TestStrReverseRouting:
    """str_reverse is Arrow-only; NumPy(object) input must route to Arrow
    rather than a missing NumPy kernel (regression for the router)."""

    def test_str_reverse_numpy_object_input(self):
        import numpy as np

        df = pd.DataFrame({"s": np.array(["abc", "xy", ""], dtype=object)})
        out = df.lazy(col("s").str.reverse().alias("r")).collect(
            use_physical_planner=True
        )["r"]
        assert out.tolist() == ["cba", "yx", ""]


class TestStrFindOffsets:
    """str_find must return character offsets (not byte) and honour start/end,
    matching pandas in both backends (regression for the arrow byte-offset bug
    and the missing start/end kwargs)."""

    @pytest.mark.parametrize("dtype", ["object", "string[pyarrow]"])
    def test_find_non_ascii_char_offset(self, dtype):
        data = ["éabc", "abc", "aéb"]
        df = pd.DataFrame({"s": pd.array(data, dtype=dtype)})
        got = df.lazy(col("s").str.find("b").alias("r")).collect(
            use_physical_planner=True
        )["r"]
        assert got.tolist() == pd.Series(data).str.find("b").tolist()

    @pytest.mark.parametrize("dtype", ["object", "string[pyarrow]"])
    def test_find_with_start(self, dtype):
        data = ["abcabc", "aaa"]
        df = pd.DataFrame({"s": pd.array(data, dtype=dtype)})
        got = df.lazy(col("s").str.find("bc", 3).alias("r")).collect(
            use_physical_planner=True
        )["r"]
        assert got.tolist() == pd.Series(data).str.find("bc", 3).tolist()


@pytest.mark.parametrize(
    "kernel, args, kwargs",
    [
        ("str_lower", (), {}),
        ("str_upper", (), {}),
        ("str_len", (), {}),
        ("str_strip", (), {}),
        ("str_lstrip", (), {}),
        ("str_rstrip", (), {}),
        ("str_contains", ("b.*d",), {}),
        ("str_contains", ("bc",), {"regex": False}),
        ("str_startswith", (" a",), {}),
        ("str_endswith", ("d ",), {}),
        ("str_replace", ("b", "xx"), {}),
        ("str_slice", (), {"start": 1, "stop": 4}),
    ],
)
def test_string_kernels_split_by_rows_match_serial(monkeypatch, kernel, args, kwargs):
    # large inputs are split across threads inside the kernel; the pieces
    # must concatenate to exactly what one call gives, nulls included
    import pyarrow as pa

    from pandas.lazy.backends import dispatch_kernel
    from pandas.lazy.backends.arrow import core

    rng = np.random.default_rng(11)
    words = np.array([" aBcd ", "bcD", "", "xyz ", " abd", None], dtype=object)
    arr = pa.array(words[rng.integers(0, len(words), 10_007)], type=pa.large_string())
    serial = dispatch_kernel(kernel, "arrow", arr, *args, **kwargs)
    monkeypatch.setattr(core, "_PARALLEL_ELEMENTWISE_MIN_ROWS", 1000)
    split = dispatch_kernel(kernel, "arrow", arr, *args, **kwargs)
    as_list = lambda a: a.to_pylist()
    assert as_list(split) == as_list(serial)
    assert split.type == serial.type


@pytest.mark.parametrize("engine", [True, False])
@pytest.mark.parametrize("missing", [True, False])
@pytest.mark.parametrize(
    "dtype",
    [
        *("str", "string[python]", "string[pyarrow]", object, "category"),
        *("arrow string", "arrow large_string"),
    ],
)
def test_len_bytes(dtype, missing, engine):
    pa = pytest.importorskip("pyarrow")
    if isinstance(dtype, str) and dtype.startswith("arrow"):
        dtype = pd.ArrowDtype(getattr(pa, dtype.split()[1])())
    texts = ["a", "é€😀", "", None if missing else "z", "abc def"]
    frame = pd.DataFrame({"s": pd.Series(texts, dtype=dtype)})
    query = frame.lazy().select(
        col("s").str.len_bytes().alias("bytes"),
        col("s").str.len().alias("chars"),
        (col("s").str.len_bytes() > 2).alias("long"),
    )
    if engine:
        result = query.collect()
    else:
        result = query.collect(optimize=False, use_physical_planner=False)
    third = None if missing else 1
    assert [None if pd.isna(n) else n for n in result["bytes"]] == [1, 9, 0, third, 7]
    # (as ``len`` in every storage)
    assert result["bytes"].dtype == result["chars"].dtype == frame["s"].str.len().dtype
    assert result["long"].fillna(False).tolist() == [False, True, False, False, True]


def test_len_bytes_of_numbers():
    frame = pd.DataFrame({"s": [1, 2]})
    with pytest.raises(AttributeError, match="Can only use .str accessor"):
        frame.lazy().select(col("s").str.len_bytes().alias("n")).collect()
