"""``pandas.lazy.sql``: its arguments, its errors, and results written out here.

``test_sql_duckdb.py`` compares many more queries with DuckDB.
"""

import datetime
from decimal import Decimal
import re

import numpy as np
import pytest

import pandas as pd
import pandas._testing as tm
from pandas.lazy import (
    LazyDataFrame,
    SQLContext,
    SQLError,
    UnsupportedSQLError,
    col,
    scan,
    sql,
)
from pandas.lazy.optimize import Optimizer
from pandas.lazy.plan import (
    DataFrameSource,
    Join,
)

pytest.importorskip("pyarrow")
pytest.importorskip("sqlglot", minversion="30.41.0")
recursion = pytest.importorskip("pandas.lazy.sql_frontend.recursion")
may_miss = pytest.importorskip("pandas.lazy.sql_frontend.tables").may_miss

NUMPY = {"i": "int64", "f": "float64", "s": "str", "b": "bool"}
STORAGES = {
    "numpy": NUMPY,
    "masked": {"i": "Int64", "f": "Float64", "s": "string", "b": "boolean"},
    "arrow": {
        "i": "int64[pyarrow]",
        "f": "double[pyarrow]",
        "s": "string[pyarrow]",
        "b": "bool[pyarrow]",
    },
}


@pytest.fixture(params=STORAGES)
def df(request):
    frame = pd.DataFrame(
        {
            "i": [1, 2, 3, 4, 5],
            "f": [1.5, None, 2.5, None, -1.0],
            "s": ["a", "b", None, "b", None],
            "b": [True, False, True, False, True],
        }
    )
    return frame.astype(STORAGES[request.param])


def rows(query, *args, **kwargs):
    result = sql(query, *args, **kwargs).collect().astype(object)
    result = result.where(result.notna(), None)
    return [tuple(row) for row in result.itertuples(index=False)]


class TestArguments:
    def test_lazy_until_collect(self, df):
        query = sql("SELECT i FROM t WHERE i > 3", t=df)
        assert isinstance(query, LazyDataFrame)
        result = query.with_columns((col("i") * 2).alias("twice")).collect()
        assert result["twice"].tolist() == [8, 10]

    def test_tables_by_mapping_and_keyword(self, df):
        query = "SELECT a.i, b.i AS other FROM a JOIN b ON a.i = b.i + 3"
        assert rows(query, {"a": df}, b=df.lazy()) == [(4, 1), (5, 2)]

    def test_table_called_query(self, df):
        result = sql("SELECT count(*) AS n FROM query", query=df).collect()
        assert result["n"].tolist() == [5]

    def test_method_calls_the_frame_self(self, df):
        result = df.lazy().filter(col("i") > 1).sql("SELECT sum(i) AS n FROM self")
        assert result.collect()["n"].tolist() == [14]
        result = df.lazy().sql("SELECT u.x FROM self JOIN u ON i = x", u=_ints(4, 9))
        assert result.collect()["x"].tolist() == [4]

    def test_names_ignore_case_unless_quoted(self, df):
        assert rows("SELECT I FROM T WHERE i = 1", t=df) == [(1,)]
        with pytest.raises(SQLError, match="no table 'T'"):
            sql('SELECT i FROM "T"', t=df)

    def test_result_keeps_names_and_storage(self, df):
        result = sql("SELECT s, i AS n, i FROM t", t=df).collect()
        expected = pd.DataFrame({"s": df["s"], "n": df["i"], "i": df["i"]})
        tm.assert_frame_equal(result, expected)

    @pytest.mark.parametrize("ending", ["parquet", "csv"])
    def test_file_by_path(self, tmp_path, ending):
        path = tmp_path / f"data.{ending}"
        frame = pd.DataFrame({"a": [1, 2, 2], "x": [0.5, 1.0, 2.0]})
        getattr(frame, f"to_{ending}")(path, index=False)
        query = f"SELECT a, sum(x) AS x FROM '{path}' GROUP BY a ORDER BY a"
        assert rows(query) == [(1, 0.5), (2, 3.0)]

    def test_dialect(self):
        t = _ints(7)
        assert rows("SELECT x / 2 FROM t", t=t) == [(3.5,)]
        assert rows("SELECT x / 2 FROM t", t=t, dialect="postgres") == [(3,)]
        assert rows("SELECT `x` FROM t", t=t, dialect="bigquery") == [(7,)]

    def test_input_is_not_changed(self, df):
        before = df.copy()
        sql("SELECT i + 1 AS i, upper(s) AS s FROM t ORDER BY i DESC", t=df).collect()
        tm.assert_frame_equal(df, before)


def _ints(*values):
    return pd.DataFrame({"x": np.array(values, dtype="int64")})


class TestContext:
    def test_queries_share_tables(self, df):
        ctx = SQLContext({"a": df}, b=df.lazy())
        assert ctx.tables() == ["a", "b"]
        query = ctx.sql("SELECT a.i FROM a JOIN b ON a.i = b.i + 3 ORDER BY 1")
        assert isinstance(query, LazyDataFrame)
        assert query.collect()["i"].tolist() == [4, 5]
        assert ctx.sql("SELECT sum(i) AS n FROM B").collect()["n"].tolist() == [15]

    def test_register_and_unregister(self):
        ctx = SQLContext()
        assert ctx.tables() == []
        ctx.register("u", _ints(1))
        ctx.register("t", _ints(1, 2))
        ctx.register("t", _ints(5))
        assert ctx.tables() == ["t", "u"]
        assert ctx.sql("SELECT x FROM t").collect()["x"].tolist() == [5]
        ctx.unregister("t")
        assert ctx.tables() == ["u"]
        with pytest.raises(SQLError, match="no table 't'; the tables given are: 'u'"):
            ctx.sql("SELECT x FROM t")

    def test_query_as_table(self):
        ctx = SQLContext(t=_ints(1, 2, 3))
        ctx.register("large", ctx.sql("SELECT x FROM t WHERE x > 1"))
        ctx.register("t", ctx.sql("SELECT x + 10 AS x FROM large"))
        query = ctx.sql("SELECT x FROM t ORDER BY x")
        # (what was made from a table keeps it)
        ctx.register("large", _ints(0))
        ctx.unregister("t")
        assert query.collect()["x"].tolist() == [12, 13]

    def test_file_is_read_by_collect(self, tmp_path):
        path = tmp_path / "data.parquet"
        _ints(1, 2).to_parquet(path)
        ctx = SQLContext(t=scan(path))
        ctx.register("view", ctx.sql("SELECT sum(x) AS n FROM t"))
        query = ctx.sql("SELECT n FROM view")
        _ints(3, 4).to_parquet(path)
        assert query.collect()["n"].tolist() == [7]

    def test_dialect(self):
        ctx = SQLContext(t=_ints(7), dialect="postgres")
        assert ctx.sql("SELECT x / 2 AS h FROM t").collect()["h"].tolist() == [3]
        assert repr(ctx) == "SQLContext(tables=['t'], dialect='postgres')"

    def test_any_name(self):
        # (names that are parameters too)
        names = ["self", "dialect", "tables", "query", "name"]
        ctx = SQLContext({name: _ints(1) for name in names}, self=_ints(2))
        for name in names:
            found = ctx.sql(f'SELECT x FROM "{name}"').collect()["x"].tolist()
            assert found == [2 if name == "self" else 1]

    def test_mapping_is_not_changed(self):
        given = {"t": _ints(1)}
        ctx = SQLContext(given)
        ctx.register("u", _ints(2))
        ctx.unregister("t")
        assert list(given) == ["t"]

    def test_errors(self):
        with pytest.raises(TypeError, match="table 't' must be a DataFrame"):
            SQLContext(t=[1])
        ctx = SQLContext(t=_ints(1))
        with pytest.raises(TypeError, match="table 't' must be a DataFrame"):
            ctx.register("t", {"x": [1]})
        with pytest.raises(TypeError, match="must be a str, got int"):
            ctx.register(1, _ints(1))
        with pytest.raises(SQLError, match="no table 'T'; .* registered are: 't'"):
            ctx.unregister("T")
        assert ctx.sql("SELECT x FROM t").collect()["x"].tolist() == [1]


class TestErrors:
    @pytest.mark.parametrize(
        "query, message",
        [
            ("SELECT nothing FROM t", "nothing"),
            ("SELECT z.i FROM t", "z"),
            ("SELECT i FROM nowhere", "no table 'nowhere'"),
            ("SELECT i FROM t a JOIN t b ON a.i = b.i", "i"),
            ("SELECT i, sum(f) FROM t GROUP BY s", "GROUP BY"),
            ("SELECT i FROM t WHERE sum(i) > 1", "aggregate"),
            ("SELEC i FROM t", "SELEC i FROM t"),
            ("SELECT i FROM", "cannot read the query"),
            ("SELECT i FROM t; SELECT i FROM t", "one statement, got 2"),
            ("", "one statement, got 0"),
            ("SELECT i FROM t UNION SELECT i, f FROM t", "column"),
            ("SELECT s + 1 FROM t", "number"),
            ("SELECT i FROM t WHERE s LIKE 'a!' ESCAPE '!'", "ends in its ESCAPE"),
            ("SELECT i FROM t UNION SELECT s FROM t", "int and text"),
            ("SELECT i FROM t WHERE s > 1", "cannot compare"),
            (
                "SELECT i FROM t WHERE i = s",
                "cannot compare a column of int with one of text",
            ),
            ("SELECT DATE '1-01-01'", "not a time: '1-01-01'"),
            ("SELECT TIMESTAMP '10:00'", "not a time: '10:00'"),
            ("SELECT (SELECT i, f FROM t)", "has 2 columns"),
            ("SELECT sum(i) OVER (RANGE 1 PRECEDING) FROM t", "needs an ORDER BY"),
            ("SELECT i + INTERVAL (i) DAY FROM t", "needs a time, not int"),
            ("SELECT DATE '2020-01-01' + INTERVAL 1 DAY * s FROM t", "needs a number"),
            (
                "SELECT sum(i) OVER (ORDER BY i, f RANGE 1 PRECEDING) FROM t",
                "ORDER BY of one value",
            ),
            (
                "SELECT sum(i) OVER (ORDER BY i RANGE INTERVAL 1 DAY PRECEDING) FROM t",
                "must be a whole number",
            ),
            (
                "SELECT sum(i) OVER (ORDER BY i ROWS BETWEEN 1 FOLLOWING AND 1 "
                "PRECEDING) FROM t",
                "must start before it ends",
            ),
            (
                "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT 'a' FROM r) "
                "SELECT n FROM r",
                "column 'n' of 'r' is of kind int in the first part and text",
            ),
            (
                "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n, n FROM r) "
                "SELECT n FROM r",
                "have 1 and 2 columns",
            ),
            ("SELECT a.i FROM t a ASOF JOIN t b", "needs ON or USING"),
            (
                "SELECT a.i FROM t a ASOF JOIN t b ON a.i = b.i",
                "needs a condition such as a.time >= b.time",
            ),
            (
                "SELECT a.i FROM t a ASOF JOIN t b ON a.i > b.i AND a.f > b.f",
                "has one inequality",
            ),
            ("SELECT ln(0) FROM t", "the logarithm of 0"),
        ],
    )
    def test_not_valid(self, df, query, message):
        with pytest.raises(SQLError, match=re.escape(message)) as info:
            sql(query, t=df)
        assert not isinstance(info.value, UnsupportedSQLError)

    def test_series_from_the_end_of_a_month(self):
        t = pd.DataFrame({"d": pd.to_datetime(["2021-01-15", "2021-01-31"])})
        query = (
            "SELECT unnest(generate_series(d, DATE '2021-05-01', INTERVAL 1 MONTH)) "
            "FROM t"
        )
        assert len(sql(query, t=t[:1]).collect()) == 4
        with pytest.raises(SQLError, match="months from the end of a month"):
            sql(query, t=t).collect()

    @pytest.mark.parametrize(
        "query",
        [
            "CREATE TABLE x AS SELECT i FROM t",
            "INSERT INTO t VALUES (1, 2, 'a', true)",
            "DROP TABLE t",
            "WITH RECURSIVE r AS (SELECT i, n FROM r) SELECT n FROM r",
            "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n FROM r UNION ALL "
            "SELECT 3 FROM r) SELECT n FROM r",
            "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n FROM r LIMIT 3) "
            "SELECT n FROM r",
            "SELECT sum(DISTINCT i) OVER (ORDER BY i ROWS 1 PRECEDING) FROM t",
            "SELECT sum(i) OVER (ORDER BY i RANGE INTERVAL 1 MONTH - INTERVAL 1 DAY "
            "PRECEDING) FROM t",
            "SELECT rank(ORDER BY s) OVER (ORDER BY i) FROM t",
            "SELECT count(*) OVER (ORDER BY i GROUPS 1 PRECEDING) FROM t",
            "SELECT strftime(DATE '2020-01-01', '%j %U %q')",
            "SELECT i FROM t WHERE i IN ()",
            "SELECT i FROM t USING SAMPLE 10%",
            "SELECT no_such_function(i) FROM t",
            "SELECT TRY_CAST(s AS UBIGINT) FROM t",
            "SELECT a.i FROM t a ASOF RIGHT JOIN t b ON a.i > b.i",
            "SELECT INTERVAL (i) MONTH FROM t",
            "SELECT DATE '2020-01-01' + f * INTERVAL (i) DAY FROM t",
            "SELECT INTERVAL (s) FROM t",
            "SELECT DATE '2020-01-01' + CASE WHEN i > 1 THEN INTERVAL (i) MONTH ELSE "
            "INTERVAL (i) DAY END FROM t",
            "SELECT a.i FROM t a ASOF JOIN t b ON a.s > b.s",
            "SELECT a.i FROM t a ASOF JOIN t b ON a.i > b.i AND a.f <> b.f",
            "SELECT a.i FROM t a ASOF JOIN t b ON a.i + b.i > 3",
            "SELECT time_bucket(INTERVAL 1 MONTH, DATE '2020-01-05' + i) FROM t",
            "SELECT array_to_string(['a', s], '-') FROM t",
            "SELECT log(3, i) FROM t",
            "SELECT quantile_cont(i, 0.5) OVER (ORDER BY i) FROM t",
            "SELECT quantile_cont(i, 0.5 ORDER BY f) FROM t",
        ],
    )
    def test_not_supported(self, df, query):
        with pytest.raises(UnsupportedSQLError):
            sql(query, t=df)

    @pytest.mark.parametrize("storage", ["numpy", "numpy_nullable", "pyarrow"])
    @pytest.mark.parametrize(
        "number, target",
        [(300, "TINYINT"), (-1, "UTINYINT"), (1e10, "INTEGER"), (9.3e18, "BIGINT")],
    )
    def test_number_too_large_for_the_type(self, storage, number, target):
        t = pd.DataFrame({"x": [1, number]})
        if storage != "numpy":
            t = t.convert_dtypes(dtype_backend=storage)
        with pytest.raises(ValueError, match="bounds|range|truncated"):
            sql(f"SELECT x::{target} FROM t", t=t).collect()
        assert rows(f"SELECT TRY_CAST(x AS {target}) FROM t", t=t) == [(1,), (None,)]

    def test_length_in_bytes_of_a_dialect(self):
        t = pd.DataFrame({"s": ["né", None]})
        query = "SELECT length(s), char_length(s) FROM t"
        assert rows(query, t=t, dialect="mysql") == [(3, 2), (None, None)]
        assert rows(query, t=t) == [(2, 2), (None, None)]

    def test_unknown_dialect(self, df):
        with pytest.raises(SQLError, match="klingon"):
            sql("SELECT i FROM t", t=df, dialect="klingon")

    def test_table_of_another_type(self):
        with pytest.raises(TypeError, match="table 't' must be a DataFrame"):
            sql("SELECT 1", t=[1, 2])

    def test_subquery_of_many_rows_as_a_value(self, df):
        # known only when the query runs
        query = "SELECT i, (SELECT i FROM t WHERE i > {}) FROM t WHERE i < 2"
        assert rows(query.format(4), t=df) == [(1, 5)]
        assert rows(query.format(5), t=df) == [(1, None)]
        with pytest.raises(ValueError, match="more than one row from the subquery"):
            sql(query.format(3), t=df).collect()


class TestWindows:
    def test_by_value_of_whole_numbers_in_floats(self):
        # (NumPy keeps whole numbers with a missing one as floats)
        query = "SELECT sum(v) OVER (ORDER BY k RANGE 1 PRECEDING) AS s FROM t"
        t = pd.DataFrame({"k": [1, 2, None, 4], "v": [1, 2, 4, 8]})
        assert sorted(rows(query, t=t)) == [(1,), (3,), (4,), (8,)]
        t["k"] = [1.0, 1.5, None, 2.5]
        with pytest.raises(TypeError, match="cannot safely cast"):
            sql(query, t=t).collect()


class TestRecursion:
    QUERY = """
        WITH RECURSIVE r(n) AS (
            SELECT i FROM t UNION ALL SELECT n + 1 FROM r WHERE n < 6
        ) SELECT n FROM r
    """

    def test_runs_at_collect(self, df, monkeypatch):
        runs = []
        run = recursion.Recursion._run
        monkeypatch.setattr(
            recursion.Recursion, "_run", lambda self: runs.append(1) or run(self)
        )
        query = sql(self.QUERY, t=df).sort("n")
        assert "SourceWhenRun('r'" in query.explain()
        assert not runs
        assert len(query.collect()) == 20
        assert runs == [1]

    def test_reads_the_table_as_it_is(self):
        t = pd.DataFrame({"i": [5]})
        query = sql(self.QUERY, t=t)
        first_rows = query.limit(9)
        assert query.collect()["n"].tolist() == [5, 6]
        assert first_rows.collect()["n"].tolist() == [5, 6]
        t.loc[1] = [6]
        assert query.sort("n").collect()["n"].tolist() == [5, 6, 6]
        assert query.limit(9).collect()["n"].tolist() == [5, 6, 6]

    def test_type_without_missing_values(self, df):
        result = sql(self.QUERY, t=df).collect()
        assert result["n"].dtype == df["i"].dtype

    def test_reference_evaluator(self, df):
        query = sql(self.QUERY, t=df).sort("n")
        expected = query.collect()
        result = query.collect(use_physical_planner=False)
        tm.assert_frame_equal(result, expected)


class TestMissingValues:
    def test_unknown_condition_keeps_no_row(self, df):
        assert rows("SELECT i FROM t WHERE f > 0", t=df) == [(1,), (3,)]
        assert rows("SELECT i FROM t WHERE NOT f > 0", t=df) == [(5,)]
        assert rows("SELECT i FROM t WHERE f <> 1.5", t=df) == [(3,), (5,)]
        assert rows("SELECT i FROM t WHERE s <> 'a'", t=df) == [(2,), (4,)]
        assert rows("SELECT i FROM t WHERE s NOT IN ('a', NULL)", t=df) == []

    def test_condition_as_a_value(self, df):
        result = rows("SELECT f > 0, s = 'a', f > 0 OR i = 2 FROM t", t=df)
        assert result == [
            (True, True, True),
            (None, False, True),
            (True, None, True),
            (None, False, None),
            (False, None, False),
        ]

    def test_group_of_its_own(self, df):
        query = "SELECT s, count(*), sum(f) FROM t GROUP BY s ORDER BY s"
        assert rows(query, t=df) == [("a", 1, 1.5), ("b", 2, None), (None, 2, 1.5)]

    def test_matches_nothing_in_a_join(self, df):
        query = "SELECT a.i, b.i FROM t a {} JOIN t b ON a.s = b.s AND a.i <> b.i"
        assert sorted(rows(query.format(""), t=df)) == [(2, 4), (4, 2)]
        result = dict(rows(query.format("LEFT"), t=df))
        assert result == {1: None, 2: 4, 3: None, 4: 2, 5: None}

    def test_columns_of_two_storages(self):
        a = pd.DataFrame({"k": [1, 2], "x": pd.array(["a", None], dtype="string")})
        b = pd.DataFrame({"k": [1, 2], "y": pd.array(["b", "b"], dtype="str")})
        query = "SELECT a.k, x = y FROM a JOIN b ON a.k = b.k"
        assert rows(query, a=a, b=b) == [(1, False), (2, None)]
        assert rows(query + " WHERE x <> y", a=a, b=b) == [(1, False)]

    def test_not_in_subquery_with_null(self, df):
        query = "SELECT i FROM t WHERE i NOT IN (SELECT {} FROM u)"
        u = pd.DataFrame({"x": [1.0, None]})
        assert rows(query.format("x"), t=df, u=u) == []
        query += " AND i < 3"
        assert rows(query.format("coalesce(x, 5)"), t=df, u=u) == [(2,)]

    def test_no_rows(self, df):
        query = "SELECT count(*), sum(i), max(s) FROM t WHERE i > 9"
        assert rows(query, t=df) == [(0, None, None)]
        assert rows(query + " GROUP BY b", t=df) == []

    @pytest.mark.parametrize("n", [10, 5_000, 600_000])
    @pytest.mark.parametrize("dtype", ["float64", "M8[us]", "object", "Int64"])
    @pytest.mark.parametrize("at", [0, -1, None])
    def test_missing_value_anywhere(self, n, dtype, at):
        if n > 5_000 and dtype == "object":
            pytest.skip("the same path as fewer rows")
        x = pd.Series(np.arange(n)).astype(dtype)
        if at is not None:
            x.iloc[at] = None
        t = pd.DataFrame({"x": x})
        assert rows("SELECT count(*) - count(x) FROM t", t=t) == [
            (int(at is not None),)
        ]
        frame = sql("SELECT x FROM t", t=t)
        if dtype != "object":
            # (that one is cast to Int64)
            assert may_miss(frame._plan, "x", {}) is (at is not None)


class TestQueries:
    def test_clauses_together(self, df):
        query = """
            WITH big AS (SELECT *, i * 10 AS ten FROM t WHERE i > 1)
            SELECT b, sum(ten) AS total, count(DISTINCT s) AS texts
            FROM big
            GROUP BY b
            HAVING count(*) > 1
            ORDER BY total DESC
            LIMIT 1
        """
        assert rows(query, t=df) == [(True, 80, 0)]

    def test_subqueries(self, df):
        query = """
            SELECT i, (SELECT max(b.i) FROM t b WHERE b.s = a.s) AS last
            FROM t a
            WHERE EXISTS (SELECT 1 FROM t c WHERE c.s = a.s AND c.i <> a.i)
               OR a.i = (SELECT min(i) FROM t)
        """
        assert sorted(rows(query, t=df)) == [(1, 1), (2, 4), (4, 4)]

    def test_windows(self, df):
        query = """
            SELECT i, row_number() OVER (PARTITION BY b ORDER BY i DESC) AS n,
                   sum(i) OVER (ORDER BY i) AS running
            FROM t ORDER BY i
        """
        expected = [(1, 3, 1), (2, 2, 3), (3, 2, 6), (4, 1, 10), (5, 1, 15)]
        assert rows(query, t=df) == expected

    def test_whole_numbers_divide_toward_zero(self):
        query = "SELECT x // 2, x % 3, x // 0, -7 % x FROM t"
        assert rows(query, t=_ints(-7, 7)) == [(-3, -1, None, 0), (3, 1, None, 0)]

    def test_small_integers_do_not_wrap_around(self):
        t = pd.DataFrame({"x": np.array([100, 120], dtype="int8")})
        assert rows("SELECT x + x, sum(x) OVER () FROM t", t=t) == [
            (200, 220),
            (240, 220),
        ]

    @pytest.mark.parametrize("dtype", ["float32", "Float32", "float[pyarrow]"])
    def test_sums_of_float32_are_float64(self, dtype):
        t = pd.DataFrame({"x": [3e38, 3e38, -1.5], "g": [1, 1, 1]})
        t["x"] = t["x"].astype("float32").astype(dtype)
        total = 2 * float(np.float32(3e38))
        query = "SELECT sum(x), avg(x) FROM t"
        for more in ("", " GROUP BY g"):
            ((first, second),) = rows(query + more, t=t)
            assert (first, second * 3) == (total, pytest.approx(total))
        assert rows("SELECT sum(x) OVER () FROM t", t=t) == [(total,)] * 3

    def test_like_matches_newlines(self):
        t = pd.DataFrame({"s": ["a\nb", "ab", "b", "a.b\n", "a%b"]})
        query = r"SELECT s LIKE 'a%b', s LIKE 'a_b', s LIKE 'a!%b' ESCAPE '!' FROM t"
        assert rows(query, t=t) == [
            (True, True, False),
            (True, False, False),
            (False, False, False),
            (False, False, False),
            (True, True, True),
        ]

    def test_two_keys_that_are_one_column(self, df):
        query = "SELECT s, coalesce(s) AS x, count(*) FROM t GROUP BY 1, 2 ORDER BY 1"
        assert rows(query, t=df) == [("a", "a", 1), ("b", "b", 2), (None, None, 2)]

    def test_constant_null(self, df):
        query = "SELECT sum(NULL) OVER (), count(NULL) OVER (), abs(NULL) FROM t"
        assert rows(query, t=df) == [(None, 0, None)] * 5

    def test_same_table_twice_and_repeated_names(self, df):
        result = sql("SELECT a.i, b.i FROM t a JOIN t b ON a.i = b.i", t=df)
        assert result.collect().shape == (5, 2)


class TestPlans:
    @pytest.mark.parametrize("backend", ["numpy_nullable", "pyarrow", None])
    def test_nearest_row(self, backend):
        trades = pd.DataFrame(
            {
                "id": [1, 2, 3, 4],
                "ticker": ["x", "y", "x", None],
                "time": pd.to_datetime(
                    ["2020-01-02", "2020-01-01", "2020-01-05", "2020-01-05"]
                ),
            }
        )
        quotes = pd.DataFrame(
            {
                "ticker": ["x", "x", "y", None],
                "time": pd.to_datetime(
                    ["2020-01-04", None, "2020-01-03", "2020-01-01"]
                ),
                "price": [10, 20, 30, 40],
            }
        )
        if backend is not None:
            quotes = quotes.convert_dtypes(dtype_backend=backend)
        query = (
            "SELECT id, price FROM trades ASOF {} JOIN quotes USING (ticker, time) "
            "ORDER BY id"
        )
        matched = sql(query.format(""), trades=trades, quotes=quotes).collect()
        assert matched.astype("int64").to_numpy().tolist() == [[3, 10]]
        every = sql(query.format("LEFT"), trades=trades, quotes=quotes).collect()
        assert every["id"].tolist() == [1, 2, 3, 4]
        assert every["price"].isna().tolist() == [True, True, False, True]

    def test_joins_that_leave_fewer_rows_come_first(self):
        n = 60_000
        sales = _ints(*range(n)).assign(item=lambda t: t["x"] % 500, day=1)
        sales["day"] = sales["x"] % 90
        stock = pd.DataFrame({"item": np.arange(5000) % 500, "place": 1})
        days = pd.DataFrame({"day": np.arange(90), "month": np.arange(90) // 30})
        query = """
            SELECT count(*), sum(place) FROM sales
            JOIN stock ON sales.item = stock.item
            JOIN days ON sales.day = days.day
            WHERE month = 1
        """
        result = sql(query, sales=sales, stock=stock, days=days)
        node, joins = Optimizer().optimize(result._plan), []
        while node.children():
            if isinstance(node, Join):
                joins.append(node.on or node.left_on)
            node = node.children()[0]
        # (from the last to the first)
        assert joins == [("item",), ("day",)]
        kept = int((sales["day"] // 30 == 1).sum()) * 10
        assert rows(query, sales=sales, stock=stock, days=days) == [(kept, kept)]

    @pytest.mark.parametrize("function, times", [("avg", 3), ("stddev", 1)])
    def test_rollup_takes_groups_from_groups(self, function, times):
        t = pd.DataFrame({"a": [1, 1, 2], "b": [1, 2, 2], "x": [1.0, 2.0, None]})
        query = f"SELECT a, b, {function}(x) FROM t GROUP BY ROLLUP (a, b)"
        # below each of the three sets, but for a deviation, which needs the rows
        assert sql(query, t=t).explain().count("group_by=['a', 'b']") == times

    @pytest.mark.parametrize(
        "query, read",
        [
            ("SELECT X FROM t WHERE z > 1", "xz"),
            ("SELECT count(*) FROM t", "x"),
            ("SELECT sum(x) FROM t AS a JOIN (SELECT y FROM t) AS b USING (y)", "xy"),
            ("SELECT x FROM t ORDER BY (SELECT max(z) FROM t)", "xz"),
            # those that do not name what they read
            ("SELECT * FROM t WHERE x > 1", "xyz"),
            ("SELECT t.* FROM t WHERE x > 1", "xyz"),
            ("SELECT count(*) FROM (SELECT * FROM t)", "xyz"),
            ("SELECT t.x FROM t NATURAL JOIN u", "xyz"),
            ("SELECT b FROM t AS t (a, b)", "xyz"),
        ],
    )
    def test_only_named_columns_are_in_the_plan(self, query, read):
        t = pd.DataFrame({"x": [1, 2], "y": [3, 4], "z": [5, 6]})
        u = pd.DataFrame({"y": [4], "z": [6], "w": [1]})
        result = sql(query, t=t, u=u)
        sources, nodes = [], [result._plan]
        while nodes:
            node = nodes.pop()
            nodes += node.children()
            if isinstance(node, DataFrameSource) and node.df is t:
                sources.append(node)
        assert {name for node in sources for name in node.resolve_schema()} == set(read)
        result.collect()

    def test_error_names_all_columns(self):
        t = pd.DataFrame({"x": [1], "y": [2]})
        with pytest.raises(SQLError, match="no column z; there are: x, y"):
            sql("SELECT z FROM t", t=t)


class TestObjectColumns:
    def test_dates(self):
        days = [datetime.date(2020, 1, 31), None, datetime.date(2021, 5, 3)]
        t = pd.DataFrame({"d": days, "x": [1, 2, 3]})
        assert rows("SELECT x FROM t WHERE d > DATE '2020-06-01'", t=t) == [(3,)]
        assert rows("SELECT year(d) FROM t WHERE x < 3", t=t) == [(2020,), (None,)]

        query = "SELECT x, d + 1, max(d) OVER () - d FROM t WHERE d IS NOT NULL"
        assert rows(query, t=t) == [
            (1, pd.Timestamp("2020-02-01"), 458),
            (3, pd.Timestamp("2021-05-04"), 0),
        ]
        for query in (
            "SELECT max(d) - min(d) FROM t",
            "SELECT DISTINCT max(d) OVER () - (SELECT min(d) FROM t) FROM t",
            "SELECT max(a.d - b.d) FROM t a, t b",
        ):
            assert rows(query, t=t) == [(458,)]

    @pytest.mark.parametrize("backend", ["numpy", "pyarrow"])
    def test_lists_can_only_be_selected(self, backend):
        t = pd.DataFrame({"v": [[1, 2], None], "x": [1, 2]})
        if backend == "pyarrow":
            t = t.convert_dtypes(dtype_backend="pyarrow")
        assert sql("SELECT v FROM t WHERE x = 1", t=t).collect().shape == (1, 1)
        assert rows("SELECT count(v), count(*) FROM t", t=t) == [(1, 2)]
        for query in (
            "SELECT DISTINCT v FROM t",
            "SELECT max(v) FROM t",
            "SELECT count(DISTINCT v) FROM t",
            "SELECT max(v) OVER () FROM t",
            "SELECT count(*) FROM t GROUP BY v",
            "SELECT x FROM t ORDER BY v",
            "SELECT a.x FROM t a JOIN t b ON a.v = b.v",
        ):
            with pytest.raises(UnsupportedSQLError, match="lists or structs"):
                sql(query, t=t)

    def test_decimals(self):
        t = pd.DataFrame({"m": [Decimal("1.50"), None, Decimal("2.25")]})
        assert rows("SELECT sum(m), min(m) FROM t", t=t) == [(3.75, 1.5)]

    def test_booleans(self):
        t = pd.DataFrame({"b": [True, None, False], "x": [1, 2, 3]})
        assert rows("SELECT x FROM t WHERE NOT b", t=t) == [(3,)]
        assert rows("SELECT x FROM t WHERE b IS NULL", t=t) == [(2,)]


@pytest.mark.parametrize("limit", ["", " LIMIT 100"])
@pytest.mark.parametrize(
    "query",
    [
        "SELECT x, y, z FROM a, b, c WHERE a.k = b.k AND a.j = c.j ORDER BY x",
        "SELECT x, y, count(*) FROM a, b, c WHERE a.k = b.k AND a.j = c.j "
        "GROUP BY x, y ORDER BY x",
    ],
)
def test_rows_that_tie_run_once(query, limit, monkeypatch):
    # (a sort of lazy frames that finds ties below a join runs again in order)
    from pandas.lazy.engine import pipeline

    again = []
    keep_orders = pipeline._keep_orders
    monkeypatch.setattr(
        pipeline, "_keep_orders", lambda plan: (again.append(plan), keep_orders(plan))
    )
    rng = np.random.default_rng(0)
    a = pd.DataFrame(rng.integers(0, 50, (4000, 3)), columns=["k", "j", "x"])
    b = pd.DataFrame({"k": np.arange(50), "y": np.arange(50) % 7})
    c = pd.DataFrame({"j": np.arange(50), "z": np.arange(50) % 3})
    joined = a.merge(b, on="k").merge(c, on="j")
    expected = joined[["x", "y", "z"]]
    if "count" in query:
        expected = joined.groupby(["x", "y"], as_index=False).size()
    expected = sorted(expected.itertuples(index=False, name=None))

    result = rows(query + limit, a=a, b=b, c=c)
    assert not again
    keys = [row[0] for row in expected]
    assert [row[0] for row in result] == (keys[:100] if limit else keys)
    if limit:
        assert set(result) <= set(expected)
    else:
        assert sorted(result) == expected


@pytest.mark.parametrize(
    "query", ["SELECT i FROM t WHERE i > ?", "SELECT i FROM t WHERE i > $1"]
)
def test_parameters_are_refused(query):
    with pytest.raises(UnsupportedSQLError, match="takes no parameters"):
        sql(query, t=pd.DataFrame({"i": [1, 2]}))


@pytest.mark.parametrize("query", [None, 5, b"SELECT 1", ["SELECT 1"]])
def test_query_must_be_text(query):
    with pytest.raises(TypeError, match="the query must be a str"):
        sql(query, t=pd.DataFrame({"i": [1, 2]}))
