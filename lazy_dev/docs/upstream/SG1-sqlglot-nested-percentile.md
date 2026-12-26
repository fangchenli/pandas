# SG1: sqlglot swaps the arguments of a nested percentile twice

Found 2026-12-25 by the SQL export, which avoids it with a subquery
(`sql_writer/plans.py`, `_aggregate`). Still in 30.41.0 and on `main` (d6aef3e,
December 23, 2026). No report found (three searches, 2026-12-26). Nothing filed.

```python
import sqlglot

query = """SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY
  (SELECT PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY a) FROM t) + b) FROM t"""
print(sqlglot.transpile(query, read="postgres", write="duckdb")[0])
# SELECT QUANTILE_CONT((SELECT QUANTILE_CONT(a, a ORDER BY a) FROM t) + b, ...
```

DuckDB refuses it: `The "quantile" argument ... must be a constant expression`.

Cause: `DuckDBGenerator.withingroup_sql` moves the arguments of the function in the tree
itself. The order key of the outer percentile is written twice, so the inner one is
swapped twice. The fix works on a copy:

```diff
     def withingroup_sql(self, expression: exp.WithinGroup) -> str:
+        # The arguments of the function are moved below. A node can be generated more than
+        # once (e.g. in the order key of another percentile), so this needs a copy.
+        parent = expression.parent
+        expression = expression.copy()
+        expression.parent = parent
         func = expression.this
```

With a test in `tests/dialects/test_duckdb.py` that fails without it; sqlglot's own tests
pass (1,809; `test_sqlglotc.py` was not run, it needs a compiler setup).
