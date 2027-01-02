# Checks of `LazyDataFrame.to_query` and of `capture` with it

What the method does is in [SQL_EXPORT.md](../docs/SQL_EXPORT.md). These scripts
need data or a server, so they are not tests:

- `check_tpch.py DIR`: the hand-written TPC-H plans, run by DuckDB
- `check_tpcds.py DIR`: the TPC-DS queries, from SQL to a plan and back
- `check_clickbench.py DIR`: the ClickBench plans, run by DuckDB
- `check_postgres.py tpch DIR` and `check_postgres.py random A B`: TPC-H and the
  random plans of the tests, run by PostgreSQL
- `check_eager.py tpch DIR` and `check_eager.py scripts`: TPC-H and the typical
  scripts as eager code, run by DuckDB
- `check_postgres.py eager DIR` and `check_postgres.py code A B`: TPC-H as eager
  code and the random programs of the tests, run by PostgreSQL

`NOT_NULL=data` makes the first three pass `not_null="data"`.
