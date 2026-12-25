# Lazy plans as SQL: a prototype

An experiment, not part of the engine. `exporter.py` writes a lazy plan as one
SQL query (`to_sql(ldf, {"orders": orders_df}, dialect="duckdb")`). It raises
`CannotExport` for what it does not know.

- `check_tpch.py DIR raw|optimized`: hand-written TPC-H plans, against DuckDB
- `check_tpcds.py DIR`: SQL to a plan and back, 99 TPC-DS queries
- `check_clickbench.py DIR`, `check_postgres.py DIR`
- `check_random.py FROM TO`, `check_order.py FROM TO`: random plans with missing
  values, and the order of rows
- `check_capture.py DIR`, `check_scripts.py`: what captured eager code runs
- `check_scalars.py DIR`: numbers that captured code computes, kept as subqueries
