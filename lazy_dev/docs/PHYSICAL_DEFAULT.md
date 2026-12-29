# What runs on the engine, and what pandas does

`collect()` runs on the engine. For an operation without a kernel it calls eager pandas on
the same columns: the answer is right, only slower.

| To | Use |
|---|---|
| be told of each such call | `pd.set_option("compute.lazy.fallback_warnings", True)` (`LazyFallbackWarning`) |
| have it raise | `collect(strict=True)` |
| list them | `with conversion_ledger() as ledger:` from `pandas.lazy.backends.convert` |
| run the whole query with eager pandas | `collect(use_physical_planner=False)` |

The last one is the reference that the tests compare the engine with: `eval_plan.py` and
`eval.py`, one eager call per step.

## Handed to pandas

Checked on December 29, 2026 for NumPy, nullable and Arrow columns:

- `quantile` of a whole column, and `median` of a whole NumPy column.
- `diff` and `rolling_*` of a whole nullable or Arrow column.
- `cum_prod` over groups.
- `+` of two text columns.
- As-of joins, windows by time (`rolling("t", period="3h")`) and group-bys with a `ddof`
  other than 1 use pandas' own kernel by design, one function for both evaluators. They
  are not counted as handed over.

A frame with a categorical that Arrow cannot hold (intervals of `pd.cut`, periods, texts
mixed with numbers) runs whole on eager pandas.
