# AG28: Arrow's group-by takes seconds for two float keys of few digits

Found 2026-12-26 (pyarrow 26.0.1) by random queries of the lazy engine.

```python
import numpy as np, pyarrow as pa

g = np.random.default_rng(1)
x, y = g.integers(-200, 200, (2, 50_000))
pa.table({"x": x * 0.5, "y": y * 0.5}).group_by(["x", "y"], use_threads=False).aggregate([])
# 42,856 groups: 1,267 ms; the same with x and y as int64: 4 ms
```

- The time grows with the square of the rows: 10,000 rows 67 ms, 30,000 rows 520 ms,
  100,000 rows 4,070 ms. One float key with 400 values: 63 ms for 100,000 rows (0.7 as
  the integers below).
- Floats such as 0.5 or 12.0 have only zeros in their lower 40 to 50 bits. The hash of a
  fixed-width key seems to keep them there (it multiplies and rotates), so that most
  keys share the bits that choose a slot. Random floats are fast (8.5 ms).
- With the bytes of each value reversed, as `int64`, 100,000 rows take 6 ms.

What the lazy engine does: `backends/arrow/groupby.floats_as_integers` reverses the
bytes before every group-by in Arrow and `integers_as_floats` puts them back.

Status: not looked up in Arrow's source; a quick search of the issues found no report.
Nothing filed.

2026-12-26: the same on pyarrow 27.0.0 (50,000 rows: 1,477 ms, as integers 3 ms); three
more searches found no report.
