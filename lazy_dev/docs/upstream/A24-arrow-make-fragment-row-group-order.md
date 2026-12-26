# A24: `ParquetFileFormat.make_fragment(row_groups=...)` loses their order

**Status:** recorded 2026-12-21 on pyarrow 27.0.0. No report found
(two searches, 2026-12-26). **Nothing filed.** Any outward action needs the human's go-ahead
(see README guardrails).

**Substrate:** pyarrow, `python/pyarrow/_dataset_parquet.pyx`.
**Surfaced by:** scanning some row groups of a file (`parquet_pieces.py`): the
rows of row groups 5 to 8 came back with group 8 first.

`make_fragment` builds its vector from `set(row_groups)`, so the order is that
of a Python set: `[5, 6, 7, 8]` becomes `[8, 5, 6, 7]`, while `[0, 1]` happens
to stay in order.

```python
import pyarrow as pa, pyarrow.dataset as ds, pyarrow.parquet as pq
from pyarrow import fs

pq.write_table(pa.table({"id": range(100)}), "t.parquet", row_group_size=10)
parquet, local = ds.ParquetFileFormat(), fs.LocalFileSystem()
made = parquet.make_fragment("t.parquet", local, row_groups=[7, 8])
print([g.id for g in made.row_groups])  # [8, 7]
made = parquet.make_fragment("t.parquet", local).subset(row_group_ids=[7, 8])
print([g.id for g in made.row_groups])  # [7, 8]
```

A pickled fragment is rebuilt through the same call: the second one above is
`[8, 7]` after `pickle.loads(pickle.dumps(made))`.

**Worked around** with `subset`, which keeps the order.
