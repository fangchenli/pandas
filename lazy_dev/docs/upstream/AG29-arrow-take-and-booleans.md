# AG29: Arrow takes a few rows of a column in chunks slowly, and hands over booleans one by one

Status: found December 26, 2026 with pyarrow 26.0.1. Not filed, and not yet looked up in
Arrow's issues.

## Take from chunks

`ChunkedArray.take` of 65,536 sorted rows out of 12M int64: 0.37 ms for one chunk, 20 ms
for 10 or 96 chunks. That is the time to join all chunks into one array first.
`read_parquet` gives a chunk for each row group, so a small take from a file's column
costs as much as a copy of it. Our kernel (`backends/arrow/chunks.take_numbers`) needs
0.5 ms.

## Booleans to NumPy

`BooleanArray.to_numpy(zero_copy_only=False)` of 12M rows: 11 ms, `np.unpackbits` of the
same bits 0.9 ms. `BoolWriter::TransferSingle` (`arrow_to_pandas.cc`) reads one bit at a
time.

```python
import time
import numpy as np
import pyarrow as pa

n = 12_000_000
values = np.arange(n)
rng = np.random.default_rng(0)
rows = pa.array(np.sort(rng.integers(0, n, 65_536)))
for chunks in (1, 10, 96):
    column = pa.chunked_array(np.array_split(values, chunks))
    start = time.perf_counter()
    column.take(rows)
    print(chunks, time.perf_counter() - start)

flags = pa.array(rng.random(n) < 0.5)
bits = np.frombuffer(flags.buffers()[1], np.uint8)
start = time.perf_counter()
flags.to_numpy(zero_copy_only=False)
print("to_numpy", time.perf_counter() - start)
start = time.perf_counter()
np.unpackbits(bits, bitorder="little")[:n].view(bool)
print("unpackbits", time.perf_counter() - start)
```
