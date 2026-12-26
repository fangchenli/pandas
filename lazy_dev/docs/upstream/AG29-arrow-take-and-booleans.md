# AG29: Arrow takes a few rows of a column in chunks slowly, and hands over booleans one by one

Status: found December 26, 2026 with pyarrow 26.0.1, the same in 27.0.0. **Both are fixed
on branches of the user's Arrow fork, nothing is submitted.** Texts to submit:
project files, `upstream-fixes/`.

- Take is known: arrow #25822 is open and "needs champion"; #39565 was closed as not
  planned. #41700 tried it with kernels that read chunks, was slower for many indices,
  and was given up in 2026. In that discussion a reviewer proposed to choose by size.
- Booleans: no report found (three searches).

## The fixes

`perf-take-few-from-chunks` (C++): if the indices are few for the size of the values, group
them by chunk, take from each chunk with the kernel that exists, concatenate the small
results and restore the order. Fixed-width, text and dictionary columns; nested types
stay as they were, since a take from a slice of nested fixed-size lists is wrong in Arrow
(#56338). A 2.7 GB `string` column in three chunks, which raised "offset overflow",
takes 0.3 ms.

`perf-bool-to-numpy` (pyarrow): a byte of bits at a time, by a multiplication.

| 12M rows, ms | pyarrow 27.0.0 | with the fix |
|---|---:|---:|
| take 65,536 sorted rows, 10 chunks | 17.5 | 0.66 |
| the same, 96 chunks | 17.9 | 0.92 |
| 65,536 rows in random order, 96 chunks | 17.6 | 3.4 |
| booleans to NumPy | 10.6 | 1.3 |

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
