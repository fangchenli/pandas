# AG27: NumPy segfaults casting a long datetime64 array that overflows the new unit

Found 2026-12-23 (NumPy 2.5.3) while testing the lazy engine's hour / minute /
second kernel on extreme ticks; the lazy engine does not make this cast.

```python
import numpy as np

info = np.iinfo(np.int64)
t = np.concatenate([np.zeros(1000, dtype=np.int64), [info.min + 1]]).view("M8[s]")
try:
    t.astype("M8[D]")
except OverflowError:
    pass
print("ok")  # never reached: Segmentation fault
```

- With 100 or fewer values before the overflowing one, the same cast raises
  `OverflowError: Overflow when converting between datetime64 units`, as it should.
  From about 1,000 values it crashes the process (exit 139), with or without pandas
  imported. The crash looks like the error path of the buffered (chunked) cast.
- Every unit (`s`, `ms`, `us`, `ns`) to `D` crashes.

Status (2026-12-26): **fixed in NumPy 2.5.5, nothing to file.** 2.5.3 and 2.5.4 crash,
2.5.5 raises for every length tried (100 to 1,000,000 values). The likely fix is #33224
"BUG: acquire the GIL in nditer and ufunc error paths" (merged 2026-11-05; not read).
