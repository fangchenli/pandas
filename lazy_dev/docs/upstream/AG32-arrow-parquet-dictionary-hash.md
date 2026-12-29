# AG32: Arrow hashes every text of a Parquet dictionary to hand on the codes

Found on 2026-12-28 (pyarrow 26.0.1) in ClickBench q34, a group-by of URLs read from a
file. Nothing was posted. `repro.py` is in `upstream-fixes/parquet-dictionary-hash` in the
project folder and needs only pyarrow.

With `read_dictionary`, the reader puts the values of each dictionary page into a
`DictionaryBuilder` (`BinaryMemoTable`), one by one, although a writer stores each value
once and the codes in the file could be handed on as they are.

| What is read, one thread, 4M rows, 4 row groups of about 630,000 texts | ms |
|---|---|
| as text | 470 |
| as dictionary | 472 |
| the same texts and codes, written as two plain columns | 137 |

ClickBench, 10M rows, four threads, as text and as dictionary: URL 217 and 431 ms, Title 396
and 530, Referer 258 and 452. In q34 the hash table takes about a quarter of the
processor time.

The reader needs the builder where a row group has several dictionaries' worth of data (a
dictionary page, then plain pages) or a batch spans row groups. For one row group with
dictionary pages only, the dictionary could be the array. How large that change is was not
looked at. Searched on 2026-12-28: no issue about it. arrow #43008 (closed), "Allow reading
dictionary without reading data via ByteArrayDictionaryRecordReader", is close.
