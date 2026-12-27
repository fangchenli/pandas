"""
Distinct rows: ``PhysicalDistinct``.

- ``distinct`` -- the operator, over whole columns in memory.
- ``equality`` -- columns as numbers that are equal where the values are.

Over batches, within a memory budget (lazy_dev/docs/LARGER_THAN_MEMORY.md):

- ``stream`` -- takes the batches, and which of the ways below it takes.
- ``one_table`` -- one table of the keys of all rows kept.
- ``two_passes`` -- the input is read twice: first for the keys that repeat.
- ``seen_keys`` -- the table of keys seen, packed into one or two numbers.
"""
