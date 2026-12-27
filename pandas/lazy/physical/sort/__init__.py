"""
Sorts: ``PhysicalSort``, and ``PhysicalTopK`` for the first rows of one.

- ``order`` -- the rows in the order of the sort keys, or the first of them: the
  one rule all sorts of the engine follow.
- ``sort`` -- the operator.
- ``top_k`` -- the first rows of a sort that is not done.
- ``ties`` -- rows that tie in a sort whose input came in another order.

Over batches, within a memory budget (lazy_dev/docs/LARGER_THAN_MEMORY.md):

- ``stream`` -- sorted runs on disk, merged as a stream.
- ``ranges`` -- parts by ranges of the first key, each sorted alone.
"""
