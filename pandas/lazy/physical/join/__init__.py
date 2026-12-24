"""
Joins: ``PhysicalHashJoin`` for two tables, ``PhysicalJoinChain`` for a chain of
inner joins.

Over whole tables in memory:

- ``hash_join`` -- the join of two tables, and which way it takes.
- ``chain`` -- a chain of inner joins as one operator.
- ``pairs`` -- which rows match, and those that do not.
- ``composite`` -- joined rows as row numbers of tables left in place.
- ``grace`` -- both tables split on disk, under a ``SpillConfig``.

Over batches, within a memory budget (lazy_dev/docs/LARGER_THAN_MEMORY.md):

- ``memory`` -- which tables are held and which stream, decided beforehand.
- ``stream`` -- a chain whose largest table streams through it.
- ``side`` -- a left, outer, semi or anti join whose tables stream.
- ``split`` -- the tables held do not fit: all are split by the key.
- ``ranges`` -- an outer join whose row order is seen, by ranges of its key.
"""
