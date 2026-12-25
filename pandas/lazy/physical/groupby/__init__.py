"""
The group-by: ``PhysicalHashAggregate`` and its ways to do it.

The operator, over whole columns in memory:

- ``aggregate`` -- the operator, and which of the ways below it takes.
- ``keys`` -- keys of any type as dense group ids.
- ``coded`` -- the aggregates of NumPy and Arrow columns over group ids.
- ``reduce`` -- sums, minima, distinct counts and so on over group ids.
- ``sorted_keys`` -- keys stored in order: their runs are the groups.
- ``acero`` -- Arrow columns in Arrow's own group-by.
- ``acero_batches`` -- the same for Arrow batches, each grouped by itself.
- ``gates`` -- from which sizes on these pay.

Over batches, within a memory budget (lazy_dev/docs/LARGER_THAN_MEMORY.md):

- ``stream`` -- takes the batches, and holds what is seen in one of these ways:
  - ``partials`` -- a partial table for each batch, or the rows as they are,
    split by a hash of the key when they get too large;
  - ``sorted_run`` -- the input comes in the order of its first key;
  - ``dense`` -- a place for each value of a whole-number key;
  - ``table`` -- one table of all groups.
- ``numbered`` -- text keys as whole numbers, for any of these ways.
- ``over_sort`` -- a group-by right above a sort that is not done.
"""
