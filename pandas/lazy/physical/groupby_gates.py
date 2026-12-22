"""Size gates of the group-by read by more than one of its modules (tests
lower them here: ``monkeypatch.setattr(groupby_gates, ...)``)."""

from __future__ import annotations

# Buckets of the partitioned (parallel) group-by and factorize: every group
# lands wholly in one bucket, each bucket runs on its own thread
# (lazy_dev/docs/PARALLEL_GROUPBY_SCOPE.md).
PARALLEL_GROUPBY_BUCKETS = 16
# rows from which a parallel factorize splits the keys into all
# ``PARALLEL_GROUPBY_BUCKETS`` buckets (fewer: one a thread)
BALANCED_BUCKETS_MIN_ROWS = 1_000_000
# Below this row count the partition + thread-spinup overhead outweighs the
# parallel speedup; the single Arrow group_by stays faster.
PARALLEL_GROUPBY_MIN_ROWS = 300_000
# Minimum sampled distinct-key ratio to go parallel: few groups => Arrow's
# single group_by is already fast and partitioning is pure overhead.
PARALLEL_GROUPBY_MIN_RATIO = 0.15
# rows from which the whole-column aggregates of several columns run side by side
GLOBAL_AGGREGATES_PARALLEL_ROWS = 100_000
# rows from which keys are factorized by hash buckets on the group-by pool
PARALLEL_FACTORIZE_MIN_ROWS = 100_000
# Direct-address group-by (one bounded int key, totals accumulated in a dense
# array indexed by ``key - min`` with np.bincount, lazy_dev/docs/Q18_DECOMP.md):
# the largest span of key values (span * 8 bytes ~ 1 GB at 128M).
DIRECT_ADDRESS_MAX_SPAN = 128_000_000
