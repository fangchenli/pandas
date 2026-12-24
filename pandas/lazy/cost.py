"""
The engine cost model (M2, lazy_dev/docs/ENGINE_DESIGN.md).

One home for every execution-decision constant, each with its measured
provenance. Two tiers:

1. **Options** — ``compute.lazy.morsel_size``,
   ``compute.lazy.numexpr_min_elements`` and ``compute.lazy.join_reorder``
   (registered in ``pandas/core/config_init.py``); everything else the
   engine decides from storage and the constants below.
2. **Engine constants** below — gathered from their original scattered
   homes (parallel.py, physical.py, numpy/core.py, keycache.py), which
   now import from here. Calibration tunes this module, not scattered
   if-statements.

This module imports nothing from pandas.lazy (it is imported by kernel
modules during registry construction), so it is cycle-free by design.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Morsel execution (engine/parallel.py)
# ---------------------------------------------------------------------------
# Canonical range per Leis et al. 2014 (~100K) and DuckDB (122,880);
# measured flat above ~10K rows. Tunable via the
# ``compute.lazy.morsel_size`` option (None = use this default).
MORSEL_SIZE = 131_072

# Below this, partitioning overhead beats any parallel gain (measured
# June 2026: a 1M-row/score-3 numeric chain regressed 2x when allowed).
MIN_PARALLEL_ROWS = 2 * MORSEL_SIZE

# 4P+4E Apple Silicon measured ~5.5x at 8 threads on compute-bound
# kernels (spike_morsel_scaling.py); more threads add nothing.
MAX_WORKERS = 8


def get_morsel_size() -> int:
    """Morsel size: the ``compute.lazy.morsel_size`` option when set,
    else ``MORSEL_SIZE`` (which tests may monkeypatch on this module)."""
    try:
        import pandas as pd

        value = pd.get_option("compute.lazy.morsel_size")
    except (ImportError, KeyError, OSError):
        value = None
    if value is None:
        return MORSEL_SIZE
    return int(value)


# ---------------------------------------------------------------------------
# Parallel kernels (backends/numpy/core.py, physical.py)
# ---------------------------------------------------------------------------
# Below these, thread spawn + merge overhead exceeds the kernel win
# (calibrated on 4P+4E Apple Silicon, June 2026).
PARALLEL_TAKE_MIN_ROWS = 500_000

# From here on a radix argsort is faster than NumPy's stable one: 6-27 ns a row
# at 4,000 rows, by the bits the keys take, against 50 (4 cores, December 2026).
RADIX_MIN_ROWS = 4_000

# Arrow's table-level multi-key sort beats lexsort only at scale.
ARROW_MULTIKEY_SORT_MIN_ROWS = 1_000_000

# ---------------------------------------------------------------------------
# Key-encoding cache (backends/keycache.py)
# ---------------------------------------------------------------------------
# Dictionary-encoding a string key costs ~8 ms/M rows; acero's
# dictionary groupby saves ~5 ms/M per query. Below this, the bookkeeping
# isn't worth it (measured June 2026: 10M keys encode 84 ms, group 13 ms
# vs 67 ms raw).
MIN_ENCODE_ROWS = 1_000_000

# ---------------------------------------------------------------------------
# Planning for several workers (distributed/planner.py)
# ---------------------------------------------------------------------------
# Rows are estimated until the stage that returns them has run. A wrong
# estimate costs time, never a wrong result.
#
# A join input of at most this many rows is sent whole to every worker
# instead of repartitioning both inputs (about what fits Spark's 10 MB
# default for a narrow table).
BROADCAST_MAX_ROWS = 1_000_000

# A larger input is still sent whole when that moves fewer rows: when its copies
# for all partitions are fewer rows than the other input has. Every worker has
# to hold it, so at most this many times ``BROADCAST_MAX_ROWS``. On TPC-H q5 at
# SF-10, 2.3M orders go to 8 partitions instead of moving 60M lineitem rows.
BROADCAST_MAX_FACTOR = 10

# Partial results of at most this many rows are merged on one worker instead
# of being hashed across all of them.
MERGE_ON_ONE_MAX_ROWS = 100_000
