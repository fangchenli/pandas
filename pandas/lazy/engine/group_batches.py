"""Whether a group-by or distinct over a Parquet file is faster batch by batch, judged
by rows of the file."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa

from pandas.lazy.backends.arrow.groupby import distinct_rows
from pandas.lazy.backends.ledger import copied_to_arrow
from pandas.lazy.backends.types import (
    is_text_type,
    n_rows,
)
from pandas.lazy.engine.batch_ops import (
    carried_codes,
    cheap,
    through,
)
from pandas.lazy.naming import extract_output_name
from pandas.lazy.physical import (
    ExecutionContext,
    PhysicalDistinct,
    PhysicalHashAggregate,
    PhysicalParquetScan,
)
from pandas.lazy.physical.base import SELECTION_COL
from pandas.lazy.physical.distinct.one_table import fits_one_table
from pandas.lazy.physical.gather import take_all_columns
from pandas.lazy.physical.groupby.keys import coded_by_runs
from pandas.lazy.physical.groupby.stream import (
    batches_per_key,
    table_key_words,
)

if TYPE_CHECKING:
    import pyarrow.dataset as ds

    from pandas.lazy.backends.types import ArrayDict
    from pandas.lazy.engine.graph import Pipeline


def few_groups(
    scan: PhysicalParquetScan, node: PhysicalHashAggregate | PhysicalDistinct
) -> bool:
    """Whether a group-by or distinct over a scan has few groups: then each batch
    shrinks to a small partial table, and reading and grouping batch by batch, on
    all cores at once, is faster than reading whole (TPC-H q1: 4 groups, 2.6 s
    against 4.7). With many groups the batches barely shrink, and the in-memory
    group-by over the whole input is faster (ClickBench q33: 1.2 s against 2.6).

    The groups in the file's first row group tell, or the size of its dictionaries that
    there are more. Where these are some more, so do
    the range of the key and whether other row groups have the same. A group-by
    without keys always has few."""
    if isinstance(node, PhysicalDistinct):
        keys = _compared(node)
        if scan.file_rows() < _DISTINCT_MIN_ROWS:
            return False
    else:
        keys = [extract_output_name(e) for e in node.group_by]
    if not keys:
        return True
    if _mostly_skipped(scan):
        return False
    many = scan.file_rows() >= _SOME_GROUPS_MIN_ROWS
    if many and len(keys) == 1 and isinstance(node, PhysicalHashAggregate):
        ends = scan.key_range(keys[0])
        if ends is not None and ends[1] - ends[0] < _SOME_VALUES:
            return True
    if scan.least_values(keys) > (_SOME_GROUPS if many else _FEW_GROUPS):
        return False
    sample = scan.group_sample(keys, _GROUP_SAMPLE_ROWS)
    if sample is None:
        # (such as for keys computed on the way)
        return False
    groups, rows = sample
    if groups.num_rows <= _FEW_GROUPS * rows:
        return True
    if not many:
        return False
    if groups.num_rows > _SOME_GROUPS * rows:
        return False
    for place in (1.0, 0.5):
        sample = scan.group_sample(keys, _GROUP_SAMPLE_ROWS // 4, place)
        if sample is None:
            return False
        others, rows = sample
        both = distinct_rows(pa.concat_tables([groups, others]))
        if both.num_rows - groups.num_rows > _FEW_GROUPS * rows:
            return False
    return True


def few_computed_groups(
    pipeline: Pipeline,
    scan: PhysicalParquetScan,
    node: PhysicalHashAggregate | PhysicalDistinct,
    ctx: ExecutionContext,
) -> bool:
    """``few_groups`` for a group-by whose keys are computed on the way, such as the
    year of a date: rows of the first row group tell."""
    keys = _compared(node)
    if (
        isinstance(node, PhysicalDistinct)
        or set(keys) <= set(scan.output_schema.names)
        or scan.file_rows() < _COMPUTED_GROUPS_MIN_ROWS
        or not all(map(cheap, pipeline.operators))
        or _mostly_skipped(scan)
    ):
        return False
    found = _sampled(pipeline, scan, scan.matching_groups()[:1], ctx)
    if found is None:
        return False
    sample = found[0]
    try:
        table = pa.table({key: copied_to_arrow(sample[key], "key") for key in keys})
        groups = distinct_rows(table)
    except (KeyError, TypeError, pa.ArrowException):
        return False
    return groups.num_rows <= _FEW_GROUPS * table.num_rows


def _mostly_skipped(scan: PhysicalParquetScan) -> bool:
    """Whether the limit or the predicate leaves few rows or row groups of the file:
    those are read whole sooner than a sample of them is judged."""
    if scan.limit is not None and scan.limit < _FEW_LEFT_ROWS:
        return True
    left = sum(rows for _, _, rows in scan.matching_groups())
    return left < min(scan.file_rows() * _FEW_LEFT, _FEW_LEFT_ROWS)


_FEW_LEFT = 0.25
_FEW_LEFT_ROWS = 1 << 22


# A group-by or distinct takes the batches of a Parquet scan too big to read
# whole (``MemoryBudget.too_big_to_read_whole``), and where its groups are few
# (``few_groups``): at most this share of a sample's rows.
_FEW_GROUPS = 0.01


# (up to this share, more samples tell, over files of so many rows)
_SOME_GROUPS = 0.25


_SOME_GROUPS_MIN_ROWS = 1 << 23


# (over fewer rows both ways take about as long where the keys are computed)
_COMPUTED_GROUPS_MIN_ROWS = 1 << 21


# (a whole-number key with so many values at most has few groups in any case)
_SOME_VALUES = 1 << 17


# So many rows for each combination of the keys are faster read whole, where the values
# serve as places. (TPC-DS q59, 77 for each day, store and flag: 580 against 960 ms)
_ROWS_PER_PLACE = 16


# (over fewer rows a distinct is done at once, in batches or not)
_DISTINCT_MIN_ROWS = 1 << 21


_GROUP_SAMPLE_ROWS = 1 << 16


def many_rows(
    pipeline: Pipeline,
    scan: PhysicalParquetScan,
    node: PhysicalHashAggregate | PhysicalDistinct,
    ctx: ExecutionContext,
) -> bool:
    """Whether so many rows of a scan reach a group-by or distinct that adding
    batches to one table is faster than reading whole, judged by a sample.

    A group-by needs keys and aggregates that the table takes (groupby/table.py).
    One whole-number key is faster read whole, where its values serve as places,
    and text sooner in batches, as the codes that the file stores, unless nearly
    every row has its own. Keys that come several times in a row are faster read
    whole too, and several numbers with few combinations (days and stores).
    """
    if (
        _one_key(node)
        or scan.limit is not None
        or not all(map(cheap, pipeline.operators))
        or scan.file_rows() < _least_rows(node)
    ):
        return False
    groups = scan.matching_groups()
    rows = sum(n for _, _, n in groups)
    if rows < _least_rows(node):
        return False
    # One row group is mostly enough to say no; a yes takes more of them
    spread = groups[:: max(len(groups) // _SAMPLED_ROW_GROUPS, 1)]
    samples = []
    words = 1
    for some in (groups[:1], spread[1 : _SAMPLED_ROW_GROUPS + 1]):
        if not some:
            continue
        found = _sampled(pipeline, scan, some, ctx)
        if found is None:
            return False
        sample, share = found
        if share * rows < _least_rows(node):
            return False
        if isinstance(node, PhysicalDistinct):
            coded = carried_codes(pipeline, scan, ctx).keys()
            if not fits_one_table(sample, _compared(node), coded):
                return False
        else:
            needed = table_key_words(node, sample)
            if not needed:
                return False
            words = max(words, needed)
        samples.append(sample)
    keys = _compared(node)
    if isinstance(node, PhysicalHashAggregate) and all(
        coded_by_runs([sample[k] for k in keys], rows) for sample in samples
    ):
        return False
    if (
        isinstance(node, PhysicalHashAggregate)
        and _combinations(samples, keys) * _ROWS_PER_PLACE <= share * rows
    ):
        return False
    if words == 1:
        return True
    return len(samples) == 2 and (
        batches_per_key(samples[0], samples[1], keys, share * rows)
        >= _LEAST_BATCHES_PER_KEY
    )


def _combinations(samples: list[ArrayDict], keys: list[str]) -> float:
    """The places that a table by the values of all ``keys`` has, by the ranges of these
    in ``samples``; infinite if one is no number."""
    places = 1.0
    for key in keys:
        columns = [np.asarray(sample[key]) for sample in samples]
        if any(column.dtype.kind not in "iufb" for column in columns):
            return math.inf
        found = np.concatenate(columns).astype("float64")
        found = found[np.isfinite(found)]
        # (and one for missing values)
        places *= found.max() - found.min() + 2 if len(found) else 1
    return places


def _sampled(
    pipeline: Pipeline,
    scan: PhysicalParquetScan,
    groups: list[tuple[ds.ParquetFileFragment, int, int]],
    ctx: ExecutionContext,
) -> tuple[ArrayDict, float] | None:
    """Rows of the row groups ``groups`` as they reach the sink of ``pipeline``, and
    the share of the scan's rows that do."""
    found = scan.sample_rows(groups, _GROUP_SAMPLE_ROWS // _SAMPLED_ROW_GROUPS)
    if found is None:
        return None
    sample, n_read = found
    sub = ctx.clone_for_subplan()
    batch = next(through(pipeline.operators, iter([sample]), sub))
    selection = batch.get(SELECTION_COL)
    if selection is not None:
        batch = take_all_columns(batch, np.flatnonzero(selection))
    return batch, n_rows(batch) / n_read


def _one_key(node: PhysicalHashAggregate | PhysicalDistinct) -> bool:
    """Whether ``node`` has one key, and that is no text, for a distinct a whole
    number."""
    names = _compared(node)
    if len(names) > 1 or any(_are_text(node)):
        return False
    if isinstance(node, PhysicalHashAggregate):
        return True
    dtype = node.output_schema.fields[names[0]].numpy_dtype
    return dtype is not None and dtype.kind in "iu"


def _are_text(node: PhysicalHashAggregate | PhysicalDistinct) -> list[bool]:
    """Which of the keys are text."""
    fields = node.output_schema.fields
    return [
        name in fields and is_text_type(fields[name].arrow_type)
        for name in _compared(node)
    ]


def _least_rows(node: PhysicalHashAggregate | PhysicalDistinct) -> int:
    """From how many rows on batches are faster."""
    if not all(_are_text(node)):
        return _TABLE_MIN_ROWS
    if isinstance(node, PhysicalDistinct):
        return _DISTINCT_MIN_ROWS
    return _TEXT_GROUPS_MIN_ROWS


def _compared(node: PhysicalHashAggregate | PhysicalDistinct) -> list[str]:
    if isinstance(node, PhysicalHashAggregate):
        return [extract_output_name(e) for e in node.group_by]
    return list(node.subset or node.output_schema.names)


# (at 12M rows both ways took as long, at 24M batches 0.5 to 0.9 of the time)
_TABLE_MIN_ROWS = 1 << 24


# (at 5M rows a little slower than whole, at 20M 0.3 to 0.95 of the time)
_TEXT_GROUPS_MIN_ROWS = 1 << 23


_SAMPLED_ROW_GROUPS = 4


# Where the table's keys have two words
_LEAST_BATCHES_PER_KEY = 1.5
