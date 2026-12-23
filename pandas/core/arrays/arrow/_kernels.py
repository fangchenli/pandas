"""
Operations on pyarrow arrays that pyarrow.compute does not offer directly.

The functions take and return pyarrow data, so that the array classes can share them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pandas.compat import HAS_PYARROW

if HAS_PYARROW:
    import pyarrow.compute as pc

if TYPE_CHECKING:
    import pyarrow as pa

_REGEX_SPECIAL = frozenset(r"\.^$*+?{}[]|()")

# Average bytes per string up to which searching for plain text was measured to be
# faster than the regex kernel even if nothing matches. The plain search is slower to
# pass over text without a match, but much faster per match.
_SHORT_TEXT = 24


def _is_short_text(values: pa.Array | pa.ChunkedArray) -> bool:
    n_bytes = pc.sum(pc.binary_length(values), min_count=0).as_py()
    return n_bytes <= _SHORT_TEXT * (len(values) - values.null_count)


def count_regex(
    values: pa.Array | pa.ChunkedArray, pat: str, *, ignore_case: bool = False
) -> pa.Array | pa.ChunkedArray:
    """
    Count the non-overlapping matches of a regular expression in each string.
    """
    if (
        not ignore_case
        and isinstance(pat, str)
        and pat != ""
        and _REGEX_SPECIAL.isdisjoint(pat)
        and _is_short_text(values)
    ):
        return pc.count_substring(values, pat)
    return pc.count_substring_regex(values, pat, ignore_case=ignore_case)
