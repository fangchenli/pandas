"""What to do about a line that has no plan, for the report of ``check``."""

from __future__ import annotations

import re

# by what the reason says, the first that fits
_BY_REASON = (
    (r"DataFrame\.pivot has", 'use pivot_table, with an aggregate such as "first"'),
    (r"\.sample has", "sample the tables before the function"),
    (r"validate=", "test the keys of the table on its own, outside the function"),
    (r"from outside the function|column_values|: use |use pandas\.|use column\.", ""),
    (r"^``(format|str)``|^len has no plan", "leave it out, or return the value"),
    (
        r"^``bool``",
        "do the same whatever the data, or pass the decision in as an argument",
    ),
    (
        r"^``(float|int|index|round|floor|ceil|trunc|complex)``",
        "keep the value as it is: it can be used in arithmetic and comparisons",
    ),
    (
        r"\.to_(csv|parquet|excel|json|pickle|sql|feather|html|markdown)\b",
        "return the table, and let the job write it, as with sink_parquet",
    ),
    (r"\.(plot|hist|boxplot)\b", "move the plot out of the function"),
    (
        r"to_numpy|\.values\b|needs the rows|\.tolist\b|``array``",
        "stay with columns of pandas",
    ),
    (r"^``(iter|len|getitem|contains)``", "use steps on whole columns, not a loop"),
    (
        r"function that reads the values of a group|function of the caller",
        'use named aggregates, such as "sum", "nunique" or "first"',
    ),
    (r"in a ``try``", "take the step out of the try, or test the values first"),
    (r"the function returns something of type", ""),
    (r"another one when it is planned", "decide by an argument of the function"),
)
_BY_CODE = (
    (r"^print\(|^display\(|\.info\(", "leave it out"),
    (r"^for .*(iterrows|itertuples|groupby)", "use steps on whole columns, not a loop"),
)


def advice_on(reason: str, code: str) -> str:
    """Empty if the reason says it, or if nothing general can be said."""
    for pattern, advice in _BY_CODE:
        if re.search(pattern, code.strip()):
            return advice
    for pattern, advice in _BY_REASON:
        if re.search(pattern, reason):
            return advice
    return ""
