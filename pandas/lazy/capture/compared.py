"""What differs between a result of eager pandas and that of a query."""

from __future__ import annotations

from typing import Any

import numpy as np

import pandas as pd
from pandas import (
    DataFrame,
    Series,
)
from pandas.api.types import (
    is_bool_dtype,
    is_numeric_dtype,
)
from pandas.lazy.capture.rows import row_numbers

_CLOSE = 1e-9  # of a number, which another order of additions may round otherwise


def differences(eager: Any, made: Any, in_order: bool = True) -> list[str]:
    """Empty if they have the same rows. ``made`` is what the queries gave."""
    if isinstance(made, DataFrame):
        made = made.reset_index(drop=True)
        table = _as_table(eager, made)
        made = _without_unseen(table, made)
        return _of_tables(table, made, in_order)
    parts = eager.items() if isinstance(eager, dict) else enumerate(eager, 1)
    queries = made.values() if isinstance(made, dict) else made
    return [
        f"{name if isinstance(eager, dict) else f'result {name}'}: {text}"
        for (name, part), query in zip(parts, queries, strict=True)
        for text in differences(part, query, in_order)
    ]


def _as_table(eager: Any, made: DataFrame) -> DataFrame:
    """What ``capture`` says comes out for ``eager``: labels with a meaning as columns,
    a total as one row."""
    if isinstance(eager, Series):
        eager = eager.to_frame("value" if eager.name is None else eager.name)
    elif isinstance(eager, dict):
        eager = DataFrame({name: [value] for name, value in eager.items()})
    elif not isinstance(eager, DataFrame):
        eager = DataFrame({"value": [eager]})
    values = [Series(eager.iloc[:, i].array) for i in range(eager.shape[1])]
    names = [str(label) for label in eager.columns]
    if len(names) < made.shape[1] and not row_numbers(eager.index):
        index = eager.index
        labels = [index.get_level_values(i) for i in range(index.nlevels)]
        values = [*(Series(level.array) for level in labels), *values]
        given = [*made.columns[: len(labels)]]
        known = zip(index.names, given, strict=False)
        names = [*(there if n is None else str(n) for n, there in known), *names]
    out = pd.concat(values, axis=1) if values else DataFrame(index=eager.index)
    out.columns = names[: out.shape[1]]
    return out


def _without_unseen(eager: DataFrame, made: DataFrame) -> DataFrame:
    """Without the empty columns of values, as of a pivot, that the sample lacks."""
    extra = [name for name in made.columns if name not in eager.columns]
    empty = [n for n in extra if (made[n].isna() | made[n].isin([0])).all()]
    return made.drop(columns=empty) if len(empty) == len(extra) else made


def _of_tables(eager: DataFrame, made: DataFrame, in_order: bool) -> list[str]:
    if [*eager.columns] != [*made.columns]:
        return [f"columns {[*made.columns]}, and in pandas {[*eager.columns]}"]
    if len(eager) != len(made):
        return [f"{len(made)} rows, and in pandas {len(eager)}"]
    if not in_order:
        eager, made = _sorted(eager), _sorted(made)
    return _of_values(eager, made)


def _sorted(df: DataFrame) -> DataFrame:
    """By the text of the values, as numbers of few digits: they may be rounded."""
    keys = DataFrame({i: _as_key(df.iloc[:, i]) for i in range(df.shape[1])})
    order = keys.sort_values([*keys.columns], kind="stable").index
    return df.iloc[order].reset_index(drop=True)


def _as_key(values: Series) -> Series:
    numbers = _as_numbers(values)
    if numbers is None:
        return values.astype(object).where(values.notna(), None).map(str)
    return Series([f"{x:.6g}" for x in numbers])


def _of_values(eager: DataFrame, made: DataFrame) -> list[str]:
    out = []
    for i, name in enumerate(eager.columns):
        want, have = eager.iloc[:, i], made.iloc[:, i]
        differ = _differ(want, have)
        n = int(differ.sum())
        if n:
            at = int(np.argmax(differ))
            out.append(
                f"{name}: {n} of {len(differ)} values, such as {have.iloc[at]!r} in "
                f"row {at}, and in pandas {want.iloc[at]!r}"
            )
    return out


def _differ(want: Series, have: Series) -> np.ndarray:
    gone, missing = want.isna().to_numpy(bool), have.isna().to_numpy(bool)
    out = gone != missing
    a, b = _as_numbers(want), _as_numbers(have)
    there = ~gone & ~missing
    if a is not None and b is not None:
        with np.errstate(invalid="ignore"):
            far = ~(np.abs(a - b) <= _CLOSE * np.maximum(np.abs(a), np.abs(b)))
            far |= np.isinf(a) | np.isinf(b)
        return out | (there & far & (a != b))
    pairs = zip(want.astype(object), have.astype(object), there, strict=True)
    other = [both and not _equal(x, y) for x, y, both in pairs]
    return out | np.array(other, dtype=bool)


def _equal(a: Any, b: Any) -> bool:
    try:
        return bool(a == b) or str(a) == str(b)
    except (TypeError, ValueError):
        return str(a) == str(b)


def _as_numbers(values: Series) -> np.ndarray | None:
    """Also of Decimals, and of numbers in a column of objects."""
    if is_numeric_dtype(values.dtype) and not is_bool_dtype(values.dtype):
        return values.to_numpy(float, na_value=np.nan)
    if values.dtype != object:
        return None
    given = values.dropna()
    if not len(given) or any(isinstance(v, (str, bool, np.bool_)) for v in given):
        return None
    try:
        return values.map(float, na_action="ignore").to_numpy(float)
    except (TypeError, ValueError):
        return None
