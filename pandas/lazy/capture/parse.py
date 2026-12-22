"""Text to dates and numbers, and times to text, by faster ways than eager's.

Each function gives what eager pandas gives, or None where it is not sure to:
then eager does it, and raises its own error if there is one. They run when
they are called, because a text that cannot be read raises there.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc


from pandas import (
    DatetimeIndex,
    PeriodIndex,
    Series,
    StringDtype,
    factorize,
    to_datetime,
)

from pandas.lazy.threads import (
    elementwise_pool,
    on_engine_thread,
    thread_count,
)

from pandas.tseries.api import guess_datetime_format

if TYPE_CHECKING:
    from collections.abc import Callable

# fewer rows are not worth a thread
_MIN_ROWS_OF_A_PART = 50_000

_DATE = "%Y-%m-%d"
_TIME = "%H:%M:%S"


def _text_of(values: Series) -> pa.Array | None:
    """The text as one Arrow array, if it is stored as one."""
    dtype = values.dtype
    if not isinstance(dtype, StringDtype) or dtype.storage != "pyarrow":
        return None
    if dtype.na_value is not np.nan:
        return None
    array: Any = values.array
    text = array.__arrow_array__()
    if isinstance(text, pa.ChunkedArray):
        text = text.chunk(0) if text.num_chunks == 1 else text.combine_chunks()
    # no value, or none that tells the type
    return None if len(text) == text.null_count else text


def _in_parts(text: pa.Array, read: Callable[[pa.Array], Any]) -> list[Any]:
    """``read`` of slices of the text, side by side."""
    parts = min(thread_count(), len(text) // _MIN_ROWS_OF_A_PART)
    if parts < 2 or on_engine_thread():
        return [read(text)]
    size = -(-len(text) // parts)
    slices = [text.slice(i * size, size) for i in range(parts)]
    return list(elementwise_pool().map(read, slices))


def _cast(text: pa.Array, to: pa.DataType) -> pa.ChunkedArray | None:
    try:
        return pa.chunked_array(_in_parts(text, lambda part: pc.cast(part, to)), to)
    except pa.ArrowInvalid:
        return None


def _format_of(text: pa.Array) -> str | None:
    """How eager would read ISO dates, if they are all written in one way."""
    lengths = pc.min_max(pc.binary_length(text)).as_py()
    length = lengths["min"]
    if length != lengths["max"] or length not in (10, 19, *range(21, 27)):
        return None
    if length == 10:
        return _DATE
    first = text[pc.index(text.is_valid(), True).as_py()].as_py()
    marks = {10: first[10:11]}
    if length > 19:
        marks[19] = "."
    data = text.cast(pa.large_binary())
    if marks[10] not in ("T", " ") or not all(
        pc.all(pc.equal(pc.binary_slice(data, at, at + 1), mark.encode())).as_py()
        for at, mark in marks.items()
    ):
        return None
    return f"{_DATE}{marks[10]}{_TIME}{'.%f' if length > 19 else ''}"


def dates(values: Series, format: str | None = None) -> Series | None:
    """``pd.to_datetime`` of ISO dates that are all written in one way."""
    text = _text_of(values)
    if text is None:
        return None
    found = _format_of(text)
    if found is None or format not in (None, found):
        return None
    first = values[values.notna().argmax() :][:1]
    if format is None and guess_datetime_format(first.iloc[0]) != found:
        return None  # eager reads each date on its own then, and says so
    read = _cast(text, pa.timestamp("us"))
    if read is None or pc.min(pc.year(read)).as_py() < 1:
        return None
    sample = to_datetime(first, format=found)
    out = read.to_numpy().astype(sample.dtype, copy=False)
    return Series(out, values.index, name=values.name)


def numbers(values: Series, dtype: np.dtype) -> Series | None:
    """``values.astype(dtype)``, for float64 and int64."""
    text = _text_of(values)
    if text is None or dtype not in (np.float64, np.int64):
        return None
    if dtype == np.int64 and (
        text.null_count
        # Arrow reads "0x1f" too
        or any(_in_parts(text, lambda part: _has(part, "x")))
    ):
        return None
    read = _cast(text, pa.from_numpy_dtype(dtype))
    if read is None:
        return None
    out = read.to_numpy()
    return Series(out, values.index, name=values.name)


def _has(text: pa.Array, letter: str) -> bool:
    found = pc.match_substring(text, letter, ignore_case=True)
    return bool(pc.any(found).as_py())


def any_numbers(values: Series) -> Series | None:
    """``pd.to_numeric``: integers if all are, else floats."""
    text = _text_of(values)
    if text is None:
        return None
    if not text.null_count:
        whole = numbers(values, np.dtype("int64"))
        if whole is not None:
            return whole
    out = numbers(values, np.dtype("float64"))
    # "+1" is a whole number to eager, not to Arrow
    if out is None or _has(text, "+"):
        return None
    read = out.to_numpy()
    # eager reads whole numbers past int64 as uint64 and leaves larger ones, and
    # "nan" is no number to it
    if (
        np.nanmax(np.abs(read), initial=0) >= 2.0**63
        or np.isnan(read).sum() > text.null_count
    ):
        return None
    return out


def times_as_text(
    values: Series, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> Series | None:
    """``values.dt.strftime(...)`` and the like: of each time once."""
    if not isinstance(values.dtype, np.dtype) or values.dtype.kind != "M":
        return None
    return _of_each(
        values,
        values.to_numpy().view("int64"),
        lambda found: getattr(Series(DatetimeIndex(found.view(values.dtype))).dt, name)(
            *args, **kwargs
        ),
    )


def periods_as_text(values: Series) -> Series | None:
    """``values.astype(str)`` of periods: of each period once."""
    freq = getattr(values.dtype, "freq", None)
    if freq is None:
        return None
    periods: Any = values.array
    return _of_each(
        values,
        periods.asi8,
        lambda found: Series(PeriodIndex.from_ordinals(found, freq=freq)).astype(str),
    )


def _of_each(
    values: Series, numbers: np.ndarray, func: Callable[[np.ndarray], Series]
) -> Series | None:
    """``func`` of the values, called on each different one; they are given as
    integers. None if most of them are different."""
    if len(numbers) == 0:
        return None
    sample = numbers[:: max(1, len(numbers) // 1000)]
    if len(numbers) > 5_000 and len(np.unique(sample)) > len(sample) // 2:
        return None
    codes, found = factorize(numbers)
    out = func(np.asarray(found)).array.take(codes)
    return Series(out, index=values.index, name=values.name, copy=False)
