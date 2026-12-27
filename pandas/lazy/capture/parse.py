"""Text to dates, numbers and parts of it, and times to text, by faster ways
than eager's.

Each function gives what eager pandas gives, or None where it is not sure to:
then eager does it, and raises its own error if there is one. They run when
they are called, because a text that cannot be read raises there.
"""

from __future__ import annotations

import re
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pandas._config import using_string_dtype

from pandas import (
    DataFrame,
    DatetimeIndex,
    NaT,
    PeriodIndex,
    Series,
    StringDtype,
    Timedelta,
    factorize,
    to_datetime,
)
from pandas.core.arrays._arrow_string_mixins import ArrowStringArrayMixin
from pandas.lazy.backends.arrow.regex_compat import python_rows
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
    """``values.dt.strftime(...)`` and the like: of each time once, or of each day if
    the text does not tell the hour."""
    if not isinstance(values.dtype, np.dtype) or values.dtype.kind != "M":
        return None

    def read(found: np.ndarray) -> Series:
        got = getattr(Series(DatetimeIndex(found.view(values.dtype))).dt, name)
        return got(*args, **kwargs) if callable(got) else got

    times = values.to_numpy()
    step = _step_of(*args, **kwargs) if name == "strftime" else "D"
    if step is None:
        return _of_each(values, times.view("int64"), read)
    first, last = values.min(), values.max()
    most = (last - first) // Timedelta(1, step) + 2 if first is not NaT else 1
    return _of_each(values, _floored(times, step), read, most)


_OF_DAYS = frozenset("YymdbBaAjUWGVuwF%")
_OF_HOURS = _OF_DAYS | set("HIp")


def _step_of(date_format: object = None) -> str | None:
    """How far times may differ and still have one text; None if by any step."""
    if not isinstance(date_format, str):
        return None
    codes = set(re.findall("%(.?)", date_format, flags=re.DOTALL))
    for step, known in (("D", _OF_DAYS), ("h", _OF_HOURS), ("m", _OF_HOURS | {"M"})):
        if codes <= known:
            return step
    return None


def _floored(times: np.ndarray, step: str) -> np.ndarray:
    """The start of the day, hour or minute of each time, as integers."""
    numbers = times.view("int64")
    unit = np.datetime_data(times.dtype)[0]
    length = np.array([1], dtype=f"m8[{step}]").astype(f"m8[{unit}]").view("int64")[0]
    if length == 0:  # the times are days
        return numbers
    out = numbers // length * length
    missing = np.isnat(times)
    if missing.any():
        out[missing] = numbers[missing]
    return out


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
    values: Series,
    numbers: np.ndarray,
    func: Callable[[np.ndarray], Series],
    most: int | None = None,
) -> Series | None:
    """``func`` of the values, called on each different one; they are given as
    integers. None if most of them are different; there are not over ``most``."""
    if len(numbers) == 0:
        return None
    if len(numbers) > 5_000 and (most is None or most > len(numbers) // 4):
        sample = numbers[:: max(1, len(numbers) // 1000)]
        if len(np.unique(sample)) > len(sample) // 2:
            return None
    codes, found = factorize(numbers)
    out = func(np.asarray(found)).array.take(codes)
    return Series(out, index=values.index, name=values.name, copy=False)


def text_of_array(values: Any) -> Any:
    """A long array of NumPy text, as ``np.select`` gives, as an array of pandas; other
    values as they are. Eager pandas reads each text as an object (2M: 130 ms, 20)."""
    if (
        not isinstance(values, np.ndarray)
        or values.dtype.kind != "U"
        or values.ndim != 1
        or len(values) < 5_000
        or not 0 < values.dtype.itemsize <= 4 * 64
        or not values.dtype.isnative
        or not using_string_dtype()
    ):
        return values
    n, width = len(values), values.dtype.itemsize // 4
    letters = np.ascontiguousarray(values).view(np.uint32).reshape(n, width)
    parts = 1 if on_engine_thread() else thread_count()
    cuts = [i * n // parts for i in range(parts + 1)]
    pieces = list(
        elementwise_pool().map(
            lambda i: _ascii_text(letters[cuts[i] : cuts[i + 1]]), range(parts)
        )
    )
    if any(piece is None for piece in pieces):
        return values
    dtype = StringDtype(na_value=np.nan)
    if dtype.storage != "pyarrow":
        return values
    return dtype.__from_arrow__(pa.chunked_array(pieces))


def _ascii_text(letters: np.ndarray) -> pa.Array | None:
    """Rows of code points as text; None if some are not ASCII."""
    if letters.size and letters.max() >= 128:
        return None
    is_letter = letters != 0
    lengths = is_letter.sum(axis=1)
    if letters.shape[1] > 1 and (is_letter[:, 1:] > is_letter[:, :-1]).any():
        return None  # a zero within a text
    offsets = np.zeros(len(letters) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    data = letters.astype(np.uint8)[is_letter]
    return pa.LargeStringArray.from_buffers(
        len(letters), pa.py_buffer(offsets), pa.py_buffer(data)
    )


class Pieces:
    """Text split at a separator."""

    def __init__(self, values: Series, lists: list[pa.Array]) -> None:
        self._values = values
        self._lists = lists

    @classmethod
    def of(
        cls, values: Series, pat: Any = None, *, n: Any = -1, regex: Any = None
    ) -> Pieces | None:
        """``values.str.split(pat, n=n)`` for a separator that is plain text."""
        text = _text_of(values)
        if (
            text is None
            or not isinstance(pat, str)
            or not pat
            or type(n) is not int
            # one character is taken as it is unless it is said to be a pattern
            or (
                (regex is True or (regex is None and len(pat) > 1))
                and any(letter in SPECIAL for letter in pat)
            )
        ):
            return None
        most = n if n > 0 else None
        return cls(
            values,
            _in_parts(text, lambda part: pc.split_pattern(part, pat, max_splits=most)),
        )

    def _column(self, make: Callable[[pa.Array], pa.Array], name: Any) -> Series:
        parts = list(elementwise_pool().map(make, self._lists))
        return _as_stored(pa.chunked_array(parts), self._values, name)

    def get(self, at: int) -> Series:
        def make(lists: pa.Array) -> pa.Array:
            offsets = lists.offsets.to_numpy()
            lengths = np.diff(offsets)
            place = offsets[:-1] + (at if at >= 0 else lengths + at)
            outside = lengths <= at if at >= 0 else lengths < -at
            if lists.null_count:
                outside |= np.asarray(lists.is_null())
            return lists.values.take(pa.array(place, mask=outside))

        return self._column(make, self._values.name)

    def frame(self) -> DataFrame | None:
        """``expand=True``."""
        width = max(
            int(np.diff(lists.offsets.to_numpy()).max(initial=0))
            for lists in self._lists
        )
        if not 0 < width <= _MAX_PIECES:
            return None
        return DataFrame({at: self.get(at) for at in range(width)}, copy=False)


SPECIAL = frozenset(".^$*+?{}[]\\|()")
# more columns than this are for eager pandas
_MAX_PIECES = 64


def _as_stored(text: pa.ChunkedArray, like: Series, name: Any) -> Series:
    """Text as a column stored as ``like`` is."""
    array: Any = like.array
    out = type(array)(text.cast(pa.large_string()), dtype=like.dtype)
    return Series(out, index=like.index, name=name, copy=False)


def groups_of(values: Series, pat: Any, flags: Any = 0) -> list[Series] | None:
    """The columns of ``values.str.extract(pat)``, named by their place."""
    text = _text_of(values)
    if text is None or not isinstance(pat, str) or flags != 0:
        return None
    named = _with_named_groups(pat)
    if named is None:
        return None
    pattern, names = named
    differ = python_rows(pat)
    if differ.whole:
        return None
    others = differ.mask(text) if differ.any_rows() else None  # for Python's re
    if others is not None and others.mean() > 0.5:
        return None
    try:
        parts = _in_parts(text, lambda part: pc.extract_regex(part, pattern))
    except pa.ArrowInvalid:
        return None
    fixed = None if others is None else values[others].str.extract(pat)
    out = []
    for at, name in enumerate(names):
        # a row without a match is missing, and so are its fields then
        column = _as_stored(
            pa.chunked_array([pc.struct_field(part, name) for part in parts]),
            values,
            at,
        )
        if fixed is not None:
            array: Any = column.array
            array[others] = fixed.iloc[:, at].array
        out.append(column)
    return out


def _with_named_groups(pat: str) -> tuple[str, list[str]] | None:
    """The pattern with a name for each group, as Arrow wants it.

    None if a group may take no part in a match: Arrow gives "" for it.
    """
    try:
        count = re.compile(pat).groups
        nodes = list(ArrowStringArrayMixin._re_parser().parse(pat))
    except re.error:
        return None
    always = 0  # groups that every match has
    while nodes:
        op, node = nodes.pop()
        if str(op) == "SUBPATTERN":
            always += node[0] is not None
            nodes.extend(node[-1])
    if not count or always != count:
        return None
    out: list[str] = []
    names: list[str] = []
    at, in_class = 0, False
    while at < len(pat):
        letter = pat[at]
        if letter == "\\":
            out.append(pat[at : at + 2])
            at += 2
            continue
        if in_class:
            in_class = letter != "]" or pat[at - 1] == "["
        elif letter == "[":
            in_class = True
        elif letter == "(" and not pat.startswith("(?:", at):
            names.append(f"g{len(names)}")
            name = re.match(r"\(\?P<\w+>", pat[at:])
            if name is None and pat.startswith("(?", at):
                return None
            out.append(f"(?P<{names[-1]}>")
            at += 1 if name is None else name.end()
            continue
        out.append(letter)
        at += 1
    return ("".join(out), names) if len(names) == count else None
