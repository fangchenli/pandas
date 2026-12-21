"""
Arrow additional String kernel implementations.

This module contains additional string operations beyond the core.
"""

import re
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from pandas.lazy.backends import KernelUnavailable, register_kernel
from pandas.lazy.backends.arrow.core import _regex_semantics
from pandas.lazy.backends.arrow.regex_compat import answer_in_python
from pandas.lazy.backends.types import PyArrowArray

# Additional String Functions
# =============================================================================


@register_kernel("str_split", "arrow")
def arrow_str_split(
    arr: PyArrowArray, pattern: str = " ", n: int = -1, regex: bool = False
) -> PyArrowArray:
    """
    Split strings by pattern.

    Parameters
    ----------
    arr : PyArrowArray
        Input string array.
    pattern : str, default " "
        String or regex pattern to split on.
    n : int, default -1
        Maximum number of splits. -1 means no limit.
    regex : bool, default False
        Whether to treat pattern as regex.

    Returns
    -------
    PyArrowArray
        List array of split strings.
    """
    # pandas treats n <= 0 (and None) as unlimited; only n > 0 caps the splits.
    max_splits = n if n > 0 else None
    if regex:
        return pc.split_pattern_regex(arr, pattern=pattern, max_splits=max_splits)
    return pc.split_pattern(arr, pattern=pattern, max_splits=max_splits)


@register_kernel("str_rsplit", "arrow")
def arrow_str_rsplit(
    arr: PyArrowArray, pattern: str = " ", n: int = -1
) -> PyArrowArray:
    """
    Split strings by pattern from the right.

    Parameters
    ----------
    arr : PyArrowArray
        Input string array.
    pattern : str, default " "
        String pattern to split on.
    n : int, default -1
        Maximum number of splits. -1 means no limit.

    Returns
    -------
    PyArrowArray
        List array of split strings.

    Notes
    -----
    PyArrow doesn't have native rsplit. When n >= 0 (limited splits), this
    implements rsplit via: reverse strings -> reverse pattern -> split ->
    reverse each element -> reverse list order.
    """
    # No limit (n <= 0): rsplit produces the same result as split.
    if n <= 0:
        return pc.split_pattern(arr, pattern=pattern, max_splits=None)

    # For limited splits, implement rsplit via reverse-split-reverse
    # 1. Reverse each string
    reversed_strings = pc.utf8_reverse(arr)

    # 2. Reverse the pattern
    reversed_pattern = pattern[::-1]

    # 3. Split with reversed pattern
    split_result = pc.split_pattern(
        reversed_strings, pattern=reversed_pattern, max_splits=n
    )

    # 4. Reverse each element in each list and reverse list order
    # Get the offsets and values from the list array
    offsets = split_result.offsets.to_pylist()
    flat_values = split_result.values

    # Reverse each string element
    reversed_elements = pc.utf8_reverse(flat_values)

    # Track null positions
    null_mask = pc.is_null(arr)

    # Rebuild lists with reversed order, preserving nulls
    result_lists: list[Any] = []
    for i in range(len(offsets) - 1):
        if null_mask[i].as_py():
            result_lists.append(None)
        else:
            start, end = offsets[i], offsets[i + 1]
            # Get elements and reverse their order
            elements = reversed_elements.slice(start, end - start).to_pylist()
            result_lists.append(elements[::-1])

    return pa.array(result_lists)


@register_kernel("str_repeat", "arrow")
def arrow_str_repeat(arr: PyArrowArray, repeats: int) -> PyArrowArray:
    """
    Repeat strings a specified number of times.

    Parameters
    ----------
    arr : PyArrowArray
        Input string array.
    repeats : int
        Number of times to repeat each string.

    Returns
    -------
    PyArrowArray
        Array with repeated strings.
    """
    return pc.binary_repeat(arr, repeats)


@register_kernel("str_get", "arrow")
def arrow_str_get(arr: PyArrowArray, index: int) -> PyArrowArray:
    """
    Extract character at specified position.

    Parameters
    ----------
    arr : PyArrowArray
        Input string array.
    index : int
        Position of character to extract (supports negative indexing).

    Returns
    -------
    PyArrowArray
        Array of single characters.
    """
    # utf8_slice_codeunits' third arg is the stop index, so the one-character
    # slice at ``index`` is [index, index + 1). ``index + 1 == 0`` (index == -1)
    # means "to the end", which is expressed by omitting stop.
    stop = index + 1
    if stop == 0:
        sliced = pc.utf8_slice_codeunits(arr, index)
    else:
        sliced = pc.utf8_slice_codeunits(arr, index, stop)
    # Out-of-range positions (and empty/null sources) yield "" from Arrow, but
    # pandas .str.get returns NaN there; null them so the two agree.
    return pc.if_else(pc.equal(sliced, ""), pa.scalar(None, type=sliced.type), sliced)


@register_kernel("str_ljust", "arrow")
def arrow_str_ljust(arr: PyArrowArray, width: int, fillchar: str = " ") -> PyArrowArray:
    """Left-justify strings in a field of given width."""
    return pc.utf8_rpad(arr, width, padding=fillchar)


@register_kernel("str_rjust", "arrow")
def arrow_str_rjust(arr: PyArrowArray, width: int, fillchar: str = " ") -> PyArrowArray:
    """Right-justify strings in a field of given width."""
    return pc.utf8_lpad(arr, width, padding=fillchar)


@register_kernel("str_normalize", "arrow")
def arrow_str_normalize(arr: PyArrowArray, form: str = "NFC") -> PyArrowArray:
    """
    Normalize Unicode strings.

    Parameters
    ----------
    arr : PyArrowArray
        Input string array.
    form : str, default "NFC"
        Unicode normalization form: "NFC", "NFKC", "NFD", or "NFKD".

    Returns
    -------
    PyArrowArray
        Normalized string array.
    """
    return pc.utf8_normalize(arr, form=form)


@register_kernel("str_capitalize", "arrow")
def arrow_str_capitalize(arr: PyArrowArray) -> PyArrowArray:
    """Capitalize strings (first char uppercase, rest lowercase)."""
    return pc.utf8_capitalize(arr)


@register_kernel("str_title", "arrow")
def arrow_str_title(arr: PyArrowArray) -> PyArrowArray:
    """Title-case strings (first char of each word uppercase)."""
    return pc.utf8_title(arr)


@register_kernel("str_swapcase", "arrow")
def arrow_str_swapcase(arr: PyArrowArray) -> PyArrowArray:
    """Swap case of strings (upper to lower, lower to upper)."""
    return pc.utf8_swapcase(arr)


@register_kernel("str_reverse", "arrow")
def arrow_str_reverse(arr: PyArrowArray) -> PyArrowArray:
    """Reverse strings."""
    return pc.utf8_reverse(arr)


@register_kernel("str_is_alnum", "arrow")
def arrow_str_is_alnum(arr: PyArrowArray) -> PyArrowArray:
    """Check if strings contain only alphanumeric characters."""
    return pc.utf8_is_alnum(arr)


@register_kernel("str_is_alpha", "arrow")
def arrow_str_is_alpha(arr: PyArrowArray) -> PyArrowArray:
    """Check if strings contain only alphabetic characters."""
    return pc.utf8_is_alpha(arr)


@register_kernel("str_is_decimal", "arrow")
def arrow_str_is_decimal(arr: PyArrowArray) -> PyArrowArray:
    """Check if strings contain only decimal characters."""
    return pc.utf8_is_decimal(arr)


@register_kernel("str_is_digit", "arrow")
def arrow_str_is_digit(arr: PyArrowArray) -> PyArrowArray:
    """Check if strings contain only digit characters."""
    return pc.utf8_is_digit(arr)


@register_kernel("str_is_lower", "arrow")
def arrow_str_is_lower(arr: PyArrowArray) -> PyArrowArray:
    """Check if strings are all lowercase."""
    return pc.utf8_is_lower(arr)


@register_kernel("str_is_upper", "arrow")
def arrow_str_is_upper(arr: PyArrowArray) -> PyArrowArray:
    """Check if strings are all uppercase."""
    return pc.utf8_is_upper(arr)


@register_kernel("str_is_numeric", "arrow")
def arrow_str_is_numeric(arr: PyArrowArray) -> PyArrowArray:
    """Check if strings contain only numeric characters."""
    return pc.utf8_is_numeric(arr)


@register_kernel("str_is_space", "arrow")
def arrow_str_is_space(arr: PyArrowArray) -> PyArrowArray:
    """Check if strings contain only whitespace."""
    return pc.utf8_is_space(arr)


@register_kernel("str_is_title", "arrow")
def arrow_str_is_title(arr: PyArrowArray) -> PyArrowArray:
    """Check if strings are title-cased."""
    return pc.utf8_is_title(arr)


@register_kernel("str_count", "arrow")
def arrow_str_count(
    arr: PyArrowArray,
    pattern: str,
    regex: bool = True,
    python_regex: bool = False,
) -> PyArrowArray:
    """
    Count occurrences of a pattern in strings.

    Parameters
    ----------
    arr : PyArrowArray
        Input string array.
    pattern : str
        Pattern to count.
    regex : bool, default True
        Whether to treat pattern as regex (``Series.str.count`` always does).
    python_regex : bool, default False
        Answer as Python's ``re`` does (see ``regex_compat``).

    Returns
    -------
    PyArrowArray
        Integer array of counts.
    """
    if regex:
        rows, pattern_re2 = _regex_semantics(pattern, python_regex)
        result = pc.count_substring_regex(arr, pattern=pattern_re2)
        if rows is not None:
            compiled = re.compile(pattern)
            result = answer_in_python(
                arr, result, rows, lambda s: len(compiled.findall(s))
            )
        return result
    return pc.count_substring(arr, pattern=pattern)


@register_kernel("str_find", "arrow")
def arrow_str_find(
    arr: PyArrowArray,
    pattern: str,
    start: int = 0,
    end: int | None = None,
    regex: bool = False,
) -> PyArrowArray:
    """
    Find first occurrence of pattern in strings.

    Parameters
    ----------
    arr : PyArrowArray
        Input string array.
    pattern : str
        Pattern to find.
    regex : bool, default False
        Whether to treat pattern as regex.

    Returns
    -------
    PyArrowArray
        Integer array of positions (-1 if not found).
    """
    chunked = pa.chunked_array([arr]) if isinstance(arr, pa.Array) else arr
    # pc.find_substring returns a *byte* offset (== char offset only for ASCII)
    # and supports neither a search window nor regex; take the fast Arrow path
    # only for the default, ASCII, non-regex case and fall back to pandas (which
    # is character-based and honours start/end) otherwise.
    if not regex and start == 0 and end is None:
        all_ascii = pc.all(
            pc.equal(pc.utf8_length(chunked), pc.binary_length(chunked))
        ).as_py()
        if all_ascii:
            # int64 as eager's (Arrow gives int32 for a string column)
            return pc.find_substring(arr, pattern=pattern).cast(pa.int64())

    # Character-based, windowed, or regex find has no Arrow kernel here;
    # eager pandas evaluates it (no detour of the column through NumPy).

    raise KernelUnavailable("str_find needs character offsets")


@register_kernel("str_pad", "arrow")
def arrow_str_pad(
    arr: PyArrowArray, width: int, side: str = "left", fillchar: str = " "
) -> PyArrowArray:
    """
    Pad strings to a specified width.

    Parameters
    ----------
    arr : PyArrowArray
        Input string array.
    width : int
        Target width.
    side : str, default "left"
        Side to pad ("left", "right", or "both").
    fillchar : str, default " "
        Character to use for padding.

    Returns
    -------
    PyArrowArray
        Padded string array.
    """
    if side == "left":
        return pc.utf8_lpad(arr, width, padding=fillchar)
    elif side == "right":
        return pc.utf8_rpad(arr, width, padding=fillchar)
    else:
        # "both" - center
        return pc.utf8_center(arr, width, padding=fillchar)


@register_kernel("str_center", "arrow")
def arrow_str_center(
    arr: PyArrowArray, width: int, fillchar: str = " "
) -> PyArrowArray:
    """
    Center strings in a field of given width.

    Parameters
    ----------
    arr : PyArrowArray
        Input string array.
    width : int
        Target width.
    fillchar : str, default " "
        Character to use for padding.

    Returns
    -------
    PyArrowArray
        Centered string array.
    """
    return pc.utf8_center(arr, width, padding=fillchar)


@register_kernel("str_zfill", "arrow")
def arrow_str_zfill(arr: PyArrowArray, width: int) -> PyArrowArray:
    """
    Pad strings with zeros on the left.

    Parameters
    ----------
    arr : PyArrowArray
        Input string array.
    width : int
        Target width.

    Returns
    -------
    PyArrowArray
        Zero-padded string array.
    """
    return pc.utf8_zfill(arr, width)


@register_kernel("str_match", "arrow")
def arrow_str_match(
    arr: PyArrowArray,
    pattern: str,
    regex: bool = True,
    python_regex: bool = False,
) -> PyArrowArray:
    """
    Check if strings match a pattern.

    Parameters
    ----------
    arr : PyArrowArray
        Input string array.
    pattern : str
        Pattern to match.
    regex : bool, default True
        Whether to treat pattern as regex.
    python_regex : bool, default False
        Answer as Python's ``re`` does (see ``regex_compat``).

    Returns
    -------
    PyArrowArray
        Boolean array indicating matches.
    """
    # pandas .str.match is anchored at the start of the string (re.match),
    # whereas Arrow's match_substring[_regex] match anywhere. Anchor to agree.
    if regex:
        rows, pattern_re2 = _regex_semantics(pattern, python_regex)
        result = pc.match_substring_regex(arr, pattern="^(?:" + pattern_re2 + ")")
        if rows is not None:
            compiled = re.compile(pattern)
            result = answer_in_python(
                arr, result, rows, lambda s: compiled.match(s) is not None
            )
        return result
    return pc.starts_with(arr, pattern=pattern)


# =============================================================================
