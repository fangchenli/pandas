"""
Times of a zone in the lazy engine: the zone's UTC offsets as a table, and a loop
that adds to each time the offset of its period.

pandas searches the period of each time by bisection. Here the range of the table is
cut into places of equal width, few of which hold a clock change, so that a period is
found by one lookup.
"""

cimport cython
from cpython.datetime cimport tzinfo
from cython cimport Py_ssize_t
from libc.stdint cimport (
    INT64_MIN,
    int32_t,
    int64_t,
    uint64_t,
)

import numpy as np

from pandas._libs.tslibs.timezones cimport (
    get_dst_info,
    get_zoneinfo_twin,
    is_tzlocal,
    is_utc,
    treat_tz_as_zoneinfo,
)


def zone_periods(tzinfo tz):
    """
    The periods of one UTC offset that pandas has for ``tz``.

    Returns
    -------
    tuple of (ndarray[int64], ndarray[int64], bool) or None
        The UTC time in nanoseconds at which each period starts (``INT64_MIN + 1``
        for the first), its offset in nanoseconds, and whether the clock goes on
        changing by a rule after the last one. None where pandas asks the zone for
        each time.
    """
    if is_utc(tz):
        return (
            np.array([INT64_MIN + 1], dtype=np.int64),
            np.zeros(1, dtype=np.int64),
            False,
        )
    if is_tzlocal(tz) or (treat_tz_as_zoneinfo(tz) and get_zoneinfo_twin(tz) is None):
        return None
    starts, offsets, _, by_rule = get_dst_info(tz)
    return starts, offsets, bool(by_rule)


@cython.boundscheck(False)
@cython.wraparound(False)
def shift_by_period(
    const int64_t[::1] times,
    const int64_t[::1] starts,
    const int64_t[::1] shifts,
    const int32_t[::1] places,
    int64_t origin,
    int width,
    int64_t low,
    int64_t high,
    int64_t[::1] out,
    Py_ssize_t lo,
    Py_ssize_t hi,
):
    """
    ``out[i] = times[i] + shifts[p]`` for ``lo <= i < hi``, where ``p`` is the period
    that holds the time: ``starts[p] <= times[i] < starts[p + 1]``.

    ``places[b]`` is the period at ``origin + (b << width)``. A time outside ``low``
    to ``high``, or in a period whose shift is ``INT64_MIN``, gets ``INT64_MIN``, as a
    missing time does. Returns how many times that were not missing got it.
    """
    cdef:
        Py_ssize_t i, left = 0, n_places = places.shape[0]
        Py_ssize_t n_periods = shifts.shape[0]
        uint64_t place, last = <uint64_t>(n_places - 1)
        int64_t t, shift
        int32_t period

    if (
        lo < 0
        or hi > times.shape[0]
        or hi > out.shape[0]
        or n_places < 1
        or not 0 <= width < 64
        or starts.shape[0] != n_periods + 1
        or high >= starts[n_periods]
    ):
        raise ValueError("the rows, places or periods do not fit")
    for i in range(n_places):
        if not 0 <= places[i] < n_periods:
            raise ValueError("a place names no period")

    with nogil:
        for i in range(lo, hi):
            t = times[i]
            if t < low or t > high:
                left += t != INT64_MIN
                out[i] = INT64_MIN
                continue
            place = 0
            if t > origin:
                place = (<uint64_t>t - <uint64_t>origin) >> width
                if place > last:
                    place = last
            period = places[place]
            while t >= starts[period + 1]:
                period += 1
            shift = shifts[period]
            if shift == INT64_MIN:
                left += 1
                out[i] = INT64_MIN
            else:
                out[i] = t + shift
    return left
