from libc.math cimport fabs


cdef inline void add_exactly(double* total, double* lost, double x) noexcept nogil:
    """Add ``x`` to ``total``. ``lost`` holds what rounding has added to the total, for
    the next one to make up for (Kahan's sum, as in eager pandas' group-by)."""
    cdef double y = x - lost[0], t = total[0] + y
    cdef double c = (t - total[0]) - y
    # (neither infinite nor NaN)
    lost[0] = c if fabs(c) < 1e308 else 0.0
    total[0] = t
