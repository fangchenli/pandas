"""Kernels on columns held in NumPy.

(No text: the string methods of an object column are eager pandas'.)
"""

# (their import registers the kernels)
from pandas.lazy.backends.numpy import (  # noqa: F401
    core,
    datetime,
    join,
    neighbors,
    reductions,
    sort,
    window,
)
